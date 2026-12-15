//! MiniMax-H3 LoRA consumption (sc-18724) — the key→module map and, more importantly, the **alpha
//! resolution rule** the lightx2v turbo checkpoints need.
//!
//! **Strategy: forward-time residual** over [`mlx_gen::adapters::AdaptableLinear`], never a merged
//! weight. Every adaptable leaf in this DiT is one, dense or packed alike, so `base(x) + Σ
//! adapter.residual(x)` holds on **every** quant tier with no dequantization: the `q4` DiT folds the
//! turbo LoRA at the same strength the `bf16` one does. Quant tier is a creative choice in this
//! product, so an adapter whose result varied with it would be a real defect.
//!
//! # Key spaces: Diffusers/PEFT, ComfyUI, and the exact MiniMax-H3 trainer namespace
//!
//! `lightx2v/Minimax-h3-Turbo` publishes each adapter twice. The **diffusers** export is the one this
//! crate consumes:
//!
//! ```text
//! transformer_blocks.{0..49}.attn.{to_q,to_k,to_v,to_out.0}.lora_{A,B}.default.weight
//! transformer_blocks.{0..49}.ff.{net.0.proj,net.2}.lora_{A,B}.default.weight
//! token_refiner.refiner_blocks.{0,1}.…  (the same six leaves)
//! ```
//!
//! 624 tensors → **312 modules**, keyed *exactly* as [`crate::dit`] names its own weights, so the map
//! is a suffix strip and nothing else. Two properties of it are load-bearing:
//!
//! * **The `.default` infix is mandatory.** These are PEFT-with-adapter-name exports (upstream's own
//!   constants), and the shared `mlx_gen::adapters::loader` PEFT path strips only `.lora_A.weight` /
//!   `.lora_B.weight`. The infix is declared per crate — `mlx-gen-ltx`, `mlx-gen-sdxl` and
//!   `candle-gen-anima` all declare it, `mlx-gen-wan` does not — so this crate must.
//! * **The token refiner cannot be stubbed.** 24 of the 624 tensors target
//!   `token_refiner.refiner_blocks.{0,1}`; a stub puts them in `unmatched_paths` and fails the strict
//!   install. sc-17144 already required a real refiner for parity — this is a second, independent
//!   reason.
//!
//! The `_comfyui_` twin of each file is a **different module shape**, not a different spelling: it
//! fuses `to_q/to_k/to_v` into one `attn.qkv_proj` (block-diagonal `B`, concatenated `A`, alpha ×3)
//! and swaps the SwiGLU halves of `mlp.fc1` to `[gate | value]` — the published DiT is
//! `[value | gate]` ([`crate::layout`]). Folding it un-converted is shape-identical and computes
//! `w2(silu(value)·gate)`: precisely the sc-18740 defect a fully green parity suite did not see.
//!
//! It is detected by [`is_comfyui_key_space`] and **converted** by [`convert_comfyui_key_space`]
//! (sc-19443). sc-18724 refused it instead, which was correct for the *published* set — every
//! comfyui file has a byte-equivalent diffusers twin in the same repo — but SceneWorks accepts
//! **user-supplied** LoRAs (epics 15404 / 14015) and community adapters are frequently distributed
//! in ComfyUI format only, so a refusal left a real input with no path forward. The detection itself
//! is unchanged: a file reaching the fold path in the wrong key space is still a
//! silent-corruption bug.
//!
//! # Generic kohya and unknown layouts (SW-7096)
//!
//! A `lora_unet_` file **without** the trainer's `networks.lora_minimax_h3` stamp is generic
//! kohya — what community trainers write, often over a subset of the blocks. Every key is rewritten
//! to its dotted module path by the shared `gen_core` mapping ([`convert_kohya_key_space`]), on
//! either module spelling (diffusers `transformer_blocks.{i}.attn.to_q` or native
//! `blocks.{i}.attn.qkv_proj`, which then takes the ComfyUI conversion above). A key that names no
//! module refuses the whole file, listing every such key; a dotted file carrying anything but LoRA
//! factors and alphas ([`unknown_lora_keys`]) is refused the same way. Nothing is ever partially
//! applied. The same install serves the image DiT ([`MiniMaxH3AdapterHost`]) and a streamed block
//! stack, whose rebuilt blocks receive the residuals again on every window
//! ([`crate::residency`]).
//!
//! # The alpha trap — why neither existing path can load these files
//!
//! The effective fold is `scale · alpha / rank`, and lightx2v's diffusers exports carry the alpha as a
//! **bare top-level `__metadata__` string** (`{"alpha": "8"}`) with **no `rank` key**, no per-target
//! `.alpha` tensor and no `lora_adapter_metadata` blob. Both in-tree paths mishandle that silently:
//!
//! | path | reads | on `alpha=8, rank=128` | error? |
//! | --- | --- | --- | --- |
//! | shared PEFT ([`mlx_gen::gen_core::weightsmeta`], sc-5513) | `lora_adapter_metadata` | absent ⇒ `alpha = rank` ⇒ scale **1.0** — **16× too strong** | none |
//! | `wmeta::parse_rank_alpha(meta("rank"), meta("alpha"))` (the LoKr path) | `rank`/`alpha` strings | no `rank` ⇒ rank `1.0`, alpha `8` ⇒ scale **8.0** — **128× too strong** | none |
//!
//! [`resolve_alpha`] reads the declared value, and the fallback for a file that declares none is a
//! **per-family policy**, [`AbsentLoraAlpha`]:
//!
//! * **H3 video — [`AbsentLoraAlpha::H3_VIDEO`] = [`DEFAULT_LORA_ALPHA`] = 8, never rank.** That is
//!   upstream `inference_minimax_h3.py`'s assumption, and the published `…_4step_v0.1` turbo file
//!   ships no alpha and must fold at `8/128` (measured in sc-18724).
//! * **H3-Image — [`AbsentLoraAlpha::H3_IMAGE`] = the target's rank** (fold `1.0`): the
//!   diffusers / PEFT / ComfyUI convention the image LoRAs are trained under. The rank is the one of
//!   the module the alpha describes — for a fused ComfyUI `attn.qkv_proj` that is the FUSED rank,
//!   resolved before the split, so the block-diagonal `÷3` still lands every q/k/v target on `1.0`.
//!
//! A declared alpha always wins over either fallback. Alpha differs *per file inside one repo*, so it
//! is read from the file every time and never hardcoded per family — measured across the published
//! video set:
//!
//! | file | `__metadata__` | rank (from shapes) | effective scale at strength 1.0 |
//! | --- | --- | --- | --- |
//! | `…_4step_v1.0_768p_bf16` | `alpha: "128"` | 128 | **1.0** |
//! | `…_8step_v1.0_bf16` | `alpha: "8"` | 128 | **0.0625** |
//! | `…_ref2v_…_4step_v0.1_bf16` | `alpha: "8"` | 128 | **0.0625** |
//! | `…_4step_v0.1` | *(none)* | 128 | **0.0625** (the default alpha) |
//!
//! Rank comes from the **factor shapes** (`lora_A` is `[r, in]`), as upstream's
//! `_validate_lora_state_dict` derives it — never from a metadata string. **Both** declared spellings
//! are cross-checks only, never sources: a `__metadata__["rank"]` string *and* a PEFT
//! `lora_adapter_metadata` `r` / `rank_pattern` that disagrees with the shapes is a hard error, not
//! a silent pick. That is a deliberate divergence from the shared loader, which takes
//! `cfg_rank.unwrap_or(factor_rank)` and so lets a blob `{"r": 8}` over rank-128 factors fold at
//! `8/8 = 1.0` instead of `8/128 = 0.0625` — the same 16× class as the alpha trap below, and just as
//! silent. PEFT writes `r` equal to the factor rank, so rejecting a disagreement rejects nothing
//! legitimate; no published turbo file carries a blob at all.
//!
//! ## The precedence chain, in one place
//!
//! Alpha reaches a target through exactly one ordering, [`resolve_target_alpha`]:
//!
//! ```text
//! per-target `.alpha` tensor  →  PEFT `lora_adapter_metadata`  →  __metadata__["alpha"]  →  AbsentLoraAlpha
//! ```
//!
//! **[`convert_comfyui_key_space`] resolves the same chain**, before it splits a fused `qkv_proj`,
//! and emits the split-adjusted result as an explicit per-target `.alpha`. That is not a tidiness
//! point: the conversion's block-diagonal `÷3` is what holds `alpha/rank` fixed across the un-fuse,
//! and a conversion that could only see the in-band `.alpha` tensor let the other three spellings
//! route around it — installing `Ok` and folding attention 3× too strong against the same file's
//! FFN. Since **no published file for this family carries an in-band `.alpha` at all**, that was the
//! dominant path, not an edge case.

use std::collections::BTreeMap;

use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;

use mlx_gen::adapters::loader::{
    apply_lokr, apply_lokr_thirdparty, is_lokr, is_lokr_keys, ApplyReport,
};
use mlx_gen::adapters::{AdaptableHost, Adapter};
use mlx_gen::array::scalar;
use mlx_gen::gen_core::weightsmeta::{
    classify_minimax_h3_lora_key_space, parse_minimax_h3_trainer_key,
    rewrite_minimax_h3_kohya_keys, validate_minimax_h3_trainer_layout, LoraAdapterMeta,
    MiniMaxH3LoraKeySpace, MiniMaxH3TrainerLayout, MiniMaxH3TrainerRole, LORA_ADAPTER_METADATA_KEY,
    MINIMAX_H3_TOKEN_REFINER_METADATA_KEY,
};
use mlx_gen::runtime::{AdapterKind, AdapterSpec};
use mlx_gen::weights::{to_f32, Weights};
use mlx_gen::{Error, Result};

use crate::dit::config::MiniMaxH3DitConfig;
use crate::dit::MiniMaxH3Dit;
use crate::tensor::slice_axis;
/// The alpha upstream's `inference_minimax_h3.py` assumes when a LoRA declares none —
/// `DEFAULT_LORA_ALPHA = 8`.
///
/// **This is the H3 VIDEO fallback ([`AbsentLoraAlpha::H3_VIDEO`]), and it is deliberately not the
/// rank.** Falling back to the rank (what both in-tree paths do) makes `alpha/rank == 1.0`, which is
/// the *correct* answer for exactly one of the published turbo files and 16× too strong for the
/// rest. `…_4step_v0.1` ships no alpha at all and must fold at `8/128 = 0.0625`. H3-Image does not
/// use it: see [`AbsentLoraAlpha::H3_IMAGE`].
pub const DEFAULT_LORA_ALPHA: f32 = 8.0;

/// What alpha a target folds at when its LoRA declares none anywhere — no per-target `.alpha`, no
/// PEFT `lora_adapter_metadata` alpha and no `__metadata__["alpha"]`. The policy is per family,
/// chosen by the install entry point ([`apply_minimax_h3_adapters`] for video,
/// [`apply_minimax_h3_image_adapters`] for H3-Image).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AbsentLoraAlpha {
    /// A fixed alpha, whatever the rank. H3 video uses [`DEFAULT_LORA_ALPHA`] (upstream's 8).
    Fixed(f32),
    /// `alpha = rank` of the module the alpha describes, so the fold is exactly `1.0` — the
    /// diffusers / PEFT / ComfyUI convention H3-Image LoRAs are trained under.
    Rank,
}

impl AbsentLoraAlpha {
    /// H3 video: upstream's [`DEFAULT_LORA_ALPHA`].
    pub const H3_VIDEO: Self = Self::Fixed(DEFAULT_LORA_ALPHA);
    /// H3-Image: the community `alpha = rank` convention.
    pub const H3_IMAGE: Self = Self::Rank;

    /// The fallback alpha for a module of rank `rank`.
    pub fn alpha_at_rank(self, rank: f32) -> f32 {
        match self {
            Self::Fixed(alpha) => alpha,
            Self::Rank => rank,
        }
    }
}

/// The top-level `__metadata__` key lightx2v stamps the alpha into, as a **string**.
pub const ALPHA_METADATA_KEY: &str = "alpha";

/// The top-level `__metadata__` key a rank would be stamped into. Read only to **cross-check** the
/// factor shapes — never as the source of the rank. See [`resolve_rank`].
pub const RANK_METADATA_KEY: &str = "rank";

/// LoRA key namespace prefixes stripped, longest-first. The published turbo files carry **none** of
/// these (their keys are bare `transformer_blocks.…` / `token_refiner.…`, identical to the
/// checkpoint's own naming); the list exists so a re-export that adds the usual diffusers namespace
/// still resolves. `diffusion_model.` is the ComfyUI namespace and is only ever reached by a file
/// that already passed [`is_comfyui_key_space`].
pub const PREFIXES: [&str; 4] = [
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
];

/// Which half of a LoRA a key names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// `lora_A` / `lora_down` — the `[rank, in]` down factor.
    Down,
    /// `lora_B` / `lora_up` — the `[out, rank]` up factor.
    Up,
    /// A per-target `.alpha` scalar (kohya / SceneWorks-trainer convention).
    Alpha,
}

/// Factor suffix → role, exact-matched. The **`.default` adapter-name infix** is what the published
/// turbo files use and what the shared PEFT loader does not strip; the bare forms are accepted too so
/// a re-export that drops the adapter name still loads.
const SUFFIXES: [(&str, Role); 9] = [
    (".lora_A.default.weight", Role::Down),
    (".lora_B.default.weight", Role::Up),
    (".lora_down.default.weight", Role::Down),
    (".lora_up.default.weight", Role::Up),
    (".lora_A.weight", Role::Down),
    (".lora_B.weight", Role::Up),
    (".lora_down.weight", Role::Down),
    (".lora_up.weight", Role::Up),
    (".alpha", Role::Alpha),
];

/// The six adaptable leaves every DiT block and every token-refiner block exposes, in the published
/// diffusers spelling. `to_out.0` and `net.{0.proj,2}` keep their `nn.Sequential` indices.
pub const BLOCK_TARGETS: [&str; 6] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];

/// The AdaLN modulation topology of the checkpoint an adapter install lands on.
///
/// The strict install classifies every target it could not resolve against this axis, because the
/// two topologies make an unmatched AdaLN stem mean different things. On the full path the module
/// exists but is deliberately not adapter-addressable. On the pruned coordinate-table path
/// (sc-26684) the full-width module does not exist at all, the reduced projections are owned by
/// the curve runtime and are bound into the pruning identity, and **no validated full→pruned
/// transformation exists for an adapter delta** — the table stores `U·S` and the projections
/// `W·Vh.T` of the *centered, post-SiLU* embedding curve, so a full-trained delta cannot be mapped
/// onto them without the basis the checkpoint never ships. Folding such a delta onto the curve,
/// rederiving a basis from the table, or dropping the target silently would each be a substitution
/// the story refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaLnSurface {
    /// Full timestep-MLP path: `time_embedder`, full-width per-block `adaln_proj.linear`, and
    /// full-width `norm_out.linear` exist as weights.
    FullTimestepMlp,
    /// Curve topology: the timestep MLP is absent and the reduced projections live in the curve
    /// runtime. Body leaves (attention/FFN) are unchanged.
    PrunedCurve,
    /// MiniMax-H3-Image (SW-7096): every linear layer of the image DiT is adapter-addressable —
    /// the block and refiner leaves, each block's `adaln_proj.linear`, `proj_in`,
    /// `context_embedder`, `time_embedder.linear_{1,2}`, `norm_out.linear` and every
    /// `pdd_proj_out.{i}` head — so an unmatched target names no module at all.
    ImageAllLinears,
}

/// The AdaLN stems a full-topology adapter may name that are never adapter-addressable, paired
/// with the human wording the refusal uses. `time_embedder` matches as a path segment; the two
/// projections match as dotted suffixes on the normalized module stem.
const ADALN_SURFACE_TARGETS: [(&str, &str); 3] = [
    (
        "time_embedder",
        "the full timestep-MLP embedding (`time_embedder`)",
    ),
    (
        "adaln_proj.linear",
        "a block's AdaLN projection (`adaln_proj.linear`)",
    ),
    (
        "norm_out.linear",
        "the final AdaLN projection (`norm_out.linear`)",
    ),
];

/// Real modules on **both** topologies that no LoRA/LoKr can attach to — the bias-Linear I/O
/// heads and the RMS norms the DiT owns directly. An unmatched stem landing here gets the
/// "exists but is excluded from the adapter surface" refusal rather than the generic miss.
const NON_ADAPTER_MODULE_STEMS: [&str; 8] = [
    "proj_in",
    "audio_proj_in",
    "proj_out",
    "audio_proj_out",
    "context_embedder",
    "norm_out.norm",
    "norm1",
    "norm2",
];

/// Whether a matched-nothing module stem names the topology-dependent AdaLN modulation surface.
fn is_adaln_surface_target(path: &str) -> bool {
    ADALN_SURFACE_TARGETS.iter().any(|(stem, _)| match *stem {
        s if s.contains('.') => path.ends_with(s),
        s => path.split('.').any(|seg| seg == s),
    })
}

/// Whether a matched-nothing module stem names a real module no H3 adapter can ever attach to.
fn is_known_non_adapter_module(path: &str) -> bool {
    NON_ADAPTER_MODULE_STEMS
        .iter()
        .any(|stem| path == *stem || path.ends_with(stem))
}

/// What a matched-nothing adapter target means on a given [`AdaLnSurface`] — the typed half of
/// the strict install's refusal contract (sc-26688). `unmatched_targets_error` renders these
/// classes; tests assert the classification directly instead of pinning message wording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmatchedTargetClass {
    /// A full-topology AdaLN target against a pruned coordinate-table checkpoint: refused as a
    /// topology mismatch, with no validated full→pruned transformation to apply.
    PrunedCurveTopologyMismatch,
    /// A real module on this checkpoint that no H3 adapter can ever attach to.
    DeliberatelyExcluded,
    /// No such module on this checkpoint — the generic strict-install miss.
    NoSuchModule,
}

/// Classify one normalized, matched-nothing module stem against the checkpoint's surface.
pub fn classify_unmatched_target(path: &str, surface: AdaLnSurface) -> UnmatchedTargetClass {
    if surface == AdaLnSurface::ImageAllLinears {
        return UnmatchedTargetClass::NoSuchModule;
    }
    if is_adaln_surface_target(path) {
        return match surface {
            AdaLnSurface::PrunedCurve => UnmatchedTargetClass::PrunedCurveTopologyMismatch,
            AdaLnSurface::FullTimestepMlp | AdaLnSurface::ImageAllLinears => {
                UnmatchedTargetClass::DeliberatelyExcluded
            }
        };
    }
    if is_known_non_adapter_module(path) {
        return UnmatchedTargetClass::DeliberatelyExcluded;
    }
    UnmatchedTargetClass::NoSuchModule
}

/// The strict-install refusal for unmatched targets, classified by the checkpoint's AdaLN
/// topology (sc-26688).
///
/// Everything here is an **error** — the classification only names the cause, exactly as the
/// strict install demands: an unmatched target is surfaced, never dropped, and the install never
/// returns `Ok` with targets unresolved. The per-path classification is
/// [`classify_unmatched_target`] — the typed contract the tests assert; this render names the
/// cause and lists every offending stem so a user can act on it.
fn unmatched_targets_error(paths: &[String], surface: AdaLnSurface) -> Error {
    let worst = paths
        .iter()
        .map(|p| classify_unmatched_target(p, surface))
        .max_by_key(|class| match class {
            UnmatchedTargetClass::PrunedCurveTopologyMismatch => 2,
            UnmatchedTargetClass::DeliberatelyExcluded => 1,
            UnmatchedTargetClass::NoSuchModule => 0,
        })
        .expect("at least one unmatched path");
    match worst {
        UnmatchedTargetClass::PrunedCurveTopologyMismatch => Error::Msg(format!(
            "minimax_h3 adapters: {} adapter target(s) address the full timestep-MLP AdaLN surface, \
             which this pruned coordinate-table checkpoint does not carry in adapter-addressable \
             form: the reduced projections are owned by the curve runtime and bound into its \
             pruning identity, and no validated full→pruned transformation exists for an adapter \
             delta. Refusing rather than dropping the targets, folding them onto the table, or \
             rederiving a basis. All unmatched targets: {:?}",
            paths.len(),
            paths
        )),
        UnmatchedTargetClass::DeliberatelyExcluded => Error::Msg(format!(
            "minimax_h3 adapters: {} adapter target(s) name real modules that no MiniMax-H3 adapter \
             can attach to — the adapter surface is exactly the attention/FFN leaves \
             (`attn.to_q/to_k/to_v/to_out.0`, `ff.net.0.proj/2`) of every transformer and \
             token-refiner block. Refusing rather than dropping. All unmatched targets: {:?}",
            paths.len(),
            paths
        )),
        UnmatchedTargetClass::NoSuchModule => Error::Msg(format!(
            "minimax_h3 adapters: {} adapter target(s) matched no module (surfaced, not silently \
             dropped): {:?}",
            paths.len(),
            paths
        )),
    }
}

/// A model the MiniMax-H3 adapter install can target: an [`AdaptableHost`] over the
/// `transformer_blocks.{i}.…` / `token_refiner.…` surface that also knows its AdaLN topology, which
/// decides what an unmatched target means.
///
/// Implemented by the video DiT ([`MiniMaxH3Dit`], resident or deferred) and by the image DiT
/// ([`crate::h3_image::MiniMaxH3ImageDit`]), which run the same block and refiner layers, so one
/// install serves both families.
pub trait MiniMaxH3AdapterHost: AdaptableHost {
    /// The AdaLN modulation topology the install lands on.
    fn adapter_surface(&self) -> AdaLnSurface;
}

impl MiniMaxH3AdapterHost for MiniMaxH3Dit {
    fn adapter_surface(&self) -> AdaLnSurface {
        MiniMaxH3Dit::adapter_surface(self)
    }
}

/// A bare block stream is an install target too (SW-7096): its slots are the block leaves, so an
/// adapter for a streamed stack installs exactly as it does on a resident one. It holds block
/// bodies only — no AdaLN projection on either topology — so an AdaLN target is unmatched and
/// named as the deliberately non-addressable full-path surface; a model over a pruned checkpoint
/// installs through its own host ([`MiniMaxH3Dit`]), which reports its real topology.
impl MiniMaxH3AdapterHost for crate::residency::DitBlockStream {
    fn adapter_surface(&self) -> AdaLnSurface {
        AdaLnSurface::FullTimestepMlp
    }
}

/// Outcome of applying the MiniMax-H3 adapter specs.
#[derive(Debug, Default, PartialEq)]
pub struct MiniMaxH3LoraReport {
    /// Target modules that received a residual.
    pub applied: usize,
    /// Adapter module paths that resolved to no module — surfaced, never silently dropped.
    /// [`apply_minimax_h3_adapters`] refuses to return with this non-empty.
    pub unmatched_paths: Vec<String>,
    /// How many specs arrived in the ComfyUI key space and were converted (sc-19443). Zero for
    /// every published diffusers file.
    pub converted_from_comfyui: usize,
    /// How many specs arrived in the exact `networks.lora_minimax_h3` trainer namespace.
    pub converted_from_trainer: usize,
    /// How many specs arrived as generic kohya `lora_unet_` files and were rewritten to dotted
    /// keys (SW-7096).
    pub converted_from_kohya: usize,
    /// Source trainer targets applied before fused QKV expands into q/k/v runtime modules.
    pub trainer_source_targets_applied: usize,
    /// Distinct source factor ranks observed across trainer adapters, sorted for stable receipts.
    pub trainer_ranks: Vec<usize>,
    /// Distinct per-target alphas observed across trainer adapters, sorted for stable receipts.
    pub trainer_alphas: Vec<f32>,
    /// Source tensors forced and GPU-view-verified at the load boundary (sc-23402 / sc-22414),
    /// summed over every spec — the whole of each adapter file, since every tensor in it is a
    /// candidate factor. The number is the **return value of** `verify_adapter_file`, so a build
    /// that drops the verification reports zero here rather than an unchanged tally.
    pub verified_source_tensors: usize,
}

/// Force and GPU-view-verify (sc-22414) **every** tensor of one adapter file, returning how many
/// were verified.
///
/// `Weights::from_file` leaves each tensor a lazy `Load` on the CPU stream, and for an adapter that
/// is the whole read set: an `a`/`b` pair (or a LoKr factor) is first consumed inside
/// `mlx_gen::adapters::AdaptableLinear`'s residual — a Metal kernel in denoise step 1. That is
/// precisely the sc-22414 seam, in the one shape of it with **no** symptom: a stale all-zero `a`/`b`
/// yields a zero residual, so the render comes out at base strength with no refusal, no degeneracy
/// trip and no unmatched-target error. Adapters are installed in `MiniMaxH3::load_task_dit` for
/// **both** denoise paths, `ref2va` included, so this is on the same route as every other cold load
/// sc-23402 verified.
///
/// [`mlx_gen::weights::Weights::materialize`] is the same evaluate-then-`verify_gpu_view` primitive
/// the other groups use, batched at 512 MiB. A converted file ([`convert_comfyui_key_space`],
/// [`convert_minimax_h3_trainer_key_space`]) is covered transitively: its factors are graph nodes
/// over these verified buffers, not fresh `Load`s.
fn verify_adapter_file(w: &Weights) -> Result<usize> {
    w.materialize()?;
    Ok(w.len())
}

/// Every module path a MiniMax-H3 adapter can address, at `cfg`'s geometry: `num_layers` transformer
/// blocks and `num_refiner_layers` refiner blocks × the six [`BLOCK_TARGETS`]. 312 at the shipped
/// geometry (50·6 + 2·6), which is exactly the module count of each published turbo file.
///
/// Derived from the config rather than hardcoded, and asserted to resolve through
/// [`AdaptableHost::adaptable_mut`], so this list and the model tree cannot drift apart.
pub fn adapter_target_paths(cfg: &MiniMaxH3DitConfig) -> Vec<String> {
    let mut v = Vec::new();
    for i in 0..cfg.num_layers {
        v.extend(
            BLOCK_TARGETS
                .iter()
                .map(|t| format!("transformer_blocks.{i}.{t}")),
        );
    }
    for i in 0..cfg.num_refiner_layers {
        v.extend(
            BLOCK_TARGETS
                .iter()
                .map(|t| format!("token_refiner.refiner_blocks.{i}.{t}")),
        );
    }
    v
}

/// Strip a known namespace prefix and apply top-level native→diffusers aliases via
/// `gen_core::adapter_routing::families::minimax_h3_alias_table` (`WGT-3`).
pub fn normalize_minimax_h3_key(key: &str) -> String {
    use mlx_gen::gen_core::adapter_routing::{families, AdapterResolution};
    let stem = PREFIXES
        .iter()
        .find_map(|p| key.strip_prefix(p))
        .unwrap_or(key);
    // Keep ComfyUI block stems intact for the dedicated ComfyUI tensor splitter; apply the shared
    // pure-data top-level aliases via `minimax_h3_alias_table`.
    if stem.starts_with("blocks.") || stem.starts_with("token_refiner.refiner_blocks.") {
        return stem.to_string();
    }
    let table = families::minimax_h3_alias_table();
    match table.resolve_stem(stem, &BTreeMap::new()) {
        AdapterResolution::Matched(mut targets) if targets.len() == 1 => {
            targets.pop().unwrap().canonical_module
        }
        _ => stem.to_string(),
    }
}

/// The native (`transformer/`, ComfyUI) names of the top-level linears and their diffusers names
/// (SW-7096). Each pair is a pure rename: the published H3-Image `transformer/` and
/// `transformer_diffusers/` tensors are byte-identical under it (checked tensor by tensor, and the
/// renames diffusers' `convert_minimax_h3_to_diffusers.py` applies). `final_layer.video_out` is
/// not here: it is the base single output head, which a PDD release replaces per step — see
/// [`NATIVE_OUTPUT_HEAD`].
///
/// One table, shared with the header-only adapter pricer (`gen_core_h3::h3_adapter_memory`), so
/// memory admission routes a native-named LoRA to the module this install adapts.
pub const NATIVE_TOP_LEVEL: [(&str, &str); 5] = gen_core_h3::h3_adapter_memory::NATIVE_TOP_LEVEL;

/// The native single output head (SW-7096). On MiniMax-H3-Image it applies to **every** per-step
/// head `pdd_proj_out.{i}`: the PDD heads replace this head step by step, and ComfyUI — the loader
/// that consumes native-named LoRAs — patches a single-head `video_out` LoRA onto the base row
/// block every step's head is built from. A host with no per-step heads leaves it unmatched.
pub const NATIVE_OUTPUT_HEAD: &str = gen_core_h3::h3_adapter_memory::NATIVE_OUTPUT_HEAD;

/// `true` if `w` is a lightx2v **`_comfyui_`** export rather than the diffusers one.
///
/// Detected on the **keys** (`attn.qkv_proj` / `attn.out_proj` / `mlp.fc{1,2}` — module names that do
/// not exist in the diffusers layout at all) rather than only on the `target_format` metadata stamp,
/// so a re-export that drops the stamp is still caught.
///
/// **Not relaxed by sc-19443.** That story changed what happens *after* detection (convert instead
/// of refuse), never the detection itself: a file that reaches the fold path in the wrong key space
/// is a silent-corruption bug.
pub fn is_comfyui_key_space(w: &Weights) -> bool {
    w.keys().any(|k| {
        k.contains(".attn.qkv_proj.") || k.contains(".attn.out_proj.") || k.contains(".mlp.fc")
    })
}

/// The LoRA rank for one module, from the **factor shapes**: `down` is stored `[rank, in]`, so the
/// rank is its leading dim. Mirrors upstream's `_validate_lora_state_dict`.
///
/// `meta_rank` is a top-level `__metadata__["rank"]`, read only to cross-check. A value that
/// disagrees with the shapes is an error rather than a silent pick — the failure the shared LoKr path
/// makes invisible is exactly a rank taken from (missing) metadata instead of from the tensors.
pub fn resolve_rank(path: &str, down: &Array, meta_rank: Option<&str>) -> Result<f32> {
    if down.shape().len() != 2 {
        return Err(Error::Msg(format!(
            "minimax_h3 adapter '{path}': lora_A must be 2-D [rank, in], got {:?}",
            down.shape()
        )));
    }
    let rank = down.shape()[0];
    if rank <= 0 {
        return Err(Error::Msg(format!(
            "minimax_h3 adapter '{path}': zero rank (empty lora_A factor) — `alpha/rank` would be \
             non-finite and NaN-poison the residual"
        )));
    }
    if let Some(raw) = meta_rank {
        let declared = raw.trim().parse::<f32>().map_err(|_| {
            Error::Msg(format!(
                "minimax_h3 adapter '{path}': __metadata__[\"{RANK_METADATA_KEY}\"] = {raw:?} is \
                 not a number"
            ))
        })?;
        if declared != rank as f32 {
            return Err(Error::Msg(format!(
                "minimax_h3 adapter '{path}': __metadata__[\"{RANK_METADATA_KEY}\"] = {declared} \
                 disagrees with the lora_A factor rank {rank}; the shapes are authoritative, so \
                 this file is inconsistent rather than merely under-specified"
            )));
        }
    }
    Ok(rank as f32)
}

/// The file-level LoRA alpha a file **declares**: top-level `__metadata__["alpha"]`, or `None` when
/// the key is absent. The fallback for `None` is the family's [`AbsentLoraAlpha`], applied per target
/// by [`resolve_target_alpha`] at that target's rank.
///
/// An `alpha` that is present but unparseable or non-finite is an **error**, not a fall-through to the
/// fallback: a typo'd stamp silently folding at the default is the same class of bug this function
/// exists to close. See [`parse_alpha_metadata`] for the accepted spelling.
pub fn resolve_alpha(w: &Weights) -> Result<Option<f32>> {
    w.metadata(ALPHA_METADATA_KEY)
        .map(parse_alpha_metadata)
        .transpose()
}

/// Parse a `__metadata__["alpha"]` string: a finite number at the start (after optional
/// whitespace), followed by the end of the string or by whitespace and arbitrary trailing text.
/// `"8"`, `" 8 "`, `"128"` and the community spelling `"16 (scaling 1.0)"`
/// (akhaliq/MiniMax-H3-Image-Character-Swap) all parse; a string with no leading number (`""`,
/// `"abc 16"`, `"nan"`, `"inf"`), a number glued to more text (`"0x10"`, `"1_000"`, `"16/32"`), or a
/// non-finite number is an error naming the key and quoting the raw value.
pub fn parse_alpha_metadata(raw: &str) -> Result<f32> {
    let refuse = || {
        Error::Msg(format!(
            "minimax_h3 adapter: __metadata__[\"{ALPHA_METADATA_KEY}\"] = {raw:?} does not begin \
             with a finite number"
        ))
    };
    let s = raw.trim_start();
    let number = leading_number(s).ok_or_else(refuse)?;
    if !s[number.len()..]
        .chars()
        .next()
        .is_none_or(char::is_whitespace)
    {
        return Err(refuse());
    }
    let alpha = number.parse::<f32>().map_err(|_| refuse())?;
    if !alpha.is_finite() {
        return Err(refuse());
    }
    Ok(alpha)
}

/// The longest leading decimal literal of `s` — optional sign, digits with an optional fraction, and
/// an optional exponent that has digits — or `None` when `s` does not start with one. Spelled-out
/// specials (`nan`, `inf`) carry no digit and are never a literal here.
fn leading_number(s: &str) -> Option<&str> {
    let b = s.as_bytes();
    let digits = |mut i: usize| {
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        i
    };
    let mut end = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let int_end = digits(end);
    let mut any_digit = int_end > end;
    end = int_end;
    if b.get(end) == Some(&b'.') {
        let frac_end = digits(end + 1);
        any_digit |= frac_end > end + 1;
        end = frac_end;
    }
    if !any_digit {
        return None;
    }
    if matches!(b.get(end), Some(b'e' | b'E')) {
        let sign = usize::from(matches!(b.get(end + 1), Some(b'+' | b'-')));
        let exp_end = digits(end + 1 + sign);
        if exp_end > end + 1 + sign {
            end = exp_end;
        }
    }
    Some(&s[..end])
}

/// `alpha/rank` — the fold the residual carries, computed in f64 then narrowed, matching a
/// reference's Python-float arithmetic. The user's `AdapterSpec::scale` multiplies this at the
/// residual, so a strength-1.0 install folds at exactly this number.
pub fn alpha_rank_fold(alpha: f32, rank: f32) -> f32 {
    (alpha as f64 / rank as f64) as f32
}

/// **The one alpha precedence chain**, used by both the install and the ComfyUI conversion:
///
/// ```text
/// per-target `.alpha` tensor  →  PEFT `lora_adapter_metadata`  →  __metadata__["alpha"]  →  absent.alpha_at_rank(rank)
/// ```
///
/// `rank` is the rank of the module the resolved alpha describes; it is read only by the
/// [`AbsentLoraAlpha::Rank`] fallback. For a fused ComfyUI `attn.qkv_proj` that is the fused rank,
/// resolved before the split.
///
/// Factored out because the *conversion* has to resolve it too, and resolving only part of it there
/// is the sc-19443 review's measured silent-corruption bug: `convert_comfyui_key_space` used to see
/// nothing but the in-band `.alpha` tensor, so a ComfyUI file whose alpha lived in the PEFT blob or
/// in `__metadata__` (the **dominant** spelling for this family — every published lightx2v file
/// stamps it there and ships no `.alpha` tensor at all) emitted no per-target alpha, and the
/// block-diagonal `÷3` that holds `alpha/rank` fixed across the qkv un-fuse never ran. The file then
/// installed `Ok`, with no error, folding attention **3× too strong** against its own FFN.
///
/// `file_alpha` is the caller's already-resolved [`resolve_alpha`] result, so a malformed
/// `__metadata__["alpha"]` is still an error rather than a fall-through to the fallback.
pub fn resolve_target_alpha(
    in_band: Option<f32>,
    blob_alpha: Option<f32>,
    file_alpha: Option<f32>,
    absent: AbsentLoraAlpha,
    rank: f32,
) -> f32 {
    in_band
        .or(blob_alpha)
        .or(file_alpha)
        .unwrap_or_else(|| absent.alpha_at_rank(rank))
}

// ─── sc-19443: the ComfyUI key space ───────────────────────────────────────────────────────────

/// Map leading raw H3 containers (`blocks.`, `token_refiner.blocks.`) to diffusers without
/// rewriting nested or unknown containers — the shared normalizer the pricer uses too.
use gen_core_h3::h3_adapter_memory::normalize_raw_container as normalize_comfy_container;

/// The four ComfyUI module names a MiniMax-H3 LoRA can name.
///
/// An **enum, not a `&str`**: `split_comfy_leaf` can only ever return one of these four, so a
/// `match` on the string form needed a catch-all arm that no input could reach — an unreachable arm
/// reads like a runtime guard while guarding nothing. With the enum the match is exhaustive by the
/// type system, and a fifth ComfyUI module cannot be added without the compiler naming every site
/// that must handle it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComfyLeaf {
    /// `attn.qkv_proj` — the fused q/k/v projection, split into three diffusers targets.
    Qkv,
    /// `attn.out_proj` → `attn.to_out.0`, a pure rename.
    OutProj,
    /// `mlp.fc1` → `ff.net.0.proj`, renamed **and** SwiGLU-half-swapped.
    Fc1,
    /// `mlp.fc2` → `ff.net.2`, a pure rename.
    Fc2,
}

/// Split `path` into `(container, comfy_leaf)` on the last ComfyUI module name it carries.
fn split_comfy_leaf(path: &str) -> Option<(&str, ComfyLeaf)> {
    for (name, leaf) in [
        ("attn.qkv_proj", ComfyLeaf::Qkv),
        ("attn.out_proj", ComfyLeaf::OutProj),
        ("mlp.fc1", ComfyLeaf::Fc1),
        ("mlp.fc2", ComfyLeaf::Fc2),
    ] {
        if let Some(head) = path.strip_suffix(name) {
            return Some((head.trim_end_matches('.'), leaf));
        }
    }
    None
}

/// Swap the two row halves of an output-side factor — `[gate | value] → [value | gate]`.
///
/// The DiT's `ff.net.0.proj` emits `[value | gate]` ([`crate::layout`]); ComfyUI's `mlp.fc1` emits
/// `[gate | value]`. A LoRA's `lora_B` is the **output-side** factor, so the swap lands on its rows
/// and `lora_A` is untouched — the input contraction is unchanged.
///
/// Folding without this swap computes `w2(silu(value)·gate)`: shape-identical, plausible output, and
/// the sc-18740 defect that shipped green at cosine 0.73–0.78.
fn swap_row_halves(path: &str, t: &Array) -> Result<Array> {
    let rows = t.shape()[0];
    if rows % 2 != 0 {
        return Err(Error::Msg(format!(
            "minimax_h3 adapter '{path}': a gated projection factor must have an even row count, \
             got {rows}"
        )));
    }
    let half = rows / 2;
    let gate = slice_axis(t, 0, 0, half)?;
    let value = slice_axis(t, 0, half, rows)?;
    Ok(concatenate_axis(&[value, gate], 0)?)
}

/// Whether `up` `[3·out, 3·r]` is **block-diagonal** at block `(out, r)` — every off-diagonal block
/// exactly zero.
///
/// Measured on the bytes, never assumed. It is what distinguishes the two legitimate fused forms in
/// [`convert_comfyui_key_space`], and a wrong answer in either direction changes the per-projection
/// rank and therefore the fold.
fn is_block_diagonal(up: &Array, out: i32, r: i32) -> Result<bool> {
    for row_block in 0..3 {
        for col_block in 0..3 {
            if row_block == col_block {
                continue;
            }
            let rows = slice_axis(up, 0, row_block * out, (row_block + 1) * out)?;
            let b = slice_axis(&rows, 1, col_block * r, (col_block + 1) * r)?;
            let m = to_f32(&b)?.abs()?.max(None)?.item::<f32>();
            if m != 0.0 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// **Convert a ComfyUI-key-space MiniMax-H3 LoRA into the diffusers key space** (sc-19443).
///
/// SceneWorks accepts user-supplied LoRAs (epics 15404 / 14015) and community adapters are
/// frequently distributed in ComfyUI format only, so this is a real input path. sc-18724 shipped a
/// hard refusal here; the refusal was *correct* but left the user with no path forward, and every
/// transform below is exactly invertible, so the conversion is chosen over confirming the refusal.
///
/// Three transforms, each separately capable of producing a runnable, wrong model:
///
/// 1. **`attn.qkv_proj` → `attn.to_q` / `to_k` / `to_v`.** Two fused forms are legitimate and are
///    told apart by measuring the bytes (`is_block_diagonal`) rather than assumed:
///    * **Block-diagonal** (`A [3r, in]`, `B [3·out, 3r]`, the lightx2v twins' form): split both,
///      giving factors byte-identical to the diffusers twin's, per-projection rank `r`, and an alpha
///      divided by 3. The published `24` becomes `8`, which against rank 128 is the same `0.0625`
///      the twin folds at — `24/384 == 8/128`.
///    * **Shared-`A`** (`A [r, in]`, `B [3·out, r]`, what a LoRA trained natively on the fused
///      module looks like): split `B`'s rows only and reuse `A`, rank `r`, alpha unchanged. Also
///      exact.
///
///      **The alpha that gets divided is the fully resolved one.** It comes from
///      [`resolve_target_alpha`], read off `w`'s own header: the in-band `.alpha` tensor, else the
///      PEFT `lora_adapter_metadata` blob, else the top-level `__metadata__["alpha"]`, else the
///      family's `absent` fallback at the FUSED rank (so [`AbsentLoraAlpha::Rank`] gives `3r` and
///      each split target folds `r/r = 1.0`) — and a per-target `.alpha` is emitted on **every** converted qkv
///      target, unconditionally. Resolving only the in-band spelling here (sc-19443's first cut)
///      left the other three routing around the `÷3` entirely: the file installed `Ok` and folded
///      attention 3× too strong, measured at rel-max-abs `2.007e0` against its own diffusers twin.
///      On this lane **two** routes bypassed it — the PEFT blob and `__metadata__` — because
///      `apply_one_lora` honors both. That is not an edge case for this family: **no published
///      lightx2v file carries an in-band `.alpha` at all**, and none ships a `rank` key either, so
///      the rank cross-check could not catch it.
/// 2. **`mlp.fc1` → `ff.net.0.proj` with the SwiGLU halves swapped** (`swap_row_halves`): the DiT
///    emits `[value | gate]` and ComfyUI `[gate | value]`, and a LoRA's `lora_B` is the output-side
///    factor, so the swap lands on its rows and `lora_A` is untouched.
/// 3. **`attn.out_proj` → `attn.to_out.0`** and **`mlp.fc2` → `ff.net.2`** — pure renames.
///
/// The container prefix is normalized too (`blocks.{i}` → `transformer_blocks.{i}`).
///
/// **The returned `Weights` carries no metadata**, because it is rebuilt key by key. The caller must
/// keep reading the file-level alpha from the ORIGINAL file — [`apply_minimax_h3_adapters`] does —
/// and every converted qkv target carries its own explicit `.alpha`, which wins over that file-level
/// value at the install and is the only thing keeping the split-adjusted number reachable.
///
/// **What this does not do.** It does not claim any *other* key space. The exact
/// `networks.lora_minimax_h3` / `lora_unet_blocks_*` trainer namespace is converted by
/// [`convert_minimax_h3_trainer_key_space`]; a generic kohya (`lora_unet_`) file is first rewritten
/// to dotted keys by [`convert_kohya_key_space`] (SW-7096) and reaches this only when it uses the
/// native module names.
pub fn convert_comfyui_key_space(w: &Weights, absent: AbsentLoraAlpha) -> Result<Weights> {
    // The file-level alpha sources, resolved ONCE, off the ORIGINAL header — `w` is the file the
    // user supplied, so the conversion needs no second parameter to reach them. `resolve_alpha`
    // still errors on a malformed stamp, so a typo'd `__metadata__["alpha"]` fails here rather than
    // folding at the default.
    let file_alpha = resolve_alpha(w)?;
    let blob = LoraAdapterMeta::from_metadata(w.metadata(LORA_ADAPTER_METADATA_KEY));
    let mut converted = Weights::empty();
    let suffix = |role: Role| match role {
        Role::Down => ".lora_A.weight",
        Role::Up => ".lora_B.weight",
        Role::Alpha => ".alpha",
    };
    let mut fused: BTreeMap<String, FusedQkv> = BTreeMap::new();

    for key in w.keys().map(str::to_string).collect::<Vec<_>>() {
        let Some((stem, role)) = SUFFIXES
            .iter()
            .find_map(|(suf, role)| key.strip_suffix(suf).map(|s| (s, *role)))
        else {
            continue;
        };
        let path = normalize_comfy_container(&normalize_minimax_h3_key(stem));
        let t = w.require(&key)?.clone();
        let Some((container, leaf)) = split_comfy_leaf(&path) else {
            converted.insert(format!("{path}{}", suffix(role)), t);
            continue;
        };
        match leaf {
            ComfyLeaf::Qkv => {
                let slot = fused.entry(container.to_string()).or_default();
                match role {
                    Role::Down => slot.down = Some(t),
                    Role::Up => slot.up = Some(t),
                    Role::Alpha => slot.alpha = Some(read_alpha_tensor(&path, &t)?),
                }
            }
            ComfyLeaf::OutProj => {
                converted.insert(format!("{container}.attn.to_out.0{}", suffix(role)), t);
            }
            ComfyLeaf::Fc1 => {
                let target = format!("{container}.ff.net.0.proj{}", suffix(role));
                let v = match role {
                    Role::Up => swap_row_halves(&target, &t)?,
                    Role::Down | Role::Alpha => t,
                };
                converted.insert(target, v);
            }
            ComfyLeaf::Fc2 => {
                converted.insert(format!("{container}.ff.net.2{}", suffix(role)), t);
            }
        }
    }

    for (container, parts) in fused {
        let (Some(down), Some(up)) = (parts.down, parts.up) else {
            return Err(Error::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': a fused qkv LoRA needs both \
                 lora_A and lora_B; one is missing"
            )));
        };
        if down.shape().len() != 2 || up.shape().len() != 2 {
            return Err(Error::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': factors must be 2-D, got \
                 a={:?} b={:?}",
                down.shape(),
                up.shape()
            )));
        }
        let r_fused = down.shape()[0];
        let (rows, r_up) = (up.shape()[0], up.shape()[1]);
        if r_fused != r_up {
            return Err(Error::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': lora_A is rank {r_fused} but \
                 lora_B is rank {r_up}; the two factors do not compose"
            )));
        }
        if rows <= 0 || rows % 3 != 0 {
            return Err(Error::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': lora_B has {rows} rows, which is \
                 not three equal q/k/v projections"
            )));
        }
        let out_dim = rows / 3;
        let block_diagonal =
            r_fused > 0 && r_fused % 3 == 0 && is_block_diagonal(&up, out_dim, r_fused / 3)?;
        // **Resolve the alpha BEFORE the split, through the whole chain.** The fused module is the
        // one the file's alpha describes, so the value that must be divided is the one that would
        // have folded onto `attn.qkv_proj` — whichever of the four spellings carried it. A PEFT
        // `alpha_pattern` is keyed on the module the file names, which is the fused one.
        let fused_path = format!("{container}.attn.qkv_proj");
        let (blob_alpha, _) = blob
            .as_ref()
            .map_or((None, None), |c| c.effective(&fused_path));
        let fused_alpha =
            resolve_target_alpha(parts.alpha, blob_alpha, file_alpha, absent, r_fused as f32);
        for (i, name) in ["to_q", "to_k", "to_v"].iter().enumerate() {
            let i = i as i32;
            let stem = format!("{container}.attn.{name}");
            let (a, b) = if block_diagonal {
                let r = r_fused / 3;
                let rows_i = slice_axis(&up, 0, i * out_dim, (i + 1) * out_dim)?;
                (
                    slice_axis(&down, 0, i * r, (i + 1) * r)?,
                    slice_axis(&rows_i, 1, i * r, (i + 1) * r)?,
                )
            } else {
                (
                    down.clone(),
                    slice_axis(&up, 0, i * out_dim, (i + 1) * out_dim)?,
                )
            };
            converted.insert(format!("{stem}.lora_A.weight"), a);
            converted.insert(format!("{stem}.lora_B.weight"), b);
            // **The alpha division is the block-diagonal case's, and only its.** Splitting a
            // `[3r, in]` `A` divides the per-projection rank by three, so the alpha must divide by
            // three to hold `alpha/rank` fixed: the published `24/384` becomes `8/128`, both
            // `0.0625`. The shared-`A` form keeps rank `r`, so its alpha is unchanged — dividing
            // there would fold three times too weak.
            //
            // **Emitted unconditionally**, not `if let Some(parts.alpha)`. The conditional form was
            // the sc-19443 review's blocker: with no in-band `.alpha` the target carried none, and
            // `apply_one_lora` re-applied the *undivided* blob-or-`__metadata__` alpha at the
            // *already split* rank — 3× too strong, `Ok`, no error. An explicit per-target alpha on
            // every converted qkv target is what makes the conversion closed: the install's own
            // precedence chain reads this value first and cannot reach a stale file-level one.
            let scaled = if block_diagonal {
                fused_alpha / 3.0
            } else {
                fused_alpha
            };
            converted.insert(format!("{stem}.alpha"), Array::from_slice(&[scaled], &[1]));
        }
    }
    Ok(converted)
}

/// Rewrite a generic kohya `lora_unet_` file to the dotted key space (SW-7096).
///
/// Every key goes through the shared
/// [`rewrite_minimax_h3_kohya_keys`],
/// so the Candle install and the adapter-memory pricing read the same mapping; a key that names no
/// MiniMax-H3 module refuses the **whole** file, listing every such key. The result always uses
/// the diffusers containers (`transformer_blocks.{i}`, `token_refiner.refiner_blocks.{i}`) but
/// keeps the file's own leaf spelling — diffusers (`attn.to_q`) or native (`attn.qkv_proj`) — so a
/// native-named file still goes through [`convert_comfyui_key_space`]'s qkv split and SwiGLU half
/// swap, and every other target already names the module it installs on.
///
/// The rewritten map is rebuilt key by key and carries no metadata, so **every target gets an
/// explicit `.alpha`**: its own in-band one when the file has it (kohya always writes one), else the
/// one [`resolve_target_alpha`] resolves from the original file's PEFT blob and `__metadata__`, else
/// the family's `absent` fallback at that stem's `lora_down` rank (its leading dim). Without that,
/// the qkv split would divide an alpha it cannot see — the sc-19443 3× class. A stem with no
/// `lora_down` gets no alpha: it is an orphan the install refuses as unmatched.
pub fn convert_kohya_key_space(w: &Weights, absent: AbsentLoraAlpha) -> Result<Weights> {
    let pairs = rewrite_minimax_h3_kohya_keys(w.keys()).map_err(|unmatched| {
        Error::Msg(format!(
            "minimax_h3 adapter: {} kohya key(s) name no MiniMax-H3 / MiniMax-H3-Image module, so \
             the layout is unknown; refusing the whole file rather than applying part of it: \
             {unmatched:?}",
            unmatched.len()
        ))
    })?;
    let file_alpha = resolve_alpha(w)?;
    let blob = LoraAdapterMeta::from_metadata(w.metadata(LORA_ADAPTER_METADATA_KEY));
    let mut out = Weights::empty();
    let mut stems: BTreeMap<String, bool> = BTreeMap::new();
    for (source, dotted) in pairs {
        // Every rewritten target gets the diffusers container here, not only the ones a later
        // ComfyUI leaf conversion would normalize: an AdaLN-only or diffusers-leaf
        // `blocks_{i}_` / `token_refiner_blocks_{i}_` file never reaches that conversion.
        let dotted = normalize_comfy_container(&dotted);
        let (stem, has_alpha) = match dotted.strip_suffix(".alpha") {
            Some(stem) => (stem.to_owned(), true),
            None => (
                dotted
                    .strip_suffix(".lora_down.weight")
                    .or_else(|| dotted.strip_suffix(".lora_up.weight"))
                    .unwrap_or(&dotted)
                    .to_owned(),
                false,
            ),
        };
        *stems.entry(stem).or_default() |= has_alpha;
        out.insert(dotted, w.require(&source)?.clone());
    }
    for (stem, has_alpha) in stems {
        if has_alpha {
            continue;
        }
        let Some(rank) = out
            .get(&format!("{stem}.lora_down.weight"))
            .and_then(|down| down.shape().first().copied())
        else {
            continue;
        };
        let path = normalize_minimax_h3_key(&stem);
        let blob_alpha = blob.as_ref().and_then(|c| c.effective(&path).0);
        let alpha = resolve_target_alpha(None, blob_alpha, file_alpha, absent, rank as f32);
        out.insert(format!("{stem}.alpha"), Array::from_slice(&[alpha], &[1]));
    }
    Ok(out)
}

/// Keys of a dotted (diffusers/PEFT or ComfyUI) file that are not a LoRA factor or alpha, sorted
/// (SW-7096). The install refuses a file carrying any: such a key (a DoRA magnitude, a full `.diff`,
/// a `lora_mid`) is part of the adapter's arithmetic, and skipping it would apply the file only
/// partially.
pub fn unknown_lora_keys<'a>(keys: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut unknown: Vec<String> = keys
        .into_iter()
        .filter(|key| !SUFFIXES.iter().any(|(suffix, _)| key.ends_with(suffix)))
        .map(str::to_owned)
        .collect();
    unknown.sort();
    unknown
}

/// Convert the exact `networks.lora_minimax_h3` / `lora_unet_blocks_*` trainer namespace through
/// the same raw-module conversion used by ComfyUI. The shared contract validates the complete
/// 50×4 census and geometry first; this backend only materializes the key rewrite and tensors.
pub fn convert_minimax_h3_trainer_key_space(
    w: &Weights,
    absent: AbsentLoraAlpha,
) -> Result<(Weights, MiniMaxH3TrainerLayout, Vec<f32>)> {
    let keys = w.keys().map(str::to_string).collect::<Vec<_>>();
    let mut entries = Vec::with_capacity(keys.len());
    for key in &keys {
        let tensor = w.require(key)?;
        let shape = tensor
            .shape()
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    Error::Msg(format!(
                        "minimax_h3 trainer tensor {key:?} has a negative dimension {dim}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        entries.push((key.clone(), shape));
    }
    let layout = validate_minimax_h3_trainer_layout(
        entries,
        w.metadata("ss_network_module"),
        w.metadata(MINIMAX_H3_TOKEN_REFINER_METADATA_KEY),
    )
    .map_err(|error| Error::Msg(format!("minimax_h3 trainer adapter: {error}")))?;

    let (raw, alphas) = unflatten_minimax_h3_trainer_tensors(w)?;
    Ok((convert_comfyui_key_space(&raw, absent)?, layout, alphas))
}

/// Rewrite already-validated trainer tensor names into the dotted raw-module intermediate. Kept
/// public for weights-light numerical fixtures; production always calls it through
/// [`convert_minimax_h3_trainer_key_space`], after the complete layout validator.
#[doc(hidden)]
pub fn unflatten_minimax_h3_trainer_tensors(w: &Weights) -> Result<(Weights, Vec<f32>)> {
    let keys = w.keys().map(str::to_string).collect::<Vec<_>>();
    let mut raw = Weights::empty();
    let mut alphas = Vec::new();
    for key in keys {
        let parsed = parse_minimax_h3_trainer_key(&key).ok_or_else(|| {
            Error::Msg(format!(
                "minimax_h3 trainer adapter: unsupported or malformed tensor {key:?}"
            ))
        })?;
        let tensor = w.require(&key)?.clone();
        if parsed.role == MiniMaxH3TrainerRole::Alpha {
            alphas.push(read_alpha_tensor(&key, &tensor)?);
        }
        raw.insert(
            format!(
                "blocks.{}.{}{}",
                parsed.block,
                parsed.leaf.dotted(),
                parsed.role.dotted_suffix()
            ),
            tensor,
        );
    }
    alphas.sort_by(f32::total_cmp);
    alphas.dedup_by(|left, right| *left == *right);
    Ok((raw, alphas))
}

/// The three parts of one fused `attn.qkv_proj` module, collected before the split.
#[derive(Default)]
struct FusedQkv {
    down: Option<Array>,
    up: Option<Array>,
    alpha: Option<f32>,
}

/// The factors and optional per-target alpha grouped for one module path.
#[derive(Default)]
struct LoraParts {
    down: Option<Array>,
    up: Option<Array>,
    alpha: Option<f32>,
}

/// Read a scalar `.alpha` tensor as f32 regardless of its on-disk dtype (real files ship it f32 or
/// bf16; a direct `as_slice::<f32>()` would panic on a mismatch). `[]`- and `[1]`-shaped both read.
fn read_alpha_tensor(path: &str, a: &Array) -> Result<f32> {
    mlx_gen::adapters::read_scalar_alpha(a, &format!("minimax_h3 adapter '{path}'"))
}

/// Install one diffusers-key-space LoRA file's residuals onto `host` at `spec.scale`.
///
/// `w` supplies the **factors**; `meta` supplies the file-level `__metadata__`. They are the same
/// `Weights` for a native diffusers file and differ for a converted ComfyUI one (sc-19443), where
/// the converted map is rebuilt key by key and carries no metadata of its own — the alpha must
/// still come from the file the user supplied.
fn apply_one_lora(
    host: &mut impl AdaptableHost,
    w: &Weights,
    meta: &Weights,
    spec: &AdapterSpec,
    absent: AbsentLoraAlpha,
    report: &mut MiniMaxH3LoraReport,
) -> Result<()> {
    let mut groups: BTreeMap<String, LoraParts> = BTreeMap::new();
    for key in w.keys().map(str::to_string).collect::<Vec<_>>() {
        let Some((stem, role)) = SUFFIXES
            .iter()
            .find_map(|(suf, role)| key.strip_suffix(suf).map(|s| (s, *role)))
        else {
            continue; // not a LoRA factor key — ignore.
        };
        let path = normalize_minimax_h3_key(stem);
        let parts = groups.entry(path.clone()).or_default();
        match role {
            Role::Down => parts.down = Some(w.require(&key)?.clone()),
            Role::Up => parts.up = Some(w.require(&key)?.clone()),
            Role::Alpha => parts.alpha = Some(read_alpha_tensor(&path, w.require(&key)?)?),
        }
    }

    // The file-level alpha, read ONCE per file — the whole point of this crate-local loader. The PEFT
    // `lora_adapter_metadata` blob (sc-5513) is honored when present because a peft-saved file is a
    // legitimate input; the turbo files carry none, so they land on the `__metadata__["alpha"]` read
    // and, when that is absent too, the family's `absent` fallback at the target's rank.
    let blob = LoraAdapterMeta::from_metadata(meta.metadata(LORA_ADAPTER_METADATA_KEY));
    let file_alpha = resolve_alpha(meta)?;
    let meta_rank = meta.metadata(RANK_METADATA_KEY);

    for (path, parts) in groups {
        let (Some(down), Some(up)) = (parts.down, parts.up) else {
            // An orphan factor (or a bare `.alpha` whose partners targeted nothing) — surfaced, so a
            // malformed file fails loudly instead of half-applying.
            report.unmatched_paths.push(path);
            continue;
        };
        let (blob_alpha, blob_rank) = blob.as_ref().map_or((None, None), |c| c.effective(&path));
        let rank = resolve_rank(&path, &down, meta_rank)?;
        // A PEFT blob's `r`/`rank_pattern` goes through the SAME disagreement check as
        // `__metadata__["rank"]`, and for the same reason: the shapes are authoritative. PEFT itself
        // writes `r` equal to the factor rank, so a consistent blob is accepted and an inconsistent
        // one is a malformed file — never a silent override. Honouring it (what the shared loader
        // does at `loader.rs`'s `cfg_rank.unwrap_or(factor_rank)`) would let `{"r": 8}` over rank-128
        // factors fold at `8/8 = 1.0` instead of `8/128 = 0.0625`: exactly the 16x class this module
        // exists to close, with no error. `!=` also covers the F-141 non-finite class without a
        // second guard: `LoraAdapterMeta::from_metadata` already drops a `≤ 0` or NaN `r`, and an
        // INFINITE one — which it keeps — cannot equal the finite, positive shape rank, so it is
        // rejected here instead of folding a non-finite `alpha/rank` into the residual.
        if let Some(declared) = blob_rank {
            if declared != rank {
                return Err(Error::Msg(format!(
                    "minimax_h3 adapter '{path}': lora_adapter_metadata declares rank {declared} \
                     but the lora_A factor is rank {rank}; the shapes are authoritative, so this \
                     file is inconsistent rather than merely under-specified"
                )));
            }
        }
        // Precedence: per-target `.alpha` tensor → the PEFT blob → the file's top-level
        // `__metadata__["alpha"]` → the family's `absent` fallback. Only the last two differ from the
        // shared loader: H3 video falls back to `DEFAULT_LORA_ALPHA`, never to `rank`; H3-Image
        // falls back to this target's factor rank (fold 1.0). A converted
        // ComfyUI file always carries a per-target `.alpha` on its qkv targets, so the
        // split-adjusted value wins here and neither of the two file-level routes can reach an
        // undivided one — see [`convert_comfyui_key_space`].
        let alpha = resolve_target_alpha(parts.alpha, blob_alpha, file_alpha, absent, rank);
        let segs: Vec<&str> = path.split('.').collect();
        if path == NATIVE_OUTPUT_HEAD {
            let fold = alpha_rank_fold(alpha, rank);
            let a = down.t();
            let b = up.t().multiply(scalar(fold).as_dtype(up.dtype())?)?;
            let mut heads = 0usize;
            while let Some(lin) = host.adaptable_mut(&["pdd_proj_out", &heads.to_string()]) {
                lin.push(Adapter::Lora {
                    a: a.clone(),
                    b: b.clone(),
                    scale: spec.scale,
                });
                heads += 1;
            }
            if heads == 0 {
                report.unmatched_paths.push(path);
            } else {
                report.applied += heads;
            }
            continue;
        }
        match host.adaptable_mut(&segs) {
            Some(lin) => {
                // Residual form: a = downᵀ [in, rank], b = upᵀ [rank, out], with `alpha/rank` folded
                // into `b` exactly as the shared `install_lora_groups` does. Factors keep their
                // loaded (bf16) dtype so the residual promotes against the activation like the
                // reference does.
                let a = down.t();
                let fold = alpha_rank_fold(alpha, rank);
                // A **dtype-matched** scalar keeps `b` at the factor's dtype (the reference's
                // weak-float multiply), exactly as `mlx-gen-sdxl`'s and `mlx-gen-wan`'s installs do.
                // The property at stake is FORK PARITY, not host widening: every published turbo
                // file is bf16, so a bare f32 scalar would promote `b` to f32 and run the whole
                // low-rank `(x·A)·B` matmul in f32 where the reference runs it in bf16 — a silent
                // numeric deviation. It could NOT widen the host Linear's output, because
                // `AdaptableLinear::apply_adapters` (sc-15265) narrows every residual to
                // `out.dtype()` before the add; that seam is where widening is prevented.
                let b = up.t().multiply(scalar(fold).as_dtype(up.dtype())?)?;
                lin.push(Adapter::Lora {
                    a,
                    b,
                    scale: spec.scale,
                });
                report.applied += 1;
            }
            None => report.unmatched_paths.push(path),
        }
    }
    Ok(())
}

// ─── SW-7517: the LoKr key space ─────────────────────────────────────────────────────────────

/// The bare diffusers module path one LoKr stem names on the MLX MiniMax-H3 hosts (SW-7517).
///
/// The shared LyCORIS install resolves a PEFT-stamped LoKr's stems **verbatim**
/// (`LycorisKeyResolution::Dotted`) and a keys-only one through a kohya table the H3 hosts do not
/// build, while [`MiniMaxH3Dit::adaptable_mut`](crate::MiniMaxH3Dit) and the H3-Image DiT accept
/// only bare paths — so a `transformer.`-namespaced LoKr matched nothing here and installed on
/// Candle. The mapping itself is
/// [`mlx_lokr_module_path`](gen_core_h3::h3_adapter_memory::mlx_lokr_module_path), shared with the
/// header-only adapter pricer so admission prices the module this install adapts; it mirrors
/// Candle's `classify_lokr_key` + `lokr_candidates` as far as the MLX hosts' modules reach
/// (namespace [`PREFIXES`] and native aliases through [`normalize_minimax_h3_key`], kohya
/// `lora_unet_`, native block containers, and the pure renames `attn.out_proj → attn.to_out.0`
/// and `mlp.fc2 → ff.net.2`).
///
/// The two native **fused** modules are refused as [`Error::Unsupported`], not mapped: Candle
/// composes a Kronecker factor onto `attn.qkv_proj` as a per-target output slice and onto `mlp.fc1`
/// with a gate/value half swap, and the MLX LyCORIS install has neither route — a dense
/// materialization would be a different install, and dropping the target would be a silent partial
/// adapter.
fn minimax_h3_lokr_module_path(stem: &str) -> Result<String> {
    gen_core_h3::h3_adapter_memory::mlx_lokr_module_path(stem, normalize_minimax_h3_key).map_err(
        |leaf| {
            Error::Unsupported(format!(
                "minimax_h3 LoKr module `{stem}` names the fused native `{leaf}` projection; the \
                 MLX LoKr install has no structured route for a fused Kronecker factor (no \
                 per-target output slice, no gate/value half swap), so the file is refused rather \
                 than installed partially or materialized densely"
            ))
        },
    )
}

/// Rewrite every LoKr factor key (`*.lokr_w{1,2}[_a|_b]`, `*.lokr_t2`) and every per-module
/// `*.alpha` of `w` onto the bare module path [`minimax_h3_lokr_module_path`] resolves (SW-7517),
/// keeping the file's metadata (`networkType`, `rank`, `alpha`) — [`Weights::clone`] then
/// `remove`/`insert`, never `Weights::from_map`, which would drop it and turn a stamped LoKr into a
/// keys-only one. Every other key is left untouched.
///
/// Two spellings of one module (`transformer.X` beside `X`, `lora_unet_X` beside `X`) are refused:
/// collapsed onto one path they would silently merge or overwrite factors, and left apart they
/// would double-apply the delta — the shared install's sc-24158 refusal, raised here because this
/// rewrite is where the spellings meet.
pub fn canonicalize_minimax_h3_lokr_keys(w: &Weights) -> Result<Weights> {
    use mlx_gen::gen_core::weightsmeta::{split_factor_key, LOKR_TP_SUFFIXES};
    let mut claimed: BTreeMap<String, String> = BTreeMap::new();
    let mut renames: Vec<(String, String)> = Vec::new();
    let keys: Vec<String> = w.keys().map(str::to_owned).collect();
    for key in &keys {
        let stem = match split_factor_key(key, &LOKR_TP_SUFFIXES) {
            Some((stem, _)) => stem,
            None => match key.strip_suffix(".alpha") {
                Some(stem) => stem,
                None => continue,
            },
        };
        let suffix = &key[stem.len()..];
        let module = minimax_h3_lokr_module_path(stem)?;
        match claimed.get(&module) {
            Some(previous) if previous != stem => {
                return Err(Error::Msg(format!(
                    "minimax_h3 LoKr carries both `{previous}` and `{stem}`, which name the same \
                     module `{module}`; refusing a double apply"
                )));
            }
            Some(_) => {}
            None => {
                claimed.insert(module.clone(), stem.to_owned());
            }
        }
        let canonical = format!("{module}{suffix}");
        if canonical != *key {
            renames.push((key.clone(), canonical));
        }
    }
    let mut out = w.clone();
    let moved: Vec<(String, Array)> = renames
        .into_iter()
        .map(|(from, to)| {
            let tensor = out
                .remove(&from)
                .ok_or_else(|| Error::MissingTensor(from.clone()))?;
            Ok((to, tensor))
        })
        .collect::<Result<_>>()?;
    for (to, tensor) in moved {
        out.insert(to, tensor);
    }
    Ok(out)
}

/// Install one LoKr file onto `host` (SW-7517): canonicalize its module paths, then dispatch as the
/// shared loader does (`apply_adapter_specs`, sc-9099) — a `networkType=lokr` stamp takes the PEFT
/// [`apply_lokr`] (one global `rank`/`alpha` from metadata), and a keys-only third-party LyCORIS
/// file takes [`apply_lokr_thirdparty`], which honours its per-module `.alpha` and tucker `lokr_t2`.
/// Sending a keys-only file to the PEFT path would drop both and install a mis-scaled delta with no
/// error.
fn apply_one_lokr(
    host: &mut impl MiniMaxH3AdapterHost,
    w: &Weights,
    spec: &AdapterSpec,
) -> Result<ApplyReport> {
    let with_path = |error: Error| match error {
        Error::Msg(msg) => Error::Msg(format!("{msg} (file {})", spec.path.display())),
        Error::Unsupported(msg) => {
            Error::Unsupported(format!("{msg} (file {})", spec.path.display()))
        }
        other => other,
    };
    let canonical = canonicalize_minimax_h3_lokr_keys(w).map_err(with_path)?;
    let report = if is_lokr(w) {
        apply_lokr(host, &canonical, spec.scale)
    } else {
        apply_lokr_thirdparty(host, &canonical, spec.scale)
    };
    report.map_err(with_path)
}

/// Install every adapter in `specs` onto a MiniMax-H3 DiT, stacking in order.
///
/// **Strict, like every other family's install:** an unmatched target path, or **any single file**
/// that matched nothing, is an error, never a silent partial fold. The zero-match check is
/// **per-spec** and deliberately not an aggregate over the whole list: an aggregate
/// `report.applied == 0` lets `[good.safetensors, junk.safetensors]` return `Ok`, silently ignoring
/// the junk file. Most wrong-model files are caught anyway — their `.lora_A.weight` keys resolve to
/// no module and trip the unmatched guard below — but a file with **no recognized LoRA suffix at
/// all** (a merged LoRA, a base checkpoint, a textual inversion) contributes neither an `applied`
/// nor an `unmatched_path`, so only a per-spec check can see it. Downstream, the aggregate form
/// reaches a user as "my second LoRA did nothing, and there was no error".
///
/// A zero-match file that DID collect unmatched targets is refused with the **classified**
/// topology error (`unmatched_targets_error`) over THAT file's targets, before the generic
/// zero-match error fires: the generic error is reserved for files carrying no recognized targets
/// at all, and a full-topology AdaLN file against a pruned curve must be named as a topology
/// mismatch, not swallowed by "no target modules matched".
///
/// The host is the **whole DiT**, not a sub-host, and that is load-bearing since sc-26688: the
/// checkpoint's [`AdaLnSurface`] decides what an unmatched target **means**. A body stem that
/// misses is a generic error; an AdaLN stem that misses is either a topology mismatch (full-trained
/// delta against a pruned curve — refused with the absent-transformation wording, never folded onto
/// the table) or a module the surface deliberately excludes — and only the DiT knows which
/// topology it loaded. Body leaves resolve identically on both topologies, so a compatible adapter
/// needs nothing else.
///
/// Routing is by the **file**, not by `spec.kind`. An exact H3 trainer claim is classified before
/// the generic LoKr predicate so trainer keys cannot be ignored by adding one valid `lokr_*`
/// factor; a mixed claim is rejected. A genuine standalone LoKr (`networkType=lokr`, or bare
/// `lokr_*` keys) then goes to the shared LyCORIS seam through `apply_one_lokr` — module paths
/// canonicalized onto the bare H3 names ([`canonicalize_minimax_h3_lokr_keys`]), a stamped file
/// to the PEFT applier and a keys-only one to the third-party applier (SW-7517) — and everything
/// else goes to the diffusers
/// LoRA path above. This also keeps the turbo files off `wmeta::parse_rank_alpha` — they carry an
/// `alpha` string and no `networkType`, so classifying them as LoKr would fold them 128× too strong.
///
/// # Every file is GPU-verified at its load boundary (sc-23402)
///
/// Each spec is forced and checked against the sc-22414 stale-view defect by
/// `verify_adapter_file` the moment it is read, before classification or folding, and the count
/// lands in [`MiniMaxH3LoraReport::verified_source_tensors`].
///
/// # The absent-alpha policy
///
/// This entry is the **H3 video** install: a LoRA that declares no alpha anywhere folds at
/// [`AbsentLoraAlpha::H3_VIDEO`] (upstream's [`DEFAULT_LORA_ALPHA`]). The H3-Image generator
/// installs through [`apply_minimax_h3_image_adapters`] instead, whose fallback is the rank.
pub fn apply_minimax_h3_adapters(
    host: &mut impl MiniMaxH3AdapterHost,
    specs: &[AdapterSpec],
) -> Result<MiniMaxH3LoraReport> {
    apply_minimax_h3_adapters_with(host, specs, AbsentLoraAlpha::H3_VIDEO)
}

/// The **H3-Image** install: [`apply_minimax_h3_adapters`] with the [`AbsentLoraAlpha::H3_IMAGE`]
/// fallback, so a LoRA that declares no alpha anywhere folds at `alpha = rank` (1.0) — the
/// diffusers / PEFT / ComfyUI convention. A declared alpha is honoured exactly as on video.
pub fn apply_minimax_h3_image_adapters(
    host: &mut impl MiniMaxH3AdapterHost,
    specs: &[AdapterSpec],
) -> Result<MiniMaxH3LoraReport> {
    apply_minimax_h3_adapters_with(host, specs, AbsentLoraAlpha::H3_IMAGE)
}

/// [`apply_minimax_h3_adapters`] with an explicit [`AbsentLoraAlpha`] policy, threaded through every
/// conversion (kohya, ComfyUI, trainer) and the install.
pub fn apply_minimax_h3_adapters_with(
    host: &mut impl MiniMaxH3AdapterHost,
    specs: &[AdapterSpec],
    absent: AbsentLoraAlpha,
) -> Result<MiniMaxH3LoraReport> {
    if !specs.is_empty() {
        let (route_id, surface) = match absent {
            AbsentLoraAlpha::Fixed(_) => ("minimax_h3", crate::model::route().structure.adapters),
            AbsentLoraAlpha::Rank => (
                "minimax_h3_image",
                crate::h3_image::model::route().structure.adapters,
            ),
        };
        let _plan = mlx_gen::adapters::loader::enforce_adapter_install_policy(
            &surface, route_id, specs, false,
        )?;
    }
    let mut report = MiniMaxH3LoraReport::default();
    for spec in specs {
        let before = report.applied;
        let before_unmatched = report.unmatched_paths.len();
        let w = mlx_gen::gen_core::__model_input_choose!(
            Weights::from_file(&spec.path),
            mlx_gen::gen_core::model_input_proof::with_model_weight_purpose(
                "minimax-h3/adapter-source",
                || Weights::from_file(&spec.path),
            )
        )?;
        // sc-23402: the load boundary. Force and GPU-verify the whole file here, before anything
        // classifies, converts or folds it — see [`verify_adapter_file`] for why a stale adapter
        // read is the silent one.
        report.verified_source_tensors += verify_adapter_file(&w)?;
        let space = classify_minimax_h3_lora_key_space(
            w.keys(),
            w.metadata("ss_network_module"),
            w.metadata("networkType"),
        )
        .map_err(|error| {
            Error::Msg(format!(
                "minimax_h3 adapter {}: {error}",
                spec.path.display()
            ))
        })?;
        let trainer = space == MiniMaxH3LoraKeySpace::Trainer;
        let lokr = is_lokr(&w) || is_lokr_keys(&w);
        if lokr {
            let ApplyReport {
                applied,
                unmatched_paths,
                ..
            } = apply_one_lokr(host, &w, spec)?;
            report.applied += applied;
            report.unmatched_paths.extend(unmatched_paths);
            if report.applied == before {
                let fresh = &report.unmatched_paths[before_unmatched..];
                if !fresh.is_empty() {
                    return Err(unmatched_targets_error(fresh, host.adapter_surface()));
                }
                return Err(Error::Msg(format!(
                    "minimax_h3 adapter {}: no target modules matched in this file",
                    spec.path.display()
                )));
            }
            continue;
        }
        // SW-7096: a generic kohya file is rewritten to dotted keys first (refusing any key that
        // names no module); a dotted file must carry nothing but LoRA factors and alphas.
        let kohya =
            if space == MiniMaxH3LoraKeySpace::Kohya {
                report.converted_from_kohya += 1;
                Some(convert_kohya_key_space(&w, absent).map_err(|error| {
                    Error::Msg(format!("{error} (file {})", spec.path.display()))
                })?)
            } else {
                if !trainer {
                    let unknown = unknown_lora_keys(w.keys());
                    if !unknown.is_empty() {
                        return Err(Error::Msg(format!(
                        "minimax_h3 adapter {}: {} key(s) are not LoRA factors of a known layout \
                         (diffusers/PEFT `.lora_A/.lora_B`, kohya `lora_unet_`, ComfyUI \
                         `.lora_down/.lora_up`, `.alpha`); refusing the whole file rather than \
                         applying part of it: {unknown:?}",
                        spec.path.display(),
                        unknown.len()
                    )));
                    }
                }
                None
            };
        let source = kohya.as_ref().unwrap_or(&w);
        // sc-19443: a `_comfyui_` export is CONVERTED, not refused. Folding it un-converted would
        // be shape-valid and numerically wrong (the sc-18740 class), so the conversion — and its
        // re-check below — is what stands between the user and a silently corrupt render.
        let comfy = !trainer && is_comfyui_key_space(source);
        let converted = if trainer {
            let (converted, layout, alphas) = convert_minimax_h3_trainer_key_space(&w, absent)?;
            if is_comfyui_key_space(&converted) {
                return Err(Error::Msg(format!(
                    "minimax_h3 adapter {}: the trainer conversion left a fused or unrenamed module behind",
                    spec.path.display()
                )));
            }
            report.converted_from_trainer += 1;
            report.trainer_source_targets_applied += layout.source_targets;
            report.trainer_ranks.extend(layout.ranks);
            report.trainer_alphas.extend(alphas);
            Some(converted)
        } else if comfy {
            let c = convert_comfyui_key_space(source, absent)?;
            if is_comfyui_key_space(&c) {
                return Err(Error::Msg(format!(
                    "minimax_h3 adapter {}: the ComfyUI conversion left a fused or unrenamed \
                     module behind — refusing rather than folding a half-converted file",
                    spec.path.display()
                )));
            }
            report.converted_from_comfyui += 1;
            Some(c)
        } else {
            None
        };
        let factors = converted.as_ref().unwrap_or(source);
        if spec.kind == AdapterKind::Lokr {
            return Err(Error::Msg(format!(
                "minimax_h3 adapter {}: declared LoKr but the file carries no `lokr_*` factors \
                 and no `networkType=lokr` stamp",
                spec.path.display()
            )));
        }
        apply_one_lora(host, factors, &w, spec, absent, &mut report)?;
        // Per-spec, NOT aggregate: this file, on its own, must have folded onto something. See the
        // doc comment — an aggregate check passes a junk file riding alongside a good one.
        if report.applied == before {
            let fresh = &report.unmatched_paths[before_unmatched..];
            if !fresh.is_empty() {
                return Err(unmatched_targets_error(fresh, host.adapter_surface()));
            }
            return Err(Error::Msg(format!(
                "minimax_h3 adapter {}: no target modules matched in this file — expected the \
                 diffusers key space (`transformer_blocks.{{i}}.…` / `token_refiner.…` with \
                 `.lora_A.default.weight` / `.lora_B.default.weight`), ComfyUI, kohya \
                 `lora_unet_`, or the exact `networks.lora_minimax_h3` trainer namespace",
                spec.path.display()
            )));
        }
    }
    if !report.unmatched_paths.is_empty() {
        return Err(unmatched_targets_error(
            &report.unmatched_paths,
            host.adapter_surface(),
        ));
    }
    report.trainer_ranks.sort_unstable();
    report.trainer_ranks.dedup();
    report.trainer_alphas.sort_by(f32::total_cmp);
    report
        .trainer_alphas
        .dedup_by(|left, right| *left == *right);
    mlx_gen::video_execution::adapter_stack(
        "h3_applied_adapters",
        serde_json::json!({"outcome":format!("{report:?}")}),
        report.applied,
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-7096: every linear of the published native `transformer/` routes to a diffusers module
    /// of `transformer_diffusers/` with the matching shape — read off the committed header fixture
    /// (names, dtypes and shapes only). The fused qkv splits into three equal row thirds, `fc1`
    /// keeps its shape (its halves swap), `final_layer.video_out` fans out to every per-step head,
    /// and the one non-linear `final_layer.norm` is no target.
    #[test]
    fn every_native_linear_routes_to_a_diffusers_module_of_its_shape() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/gen-core/tests/fixtures/adapters/h3_image_native_vs_diffusers_header.json"
        )))
        .unwrap();
        let shape = |side: &str, key: &str| -> Option<Vec<u64>> {
            fixture[side][key][1]
                .as_array()
                .map(|a| a.iter().map(|d| d.as_u64().unwrap()).collect())
        };
        let mut routed = Vec::new();
        let mut linears = 0;
        for key in fixture["native"].as_object().unwrap().keys() {
            let Some(stem) = key.strip_suffix(".weight") else {
                continue;
            };
            let native = shape("native", key).unwrap();
            if native.len() != 2 {
                // Norm gains and the like: not linears, so never a LoRA target.
                continue;
            }
            linears += 1;
            let path = normalize_comfy_container(&normalize_minimax_h3_key(&format!(
                "diffusion_model.{stem}"
            )));
            let targets: Vec<(String, Vec<u64>)> = if path == NATIVE_OUTPUT_HEAD {
                (0..6)
                    .map(|i| (format!("pdd_proj_out.{i}"), native.clone()))
                    .collect()
            } else if let Some((container, leaf)) = split_comfy_leaf(&path) {
                match leaf {
                    ComfyLeaf::Qkv => ["to_q", "to_k", "to_v"]
                        .iter()
                        .map(|n| {
                            (
                                format!("{container}.attn.{n}"),
                                vec![native[0] / 3, native[1]],
                            )
                        })
                        .collect(),
                    ComfyLeaf::OutProj => {
                        vec![(format!("{container}.attn.to_out.0"), native.clone())]
                    }
                    ComfyLeaf::Fc1 => vec![(format!("{container}.ff.net.0.proj"), native.clone())],
                    ComfyLeaf::Fc2 => vec![(format!("{container}.ff.net.2"), native.clone())],
                }
            } else {
                vec![(path.clone(), native.clone())]
            };
            for (target, want) in targets {
                assert_eq!(
                    shape("diffusers", &format!("{target}.weight")),
                    Some(want),
                    "{key} -> {target}"
                );
                routed.push(target);
            }
        }
        assert_eq!(
            linears, 19,
            "block 0 (5), two refiner blocks (8), and six top-level linears"
        );
        assert!(routed.iter().any(|t| t == "norm_out.linear"));
        assert!(routed.iter().any(|t| t == "pdd_proj_out.5"));
        assert!(!routed.iter().any(|t| t.contains("norm_out.norm")));
        let image = crate::h3_image::dit::image_adapter_target_paths(
            &crate::dit::config::MiniMaxH3ImageDitConfig::default(),
        );
        for target in &routed {
            assert!(
                image.contains(target),
                "{target} is not an image adapter target"
            );
        }
    }
    use mlx_rs::Dtype;
    use std::collections::BTreeSet;

    // ─── SW-7096: kohya, unknown layouts, per-LoRA scale, ten stacked files ──────────────────

    /// A deterministic factor from `seed` — distinct per file and projection so a mis-route or a
    /// swapped scale is observable.
    fn seeded(shape: &[i32], seed: u32) -> Array {
        let n: i32 = shape.iter().product();
        let values: Vec<f32> = (0..n as u32)
            .map(|i| {
                ((i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) % 997) as f32 / 997.0
                    - 0.5
            })
            .collect();
        Array::from_slice(&values, shape)
    }

    fn save(
        dir: &std::path::Path,
        name: &str,
        tensors: &[(&str, Array)],
        meta: &[(&str, &str)],
    ) -> AdapterSpec {
        let path = dir.join(name);
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (*k, v)).collect();
        let meta: std::collections::HashMap<String, String> = meta
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Array::save_safetensors(refs, Some(&meta), &path).expect("write adapter");
        AdapterSpec::new(path, 1.0, AdapterKind::Lora)
    }

    fn stream_host(dir: &std::path::Path) -> crate::residency::DitBlockStream {
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        crate::residency::DitBlockStream::new(dir, Dtype::Bfloat16, MiniMaxH3DitConfig::default())
            .unwrap()
    }

    fn scales_at(host: &mut crate::residency::DitBlockStream, path: &str) -> Vec<f32> {
        let segs: Vec<&str> = path.split('.').collect();
        host.adaptable_mut(&segs)
            .unwrap()
            .adapters()
            .iter()
            .map(|a| match a {
                Adapter::Lora { scale, .. } => *scale,
                _ => panic!("{path}: expected a LoRA residual"),
            })
            .collect()
    }

    /// The production install, weights-free: a diffusers LoRA that declares no alpha anywhere folds
    /// at `8/rank` through the video entry and at exactly `1.0` (`alpha = rank`) through the
    /// H3-Image entry.
    #[test]
    fn an_absent_alpha_folds_per_family_at_the_install() {
        let dir = tempfile::tempdir().unwrap();
        let (hidden, inner, rank) = (5376, 7168, 4);
        let spec = save(
            dir.path(),
            "no_alpha.safetensors",
            &[
                (
                    "transformer_blocks.0.attn.to_q.lora_A.weight",
                    seeded(&[rank, hidden], 1),
                ),
                (
                    "transformer_blocks.0.attn.to_q.lora_B.weight",
                    Array::ones::<f32>(&[inner, rank]).unwrap(),
                ),
            ],
            &[("format", "pt")],
        );
        let installed_fold = |image: bool| {
            let mut host = stream_host(dir.path());
            if image {
                apply_minimax_h3_image_adapters(&mut host, std::slice::from_ref(&spec)).unwrap();
            } else {
                apply_minimax_h3_adapters(&mut host, std::slice::from_ref(&spec)).unwrap();
            }
            let lin = host
                .adaptable_mut(&["transformer_blocks", "0", "attn", "to_q"])
                .unwrap();
            let [Adapter::Lora { b, .. }] = lin.adapters() else {
                panic!("expected exactly one LoRA residual");
            };
            let b = to_f32(b).unwrap();
            let (lo, hi) = (
                b.min(None).unwrap().item::<f32>(),
                b.max(None).unwrap().item::<f32>(),
            );
            assert_eq!(lo, hi, "an all-ones lora_B folds to one value");
            hi
        };
        assert_eq!(
            installed_fold(false),
            alpha_rank_fold(DEFAULT_LORA_ALPHA, rank as f32)
        );
        assert_eq!(installed_fold(true), 1.0);
    }

    /// A fused ComfyUI `attn.qkv_proj` with no alpha anywhere, under the H3-Image policy: the
    /// fallback is the FUSED rank, resolved before the split, so every split q/k/v target folds at
    /// exactly 1.0 — for the block-diagonal form (rank ÷ 3, alpha ÷ 3) and the shared-`A` form.
    #[test]
    fn a_fused_qkv_without_alpha_folds_one_per_split_target_under_rank() {
        let (r, out, inp) = (2i32, 4i32, 8i32);
        // Block-diagonal `B [3·out, 3r]`: row block i is non-zero only in column block i.
        let mut bd = vec![0.0f32; (3 * out * 3 * r) as usize];
        for row in 0..3 * out {
            let block = row / out;
            for col in block * r..(block + 1) * r {
                bd[(row * 3 * r + col) as usize] = 1.0 + (row + col) as f32;
            }
        }
        let cases = [
            (
                seeded(&[3 * r, inp], 1),
                Array::from_slice(&bd, &[3 * out, 3 * r]),
                r,
            ),
            (seeded(&[r, inp], 2), seeded(&[3 * out, r], 3), r),
        ];
        for (down, up, split_rank) in cases {
            let w = Weights::from_map(std::collections::HashMap::from([
                ("blocks.0.attn.qkv_proj.lora_down.weight".to_string(), down),
                ("blocks.0.attn.qkv_proj.lora_up.weight".to_string(), up),
            ]));
            let converted = convert_comfyui_key_space(&w, AbsentLoraAlpha::H3_IMAGE).unwrap();
            for name in ["to_q", "to_k", "to_v"] {
                let stem = format!("transformer_blocks.0.attn.{name}");
                let a = converted.require(&format!("{stem}.lora_A.weight")).unwrap();
                assert_eq!(a.shape()[0], split_rank, "{stem}");
                let alpha = to_f32(converted.require(&format!("{stem}.alpha")).unwrap())
                    .unwrap()
                    .item::<f32>();
                assert_eq!(
                    alpha_rank_fold(alpha, a.shape()[0] as f32),
                    1.0,
                    "{stem}: alpha {alpha}"
                );
            }
        }
    }

    /// A kohya file naming the native fused `attn.qkv_proj` with no alpha anywhere, under the
    /// H3-Image policy: the kohya rewrite emits the FUSED rank as the stem's alpha and the ComfyUI
    /// split then divides it with the rank, so each q/k/v target folds at exactly 1.0 — for the
    /// block-diagonal and the shared-`A` forms.
    #[test]
    fn a_kohya_fused_qkv_without_alpha_folds_one_per_split_target_under_rank() {
        let (r, out, inp) = (2i32, 4i32, 8i32);
        let mut bd = vec![0.0f32; (3 * out * 3 * r) as usize];
        for row in 0..3 * out {
            let block = row / out;
            for col in block * r..(block + 1) * r {
                bd[(row * 3 * r + col) as usize] = 1.0 + (row + col) as f32;
            }
        }
        let cases = [
            (
                seeded(&[3 * r, inp], 4),
                Array::from_slice(&bd, &[3 * out, 3 * r]),
            ),
            (seeded(&[r, inp], 5), seeded(&[3 * out, r], 6)),
        ];
        for (down, up) in cases {
            let w = Weights::from_map(std::collections::HashMap::from([
                (
                    "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight".to_string(),
                    down,
                ),
                (
                    "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight".to_string(),
                    up,
                ),
            ]));
            let rewritten = convert_kohya_key_space(&w, AbsentLoraAlpha::H3_IMAGE).unwrap();
            assert!(is_comfyui_key_space(&rewritten));
            let converted =
                convert_comfyui_key_space(&rewritten, AbsentLoraAlpha::H3_IMAGE).unwrap();
            for name in ["to_q", "to_k", "to_v"] {
                let stem = format!("transformer_blocks.0.attn.{name}");
                let a = converted.require(&format!("{stem}.lora_A.weight")).unwrap();
                assert_eq!(a.shape()[0], r, "{stem}");
                let alpha = to_f32(converted.require(&format!("{stem}.alpha")).unwrap())
                    .unwrap()
                    .item::<f32>();
                assert_eq!(
                    alpha_rank_fold(alpha, a.shape()[0] as f32),
                    1.0,
                    "{stem}: alpha {alpha}"
                );
            }
        }
    }

    /// A generic kohya file is rewritten on both module spellings, and every target leaves the
    /// rewrite with an explicit alpha: its own, else the file's resolved one (here the default 8).
    #[test]
    fn a_generic_kohya_file_is_rewritten_with_an_explicit_alpha_per_target() {
        let w = Weights::from_map(std::collections::HashMap::from([
            (
                "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight".to_string(),
                seeded(&[6, 8], 1),
            ),
            (
                "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight".to_string(),
                seeded(&[36, 6], 2),
            ),
            (
                "lora_unet_blocks_0_attn_qkv_proj.alpha".to_string(),
                Array::from_slice(&[3.0f32], &[1]),
            ),
            (
                "lora_unet_transformer_blocks_1_ff_net_2.lora_down.weight".to_string(),
                seeded(&[2, 32], 3),
            ),
            (
                "lora_unet_transformer_blocks_1_ff_net_2.lora_up.weight".to_string(),
                seeded(&[8, 2], 4),
            ),
        ]));
        let out = convert_kohya_key_space(&w, AbsentLoraAlpha::H3_VIDEO).unwrap();
        let mut keys: Vec<&str> = out.keys().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "transformer_blocks.0.attn.qkv_proj.alpha",
                "transformer_blocks.0.attn.qkv_proj.lora_down.weight",
                "transformer_blocks.0.attn.qkv_proj.lora_up.weight",
                "transformer_blocks.1.ff.net.2.alpha",
                "transformer_blocks.1.ff.net.2.lora_down.weight",
                "transformer_blocks.1.ff.net.2.lora_up.weight",
            ]
        );
        let alpha = |k: &str| {
            out.require(k)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap()
                .item::<f32>()
        };
        assert_eq!(
            alpha("transformer_blocks.0.attn.qkv_proj.alpha"),
            3.0,
            "the in-band alpha is kept"
        );
        assert_eq!(
            alpha("transformer_blocks.1.ff.net.2.alpha"),
            DEFAULT_LORA_ALPHA,
            "a missing alpha resolves through the file chain, never to the rank"
        );

        // H3-Image: the same stem without an alpha gets its own lora_down rank (2), so it folds
        // at 1.0; the in-band alpha is still kept.
        let image = convert_kohya_key_space(&w, AbsentLoraAlpha::H3_IMAGE).unwrap();
        let image_alpha = |k: &str| {
            image
                .require(k)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap()
                .item::<f32>()
        };
        assert_eq!(image_alpha("transformer_blocks.1.ff.net.2.alpha"), 2.0);
        assert_eq!(image_alpha("transformer_blocks.0.attn.qkv_proj.alpha"), 3.0);
    }

    /// `(key, factor shape)` pairs of one synthetic adapter file.
    type FileKeys<'a> = &'a [(&'a str, &'a [i32])];

    /// The module paths one generic kohya file installs on: the installer's own kohya rewrite,
    /// then its ComfyUI leaf conversion only when the rewritten keys need one.
    fn kohya_install_paths(keys: FileKeys<'_>) -> Result<BTreeSet<String>> {
        let w = Weights::from_map(
            keys.iter()
                .enumerate()
                .map(|(i, (k, shape))| (k.to_string(), seeded(shape, i as u32)))
                .collect(),
        );
        let mut out = convert_kohya_key_space(&w, AbsentLoraAlpha::H3_VIDEO)?;
        if is_comfyui_key_space(&out) {
            out = convert_comfyui_key_space(&out, AbsentLoraAlpha::H3_VIDEO)?;
        }
        Ok(module_paths(&out))
    }

    /// The module path of every LoRA factor/alpha key in `w`, namespace-stripped.
    fn module_paths(w: &Weights) -> BTreeSet<String> {
        w.keys()
            .filter_map(|k| {
                SUFFIXES
                    .iter()
                    .find_map(|(suffix, _)| k.strip_suffix(suffix))
                    .map(normalize_minimax_h3_key)
            })
            .collect()
    }

    /// PR #1430 review: every rewritten kohya target gets the diffusers container, so an
    /// AdaLN-only `blocks_{i}_` file and a diffusers-leaf `token_refiner_blocks_{i}_` file — neither
    /// of which carries a ComfyUI leaf — name image-DiT modules; QKV/MLP kohya and ComfyUI files
    /// still map; and a key naming no module still refuses the file.
    #[test]
    fn every_rewritten_kohya_target_names_its_diffusers_container() {
        let targets: BTreeSet<String> = crate::h3_image::dit::image_adapter_target_paths(
            &crate::dit::config::MiniMaxH3ImageDitConfig::default(),
        )
        .into_iter()
        .collect();
        let cases: [(FileKeys<'_>, &[&str]); 3] = [
            (
                &[
                    (
                        "lora_unet_blocks_4_adaln_proj_linear.lora_down.weight",
                        &[2, 8],
                    ),
                    (
                        "lora_unet_blocks_4_adaln_proj_linear.lora_up.weight",
                        &[8, 2],
                    ),
                ],
                &["transformer_blocks.4.adaln_proj.linear"],
            ),
            (
                &[
                    (
                        "lora_unet_token_refiner_blocks_1_attn_to_q.lora_down.weight",
                        &[2, 8],
                    ),
                    (
                        "lora_unet_token_refiner_blocks_1_attn_to_q.lora_up.weight",
                        &[8, 2],
                    ),
                    (
                        "lora_unet_token_refiner_blocks_0_ff_net_2.lora_down.weight",
                        &[2, 8],
                    ),
                    (
                        "lora_unet_token_refiner_blocks_0_ff_net_2.lora_up.weight",
                        &[8, 2],
                    ),
                ],
                &[
                    "token_refiner.refiner_blocks.0.ff.net.2",
                    "token_refiner.refiner_blocks.1.attn.to_q",
                ],
            ),
            (
                &[
                    ("lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", &[2, 8]),
                    ("lora_unet_blocks_0_attn_qkv_proj.lora_up.weight", &[36, 2]),
                    ("lora_unet_blocks_2_mlp_fc1.lora_down.weight", &[2, 8]),
                    ("lora_unet_blocks_2_mlp_fc1.lora_up.weight", &[16, 2]),
                    (
                        "lora_unet_token_refiner_blocks_1_attn_out_proj.lora_down.weight",
                        &[2, 8],
                    ),
                    (
                        "lora_unet_token_refiner_blocks_1_attn_out_proj.lora_up.weight",
                        &[8, 2],
                    ),
                ],
                &[
                    "token_refiner.refiner_blocks.1.attn.to_out.0",
                    "transformer_blocks.0.attn.to_k",
                    "transformer_blocks.0.attn.to_q",
                    "transformer_blocks.0.attn.to_v",
                    "transformer_blocks.2.ff.net.0.proj",
                ],
            ),
        ];
        for (keys, want) in cases {
            let paths = kohya_install_paths(keys).unwrap();
            let want: BTreeSet<String> = want.iter().map(|p| p.to_string()).collect();
            assert_eq!(paths, want, "{keys:?}");
            assert!(paths.is_subset(&targets), "{paths:?}");
        }

        // A ComfyUI (dotted, native-named) file still converts onto the same modules.
        let comfy = Weights::from_map(std::collections::HashMap::from([
            (
                "diffusion_model.blocks.3.attn.qkv_proj.lora_A.weight".to_string(),
                seeded(&[2, 8], 1),
            ),
            (
                "diffusion_model.blocks.3.attn.qkv_proj.lora_B.weight".to_string(),
                seeded(&[36, 2], 2),
            ),
            (
                "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_A.weight".to_string(),
                seeded(&[2, 8], 3),
            ),
            (
                "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_B.weight".to_string(),
                seeded(&[8, 2], 4),
            ),
        ]));
        assert!(is_comfyui_key_space(&comfy));
        let want: BTreeSet<String> = [
            "token_refiner.refiner_blocks.0.ff.net.2",
            "transformer_blocks.3.attn.to_k",
            "transformer_blocks.3.attn.to_q",
            "transformer_blocks.3.attn.to_v",
        ]
        .map(String::from)
        .into();
        assert_eq!(
            module_paths(&convert_comfyui_key_space(&comfy, AbsentLoraAlpha::H3_VIDEO).unwrap()),
            want
        );

        // A key that names no module still refuses the whole file.
        let Err(error) = kohya_install_paths(&[
            (
                "lora_unet_blocks_4_adaln_proj_linear.lora_down.weight",
                &[2, 8],
            ),
            (
                "lora_unet_blocks_4_adaln_proj_linear.lora_up.weight",
                &[8, 2],
            ),
            ("lora_unet_blocks_4_adaln_norm.lora_down.weight", &[2, 8]),
        ]) else {
            panic!("an unknown kohya key must refuse the file");
        };
        let error = error.to_string();
        assert!(
            error.contains("lora_unet_blocks_4_adaln_norm.lora_down.weight"),
            "{error}"
        );
        assert!(!error.contains("adaln_proj_linear"), "{error}");
    }

    /// An unknown layout is refused naming every unmatched key, on both key spaces.
    #[test]
    fn an_unknown_layout_is_refused_naming_its_keys() {
        let w = Weights::from_map(std::collections::HashMap::from([
            (
                "lora_unet_blocks_0_mlp_fc2.lora_down.weight".to_string(),
                seeded(&[2, 8], 1),
            ),
            (
                "lora_unet_final_layer_linear.lora_down.weight".to_string(),
                seeded(&[2, 8], 2),
            ),
            (
                "lora_unet_rope_inv_freq.lora_up.weight".to_string(),
                seeded(&[8, 2], 3),
            ),
        ]));
        let Err(error) = convert_kohya_key_space(&w, AbsentLoraAlpha::H3_VIDEO) else {
            panic!("an unknown kohya key must refuse the file");
        };
        let error = error.to_string();
        for key in [
            "lora_unet_final_layer_linear.lora_down.weight",
            "lora_unet_rope_inv_freq.lora_up.weight",
        ] {
            assert!(error.contains(key), "{error}");
        }
        assert!(!error.contains("lora_unet_blocks_0_mlp_fc2"), "{error}");
        assert_eq!(
            unknown_lora_keys([
                "transformer_blocks.0.attn.to_q.lora_A.weight",
                "transformer_blocks.0.attn.to_q.lora_magnitude_vector",
                "diffusion_model.blocks.0.attn.out_proj.diff",
                "transformer_blocks.0.attn.to_q.alpha",
            ]),
            [
                "diffusion_model.blocks.0.attn.out_proj.diff",
                "transformer_blocks.0.attn.to_q.lora_magnitude_vector",
            ]
        );
    }

    /// The production install, weights-free: ten files in the four layouts stacked onto one
    /// streamed block stack, each at its own scale, in order — and an unknown-layout file refused
    /// before anything of it lands.
    #[test]
    fn ten_loras_in_every_layout_stack_with_their_own_scales() {
        let dir = tempfile::tempdir().unwrap();
        let mut host = stream_host(dir.path());
        let (hidden, inner) = (5376, 7168);
        let r = 1;
        let mut specs = Vec::new();
        for i in 0..10u32 {
            let s = i * 10;
            let spec = match i % 4 {
                // Diffusers / PEFT with the adapter-name infix and the `transformer.` namespace.
                0 => save(
                    dir.path(),
                    &format!("{i}.safetensors"),
                    &[
                        (
                            "transformer.transformer_blocks.0.attn.to_q.lora_A.default.weight",
                            seeded(&[r, hidden], s),
                        ),
                        (
                            "transformer.transformer_blocks.0.attn.to_q.lora_B.default.weight",
                            seeded(&[inner, r], s + 1),
                        ),
                    ],
                    &[("alpha", "1")],
                ),
                // kohya, diffusers module names.
                1 => save(
                    dir.path(),
                    &format!("{i}.safetensors"),
                    &[
                        (
                            "lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight",
                            seeded(&[r, hidden], s),
                        ),
                        (
                            "lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight",
                            seeded(&[inner, r], s + 1),
                        ),
                        (
                            "lora_unet_transformer_blocks_0_attn_to_q.alpha",
                            Array::from_slice(&[1.0f32], &[1]),
                        ),
                    ],
                    &[("ss_network_module", "networks.lora")],
                ),
                // kohya, native module names: the fused qkv splits onto to_q/to_k/to_v.
                2 => save(
                    dir.path(),
                    &format!("{i}.safetensors"),
                    &[
                        (
                            "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight",
                            seeded(&[r, hidden], s),
                        ),
                        (
                            "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight",
                            seeded(&[3 * inner, r], s + 1),
                        ),
                        (
                            "lora_unet_blocks_0_attn_qkv_proj.alpha",
                            Array::from_slice(&[1.0f32], &[1]),
                        ),
                    ],
                    &[],
                ),
                // ComfyUI: the `diffusion_model.` namespace and native names.
                _ => save(
                    dir.path(),
                    &format!("{i}.safetensors"),
                    &[
                        (
                            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
                            seeded(&[r, hidden], s),
                        ),
                        (
                            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
                            seeded(&[3 * inner, r], s + 1),
                        ),
                    ],
                    &[("alpha", "1")],
                ),
            };
            specs.push(AdapterSpec {
                scale: 0.1 * (i + 1) as f32,
                ..spec
            });
        }
        let report = apply_minimax_h3_adapters(&mut host, &specs).unwrap();
        assert_eq!(report.converted_from_kohya, 5);
        // Three PEFT + three diffusers-named kohya (one leaf each), two native kohya + two ComfyUI
        // (the fused qkv lands on three leaves each).
        assert_eq!(report.applied, 3 + 3 + 2 * 3 + 2 * 3);
        let q = scales_at(&mut host, "transformer_blocks.0.attn.to_q");
        let want: Vec<f32> = (0..10).map(|i| 0.1 * (i + 1) as f32).collect();
        assert_eq!(
            q, want,
            "every file lands on to_q at its own scale, in order"
        );
        let k = scales_at(&mut host, "transformer_blocks.0.attn.to_k");
        let want_k: Vec<f32> = (0..10)
            .filter(|i| i % 4 >= 2)
            .map(|i| 0.1 * (i + 1) as f32)
            .collect();
        assert_eq!(k, want_k, "only the fused files reach to_k");

        // The fold is alpha/rank, per file: rank 1 at alpha 1 leaves `b` equal to `upᵀ`.
        let Adapter::Lora { b, .. } = &host
            .adaptable_mut(&["transformer_blocks", "0", "attn", "to_q"])
            .unwrap()
            .adapters()[1]
        else {
            panic!("a LoRA residual");
        };
        let up = seeded(&[inner, r], 11).t();
        assert_eq!(
            mlx_gen::testing::max_abs_diff_f32(b, &up),
            0.0,
            "kohya alpha 1 over rank 1 folds at exactly 1"
        );

        // An unknown layout refuses its whole file, naming the key, and installs nothing of it.
        let before = host.adapters().residual_count();
        let bad = save(
            dir.path(),
            "bad.safetensors",
            &[
                (
                    "lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight",
                    seeded(&[r, hidden], 99),
                ),
                (
                    "lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight",
                    seeded(&[inner, r], 98),
                ),
                (
                    "lora_unet_final_layer_norm.lora_down.weight",
                    seeded(&[r, 8], 97),
                ),
            ],
            &[],
        );
        let error = apply_minimax_h3_adapters(&mut host, &[bad])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("lora_unet_final_layer_norm.lora_down.weight"),
            "{error}"
        );
        assert_eq!(
            host.adapters().residual_count(),
            before,
            "nothing of the file was applied"
        );
    }

    /// Block 0's `to_q` / `to_k` / `to_v` as resident [`AdaptableLinear`]s at one tier: dense, or
    /// packed through the shared affine quantizer at `bits`.
    struct TierHost([mlx_gen::adapters::AdaptableLinear; 3]);

    impl AdaptableHost for TierHost {
        fn adaptable_mut(
            &mut self,
            path: &[&str],
        ) -> Option<&mut mlx_gen::adapters::AdaptableLinear> {
            let leaf = match path {
                ["transformer_blocks", "0", "attn", leaf] => *leaf,
                _ => return None,
            };
            let i = ["to_q", "to_k", "to_v"].iter().position(|l| *l == leaf)?;
            Some(&mut self.0[i])
        }
    }

    impl MiniMaxH3AdapterHost for TierHost {
        fn adapter_surface(&self) -> AdaLnSurface {
            AdaLnSurface::FullTimestepMlp
        }
    }

    /// SW-7096 AC1 at every tier: the diffusers/PEFT, kohya `lora_unet_` and ComfyUI (fused
    /// `qkv_proj`) spellings of one `to_q` factor pair install through the production installer
    /// onto a dense, a q8 and a q4 resident `to_q`, fold to the same `a · b`, and stacked together
    /// keep their own scales in file order. The residuals are read back as installed.
    #[test]
    fn three_layouts_install_on_every_tier_with_their_own_scales() {
        let dir = tempfile::tempdir().unwrap();
        let (width, r) = (64, 2);
        let host = |bits: Option<i32>| {
            TierHost(std::array::from_fn(|i| {
                let mut lin = mlx_gen::adapters::AdaptableLinear::dense(
                    seeded(&[width, width], 500 + i as u32),
                    None,
                );
                if let Some(bits) = bits {
                    lin.quantize(bits, Some(64)).unwrap();
                }
                lin
            }))
        };
        let qkv: Vec<(Array, Array)> = (0..3u32)
            .map(|i| (seeded(&[r, width], 10 * i), seeded(&[width, r], 10 * i + 1)))
            .collect();
        let (down, up) = qkv[0].clone();
        let rank = r.to_string();
        let peft = save(
            dir.path(),
            "peft.safetensors",
            &[
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    down.clone(),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    up.clone(),
                ),
            ],
            &[("alpha", &rank)],
        );
        let kohya = save(
            dir.path(),
            "kohya.safetensors",
            &[
                (
                    "lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight",
                    down,
                ),
                (
                    "lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight",
                    up,
                ),
                (
                    "lora_unet_transformer_blocks_0_attn_to_q.alpha",
                    Array::from_slice(&[r as f32], &[1]),
                ),
            ],
            &[("ss_network_module", "networks.lora")],
        );
        // ComfyUI's fused projection: concatenated downs, a block-diagonal up, alpha x 3.
        let fused_down = concatenate_axis(&[&qkv[0].0, &qkv[1].0, &qkv[2].0], 0).unwrap();
        let zero = Array::zeros::<f32>(&[width, r]).unwrap();
        let rows: Vec<Array> = (0..3)
            .map(|i| {
                let parts: Vec<&Array> = (0..3)
                    .map(|j| if i == j { &qkv[i].1 } else { &zero })
                    .collect();
                concatenate_axis(&parts, 1).unwrap()
            })
            .collect();
        let fused_up = concatenate_axis(&rows.iter().collect::<Vec<_>>(), 0).unwrap();
        let comfy = save(
            dir.path(),
            "comfyui.safetensors",
            &[
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
                    fused_down,
                ),
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
                    fused_up,
                ),
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.alpha",
                    Array::from_slice(&[3.0 * r as f32], &[1]),
                ),
            ],
            &[],
        );
        let installed = |host: &mut TierHost, leaf: &str| -> Vec<(f32, Array)> {
            host.adaptable_mut(&["transformer_blocks", "0", "attn", leaf])
                .unwrap()
                .adapters()
                .iter()
                .map(|a| match a {
                    Adapter::Lora { a, b, scale } => (
                        *scale,
                        a.as_dtype(Dtype::Float32)
                            .unwrap()
                            .matmul(b.as_dtype(Dtype::Float32).unwrap())
                            .unwrap(),
                    ),
                    _ => panic!("{leaf}: expected a LoRA residual"),
                })
                .collect()
        };
        for bits in [None, Some(8), Some(4)] {
            let mut folds = Vec::new();
            for file in [&peft, &kohya, &comfy] {
                let mut h = host(bits);
                assert_eq!(
                    h.adaptable_mut(&["transformer_blocks", "0", "attn", "to_q"])
                        .unwrap()
                        .quantized_params()
                        .is_some(),
                    bits.is_some()
                );
                apply_minimax_h3_adapters(&mut h, std::slice::from_ref(file))
                    .unwrap_or_else(|e| panic!("{bits:?} {}: {e}", file.path.display()));
                let mut got = installed(&mut h, "to_q");
                assert_eq!(got.len(), 1, "{bits:?} {}", file.path.display());
                folds.push(got.remove(0).1);
            }
            let peak = mlx_gen::testing::max_abs(&folds[0]);
            assert!(peak > 0.0);
            for (name, fold) in [("kohya", &folds[1]), ("comfyui", &folds[2])] {
                let diff = mlx_gen::testing::max_abs_diff_f32(fold, &folds[0]);
                assert!(
                    diff <= 1e-2 * peak,
                    "{bits:?}: {name} folds unlike PEFT ({diff} of {peak})"
                );
            }

            let mut h = host(bits);
            let scales = [0.25f32, 0.5, 1.5];
            let specs: Vec<AdapterSpec> = [&peft, &kohya, &comfy]
                .into_iter()
                .zip(scales)
                .map(|(file, scale)| AdapterSpec {
                    scale,
                    ..file.clone()
                })
                .collect();
            apply_minimax_h3_adapters(&mut h, &specs).unwrap();
            let stacked = installed(&mut h, "to_q");
            assert_eq!(
                stacked.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
                scales,
                "{bits:?}: every file at its own scale, in order"
            );
            for (_, fold) in &stacked {
                assert!(mlx_gen::testing::max_abs_diff_f32(fold, &folds[0]) <= 1e-2 * peak);
            }
            // Only the fused file reaches to_k, at its own scale.
            let to_k: Vec<f32> = installed(&mut h, "to_k").iter().map(|(s, _)| *s).collect();
            assert_eq!(to_k, vec![1.5], "{bits:?}");
        }
    }

    /// SW-7096: every block-leaf key the MLX real-weight LoRA gate writes names an image-DiT
    /// module — PEFT through the prefix strip, kohya through the shared rewrite (native spellings
    /// then through the ComfyUI conversion) — so the gate's adapters cannot miss silently.
    #[test]
    fn the_real_weight_gate_keys_name_image_dit_modules() {
        let cfg = crate::dit::config::MiniMaxH3ImageDitConfig::default();
        let targets: BTreeSet<String> = crate::h3_image::dit::image_adapter_target_paths(&cfg)
            .into_iter()
            .collect();
        let native = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        for block in 0..3 {
            for leaf in BLOCK_TARGETS {
                let key = format!("transformer.transformer_blocks.{block}.{leaf}");
                let path = normalize_minimax_h3_key(&key);
                assert!(targets.contains(&path), "{key} -> {path}");
            }
            let kohya: Vec<String> = native
                .iter()
                .map(|leaf| {
                    format!(
                        "lora_unet_blocks_{block}_{}.lora_down.weight",
                        leaf.replace('.', "_")
                    )
                })
                .collect();
            let rewritten = rewrite_minimax_h3_kohya_keys(kohya.iter().map(String::as_str))
                .expect("every native kohya block key names a module");
            let dotted: BTreeSet<String> = rewritten.into_iter().map(|(_, d)| d).collect();
            for leaf in native {
                assert!(
                    dotted.contains(&format!("blocks.{block}.{leaf}.lora_down.weight")),
                    "{dotted:?}"
                );
            }
        }
    }

    /// SW-7096: a file that matches no module is refused rather than installed as zero residuals —
    /// whether its factors name a module the DiT does not have, or it carries no LoRA factor at
    /// all — and nothing of it reaches the host.
    #[test]
    fn a_file_that_matches_nothing_is_refused_not_applied_as_zero_modules() {
        let dir = tempfile::tempdir().unwrap();
        let mut host = stream_host(dir.path());
        let missing = save(
            dir.path(),
            "missing.safetensors",
            &[
                (
                    "transformer.transformer_blocks.0.attn.to_qq.lora_A.weight",
                    seeded(&[1, 8], 1),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_qq.lora_B.weight",
                    seeded(&[8, 1], 2),
                ),
            ],
            &[("alpha", "1")],
        );
        let error = apply_minimax_h3_adapters(&mut host, &[missing])
            .unwrap_err()
            .to_string();
        assert!(error.contains("transformer_blocks.0.attn.to_qq"), "{error}");
        let no_factors = save(
            dir.path(),
            "no-factors.safetensors",
            &[("transformer.proj_in.weight", seeded(&[8, 8], 3))],
            &[],
        );
        assert!(apply_minimax_h3_adapters(&mut host, &[no_factors]).is_err());
        assert_eq!(host.adapters().residual_count(), 0);
    }

    #[test]
    fn clay_raw_refiner_header_maps_to_exact_native_targets() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/gen-core/tests/fixtures/adapters/h3_clay_refiner_header.json"
        )))
        .unwrap();
        let header = fixture["header"].as_object().unwrap();
        assert_eq!(header.len(), 16);
        let targets = adapter_target_paths(&MiniMaxH3DitConfig::default());
        let mut matched = BTreeSet::new();
        for (key, entry) in header {
            let (stem, _) = SUFFIXES
                .iter()
                .find_map(|(suffix, role)| key.strip_suffix(suffix).map(|stem| (stem, role)))
                .unwrap();
            let path = normalize_comfy_container(&normalize_minimax_h3_key(stem));
            let (container, leaf) = split_comfy_leaf(&path).unwrap();
            assert!(
                container == "token_refiner.refiner_blocks.0"
                    || container == "token_refiner.refiner_blocks.1"
            );
            let leaves: &[&str] = match leaf {
                ComfyLeaf::Qkv => &["attn.to_q", "attn.to_k", "attn.to_v"],
                ComfyLeaf::OutProj => &["attn.to_out.0"],
                ComfyLeaf::Fc1 => &["ff.net.0.proj"],
                ComfyLeaf::Fc2 => &["ff.net.2"],
            };
            for leaf in leaves {
                let target = format!("{container}.{leaf}");
                assert!(targets.contains(&target), "{key} -> {target}");
                matched.insert(target);
            }
            assert_eq!(entry["dtype"], "F16");
            let is_down = key.contains(".lora_A.");
            let shape = if is_down {
                match leaf {
                    ComfyLeaf::OutProj => [16, 7168],
                    ComfyLeaf::Fc2 => [16, 14336],
                    _ => [16, 5376],
                }
            } else {
                match leaf {
                    ComfyLeaf::Qkv => [21504, 16],
                    ComfyLeaf::Fc1 => [28672, 16],
                    _ => [5376, 16],
                }
            };
            assert_eq!(entry["shape"], serde_json::json!(shape), "{key}");
            let canonical = normalize_minimax_h3_key(stem).replacen(
                "token_refiner.blocks.",
                "token_refiner.refiner_blocks.",
                1,
            );
            assert_eq!(normalize_comfy_container(&canonical), canonical);
        }
        assert_eq!(matched.len(), 12);
        for unknown in [
            "unrelated.token_refiner.blocks.0.attn.out_proj",
            "token_refiner.other.blocks.0.attn.out_proj",
            "token_refiner.blocks_extra.0.attn.out_proj",
        ] {
            assert_eq!(normalize_comfy_container(unknown), unknown);
            assert!(!targets.contains(&unknown.to_string()));
        }
    }

    /// A `Weights` carrying `__metadata__` — built through a real safetensors round-trip, since
    /// `Weights` exposes no metadata setter and the metadata read is the thing under test.
    fn file_with_metadata(dir: &std::path::Path, name: &str, meta: &[(&str, &str)]) -> Weights {
        let path = dir.join(name);
        let map: std::collections::HashMap<String, String> = meta
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let t = Array::zeros::<f32>(&[2, 2]).unwrap();
        Array::save_safetensors(vec![("probe", &t)], Some(&map), &path).unwrap();
        Weights::from_file(&path).unwrap()
    }

    /// The three published `__metadata__` spellings resolve to the three alphas the turbo set
    /// actually ships — and the ABSENT case is 8, not the rank.
    #[test]
    fn alpha_resolution_covers_every_published_spelling() {
        let dir = tempfile::tempdir().unwrap();
        // `…_4step_v1.0_768p_bf16`.
        let w = file_with_metadata(dir.path(), "a.safetensors", &[("alpha", "128")]);
        assert_eq!(resolve_alpha(&w).unwrap(), Some(128.0));
        // `…_8step_v1.0_bf16` and `…_ref2v_…_4step_v0.1_bf16`.
        let w = file_with_metadata(dir.path(), "b.safetensors", &[("alpha", "8")]);
        assert_eq!(resolve_alpha(&w).unwrap(), Some(8.0));
        // `…_4step_v0.1` — no alpha at all.
        let w = file_with_metadata(dir.path(), "c.safetensors", &[("format", "pt")]);
        let declared = resolve_alpha(&w).unwrap();
        assert_eq!(declared, None);
        assert_eq!(
            resolve_target_alpha(None, None, declared, AbsentLoraAlpha::H3_VIDEO, 128.0),
            DEFAULT_LORA_ALPHA,
            "an absent alpha must fall back to upstream's DEFAULT_LORA_ALPHA on H3 video"
        );
        // akhaliq/MiniMax-H3-Image-Character-Swap stamps a number followed by a note.
        let w = file_with_metadata(
            dir.path(),
            "d.safetensors",
            &[("alpha", "16 (scaling 1.0)")],
        );
        assert_eq!(resolve_alpha(&w).unwrap(), Some(16.0));
    }

    /// The absent-alpha policy is per family: H3 video folds `8/rank`, H3-Image folds exactly 1.0
    /// (`alpha = rank`). A declared alpha wins over both, at every precedence step.
    #[test]
    fn absent_alpha_policy_is_per_family() {
        for rank in [4.0f32, 16.0, 128.0] {
            let video = resolve_target_alpha(None, None, None, AbsentLoraAlpha::H3_VIDEO, rank);
            assert_eq!(alpha_rank_fold(video, rank), alpha_rank_fold(8.0, rank));
            let image = resolve_target_alpha(None, None, None, AbsentLoraAlpha::H3_IMAGE, rank);
            assert_eq!(alpha_rank_fold(image, rank), 1.0);
            for absent in [AbsentLoraAlpha::H3_VIDEO, AbsentLoraAlpha::H3_IMAGE] {
                assert_eq!(
                    resolve_target_alpha(Some(3.0), Some(5.0), Some(7.0), absent, rank),
                    3.0
                );
                assert_eq!(
                    resolve_target_alpha(None, Some(5.0), Some(7.0), absent, rank),
                    5.0
                );
                assert_eq!(
                    resolve_target_alpha(None, None, Some(7.0), absent, rank),
                    7.0
                );
            }
        }
    }

    /// `__metadata__["alpha"]` accepts a leading finite number with trailing text, and refuses
    /// anything without one — naming the key and quoting the raw value.
    #[test]
    fn alpha_metadata_accepts_a_leading_number_only() {
        for (raw, want) in [
            ("8", 8.0f32),
            ("128", 128.0),
            (" 8 ", 8.0),
            ("16 (scaling 1.0)", 16.0),
            ("0.5", 0.5),
            ("1e1 note", 10.0),
        ] {
            assert_eq!(parse_alpha_metadata(raw).unwrap(), want, "{raw:?}");
        }
        for bad in [
            "",
            "   ",
            "abc 16",
            "nan",
            "inf",
            "-inf",
            "NaN 8",
            "1e400",
            "eight",
            ".",
            "0x10",
            "1_000",
            "16/32",
            "16(scaling 1.0)",
            "16abc",
        ] {
            let error = parse_alpha_metadata(bad).unwrap_err().to_string();
            assert!(
                error.contains("__metadata__[\"alpha\"]") && error.contains(&format!("{bad:?}")),
                "{bad:?}: {error}"
            );
        }
    }

    /// The fold each published file produces at rank 128. **The 0.0625 cases are the point**: a test
    /// that only covered the alpha=128 file would assert the code's own do-nothing default and prove
    /// nothing at all.
    #[test]
    fn published_alphas_produce_the_measured_folds() {
        assert_eq!(alpha_rank_fold(128.0, 128.0), 1.0, "4step_v1.0_768p");
        assert_eq!(alpha_rank_fold(8.0, 128.0), 0.0625, "8step_v1.0");
        assert_eq!(
            alpha_rank_fold(DEFAULT_LORA_ALPHA, 128.0),
            0.0625,
            "4step_v0.1"
        );
        // The two failure modes the story names, stated as the numbers they would produce.
        assert_eq!(
            alpha_rank_fold(128.0, 128.0) / alpha_rank_fold(8.0, 128.0),
            16.0,
            "falling back to alpha = rank folds the 8-step file 16x too strong"
        );
        assert_eq!(
            alpha_rank_fold(8.0, 1.0) / alpha_rank_fold(8.0, 128.0),
            128.0,
            "a rank defaulted to 1.0 (parse_rank_alpha) folds it 128x too strong"
        );
    }

    /// A present-but-malformed alpha must fail loudly rather than fall through to the default —
    /// otherwise the correction is indistinguishable from the bug it replaces.
    #[test]
    fn a_malformed_alpha_is_rejected_not_defaulted() {
        let dir = tempfile::tempdir().unwrap();
        for bad in ["", "eight", "nan", "inf", "abc 16"] {
            let w = file_with_metadata(dir.path(), "bad.safetensors", &[("alpha", bad)]);
            assert!(
                resolve_alpha(&w).is_err(),
                "alpha={bad:?} must be rejected, not silently treated as {DEFAULT_LORA_ALPHA}"
            );
        }
    }

    /// Rank comes from the factor shapes. A metadata `rank` is a cross-check only, and a
    /// disagreement is an error rather than a silent pick.
    #[test]
    fn rank_comes_from_the_factor_shapes() {
        let down = Array::zeros::<f32>(&[128, 5376]).unwrap();
        assert_eq!(resolve_rank("p", &down, None).unwrap(), 128.0);
        assert_eq!(resolve_rank("p", &down, Some("128")).unwrap(), 128.0);
        assert!(
            resolve_rank("p", &down, Some("1")).is_err(),
            "a metadata rank that disagrees with the shapes must not be silently preferred"
        );
        assert!(resolve_rank("p", &down, Some("oops")).is_err());
        // Zero rank would make `alpha/rank` non-finite.
        let empty = Array::zeros::<f32>(&[0, 8]).unwrap();
        assert!(resolve_rank("p", &empty, None).is_err());
        // A 1-D factor is malformed.
        let flat = Array::zeros::<f32>(&[8]).unwrap();
        assert!(resolve_rank("p", &flat, None).is_err());
    }

    /// The `.default` infix — the spelling the shared PEFT loader does not strip — plus the bare
    /// forms, all resolve to the checkpoint's own module path.
    #[test]
    fn the_default_infix_and_the_bare_forms_both_strip_to_a_module_path() {
        let cases = [
            (
                "transformer_blocks.0.attn.to_q.lora_A.default.weight",
                "transformer_blocks.0.attn.to_q",
                Role::Down,
            ),
            (
                "transformer_blocks.49.attn.to_out.0.lora_B.default.weight",
                "transformer_blocks.49.attn.to_out.0",
                Role::Up,
            ),
            (
                "token_refiner.refiner_blocks.1.ff.net.0.proj.lora_A.default.weight",
                "token_refiner.refiner_blocks.1.ff.net.0.proj",
                Role::Down,
            ),
            (
                "diffusion_model.transformer_blocks.3.ff.net.2.lora_B.weight",
                "transformer_blocks.3.ff.net.2",
                Role::Up,
            ),
            (
                "transformer.transformer_blocks.3.attn.to_v.lora_down.weight",
                "transformer_blocks.3.attn.to_v",
                Role::Down,
            ),
            (
                "transformer_blocks.3.attn.to_k.alpha",
                "transformer_blocks.3.attn.to_k",
                Role::Alpha,
            ),
        ];
        for (key, want, want_role) in cases {
            let (stem, role) = SUFFIXES
                .iter()
                .find_map(|(suf, r)| key.strip_suffix(suf).map(|s| (s, *r)))
                .unwrap_or_else(|| panic!("no suffix matched {key}"));
            assert_eq!(normalize_minimax_h3_key(stem), want, "key {key}");
            assert_eq!(role, want_role, "key {key}");
        }
        // A base weight is not a factor key.
        assert!(SUFFIXES
            .iter()
            .all(|(suf, _)| "transformer_blocks.0.attn.to_q.weight"
                .strip_suffix(suf)
                .is_none()));
    }

    /// The target list is the published module count and covers BOTH stacks.
    #[test]
    fn target_paths_cover_the_published_three_hundred_and_twelve_modules() {
        let cfg = MiniMaxH3DitConfig::default();
        let paths = adapter_target_paths(&cfg);
        assert_eq!(cfg.num_layers, 50);
        assert_eq!(cfg.num_refiner_layers, 2);
        assert_eq!(
            paths.len(),
            312,
            "50·6 + 2·6 — the turbo files' module count"
        );
        assert_eq!(paths.len() * 2, 624, "each module carries lora_A + lora_B");
        for expect in [
            "transformer_blocks.0.attn.to_q",
            "transformer_blocks.49.attn.to_out.0",
            "transformer_blocks.49.ff.net.0.proj",
            "transformer_blocks.49.ff.net.2",
            "token_refiner.refiner_blocks.0.attn.to_k",
            "token_refiner.refiner_blocks.1.ff.net.2",
        ] {
            assert!(paths.iter().any(|p| p == expect), "missing {expect}");
        }
        assert_eq!(
            paths
                .iter()
                .filter(|p| p.starts_with("token_refiner."))
                .count(),
            12,
            "24 of the 624 tensors target the refiner — it cannot be stubbed"
        );
        assert!(
            !paths.iter().any(|p| p.contains("adaln")),
            "nothing in the turbo set targets AdaLN, so precompute-and-evict is unaffected"
        );
    }

    /// The `_comfyui_` key space is refused by name, and the diffusers one is not.
    #[test]
    fn the_comfyui_key_space_is_detected_and_the_diffusers_one_is_not() {
        let t = || Array::zeros::<f32>(&[2, 2]).unwrap();
        let mut comfy = Weights::empty();
        comfy.insert("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", t());
        assert!(is_comfyui_key_space(&comfy));
        let mut comfy_mlp = Weights::empty();
        comfy_mlp.insert("diffusion_model.blocks.0.mlp.fc1.lora_A.weight", t());
        assert!(is_comfyui_key_space(&comfy_mlp));
        let mut comfy_out = Weights::empty();
        comfy_out.insert("diffusion_model.blocks.0.attn.out_proj.lora_B.weight", t());
        assert!(is_comfyui_key_space(&comfy_out));

        let mut diffusers = Weights::empty();
        diffusers.insert(
            "transformer_blocks.0.attn.to_out.0.lora_A.default.weight",
            t(),
        );
        diffusers.insert(
            "transformer_blocks.0.ff.net.0.proj.lora_B.default.weight",
            t(),
        );
        assert!(
            !is_comfyui_key_space(&diffusers),
            "the diffusers export must not trip the comfyui guard"
        );
    }

    /// A property of **bf16 itself**, not of the install: scaling a bf16 array by an exact power of
    /// two is lossless, so the 0.0625 fold is not quietly rounded away and the bf16 test fixtures can
    /// assert exact folds.
    ///
    /// This test reimplements the multiply and therefore **cannot** see a change to the install's
    /// fold scalar — that guard is
    /// `turbo_lora::the_installed_fold_keeps_the_bf16_factor_dtype`, which asserts the dtype of the
    /// array `apply_minimax_h3_adapters` actually installed.
    #[test]
    fn a_bf16_array_scaled_by_a_power_of_two_is_exact() {
        let up = Array::from_slice(&[1.0f32, 2.0, 4.0, 8.0], &[2, 2])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let fold = alpha_rank_fold(8.0, 128.0);
        let scaled = up
            .multiply(
                Array::from_slice(&[fold], &[1])
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap(),
            )
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        assert_eq!(scaled.as_slice::<f32>(), [0.0625, 0.125, 0.25, 0.5]);
    }

    // ─── SW-7517: the LoKr key space and dispatch ─────────────────────────────────────────────

    /// Block 0's `to_q` / `to_k` / `to_v` as dense `[4, 4]` resident linears — the bare paths
    /// every MLX H3 host accepts and nothing else.
    fn dense_lokr_host() -> TierHost {
        TierHost(std::array::from_fn(|i| {
            mlx_gen::adapters::AdaptableLinear::dense(seeded(&[4, 4], 700 + i as u32), None)
        }))
    }

    /// Write a LoKr file and declare it as one.
    fn save_lokr(
        dir: &std::path::Path,
        name: &str,
        tensors: &[(&str, Array)],
        meta: &[(&str, &str)],
    ) -> AdapterSpec {
        AdapterSpec::new(save(dir, name, tensors, meta).path, 1.0, AdapterKind::Lokr)
    }

    /// The `(min, max)` of the single dense LoKr delta installed on `leaf` of block 0, with its
    /// residual scale.
    fn installed_lokr(host: &mut TierHost, leaf: &str) -> (f32, f32, f32) {
        let lin = host
            .adaptable_mut(&["transformer_blocks", "0", "attn", leaf])
            .unwrap();
        let [Adapter::Lokr { delta, scale }] = lin.adapters() else {
            panic!("{leaf}: expected exactly one dense LoKr residual");
        };
        let delta = to_f32(delta).unwrap();
        (
            delta.min(None).unwrap().item::<f32>(),
            delta.max(None).unwrap().item::<f32>(),
            *scale,
        )
    }

    fn residuals(host: &mut TierHost) -> usize {
        ["to_q", "to_k", "to_v"]
            .iter()
            .map(|leaf| {
                host.adaptable_mut(&["transformer_blocks", "0", "attn", leaf])
                    .unwrap()
                    .adapters()
                    .len()
            })
            .sum()
    }

    /// SW-7517: Candle's LoKr stem set, as far as the MLX hosts' modules reach — namespaces,
    /// kohya `lora_unet_`, native block containers and the two pure native renames resolve to the
    /// bare diffusers path; the two fused native modules are refused as unsupported, not mapped.
    #[test]
    fn lokr_stems_resolve_to_the_bare_module_or_refuse_a_fused_native_one() {
        for (stem, want) in [
            (
                "transformer_blocks.0.attn.to_q",
                "transformer_blocks.0.attn.to_q",
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q",
                "transformer_blocks.0.attn.to_q",
            ),
            (
                "diffusion_model.transformer_blocks.3.ff.net.2",
                "transformer_blocks.3.ff.net.2",
            ),
            (
                "model.diffusion_model.token_refiner.refiner_blocks.1.attn.to_v",
                "token_refiner.refiner_blocks.1.attn.to_v",
            ),
            (
                "lora_unet_transformer_blocks_0_attn_to_out_0",
                "transformer_blocks.0.attn.to_out.0",
            ),
            (
                "lora_unet_token_refiner_refiner_blocks_1_ff_net_0_proj",
                "token_refiner.refiner_blocks.1.ff.net.0.proj",
            ),
            (
                "blocks.2.attn.out_proj",
                "transformer_blocks.2.attn.to_out.0",
            ),
            (
                "diffusion_model.blocks.2.mlp.fc2",
                "transformer_blocks.2.ff.net.2",
            ),
            (
                "token_refiner.refiner_blocks.1.attn.out_proj",
                "token_refiner.refiner_blocks.1.attn.to_out.0",
            ),
        ] {
            assert_eq!(
                minimax_h3_lokr_module_path(stem).unwrap(),
                want,
                "stem {stem}"
            );
        }
        for stem in [
            "blocks.0.attn.qkv_proj",
            "diffusion_model.blocks.0.mlp.fc1",
            "lora_unet_blocks_0_attn_qkv_proj",
        ] {
            let error = minimax_h3_lokr_module_path(stem).unwrap_err();
            assert!(
                matches!(error, Error::Unsupported(_)),
                "{stem}: a fused native LoKr target is a typed capability refusal: {error}"
            );
            assert!(error.to_string().contains(stem), "{error}");
        }
    }

    /// SW-7517: a PEFT-stamped LoKr under each namespace installs on the bare module through both
    /// family entries, and its metadata survives the key rewrite — `rank=2, alpha=1` folds the
    /// all-ones Kronecker product at exactly 0.5, where a rewrite that dropped the metadata would
    /// route the file as keys-only and fold it at 1.0.
    #[test]
    fn a_namespaced_peft_lokr_installs_on_the_bare_module_with_its_metadata() {
        let dir = tempfile::tempdir().unwrap();
        for (i, prefix) in ["transformer.", "diffusion_model.", "model.diffusion_model."]
            .into_iter()
            .enumerate()
        {
            let w1 = format!("{prefix}transformer_blocks.0.attn.to_q.lokr_w1");
            let w2 = format!("{prefix}transformer_blocks.0.attn.to_q.lokr_w2");
            let spec = save_lokr(
                dir.path(),
                &format!("peft_lokr_{i}.safetensors"),
                &[
                    (w1.as_str(), Array::ones::<f32>(&[2, 2]).unwrap()),
                    (w2.as_str(), Array::ones::<f32>(&[2, 2]).unwrap()),
                ],
                &[("networkType", "lokr"), ("rank", "2"), ("alpha", "1")],
            );
            for image in [false, true] {
                let mut host = dense_lokr_host();
                let report = if image {
                    apply_minimax_h3_image_adapters(&mut host, std::slice::from_ref(&spec))
                } else {
                    apply_minimax_h3_adapters(&mut host, std::slice::from_ref(&spec))
                }
                .unwrap_or_else(|e| panic!("{prefix} (image {image}): {e}"));
                assert_eq!(report.applied, 1, "{prefix} (image {image})");
                assert!(report.unmatched_paths.is_empty(), "{prefix}");
                assert_eq!(
                    installed_lokr(&mut host, "to_q"),
                    (0.5, 0.5, 1.0),
                    "{prefix} (image {image}): alpha/rank from the kept metadata"
                );
                assert_eq!(residuals(&mut host), 1, "only to_q is adapted");
            }
        }
    }

    /// SW-7517: two spellings of one module in one LoKr file are refused naming both, and nothing
    /// of the file reaches the host — collapsed they would merge factors, apart they would apply
    /// the delta twice.
    #[test]
    fn a_lokr_naming_one_module_twice_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let ones = || Array::ones::<f32>(&[2, 2]).unwrap();
        let spec = save_lokr(
            dir.path(),
            "duplicate_lokr.safetensors",
            &[
                ("transformer.transformer_blocks.0.attn.to_q.lokr_w1", ones()),
                ("transformer.transformer_blocks.0.attn.to_q.lokr_w2", ones()),
                ("transformer_blocks.0.attn.to_q.lokr_w1", ones()),
                ("transformer_blocks.0.attn.to_q.lokr_w2", ones()),
            ],
            &[("networkType", "lokr"), ("rank", "2"), ("alpha", "2")],
        );
        for image in [false, true] {
            let mut host = dense_lokr_host();
            let error = if image {
                apply_minimax_h3_image_adapters(&mut host, std::slice::from_ref(&spec))
            } else {
                apply_minimax_h3_adapters(&mut host, std::slice::from_ref(&spec))
            }
            .unwrap_err()
            .to_string();
            assert!(error.contains("name the same module"), "{error}");
            assert!(
                error.contains("`transformer.transformer_blocks.0.attn.to_q`")
                    && error.contains("`transformer_blocks.0.attn.to_q`"),
                "the refusal names both spellings: {error}"
            );
            assert_eq!(residuals(&mut host), 0, "nothing of the file was applied");
        }
    }

    /// SW-7517: a keys-only third-party LoKr (no `networkType`) takes the third-party applier,
    /// which honours each module's own `.alpha`. Both modules carry `kron(1₂ₓ₂, w2_a·w2_b) = 2` at
    /// rank 2: `to_q` (kohya `lora_unet_` spelling, alpha 1) folds at `1/2 → 1.0`, `to_k`
    /// (`diffusion_model.` spelling, alpha 2) at `2/2 → 2.0`. The PEFT applier would read
    /// `rank = alpha = 1` from the absent metadata and fold both at 2.0.
    #[test]
    fn a_keys_only_third_party_lokr_honours_its_per_module_alpha() {
        let dir = tempfile::tempdir().unwrap();
        let ones = || Array::ones::<f32>(&[2, 2]).unwrap();
        let spec = save_lokr(
            dir.path(),
            "thirdparty_lokr.safetensors",
            &[
                ("lora_unet_transformer_blocks_0_attn_to_q.lokr_w1", ones()),
                ("lora_unet_transformer_blocks_0_attn_to_q.lokr_w2_a", ones()),
                ("lora_unet_transformer_blocks_0_attn_to_q.lokr_w2_b", ones()),
                (
                    "lora_unet_transformer_blocks_0_attn_to_q.alpha",
                    Array::from_slice(&[1.0f32], &[1]),
                ),
                (
                    "diffusion_model.transformer_blocks.0.attn.to_k.lokr_w1",
                    ones(),
                ),
                (
                    "diffusion_model.transformer_blocks.0.attn.to_k.lokr_w2_a",
                    ones(),
                ),
                (
                    "diffusion_model.transformer_blocks.0.attn.to_k.lokr_w2_b",
                    ones(),
                ),
                (
                    "diffusion_model.transformer_blocks.0.attn.to_k.alpha",
                    Array::from_slice(&[2.0f32], &[1]),
                ),
            ],
            &[],
        );
        for image in [false, true] {
            let mut host = dense_lokr_host();
            let report = if image {
                apply_minimax_h3_image_adapters(&mut host, std::slice::from_ref(&spec))
            } else {
                apply_minimax_h3_adapters(&mut host, std::slice::from_ref(&spec))
            }
            .unwrap_or_else(|e| panic!("image {image}: {e}"));
            assert_eq!(report.applied, 2, "image {image}");
            assert_eq!(installed_lokr(&mut host, "to_q"), (1.0, 1.0, 1.0));
            assert_eq!(installed_lokr(&mut host, "to_k"), (2.0, 2.0, 1.0));
            assert_eq!(residuals(&mut host), 2, "to_v is untouched");
        }
    }
}
