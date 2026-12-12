//! MiniMax-H3 LoRA consumption on the **candle/CUDA** lane (sc-18728) — the key→module map, the
//! **alpha resolution rule** the lightx2v turbo checkpoints need, and the **ComfyUI key-space
//! conversion** (sc-19443).
//!
//! The twin of `mlx_gen_minimax_h3::adapters` (not linkable — the MLX crate is not a dependency
//! of this one). Every rule below is the same rule the MLX lane
//! enforces, because a LoRA that folded at a different strength per backend would make the quant
//! tier — a creative choice in this product — decide the picture.
//!
//! **Strategy: forward-time residual** over [`crate::dit::layers::LinearNoBias`], never a merged
//! weight, so `base(x) + Σ adapter.residual(x)` holds unchanged whatever the base is.
//!
//! sc-18728's text asked for a *tier-selected* install — fold on a dense tier, residual on a packed
//! one, after `candle-gen-wan`. That was written before sc-18724 landed, and the MLX lane it names
//! as the parity target chose **residual unconditionally** instead. This lane follows the parity
//! target rather than the story text, for two reasons that are checkable rather than stylistic:
//!
//! * A fold mutates the base weight, so it cannot run on a packed base without dequantizing it —
//!   which is precisely the tier the story says "is the one that matters". Residual-always is the
//!   superset: it is the only form that works on a packed tier, and it is exact on a dense one.
//! * When this was written the crate had **no tier loader at all**, so a tier-selected branch would
//!   have had a dense arm that runs and a packed arm nothing could reach — an unreachable branch is
//!   not a capability, it is an untested claim.
//!
//!   **That premise is now gone** (sc-20267): [`crate::model::descriptor`] advertises
//!   `supported_quants: [Q4, Q8]` and `crate::tier` + `crate::quant` really do load a packed tier, so
//!   the packed arm *is* reachable today. The conclusion is unchanged and the first reason is why:
//!   residual-always is the superset, and it is the only form that works on a packed base at all. The
//!   install is deliberately tier-**blind** — `crate::quant::lin` hands
//!   [`crate::dit::layers::LinearNoBias`] a `candle_gen::quant::AdaptLinear` whose base may be packed
//!   or dense, and the residual composes over either without asking which. So a tier-selected branch
//!   would now be reachable *and* still pointless.
//!
//! # Key spaces: Diffusers/PEFT, ComfyUI, and the exact MiniMax-H3 trainer namespace
//!
//! `lightx2v/Minimax-h3-Turbo` publishes each adapter twice. The **diffusers** export is the native
//! key space:
//!
//! ```text
//! transformer_blocks.{0..49}.attn.{to_q,to_k,to_v,to_out.0}.lora_{A,B}.default.weight
//! transformer_blocks.{0..49}.ff.{net.0.proj,net.2}.lora_{A,B}.default.weight
//! token_refiner.refiner_blocks.{0,1}.…  (the same six leaves)
//! ```
//!
//! 624 tensors → **312 modules**, keyed exactly as [`crate::dit`] names its own weights, so the map
//! is a suffix strip and nothing else. Two properties of it are load-bearing:
//!
//! * **The `.default` infix is mandatory.** These are PEFT-with-adapter-name exports (upstream's own
//!   constants); `candle-gen-anima/src/adapters.rs` is the in-tree precedent for declaring it. The
//!   bare forms are accepted too, so a re-export that drops the adapter name still loads.
//! * **The token refiner cannot be stubbed.** 24 of the 624 tensors target
//!   `token_refiner.refiner_blocks.{0,1}`; a stub puts them in
//!   [`MiniMaxH3LoraReport::unmatched_paths`] and fails the strict install.
//!
//! The `_comfyui_` twin of each file is a **different module shape**, not a different spelling. It
//! is detected on the keys by [`is_comfyui_key_space`] and **converted** by
//! [`convert_comfyui_key_space`] rather than folded as-is: folding it un-converted is shape-valid
//! and computes the wrong thing, which is the sc-18740 defect class a fully green parity suite did
//! not see. See [`convert_comfyui_key_space`] for the three transforms and what each one is worth.
//!
//! # Generic kohya and unknown layouts (SW-7096)
//!
//! A `lora_unet_` file **without** the trainer's `networks.lora_minimax_h3` stamp is generic
//! kohya. Every key is rewritten to its dotted module path by the shared `gen_core` mapping
//! ([`convert_kohya_key_space`]) — the same one the MLX install and the adapter-memory pricing
//! read — on either module spelling; a native-named result then takes the ComfyUI conversion. A key
//! that names no module refuses the whole file, listing every such key, and so does a dotted file
//! carrying anything but LoRA factors and alphas ([`unknown_lora_keys`]). The image generator
//! installs through this same seam onto its `transformer_diffusers/` DiT.
//!
//! # The alpha trap — why neither shared path can load these files
//!
//! The effective fold is `scale · alpha / rank`, and lightx2v's diffusers exports carry the alpha as
//! a **bare top-level `__metadata__` string** (`{"alpha": "8"}`) with **no `rank` key**, no
//! per-target `.alpha` tensor and no `lora_adapter_metadata` blob. A loader that falls back to
//! `alpha = rank` folds the 8-step file **16× too strong**; one that defaults a missing rank to 1.0
//! folds it **128×**. Neither errors.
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
//! is read from the file every time — measured by sc-18724 across the published video set:
//!
//! | file | `__metadata__` | rank (from shapes) | effective scale at strength 1.0 |
//! | --- | --- | --- | --- |
//! | `…_4step_v1.0_768p_bf16` | `alpha: "128"` | 128 | **1.0** |
//! | `…_8step_v1.0_bf16` | `alpha: "8"` | 128 | **0.0625** |
//! | `…_ref2v_…_4step_v0.1_bf16` | `alpha: "8"` | 128 | **0.0625** |
//! | `…_4step_v0.1` | *(none)* | 128 | **0.0625** (the default alpha) |
//!
//! Rank comes from the **factor shapes** (`lora_A` is `[r, in]`), never from a metadata string. Both
//! declared spellings are cross-checks only: a `__metadata__["rank"]` that disagrees with the shapes
//! — or a PEFT `lora_adapter_metadata` `r` / `rank_pattern` that does — is a hard error, not a
//! silent pick.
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

use std::collections::{BTreeMap, BTreeSet, HashMap};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::weightsmeta::{
    classify_minimax_h3_lora_key_space, parse_minimax_h3_trainer_key,
    rewrite_minimax_h3_kohya_keys, validate_minimax_h3_trainer_layout, MiniMaxH3LoraKeySpace,
    MiniMaxH3TrainerLayout, MiniMaxH3TrainerRole, MINIMAX_H3_TOKEN_REFINER_METADATA_KEY,
};
use candle_gen::gen_core::{AdapterKind, AdapterSpec};
use candle_gen::quant::LokrFactors;
use candle_gen::train::lora::{parse_lokr_metadata, LoraAdapterMeta};
use candle_gen::train::merge::{read_adapter, read_scalar};
use candle_gen::{CandleError, Result};

use crate::dit::config::MiniMaxH3DitConfig;
use crate::dit::model::MiniMaxH3Dit;

/// The alpha upstream's `inference_minimax_h3.py` assumes when a LoRA declares none —
/// `DEFAULT_LORA_ALPHA = 8`.
///
/// **This is the H3 VIDEO fallback ([`AbsentLoraAlpha::H3_VIDEO`]), and it is deliberately not the
/// rank.** Falling back to the rank makes `alpha/rank == 1.0`, which is the correct answer for
/// exactly one of the published turbo files and 16× too strong for the rest. H3-Image does not use
/// it: see [`AbsentLoraAlpha::H3_IMAGE`].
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
/// these; the list exists so a re-export that adds the usual diffusers namespace still resolves.
/// `diffusion_model.` is the ComfyUI namespace.
pub const PREFIXES: [&str; 4] = [
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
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

/// The AdaLN modulation topology of the checkpoint an adapter install lands on — the candle twin
/// of `mlx_gen_minimax_h3::adapters::AdaLnSurface` (sc-26688).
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
/// the strict install's refusal contract (sc-26688), the candle twin of
/// `mlx_gen_minimax_h3::adapters::UnmatchedTargetClass`. `unmatched_targets_error` renders
/// these classes; tests assert the classification directly instead of pinning message wording.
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
fn unmatched_targets_error(paths: &[String], surface: AdaLnSurface) -> CandleError {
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
        UnmatchedTargetClass::PrunedCurveTopologyMismatch => CandleError::Msg(format!(
            "minimax_h3 adapters: {} adapter target(s) address the full timestep-MLP AdaLN surface, \
             which this pruned coordinate-table checkpoint does not carry in adapter-addressable \
             form: the reduced projections are owned by the curve runtime and bound into its \
             pruning identity, and no validated full→pruned transformation exists for an adapter \
             delta. Refusing rather than dropping the targets, folding them onto the table, or \
             rederiving a basis. All unmatched targets: {:?}",
            paths.len(),
            paths
        )),
        UnmatchedTargetClass::DeliberatelyExcluded => CandleError::Msg(format!(
            "minimax_h3 adapters: {} adapter target(s) name real modules that no MiniMax-H3 adapter \
             can attach to — the adapter surface is exactly the attention/FFN leaves \
             (`attn.to_q/to_k/to_v/to_out.0`, `ff.net.0.proj/2`) of every transformer and \
             token-refiner block. Refusing rather than dropping. All unmatched targets: {:?}",
            paths.len(),
            paths
        )),
        UnmatchedTargetClass::NoSuchModule => CandleError::Msg(format!(
            "minimax_h3 adapters: {} adapter target(s) matched no module (surfaced, not silently \
             dropped): {:?}",
            paths.len(),
            paths
        )),
    }
}

/// Which half of a LoRA a key names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// `lora_A` / `lora_down` — the `[rank, in]` down factor.
    Down,
    /// `lora_B` / `lora_up` — the `[out, rank]` up factor.
    Up,
    /// A per-target `.alpha` scalar (kohya / ComfyUI convention).
    Alpha,
}

/// Factor suffix → role, exact-matched, longest-first within each family. The **`.default`
/// adapter-name infix** is what the published turbo files use and what the shared PEFT loaders do
/// not strip; the bare forms are accepted too.
pub const SUFFIXES: [(&str, Role); 9] = [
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

/// LoKr factor suffixes, longest-first. Both LyCORIS' bare spelling and PEFT-style `.weight`
/// exports are accepted; the stem before the suffix remains the MiniMax-H3 module path.
const LOKR_SUFFIXES: [(&str, &str); 12] = [
    (".lokr_w1_a.weight", "lokr_w1_a"),
    (".lokr_w1_b.weight", "lokr_w1_b"),
    (".lokr_w2_a.weight", "lokr_w2_a"),
    (".lokr_w2_b.weight", "lokr_w2_b"),
    (".lokr_w1.weight", "lokr_w1"),
    (".lokr_w2.weight", "lokr_w2"),
    (".lokr_w1_a", "lokr_w1_a"),
    (".lokr_w1_b", "lokr_w1_b"),
    (".lokr_w2_a", "lokr_w2_a"),
    (".lokr_w2_b", "lokr_w2_b"),
    (".lokr_w1", "lokr_w1"),
    (".lokr_w2", "lokr_w2"),
];

/// Outcome of applying the MiniMax-H3 adapter specs.
#[derive(Debug, Default, PartialEq)]
pub struct MiniMaxH3LoraReport {
    /// Target modules that received a residual.
    pub applied: usize,
    /// Adapter module paths that resolved to no module — surfaced, never silently dropped.
    /// [`apply_minimax_h3_adapters`] refuses to return with this non-empty.
    pub unmatched_paths: Vec<String>,
    /// How many of the applied specs arrived in the ComfyUI key space and were converted
    /// (sc-19443). Zero for every published diffusers file.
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
}

/// Every module path a MiniMax-H3 adapter can address, at `cfg`'s geometry: `num_layers`
/// transformer blocks and `num_refiner_layers` refiner blocks × the six [`BLOCK_TARGETS`]. 312 at
/// the shipped geometry (50·6 + 2·6), which is exactly the module count of each published turbo
/// file.
///
/// Derived from the config rather than hardcoded, and asserted to resolve through
/// [`MiniMaxH3Dit::adaptable_mut`], so this list and the model tree cannot drift apart.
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

/// Every module path an adapter can address on the **image** DiT (SW-7096): the body surface of
/// [`adapter_target_paths`] plus each block's `adaln_proj.linear`, `proj_in`, `context_embedder`,
/// `time_embedder.linear_{1,2}`, `norm_out.linear` and every `pdd_proj_out.{i}` head.
pub fn image_adapter_target_paths(cfg: &MiniMaxH3DitConfig) -> Vec<String> {
    let mut v = adapter_target_paths(cfg);
    v.extend((0..cfg.num_layers).map(|i| format!("transformer_blocks.{i}.adaln_proj.linear")));
    v.extend(
        [
            "proj_in",
            "context_embedder",
            "time_embedder.linear_1",
            "time_embedder.linear_2",
            "norm_out.linear",
        ]
        .map(String::from),
    );
    v.extend((0..cfg.num_pdd_heads().unwrap_or(0)).map(|i| format!("pdd_proj_out.{i}")));
    v
}

/// Whether the image DiT's AdaLN precompute reads the projection at this canonical `path`: the
/// timestep MLP, `norm_out` and every block's `adaln_proj`. A residual there is baked into the
/// modulation tables, so it cannot be exchanged on a prepared DiT
/// ([`crate::dit::PreparedImageDit::replace_adapters`]).
pub(crate) fn is_modulation_path(path: &str) -> bool {
    path.split('.')
        .any(|segment| matches!(segment, "time_embedder" | "norm_out" | "adaln_proj"))
}

/// Strip a known namespace prefix and apply top-level native→diffusers aliases via
/// `gen_core::adapter_routing::families::minimax_h3_alias_table` (`WGT-3`).
pub fn normalize_minimax_h3_key(key: &str) -> String {
    use candle_gen::gen_core::adapter_routing::{families, AdapterResolution};
    let stem = PREFIXES
        .iter()
        .find_map(|p| key.strip_prefix(p))
        .unwrap_or(key);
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

/// Split a key into `(module_path, role)`, or `None` when it is not a LoRA factor key at all.
pub fn classify_key(key: &str) -> Option<(String, Role)> {
    SUFFIXES.iter().find_map(|(suf, role)| {
        key.strip_suffix(suf)
            .map(|stem| (normalize_minimax_h3_key(stem), *role))
    })
}

/// `true` if `keys` are a lightx2v **`_comfyui_`** export rather than the diffusers one.
///
/// Detected on the **keys** (`attn.qkv_proj` / `attn.out_proj` / `mlp.fc{1,2}` — module names that
/// do not exist in the diffusers layout at all) rather than only on a `target_format` metadata
/// stamp, so a re-export that drops the stamp is still caught.
///
/// **Not relaxed by sc-19443.** A file that reaches the fold path in the wrong key space is a
/// silent-corruption bug; sc-19443 changed what happens *after* detection (convert instead of
/// refuse), never the detection itself.
pub fn is_comfyui_key_space<'a>(keys: impl IntoIterator<Item = &'a str>) -> bool {
    keys.into_iter().any(|k| {
        k.contains(".attn.qkv_proj.") || k.contains(".attn.out_proj.") || k.contains(".mlp.fc")
    })
}

/// The LoRA rank for one module, from the **factor shapes**: `down` is stored `[rank, in]`, so the
/// rank is its leading dim. Mirrors upstream's `_validate_lora_state_dict`.
///
/// `meta_rank` is a top-level `__metadata__["rank"]`, read only to cross-check. A value that
/// disagrees with the shapes is an error rather than a silent pick.
pub fn resolve_rank(path: &str, down: &Tensor, meta_rank: Option<&str>) -> Result<f32> {
    if down.rank() != 2 {
        return Err(CandleError::Msg(format!(
            "minimax_h3 adapter '{path}': lora_A must be 2-D [rank, in], got {:?}",
            down.dims()
        )));
    }
    let rank = down.dims()[0];
    if rank == 0 {
        return Err(CandleError::Msg(format!(
            "minimax_h3 adapter '{path}': zero rank (empty lora_A factor) — `alpha/rank` would be \
             non-finite and NaN-poison the residual"
        )));
    }
    if let Some(raw) = meta_rank {
        let declared = raw.trim().parse::<f32>().map_err(|_| {
            CandleError::Msg(format!(
                "minimax_h3 adapter '{path}': __metadata__[\"{RANK_METADATA_KEY}\"] = {raw:?} is \
                 not a number"
            ))
        })?;
        if declared != rank as f32 {
            return Err(CandleError::Msg(format!(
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
/// An `alpha` that is present but unparseable or non-finite is an **error**, not a fall-through to
/// the fallback: a typo'd stamp silently folding at the default is the same class of bug this
/// function exists to close. See [`parse_alpha_metadata`] for the accepted spelling.
pub fn resolve_alpha(meta: &HashMap<String, String>) -> Result<Option<f32>> {
    meta.get(ALPHA_METADATA_KEY)
        .map(|raw| parse_alpha_metadata(raw))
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
        CandleError::Msg(format!(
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
/// nothing but the in-band `.alpha` tensor, so a ComfyUI file whose alpha lived in `__metadata__`
/// (the **dominant** spelling for this family — every published lightx2v file stamps it there and
/// ships no `.alpha` tensor at all) emitted no per-target alpha, and the block-diagonal `÷3` that
/// holds `alpha/rank` fixed across the qkv un-fuse never ran. The file then installed `Ok`, with no
/// error, folding attention **3× too strong** against its own FFN.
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
/// `[gate | value]`. A LoRA's `lora_B` is the **output-side** factor (`[2·ffn, rank]`), so the swap
/// lands on its rows and `lora_A` is untouched — the input contraction is unchanged.
///
/// Applying the fold without this swap computes `w2(silu(value)·gate)`: shape-identical, plausible
/// output, and the sc-18740 defect that shipped green at cosine 0.73–0.78.
fn swap_row_halves(path: &str, t: &Tensor) -> Result<Tensor> {
    let rows = t.dim(0)?;
    if rows % 2 != 0 {
        return Err(CandleError::Msg(format!(
            "minimax_h3 adapter '{path}': a gated projection factor must have an even row count, \
             got {rows}"
        )));
    }
    let half = rows / 2;
    let gate = t.narrow(0, 0, half)?;
    let value = t.narrow(0, half, half)?;
    Ok(Tensor::cat(&[&value, &gate], 0)?.contiguous()?)
}

/// Whether `up` `[3·out, 3·r]` is **block-diagonal** at block `(out, r)` — i.e. every off-diagonal
/// block is exactly zero.
///
/// This is *measured on the bytes*, never assumed. It is what distinguishes the two legitimate fused
/// forms in [`convert_comfyui_key_space`], and getting it wrong in either direction changes the
/// per-projection rank and therefore the fold.
fn is_block_diagonal(up: &Tensor, out: usize, r: usize) -> Result<bool> {
    for row_block in 0..3 {
        for col_block in 0..3 {
            if row_block == col_block {
                continue;
            }
            let b = up
                .narrow(0, row_block * out, out)?
                .narrow(1, col_block * r, r)?
                .to_dtype(DType::F32)?;
            let m = b.abs()?.max_all()?.to_scalar::<f32>()?;
            if m != 0.0 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// **Convert a ComfyUI-key-space MiniMax-H3 LoRA into the diffusers key space** (sc-19443).
///
/// Returns the converted tensor map. SceneWorks accepts user-supplied LoRAs (epics 15404 / 14015)
/// and community adapters are frequently distributed in ComfyUI format only, so this is a real input
/// path rather than a hypothetical. sc-18724 shipped a hard refusal here; the refusal was *correct*
/// but left the user with no path forward, and every transform below is exactly invertible, so the
/// conversion is chosen over confirming the refusal.
///
/// Three transforms, and each is worth stating because each is separately capable of producing a
/// runnable, wrong model:
///
/// 1. **`attn.qkv_proj` → `attn.to_q` / `to_k` / `to_v`.** Two fused forms are legitimate and are
///    told apart by measuring the bytes (`is_block_diagonal`) rather than assumed:
///    * **Block-diagonal** (`A [3r, in]`, `B [3·out, 3r]`, the lightx2v twins' form): split both,
///      giving factors byte-identical to the diffusers twin's, per-projection rank `r`, and an alpha
///      divided by 3. The published `24` becomes `8`, which against rank 128 is the same `0.0625`
///      the twin folds at — `24/384 == 8/128`.
///    * **Shared-`A`** (`A [r, in]`, `B [3·out, r]`, what a LoRA trained natively on the fused
///      module looks like): split `B`'s rows only and reuse `A` for all three, rank `r`, alpha
///      unchanged. Also exact.
///
///      An `A` and `B` whose inner dims disagree, or a `[3·out, 3r]` `B` that is neither
///      block-diagonal nor shared-`A`-shaped, is an error — not a guess.
///
///      **The alpha that gets divided is the fully resolved one**, which is why `meta` is a
///      parameter rather than something the caller applies afterwards. It comes from
///      [`resolve_target_alpha`]: the in-band `.alpha` tensor, else the PEFT
///      `lora_adapter_metadata` blob, else the file's top-level `__metadata__["alpha"]`, else the
///      family's `absent` fallback at the FUSED rank (so [`AbsentLoraAlpha::Rank`] gives `3r` and
///      each split target folds `r/r = 1.0`) — and a per-target `.alpha` is emitted on **every** converted qkv
///      target, unconditionally. Resolving only the in-band spelling here (sc-19443's first cut)
///      left the other three routing around the `÷3` entirely: the file installed `Ok` and folded
///      attention 3× too strong, measured at rel-max-abs `2.007e0` against its own diffusers twin.
///      That is not an edge case for this family — **no published lightx2v file carries an in-band
///      `.alpha` at all**; every one of them stamps the alpha into `__metadata__` (see the module
///      header). The `__metadata__["rank"]` cross-check cannot catch it either, because these files
///      ship no `rank` key.
/// 2. **`mlp.fc1` → `ff.net.0.proj` with the SwiGLU halves swapped** (`swap_row_halves`): the DiT
///    emits `[value | gate]` and ComfyUI `[gate | value]`, and a LoRA's `lora_B` is the output-side
///    factor, so the swap lands on its rows and `lora_A` is untouched.
/// 3. **`attn.out_proj` → `attn.to_out.0`** and **`mlp.fc2` → `ff.net.2`** — pure renames; both
///    projections are unfused and unswapped on both sides.
///
/// The container prefix is normalized too (`blocks.{i}` → `transformer_blocks.{i}`), leaving an
/// export that already spells the trunk or the refiner the diffusers way alone.
///
/// **What this does not do.** It does not claim any *other* key space. The exact
/// `networks.lora_minimax_h3` / `lora_unet_blocks_*` trainer namespace is converted by
/// [`convert_minimax_h3_trainer_key_space`]; a generic kohya (`lora_unet_`) file is first rewritten
/// to dotted keys by [`convert_kohya_key_space`] (SW-7096) and reaches this only when it uses the
/// native module names.
pub fn convert_comfyui_key_space(
    tensors: &HashMap<String, Tensor>,
    meta: &HashMap<String, String>,
    absent: AbsentLoraAlpha,
) -> Result<HashMap<String, Tensor>> {
    // The file-level alpha sources, resolved ONCE. `resolve_alpha` still errors on a malformed
    // stamp, so a typo'd `__metadata__["alpha"]` fails here rather than folding at the default.
    let file_alpha = resolve_alpha(meta)?;
    let blob = LoraAdapterMeta::from_file_metadata(meta);
    let mut converted: HashMap<String, Tensor> = HashMap::new();
    // Spell a converted key back in the bare PEFT family, whatever family it arrived in.
    let suffix = |role: Role| match role {
        Role::Down => ".lora_A.weight",
        Role::Up => ".lora_B.weight",
        Role::Alpha => ".alpha",
    };

    // The fused `qkv_proj` needs all of its parts together, so collect first and emit after.
    let mut fused: BTreeMap<String, FusedQkv> = BTreeMap::new();

    for (key, t) in tensors {
        let Some((path, role)) = classify_key(key) else {
            // Not a LoRA factor key. The published ComfyUI twins carry nothing else; anything that
            // does is dropped here exactly as it would have been ignored downstream.
            continue;
        };
        let path = normalize_comfy_container(&path);
        let Some((container, leaf)) = split_comfy_leaf(&path) else {
            // Already a diffusers module path inside a ComfyUI-detected file — carry it through.
            converted.insert(format!("{path}{}", suffix(role)), t.clone());
            continue;
        };
        match leaf {
            ComfyLeaf::Qkv => {
                let slot = fused.entry(container.to_string()).or_default();
                match role {
                    Role::Down => slot.down = Some(t.clone()),
                    Role::Up => slot.up = Some(t.clone()),
                    Role::Alpha => slot.alpha = Some(read_scalar(key, "alpha", t)?),
                }
            }
            ComfyLeaf::OutProj => {
                converted.insert(
                    format!("{container}.attn.to_out.0{}", suffix(role)),
                    t.clone(),
                );
            }
            ComfyLeaf::Fc1 => {
                let target = format!("{container}.ff.net.0.proj{}", suffix(role));
                let v = match role {
                    // The output-side factor is the one the SwiGLU swap lands on.
                    Role::Up => swap_row_halves(&target, t)?,
                    Role::Down | Role::Alpha => t.clone(),
                };
                converted.insert(target, v);
            }
            ComfyLeaf::Fc2 => {
                converted.insert(format!("{container}.ff.net.2{}", suffix(role)), t.clone());
            }
        }
    }

    for (container, parts) in fused {
        let (Some(down), Some(up)) = (parts.down, parts.up) else {
            return Err(CandleError::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': a fused qkv LoRA needs both \
                 lora_A and lora_B; one is missing"
            )));
        };
        if down.rank() != 2 || up.rank() != 2 {
            return Err(CandleError::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': factors must be 2-D, got \
                 a={:?} b={:?}",
                down.dims(),
                up.dims()
            )));
        }
        let r_fused = down.dims()[0];
        let (rows, r_up) = (up.dims()[0], up.dims()[1]);
        if r_fused != r_up {
            return Err(CandleError::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': lora_A is rank {r_fused} but \
                 lora_B is rank {r_up}; the two factors do not compose"
            )));
        }
        if rows == 0 || rows % 3 != 0 {
            return Err(CandleError::Msg(format!(
                "minimax_h3 adapter '{container}.attn.qkv_proj': lora_B has {rows} rows, which is \
                 not three equal q/k/v projections"
            )));
        }
        let out_dim = rows / 3;
        // Block-diagonal is only *possible* when the fused rank divides by three; when it does, the
        // bytes decide. Shared-`A` is the fallback and is exact for any fused rank.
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
            let stem = format!("{container}.attn.{name}");
            let (a, b) = if block_diagonal {
                let r = r_fused / 3;
                (
                    down.narrow(0, i * r, r)?.contiguous()?,
                    up.narrow(0, i * out_dim, out_dim)?
                        .narrow(1, i * r, r)?
                        .contiguous()?,
                )
            } else {
                (
                    down.clone(),
                    up.narrow(0, i * out_dim, out_dim)?.contiguous()?,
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
            // the install downstream re-applied the *undivided* file-level alpha at the *already
            // split* rank — 3× too strong, `Ok`, no error. An explicit per-target alpha on every
            // converted qkv target is what makes the conversion closed: the install's own
            // precedence chain then reads this value first and cannot reach a stale file-level one.
            let scaled = if block_diagonal {
                fused_alpha / 3.0
            } else {
                fused_alpha
            };
            converted.insert(
                format!("{stem}.alpha"),
                Tensor::new(&[scaled], &Device::Cpu)?,
            );
        }
    }
    Ok(converted)
}

/// Convert the exact `networks.lora_minimax_h3` / `lora_unet_blocks_*` trainer namespace through
/// the same raw-module conversion used by ComfyUI. The shared contract validates the complete
/// 50×4 census and geometry first; this backend only materializes the key rewrite and tensors.
pub fn convert_minimax_h3_trainer_key_space(
    tensors: &HashMap<String, Tensor>,
    meta: &HashMap<String, String>,
    absent: AbsentLoraAlpha,
) -> Result<(HashMap<String, Tensor>, MiniMaxH3TrainerLayout, Vec<f32>)> {
    let entries = tensors
        .iter()
        .map(|(key, tensor)| (key.clone(), tensor.dims().to_vec()))
        .collect::<Vec<_>>();
    let layout = validate_minimax_h3_trainer_layout(
        entries,
        meta.get("ss_network_module").map(String::as_str),
        meta.get(MINIMAX_H3_TOKEN_REFINER_METADATA_KEY)
            .map(String::as_str),
    )
    .map_err(|error| CandleError::Msg(format!("minimax_h3 trainer adapter: {error}")))?;

    let (raw, alphas) = unflatten_minimax_h3_trainer_tensors(tensors)?;
    Ok((
        convert_comfyui_key_space(&raw, meta, absent)?,
        layout,
        alphas,
    ))
}

/// Rewrite already-validated trainer tensor names into the dotted raw-module intermediate. Kept
/// public for weights-light numerical fixtures; production always calls it through
/// [`convert_minimax_h3_trainer_key_space`], after the complete layout validator.
#[doc(hidden)]
pub fn unflatten_minimax_h3_trainer_tensors(
    tensors: &HashMap<String, Tensor>,
) -> Result<(HashMap<String, Tensor>, Vec<f32>)> {
    let mut raw = HashMap::with_capacity(tensors.len());
    let mut alphas = Vec::new();
    for (key, tensor) in tensors {
        let parsed = parse_minimax_h3_trainer_key(key).ok_or_else(|| {
            CandleError::Msg(format!(
                "minimax_h3 trainer adapter: unsupported or malformed tensor {key:?}"
            ))
        })?;
        if parsed.role == MiniMaxH3TrainerRole::Alpha {
            let alpha = read_scalar(key, "alpha", tensor)?;
            if !alpha.is_finite() {
                return Err(CandleError::Msg(format!(
                    "minimax_h3 adapter '{key}': .alpha {alpha} is not finite"
                )));
            }
            alphas.push(alpha);
        }
        raw.insert(
            format!(
                "blocks.{}.{}{}",
                parsed.block,
                parsed.leaf.dotted(),
                parsed.role.dotted_suffix()
            ),
            tensor.clone(),
        );
    }
    alphas.sort_by(f32::total_cmp);
    alphas.dedup_by(|left, right| *left == *right);
    Ok((raw, alphas))
}

/// The three parts of one fused `attn.qkv_proj` module, collected before the split.
#[derive(Default)]
struct FusedQkv {
    down: Option<Tensor>,
    up: Option<Tensor>,
    alpha: Option<f32>,
}

// ─── the install ───────────────────────────────────────────────────────────────────────────────

/// The factors and optional per-target alpha grouped for one module path.
#[derive(Default)]
struct LoraParts {
    down: Option<Tensor>,
    up: Option<Tensor>,
    alpha: Option<f32>,
}

/// The six tensors that can describe one 2-D LoKr module. Each Kronecker leg is either a complete
/// factor or the product of its `_a`/`_b` pair; ambiguous and half-present legs are rejected.
#[derive(Default)]
struct LokrParts {
    w1: Option<Tensor>,
    w1_a: Option<Tensor>,
    w1_b: Option<Tensor>,
    w2: Option<Tensor>,
    w2_a: Option<Tensor>,
    w2_b: Option<Tensor>,
}

#[derive(Clone, Copy)]
enum LokrRoute {
    Direct,
    OutputSlice { start: usize, len: usize },
    SwapOutputHalves,
}

struct LokrCandidate {
    key: String,
    route: LokrRoute,
}

fn classify_lokr_key(key: &str) -> Option<(String, &'static str)> {
    LOKR_SUFFIXES.iter().find_map(|(suffix, factor)| {
        key.strip_suffix(suffix)
            .map(|stem| (normalize_minimax_h3_key(stem), *factor))
    })
}

fn block_parts<'a>(path: &'a str, root: &str) -> Option<(usize, &'a str)> {
    let rest = path.strip_prefix(root)?.strip_prefix('.')?;
    let (index, suffix) = rest.split_once('.')?;
    Some((index.parse().ok()?, suffix))
}

/// Candidate source modules for one runtime projection. The direct diffusers path is always first.
/// The raw MiniMax-H3 spelling then maps fused QKV to three output slices and maps MLP FC1 through
/// its required gate/value half swap. All routes retain structured factors; none forms `[out, in]`.
fn lokr_candidates(path: &str, out_features: usize) -> Vec<LokrCandidate> {
    let mut candidates = vec![
        LokrCandidate {
            key: path.to_string(),
            route: LokrRoute::Direct,
        },
        LokrCandidate {
            key: format!("lora_unet_{}", path.replace('.', "_")),
            route: LokrRoute::Direct,
        },
    ];

    let block = block_parts(path, "transformer_blocks")
        .map(|(index, suffix)| (format!("blocks.{index}"), suffix))
        .or_else(|| {
            block_parts(path, "token_refiner.refiner_blocks")
                .map(|(index, suffix)| (format!("token_refiner.refiner_blocks.{index}"), suffix))
        });
    let Some((container, suffix)) = block else {
        return candidates;
    };

    let mut add = |key: String, route| candidates.push(LokrCandidate { key, route });
    match suffix {
        "attn.to_q" | "attn.to_k" | "attn.to_v" => {
            let index = match suffix {
                "attn.to_q" => 0,
                "attn.to_k" => 1,
                _ => 2,
            };
            let route = LokrRoute::OutputSlice {
                start: index * out_features,
                len: out_features,
            };
            add(format!("{container}.attn.qkv_proj"), route);
        }
        "attn.to_out.0" => {
            add(format!("{container}.attn.out_proj"), LokrRoute::Direct);
        }
        "ff.net.0.proj" => {
            add(format!("{container}.mlp.fc1"), LokrRoute::SwapOutputHalves);
        }
        "ff.net.2" => {
            add(format!("{container}.mlp.fc2"), LokrRoute::Direct);
        }
        _ => {}
    }
    candidates
}

fn validate_lokr_leg(
    path: &str,
    leg: &str,
    full: &Option<Tensor>,
    a: &Option<Tensor>,
    b: &Option<Tensor>,
) -> Result<()> {
    match (full.is_some(), a.is_some(), b.is_some()) {
        (true, false, false) | (false, true, true) => Ok(()),
        (false, false, false) => Err(CandleError::Msg(format!(
            "minimax_h3 LoKr '{path}': {leg} is missing (need full {leg} or {leg}_a·{leg}_b)"
        ))),
        _ => Err(CandleError::Msg(format!(
            "minimax_h3 LoKr '{path}': {leg} is ambiguous or partial; provide exactly the full factor or both {leg}_a/{leg}_b"
        ))),
    }
}

/// Install one LoKr file over the complete MiniMax-H3 adaptable surface. Direct diffusers targets,
/// raw fused QKV/out/MLP targets, and the token-refiner counterparts all resolve through the same
/// bounded Kronecker vec-trick.
fn apply_one_lokr(
    host: &mut MiniMaxH3Dit,
    tensors: &HashMap<String, Tensor>,
    meta: &HashMap<String, String>,
    scale: f32,
    report: &mut MiniMaxH3LoraReport,
) -> Result<()> {
    if !scale.is_finite() {
        return Err(CandleError::Msg(format!(
            "minimax_h3 LoKr adapter scale must be finite, got {scale}"
        )));
    }
    let (rank, alpha) = parse_lokr_metadata(
        meta.get(RANK_METADATA_KEY).map(String::as_str),
        meta.get(ALPHA_METADATA_KEY).map(String::as_str),
    )?;
    let full_scale = (alpha as f64 / rank as f64) * scale as f64;
    let mut groups: BTreeMap<String, LokrParts> = BTreeMap::new();
    let mut unknown = Vec::new();
    for (key, tensor) in tensors {
        let Some((path, factor)) = classify_lokr_key(key) else {
            unknown.push(key.clone());
            continue;
        };
        let parts = groups.entry(path).or_default();
        let slot = match factor {
            "lokr_w1" => &mut parts.w1,
            "lokr_w1_a" => &mut parts.w1_a,
            "lokr_w1_b" => &mut parts.w1_b,
            "lokr_w2" => &mut parts.w2,
            "lokr_w2_a" => &mut parts.w2_a,
            "lokr_w2_b" => &mut parts.w2_b,
            _ => unreachable!("LOKR_SUFFIXES has a closed factor set"),
        };
        if slot.replace(tensor.clone()).is_some() {
            return Err(CandleError::Msg(format!(
                "minimax_h3 LoKr file supplies duplicate spellings for factor {factor:?}"
            )));
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(CandleError::Msg(format!(
            "minimax_h3 LoKr file contains {} unknown tensor key(s); refusing a partial install: {:?}",
            unknown.len(),
            unknown
        )));
    }
    if groups.is_empty() {
        return Err(CandleError::Msg(
            "minimax_h3 LoKr file declares no lokr_w1/w2 factor groups".into(),
        ));
    }
    for (path, parts) in &groups {
        validate_lokr_leg(path, "lokr_w1", &parts.w1, &parts.w1_a, &parts.w1_b)?;
        validate_lokr_leg(path, "lokr_w2", &parts.w2, &parts.w2_a, &parts.w2_b)?;
    }

    let device = host.device().clone();
    let paths = if host.adapter_surface() == AdaLnSurface::ImageAllLinears {
        image_adapter_target_paths(&host.config().clone())
    } else {
        adapter_target_paths(&host.config().clone())
    };
    let mut matched = BTreeSet::new();
    for path in paths {
        let segments = path.split('.').collect::<Vec<_>>();
        let Some(linear) = host.adaptable_mut(&segments) else {
            return Err(CandleError::Msg(format!(
                "minimax_h3 internal adapter target {path:?} no longer resolves through the model tree"
            )));
        };
        let (out_features, in_features) = linear.base_shape()?;
        for candidate in lokr_candidates(&path, out_features) {
            let Some(parts) = groups.get(&candidate.key) else {
                continue;
            };
            let built = match candidate.route {
                LokrRoute::Direct | LokrRoute::SwapOutputHalves => LokrFactors::build(
                    full_scale,
                    (out_features, in_features),
                    parts.w1.as_ref(),
                    parts.w1_a.as_ref(),
                    parts.w1_b.as_ref(),
                    parts.w2.as_ref(),
                    None,
                    parts.w2_a.as_ref(),
                    parts.w2_b.as_ref(),
                ),
                LokrRoute::OutputSlice { start, len } => LokrFactors::build_sliced(
                    full_scale,
                    in_features,
                    (start, len),
                    parts.w1.as_ref(),
                    parts.w1_a.as_ref(),
                    parts.w1_b.as_ref(),
                    parts.w2.as_ref(),
                    None,
                    parts.w2_a.as_ref(),
                    parts.w2_b.as_ref(),
                ),
            }?;
            let Some(factors) = built else {
                return Err(CandleError::Msg(format!(
                    "minimax_h3 LoKr target {:?} cannot compose onto runtime projection {path:?} with shape [{out_features}, {in_features}] without materializing a dense delta",
                    candidate.key
                )));
            };
            linear.push_lokr(
                factors.to_device(&device)?,
                matches!(candidate.route, LokrRoute::SwapOutputHalves),
                scale as f64,
            );
            matched.insert(candidate.key);
            report.applied += 1;
        }
    }
    for path in groups.keys() {
        if !matched.contains(path) {
            report.unmatched_paths.push(path.clone());
        }
    }
    Ok(())
}

/// Rewrite a generic kohya `lora_unet_` file to the dotted key space (SW-7096) — the Candle twin
/// of `mlx_gen_minimax_h3::adapters::convert_kohya_key_space`, over the same shared
/// [`rewrite_minimax_h3_kohya_keys`] mapping.
///
/// A key that names no MiniMax-H3 module refuses the **whole** file, listing every such key. The
/// result always uses the diffusers containers (`transformer_blocks.{i}`,
/// `token_refiner.refiner_blocks.{i}`) but keeps the file's own leaf spelling (diffusers or
/// native), so a native-named file still goes through [`convert_comfyui_key_space`]'s qkv split
/// and SwiGLU half swap, and every other target already names the module it installs on. Every
/// target gets an
/// explicit `.alpha` — its own in-band one, else the one [`resolve_target_alpha`] resolves from
/// `meta`, else the family's `absent` fallback at that stem's `lora_down` rank (its leading dim) —
/// so no later stage depends on reading the original header. A stem with no `lora_down` gets no
/// alpha: it is an orphan the install refuses as unmatched.
pub fn convert_kohya_key_space(
    tensors: &HashMap<String, Tensor>,
    meta: &HashMap<String, String>,
    absent: AbsentLoraAlpha,
) -> Result<HashMap<String, Tensor>> {
    let pairs =
        rewrite_minimax_h3_kohya_keys(tensors.keys().map(String::as_str)).map_err(|unmatched| {
            CandleError::Msg(format!(
                "minimax_h3 adapter: {} kohya key(s) name no MiniMax-H3 / MiniMax-H3-Image module, \
                 so the layout is unknown; refusing the whole file rather than applying part of \
                 it: {unmatched:?}",
                unmatched.len()
            ))
        })?;
    let file_alpha = resolve_alpha(meta)?;
    let blob = LoraAdapterMeta::from_file_metadata(meta);
    let mut out = HashMap::with_capacity(pairs.len());
    let mut stems: BTreeMap<String, bool> = BTreeMap::new();
    let mut device = Device::Cpu;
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
        let tensor = tensors[&source].clone();
        device = tensor.device().clone();
        out.insert(dotted, tensor);
    }
    for (stem, has_alpha) in stems {
        if has_alpha {
            continue;
        }
        let Some(rank) = out
            .get(&format!("{stem}.lora_down.weight"))
            .and_then(|down| down.dims().first().copied())
        else {
            continue;
        };
        let path = normalize_minimax_h3_key(&stem);
        let blob_alpha = blob.as_ref().and_then(|c| c.effective(&path).0);
        let alpha = resolve_target_alpha(None, blob_alpha, file_alpha, absent, rank as f32);
        out.insert(format!("{stem}.alpha"), Tensor::new(&[alpha], &device)?);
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
        .filter(|key| classify_key(key).is_none())
        .map(str::to_owned)
        .collect();
    unknown.sort();
    unknown
}

/// Install one diffusers-key-space LoRA file's residuals onto `host` at `scale`.
fn apply_one_lora(
    host: &mut MiniMaxH3Dit,
    tensors: &HashMap<String, Tensor>,
    meta: &HashMap<String, String>,
    scale: f32,
    absent: AbsentLoraAlpha,
    report: &mut MiniMaxH3LoraReport,
) -> Result<()> {
    let device = host.device().clone();
    let mut groups: BTreeMap<String, LoraParts> = BTreeMap::new();
    for (key, t) in tensors {
        let Some((path, role)) = classify_key(key) else {
            continue; // not a LoRA factor key — ignore.
        };
        let parts = groups.entry(path).or_default();
        match role {
            Role::Down => parts.down = Some(t.clone()),
            Role::Up => parts.up = Some(t.clone()),
            Role::Alpha => parts.alpha = Some(read_scalar(key, "alpha", t)?),
        }
    }

    // The file-level alpha sources, read ONCE per file — the whole point of this module. The PEFT
    // `lora_adapter_metadata` blob (sc-5374) is honored when present because a peft-saved file is a
    // legitimate input and the MLX twin honors it; the published turbo files carry none, so they
    // land on the `__metadata__["alpha"]` read and, when that is absent too, the family's `absent`
    // fallback at the target's rank.
    let file_alpha = resolve_alpha(meta)?;
    let blob = LoraAdapterMeta::from_file_metadata(meta);
    let meta_rank = meta.get(RANK_METADATA_KEY).map(String::as_str);

    for (path, parts) in groups {
        let (Some(down), Some(up)) = (parts.down, parts.up) else {
            // An orphan factor (or a bare `.alpha` whose partners targeted nothing) — surfaced, so
            // a malformed file fails loudly instead of half-applying.
            report.unmatched_paths.push(path);
            continue;
        };
        let (blob_alpha, blob_rank) = blob.as_ref().map_or((None, None), |c| c.effective(&path));
        let rank = resolve_rank(&path, &down, meta_rank)?;
        // A PEFT blob's `r`/`rank_pattern` goes through the SAME disagreement check as
        // `__metadata__["rank"]`, and for the same reason: the shapes are authoritative. PEFT writes
        // `r` equal to the factor rank, so a consistent blob is accepted and an inconsistent one is
        // a malformed file — never a silent override. The shared loaders' `cfg_rank
        // .unwrap_or(factor_rank)` would let `{"r": 8}` over rank-128 factors fold at `8/8 = 1.0`
        // instead of `8/128 = 0.0625`: the same 16× class this module exists to close, silently.
        if let Some(declared) = blob_rank {
            if declared != rank {
                return Err(CandleError::Msg(format!(
                    "minimax_h3 adapter '{path}': lora_adapter_metadata declares rank {declared} \
                     but the lora_A factor is rank {rank}; the shapes are authoritative, so this \
                     file is inconsistent rather than merely under-specified"
                )));
            }
        }
        // Precedence: per-target `.alpha` tensor → the PEFT blob → the file's top-level
        // `__metadata__["alpha"]` → the family's `absent` fallback: H3 video falls back to
        // `DEFAULT_LORA_ALPHA`, never to `rank`; H3-Image falls back to this target's factor rank
        // (fold 1.0). A converted ComfyUI file always carries a per-target `.alpha` on its
        // qkv targets, so the split-adjusted value wins here and the undivided file-level one is
        // unreachable — see [`convert_comfyui_key_space`].
        let alpha = resolve_target_alpha(parts.alpha, blob_alpha, file_alpha, absent, rank);
        let segs: Vec<&str> = path.split('.').collect();
        if path == NATIVE_OUTPUT_HEAD {
            let fold = alpha_rank_fold(alpha, rank);
            let a = down.t()?.contiguous()?.to_device(&device)?;
            let b = up
                .t()?
                .contiguous()?
                .affine(fold as f64, 0.0)?
                .to_device(&device)?;
            let mut heads = 0usize;
            while let Some(lin) = host.adaptable_mut(&["pdd_proj_out", &heads.to_string()]) {
                lin.push_lora(a.clone(), b.clone(), scale as f64)?;
                heads += 1;
            }
            if heads == 0 {
                report.unmatched_paths.push(path);
            } else {
                report.applied += heads;
            }
            continue;
        }
        let Some(lin) = host.adaptable_mut(&segs) else {
            report.unmatched_paths.push(path);
            continue;
        };
        // Residual form: a = downᵀ [in, rank], b = upᵀ [rank, out], with `alpha/rank` folded into
        // `b`. `affine` multiplies **at the tensor's own dtype**, so a bf16 factor stays bf16 and
        // the low-rank `(x·A)·B` runs at the precision the reference runs it at. Widening `b` to f32
        // here would be invisible to every numeric assertion in the suite — every published fold is
        // an exact power of two, so the bf16 and f32 products are bit-identical. Only
        // `the_installed_fold_keeps_the_factor_dtype` can see it.
        let fold = alpha_rank_fold(alpha, rank);
        let a = down.t()?.contiguous()?.to_device(&device)?;
        let b = up
            .t()?
            .contiguous()?
            .affine(fold as f64, 0.0)?
            .to_device(&device)?;
        lin.push_lora(a, b, scale as f64)?;
        report.applied += 1;
    }
    Ok(())
}

/// Install every adapter in `specs` onto a MiniMax-H3 DiT, stacking in order.
///
/// **Strict, like every other family's install:** an unmatched target path, or **any single file**
/// that matched nothing, is an error, never a silent partial fold. The zero-match check is
/// **per-spec** and deliberately not an aggregate over the whole list: an aggregate
/// `report.applied == 0` lets `[good.safetensors, junk.safetensors]` return `Ok`, silently ignoring
/// the junk file. Most wrong-model files are caught anyway — their `.lora_A.weight` keys resolve to
/// no module and trip the unmatched guard — but a file with **no recognized LoRA suffix at all** (a
/// merged LoRA, a base checkpoint, a textual inversion) contributes neither an `applied` nor an
/// `unmatched_path`, so only a per-spec check can see it. The MLX lane fixed exactly this in review.
///
/// A zero-match file that DID collect unmatched targets is refused with the **classified**
/// topology error (`unmatched_targets_error`) over THAT file's targets, before the generic
/// zero-match error fires: the generic error is reserved for files carrying no recognized targets
/// at all, and a full-topology AdaLN file against a pruned curve must be named as a topology
/// mismatch, not swallowed by "no target modules matched".
///
/// A `_comfyui_` export is **converted** ([`convert_comfyui_key_space`]) rather than refused
/// (sc-19443), and the conversion's own result is re-checked against [`is_comfyui_key_space`] so a
/// conversion that left a fused module behind fails here instead of reaching the fold.
///
/// A genuine LoKr file routes by its contents through the structured Kronecker seam before the LoRA
/// path. The exact H3 trainer namespace is classified first so a mixed trainer/LoKr file cannot use
/// one valid factor pair to route around the trainer's complete-layout validation.
///
/// # The absent-alpha policy
///
/// This entry is the **H3 video** install: a LoRA that declares no alpha anywhere folds at
/// [`AbsentLoraAlpha::H3_VIDEO`] (upstream's [`DEFAULT_LORA_ALPHA`]). The H3-Image generator
/// installs through [`apply_minimax_h3_image_adapters`] instead, whose fallback is the rank.
pub fn apply_minimax_h3_adapters(
    host: &mut MiniMaxH3Dit,
    specs: &[AdapterSpec],
) -> Result<MiniMaxH3LoraReport> {
    apply_minimax_h3_adapters_with(host, specs, VIDEO_ABSENT_ALPHA)
}

/// The **H3-Image** install: [`apply_minimax_h3_adapters`] with the [`AbsentLoraAlpha::H3_IMAGE`]
/// fallback, so a LoRA that declares no alpha anywhere folds at `alpha = rank` (1.0) — the
/// diffusers / PEFT / ComfyUI convention. A declared alpha is honoured exactly as on video.
pub fn apply_minimax_h3_image_adapters(
    host: &mut MiniMaxH3Dit,
    specs: &[AdapterSpec],
) -> Result<MiniMaxH3LoraReport> {
    apply_minimax_h3_adapters_with(host, specs, IMAGE_ABSENT_ALPHA)
}

/// The policy [`apply_minimax_h3_adapters`] (H3 video) passes — a test seam, since no Candle host
/// can be built without a model fixture.
pub(crate) const VIDEO_ABSENT_ALPHA: AbsentLoraAlpha = AbsentLoraAlpha::H3_VIDEO;
/// The policy [`apply_minimax_h3_image_adapters`] (H3-Image) passes.
pub(crate) const IMAGE_ABSENT_ALPHA: AbsentLoraAlpha = AbsentLoraAlpha::H3_IMAGE;

/// [`apply_minimax_h3_adapters`] with an explicit [`AbsentLoraAlpha`] policy, threaded through every
/// conversion (kohya, ComfyUI, trainer) and the install.
pub fn apply_minimax_h3_adapters_with(
    host: &mut MiniMaxH3Dit,
    specs: &[AdapterSpec],
    absent: AbsentLoraAlpha,
) -> Result<MiniMaxH3LoraReport> {
    if !specs.is_empty() {
        let (route_id, surface) = match absent {
            AbsentLoraAlpha::Fixed(_) => {
                ("minimax_h3", crate::model::route_video().structure.adapters)
            }
            AbsentLoraAlpha::Rank => (
                "minimax_h3_image",
                crate::image_model::route_image().structure.adapters,
            ),
        };
        let _plan = candle_gen::train::merge::enforce_adapter_install_policy(
            &surface, route_id, specs, false,
        )?;
    }
    let mut report = MiniMaxH3LoraReport::default();
    for spec in specs {
        let before = report.applied;
        let before_unmatched = report.unmatched_paths.len();
        let af = read_adapter(&spec.path)?;
        let space = classify_minimax_h3_lora_key_space(
            af.tensors.keys().map(String::as_str),
            af.meta.get("ss_network_module").map(String::as_str),
            af.meta.get("networkType").map(String::as_str),
        )
        .map_err(|error| {
            CandleError::Msg(format!(
                "minimax_h3 adapter {}: {error}",
                spec.path.display()
            ))
        })?;
        let trainer = space == MiniMaxH3LoraKeySpace::Trainer;
        let lokr = af.declares_lokr() || has_lokr_keys(&af.tensors);
        if lokr {
            apply_one_lokr(host, &af.tensors, &af.meta, spec.scale, &mut report)?;
            if report.applied == before {
                let fresh = &report.unmatched_paths[before_unmatched..];
                if !fresh.is_empty() {
                    return Err(unmatched_targets_error(fresh, host.adapter_surface()));
                }
                return Err(CandleError::Msg(format!(
                    "minimax_h3 adapter {}: no target modules matched in this LoKr file",
                    spec.path.display()
                )));
            }
            continue;
        }
        if spec.kind == AdapterKind::Lokr {
            return Err(CandleError::Msg(format!(
                "minimax_h3 adapter {}: declared LoKr but the file carries no `lokr_*` factors and no `networkType=lokr` stamp",
                spec.path.display()
            )));
        }
        // SW-7096: a generic kohya file is rewritten to dotted keys first (refusing any key that
        // names no module); a dotted file must carry nothing but LoRA factors and alphas.
        let kohya = if space == MiniMaxH3LoraKeySpace::Kohya {
            report.converted_from_kohya += 1;
            Some(
                convert_kohya_key_space(&af.tensors, &af.meta, absent).map_err(|error| {
                    CandleError::Msg(format!("{error} (file {})", spec.path.display()))
                })?,
            )
        } else {
            if !trainer {
                let unknown = unknown_lora_keys(af.tensors.keys().map(String::as_str));
                if !unknown.is_empty() {
                    return Err(CandleError::Msg(format!(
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
        let source = kohya.as_ref().unwrap_or(&af.tensors);
        let comfy = !trainer && is_comfyui_key_space(source.keys().map(String::as_str));
        let tensors = if trainer {
            let (converted, layout, alphas) =
                convert_minimax_h3_trainer_key_space(&af.tensors, &af.meta, absent)?;
            if is_comfyui_key_space(converted.keys().map(String::as_str)) {
                return Err(CandleError::Msg(format!(
                    "minimax_h3 adapter {}: the trainer conversion left a fused or unrenamed module behind",
                    spec.path.display()
                )));
            }
            report.converted_from_trainer += 1;
            report.trainer_source_targets_applied += layout.source_targets;
            report.trainer_ranks.extend(layout.ranks);
            report.trainer_alphas.extend(alphas);
            converted
        } else if comfy {
            // `af.meta` is the ORIGINAL file's header: the converted map is rebuilt key by key and
            // carries no metadata of its own, so the alpha the conversion divides has to come from
            // the file the user supplied.
            let converted = convert_comfyui_key_space(source, &af.meta, absent)?;
            if is_comfyui_key_space(converted.keys().map(String::as_str)) {
                return Err(CandleError::Msg(format!(
                    "minimax_h3 adapter {}: the ComfyUI conversion left a fused or unrenamed \
                     module behind — refusing rather than folding a half-converted file",
                    spec.path.display()
                )));
            }
            report.converted_from_comfyui += 1;
            converted
        } else {
            source.clone()
        };
        apply_one_lora(host, &tensors, &af.meta, spec.scale, absent, &mut report)?;
        // Per-spec, NOT aggregate: this file, on its own, must have folded onto something.
        if report.applied == before {
            let fresh = &report.unmatched_paths[before_unmatched..];
            if !fresh.is_empty() {
                return Err(unmatched_targets_error(fresh, host.adapter_surface()));
            }
            return Err(CandleError::Msg(format!(
                "minimax_h3 adapter {}: no target modules matched in this file — expected the \
                 diffusers key space (`transformer_blocks.{{i}}.…` / `token_refiner.…` with \
                 `.lora_A.default.weight` / `.lora_B.default.weight`), a PEFT-stamped LoKr, a \
                 ComfyUI export this lane can convert, a kohya `lora_unet_` file, or the exact \
                 `networks.lora_minimax_h3` trainer namespace",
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
    Ok(report)
}

/// Whether any key names a LyCORIS LoKr factor — the third-party spelling that carries no
/// `networkType` stamp.
fn has_lokr_keys(tensors: &HashMap<String, Tensor>) -> bool {
    tensors.keys().any(|k| k.contains(".lokr_w"))
}

#[cfg(test)]
mod alias_tests {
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
        let meta = HashMap::from([("alpha".to_string(), "16 (scaling 1.0)".to_string())]);
        assert_eq!(resolve_alpha(&meta).unwrap(), Some(16.0));
        assert_eq!(resolve_alpha(&HashMap::new()).unwrap(), None);
    }

    /// A fused ComfyUI `attn.qkv_proj` with no alpha anywhere, under the H3-Image policy: the
    /// fallback is the FUSED rank, resolved before the split, so every split q/k/v target folds at
    /// exactly 1.0 — for the block-diagonal form (rank ÷ 3, alpha ÷ 3) and the shared-`A` form.
    #[test]
    fn a_fused_qkv_without_alpha_folds_one_per_split_target_under_rank() {
        let dev = Device::Cpu;
        let (r, out, inp) = (2usize, 4usize, 8usize);
        // Block-diagonal `B [3·out, 3r]`: row block i is non-zero only in column block i.
        let mut bd = vec![0.0f32; 3 * out * 3 * r];
        for row in 0..3 * out {
            let block = row / out;
            for col in block * r..(block + 1) * r {
                bd[row * 3 * r + col] = 1.0 + (row + col) as f32;
            }
        }
        let ones = |shape: &[usize]| Tensor::ones(shape, DType::F32, &dev).unwrap();
        let cases = [
            (
                ones(&[3 * r, inp]),
                Tensor::from_vec(bd, (3 * out, 3 * r), &dev).unwrap(),
            ),
            (ones(&[r, inp]), ones(&[3 * out, r])),
        ];
        for (down, up) in cases {
            let tensors = HashMap::from([
                ("blocks.0.attn.qkv_proj.lora_down.weight".to_string(), down),
                ("blocks.0.attn.qkv_proj.lora_up.weight".to_string(), up),
            ]);
            let converted =
                convert_comfyui_key_space(&tensors, &HashMap::new(), AbsentLoraAlpha::H3_IMAGE)
                    .unwrap();
            for name in ["to_q", "to_k", "to_v"] {
                let stem = format!("transformer_blocks.0.attn.{name}");
                let split_rank = converted[&format!("{stem}.lora_A.weight")].dims()[0];
                assert_eq!(split_rank, r, "{stem}");
                let alpha = converted[&format!("{stem}.alpha")]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()[0];
                assert_eq!(
                    alpha_rank_fold(alpha, split_rank as f32),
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
        let dev = Device::Cpu;
        let (r, out, inp) = (2usize, 4usize, 8usize);
        let mut bd = vec![0.0f32; 3 * out * 3 * r];
        for row in 0..3 * out {
            let block = row / out;
            for col in block * r..(block + 1) * r {
                bd[row * 3 * r + col] = 1.0 + (row + col) as f32;
            }
        }
        let ones = |shape: &[usize]| Tensor::ones(shape, DType::F32, &dev).unwrap();
        let cases = [
            (
                ones(&[3 * r, inp]),
                Tensor::from_vec(bd, (3 * out, 3 * r), &dev).unwrap(),
            ),
            (ones(&[r, inp]), ones(&[3 * out, r])),
        ];
        let meta = HashMap::new();
        for (down, up) in cases {
            let tensors = HashMap::from([
                (
                    "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight".to_string(),
                    down,
                ),
                (
                    "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight".to_string(),
                    up,
                ),
            ]);
            let rewritten =
                convert_kohya_key_space(&tensors, &meta, AbsentLoraAlpha::H3_IMAGE).unwrap();
            assert!(is_comfyui_key_space(rewritten.keys().map(String::as_str)));
            let converted =
                convert_comfyui_key_space(&rewritten, &meta, AbsentLoraAlpha::H3_IMAGE).unwrap();
            for name in ["to_q", "to_k", "to_v"] {
                let stem = format!("transformer_blocks.0.attn.{name}");
                let split_rank = converted[&format!("{stem}.lora_A.weight")].dims()[0];
                assert_eq!(split_rank, r, "{stem}");
                let alpha = converted[&format!("{stem}.alpha")]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()[0];
                assert_eq!(
                    alpha_rank_fold(alpha, split_rank as f32),
                    1.0,
                    "{stem}: alpha {alpha}"
                );
            }
        }
    }

    /// The H3-Image install entry passes the `alpha = rank` policy and the video entry upstream's
    /// fixed 8. No Candle `MiniMaxH3Dit` host can be built without a model fixture (those tests are
    /// manual-dispatch only), so this pins the policy constants both entries pass, and what each
    /// folds an absent alpha to.
    #[test]
    fn each_install_entry_passes_its_family_absent_alpha_policy() {
        assert_eq!(IMAGE_ABSENT_ALPHA, AbsentLoraAlpha::Rank);
        assert_eq!(
            VIDEO_ABSENT_ALPHA,
            AbsentLoraAlpha::Fixed(DEFAULT_LORA_ALPHA)
        );
        let rank = 16.0;
        let fold =
            |absent| alpha_rank_fold(resolve_target_alpha(None, None, None, absent, rank), rank);
        assert_eq!(fold(IMAGE_ABSENT_ALPHA), 1.0);
        assert_eq!(fold(VIDEO_ABSENT_ALPHA), DEFAULT_LORA_ALPHA / rank);
    }

    /// SW-7096: a generic kohya file is rewritten on both module spellings, every target leaves
    /// with an explicit alpha, and an unknown layout is refused naming each unmatched key.
    #[test]
    fn a_generic_kohya_file_is_rewritten_and_an_unknown_layout_is_named() {
        let dev = Device::Cpu;
        let t = |shape: &[usize]| Tensor::ones(shape, DType::F32, &dev).unwrap();
        let mut tensors = HashMap::from([
            (
                "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight".to_string(),
                t(&[6, 8]),
            ),
            (
                "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight".to_string(),
                t(&[36, 6]),
            ),
            (
                "lora_unet_blocks_0_attn_qkv_proj.alpha".to_string(),
                Tensor::new(&[3.0f32], &dev).unwrap(),
            ),
            (
                "lora_unet_transformer_blocks_1_ff_net_2.lora_down.weight".to_string(),
                t(&[2, 32]),
            ),
            (
                "lora_unet_transformer_blocks_1_ff_net_2.lora_up.weight".to_string(),
                t(&[8, 2]),
            ),
        ]);
        let meta = HashMap::new();
        let out = convert_kohya_key_space(&tensors, &meta, AbsentLoraAlpha::H3_VIDEO).unwrap();
        let mut keys: Vec<&str> = out.keys().map(String::as_str).collect();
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
        let alpha = |k: &str| out[k].flatten_all().unwrap().to_vec1::<f32>().unwrap()[0];
        assert_eq!(alpha("transformer_blocks.0.attn.qkv_proj.alpha"), 3.0);
        assert_eq!(
            alpha("transformer_blocks.1.ff.net.2.alpha"),
            DEFAULT_LORA_ALPHA
        );
        // H3-Image: the same stem without an alpha gets its own lora_down rank (2), so it folds
        // at 1.0; the in-band alpha is still kept.
        let image = convert_kohya_key_space(&tensors, &meta, AbsentLoraAlpha::H3_IMAGE).unwrap();
        let image_alpha = |k: &str| image[k].flatten_all().unwrap().to_vec1::<f32>().unwrap()[0];
        assert_eq!(image_alpha("transformer_blocks.1.ff.net.2.alpha"), 2.0);
        assert_eq!(image_alpha("transformer_blocks.0.attn.qkv_proj.alpha"), 3.0);
        // A converted native file is still a ComfyUI-space map, so the qkv split runs on it.
        assert!(is_comfyui_key_space(out.keys().map(String::as_str)));

        tensors.insert(
            "lora_unet_final_layer_linear.lora_down.weight".into(),
            t(&[2, 8]),
        );
        let error = convert_kohya_key_space(&tensors, &meta, AbsentLoraAlpha::H3_VIDEO)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("lora_unet_final_layer_linear.lora_down.weight"),
            "{error}"
        );
        assert!(
            !error.contains("lora_unet_blocks_0_attn_qkv_proj"),
            "{error}"
        );

        assert_eq!(
            unknown_lora_keys([
                "transformer_blocks.0.attn.to_q.lora_A.weight",
                "transformer_blocks.0.attn.to_q.lora_magnitude_vector",
                "diffusion_model.blocks.0.attn.out_proj.diff",
            ]),
            [
                "diffusion_model.blocks.0.attn.out_proj.diff",
                "transformer_blocks.0.attn.to_q.lora_magnitude_vector",
            ]
        );
    }

    /// `(key, factor shape)` pairs of one synthetic adapter file.
    type FileKeys<'a> = &'a [(&'a str, &'a [usize])];

    /// The module paths one generic kohya file installs on: the installer's own kohya rewrite,
    /// then its ComfyUI leaf conversion only when the rewritten keys need one.
    fn kohya_install_paths(keys: FileKeys<'_>) -> Result<BTreeSet<String>> {
        let tensors: HashMap<String, Tensor> = keys
            .iter()
            .map(|(k, shape)| {
                let t = Tensor::ones(*shape, DType::F32, &Device::Cpu).unwrap();
                (k.to_string(), t)
            })
            .collect();
        let meta = HashMap::new();
        let mut out = convert_kohya_key_space(&tensors, &meta, AbsentLoraAlpha::H3_VIDEO)?;
        if is_comfyui_key_space(out.keys().map(String::as_str)) {
            out = convert_comfyui_key_space(&out, &meta, AbsentLoraAlpha::H3_VIDEO)?;
        }
        Ok(out
            .keys()
            .filter_map(|k| classify_key(k))
            .map(|(path, _)| path)
            .collect())
    }

    /// PR #1430 review: every rewritten kohya target gets the diffusers container, so an
    /// AdaLN-only `blocks_{i}_` file and a diffusers-leaf `token_refiner_blocks_{i}_` file — neither
    /// of which carries a ComfyUI leaf — name image-DiT modules; QKV/MLP kohya and ComfyUI files
    /// still map; and a key naming no module still refuses the file.
    #[test]
    fn every_rewritten_kohya_target_names_its_diffusers_container() {
        let targets: BTreeSet<String> = image_adapter_target_paths(&MiniMaxH3DitConfig::default())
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
        let dev = Device::Cpu;
        let t = |shape: &[usize]| Tensor::ones(shape, DType::F32, &dev).unwrap();
        let comfy = HashMap::from([
            (
                "diffusion_model.blocks.3.attn.qkv_proj.lora_A.weight".to_string(),
                t(&[2, 8]),
            ),
            (
                "diffusion_model.blocks.3.attn.qkv_proj.lora_B.weight".to_string(),
                t(&[36, 2]),
            ),
            (
                "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_A.weight".to_string(),
                t(&[2, 8]),
            ),
            (
                "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_B.weight".to_string(),
                t(&[8, 2]),
            ),
        ]);
        assert!(is_comfyui_key_space(comfy.keys().map(String::as_str)));
        let converted =
            convert_comfyui_key_space(&comfy, &HashMap::new(), AbsentLoraAlpha::H3_VIDEO).unwrap();
        let paths: BTreeSet<String> = converted
            .keys()
            .filter_map(|k| classify_key(k))
            .map(|(path, _)| path)
            .collect();
        let want: BTreeSet<String> = [
            "token_refiner.refiner_blocks.0.ff.net.2",
            "transformer_blocks.3.attn.to_k",
            "transformer_blocks.3.attn.to_q",
            "transformer_blocks.3.attn.to_v",
        ]
        .map(String::from)
        .into();
        assert_eq!(paths, want);

        // A key that names no module still refuses the whole file.
        let error = kohya_install_paths(&[
            (
                "lora_unet_blocks_4_adaln_proj_linear.lora_down.weight",
                &[2, 8],
            ),
            (
                "lora_unet_blocks_4_adaln_proj_linear.lora_up.weight",
                &[8, 2],
            ),
            ("lora_unet_blocks_4_adaln_norm.lora_down.weight", &[2, 8]),
        ])
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("lora_unet_blocks_4_adaln_norm.lora_down.weight"),
            "{error}"
        );
        assert!(!error.contains("adaln_proj_linear"), "{error}");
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
}
