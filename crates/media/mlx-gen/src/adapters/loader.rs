//! Adapter-file loaders — read a trained LoRA/LoKr `.safetensors` and install it onto a
//! model tree via [`AdaptableHost`]. Closes out sc-2343's loader piece.
//!
//! **LoKr** is generic and faithfully ported from the fork's `LoKrLoader.apply`: keys are
//! bare module paths (`‹path›.lokr_w1`/`lokr_w2`, full or low-rank `_a`/`_b`) and the file
//! carries `networkType=lokr` + `alpha`/`rank` in safetensors metadata, so the delta and
//! target path are fully determined by the file — no per-model mapping table.
//!
//! **LoRA** here covers two on-disk conventions, both family-agnostic:
//! - **PEFT/diffusers** (`‹prefix›‹path›.lora_A/B.weight` + optional `‹path›.alpha`): dotted module
//!   paths resolve directly via [`AdaptableHost::adaptable_mut`] ([`apply_lora_peft`]).
//! - **kohya / sd-scripts** (`lora_unet_‹path, .→_›.lora_down/up.weight` + optional `.alpha`,
//!   sc-2618): the flattened module path can't be re-split blindly, so it resolves through a
//!   `flattened → dotted` table built from [`AdaptableHost::adaptable_paths`]
//!   ([`apply_lora_kohya`]). kohya `lora_down`/`lora_up` == PEFT `lora_A`/`lora_B`, so both feed the
//!   shared `install_lora_groups` and a kohya file yields the identical adapter to its PEFT twin.
//!
//! - **BFL / ComfyUI** (`lora_unet_double_blocks_*` / `diffusion_model.…` / `base_model.model.…`,
//!   sc-2743): a *fused* source linear (`…img_attn.qkv`, `…linear1`) is row-sliced into the model's
//!   *split* targets (`attn.to_q/to_k/to_v`, …) via per-target [`LoraRowSlice`] transforms, with BFL
//!   module renames (`img_in`→`x_embedder`). This is fused→split weight surgery, orthogonal to the
//!   kohya underscore form; the host supplies its table via [`AdaptableHost::bfl_targets`]
//!   ([`apply_lora_bfl`]). Only FLUX.2/FLUX.1 expose one; for other hosts a BFL file's keys surface as
//!   unmatched (loud), never silently dropped.
//!
//! Layout (sc-27427): this module keeps the format dispatch (`apply_adapter_specs*`,
//! `classify_*`), the alpha-control reads and the strict provider install; each format's
//! production code lives in its own submodule (`lokr`, `loha`, `lycoris`, `peft`, `kohya`, `bfl`,
//! `diff`, plus the header-only `configured` facts) and is re-exported here.

use std::collections::{BTreeMap, BTreeSet};

// Specialized unfused source-prefix facts; existing public facts/enums/JSON remain separate.
pub mod source_facts;

// Per-format production modules (sc-27427), each re-exported so the public paths are unchanged.
mod lokr;
pub use lokr::*;
mod lycoris;
pub use lycoris::*;
mod loha;
pub use loha::*;
mod peft;
pub use peft::*;
mod kohya;
pub use kohya::*;
mod bfl;
pub use bfl::*;
mod configured;
pub use configured::*;
mod diff;
pub use diff::*;

use mlx_rs::memory::{get_active_memory, get_memory_limit};
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{add, concatenate_axis};
use mlx_rs::{Array, Dtype};

use super::{
    apply_adapter_row_slice, build_lokr_factors, conv_lora_delta, reconstruct_loha_delta,
    reconstruct_lokr_delta, reconstruct_lokr_delta_scaled, AdaptableHost, Adapter,
    CanonicalAdapterRouter, CanonicalAdapterSurface, DiffPatchPart, LokrFactors, OrderedFoldOp,
    DEFAULT_DORA_EPS,
};
use crate::runtime::{AdapterKind, AdapterSpec};
use crate::weights::Weights;
use crate::{Error, Result};
use gen_core::adapter_routing::{
    classify_adapter_weight_kind, keys_contain_diff_patch, resolve_adapter_install_policy,
    split_adapter_key, AdapterAliasRule, AdapterAliasTable, AdapterFactorRole, AdapterInstallPlan,
    AdapterInstallRequest, AdapterResolution, AdapterRowSlice, AdapterWeightKind,
    ResolvedAdapterTarget,
};
use gen_core::phase::PhaseAdapterScale;
use gen_core::route::{AdapterInstallPolicy, AdapterSurface};

// The format predicates, factor-suffix tables, rank/alpha parsing, and key-alias resolution are
// backend-neutral string/metadata logic and live in gen-core (sc-3722); this module supplies the
// `Weights`/`Array` half (factor grouping + delta reconstruction). The historical
// `mlx_gen::adapters::loader::{KOHYA_PREFIX, COMMON_LORA_PREFIXES, resolve_lokr_path}` paths stay
// resolvable via these re-exports.
use gen_core::weightsmeta as wmeta;
pub use gen_core::weightsmeta::{resolve_lokr_path, COMMON_LORA_PREFIXES, KOHYA_PREFIX};

/// Bounded alpha CONTROL read for header-only configured iOS graph normalization. This is the sole
/// payload exception: read the required native scalar (at most eight bytes), never a factor/model
/// tensor, Array or eval. Hash only the normalized zero/active branch, not this value or file path.
/// Matches the served shared scalar_alpha first-element semantics, including multi-element alpha
/// controls. No speculative SDXL reshape mode is exposed: its graph does not need this read.
pub fn read_control_scalar_f32(path: &std::path::Path, key: &str) -> Result<f32> {
    if key != "alpha" && !key.ends_with(".alpha") {
        return Err(Error::Unsupported(
            "bounded adapter control reader only accepts alpha keys".into(),
        ));
    }
    let layout = wmeta::safetensors_file_tensor_locations(path).map_err(Error::from)?;
    let location = layout
        .tensors
        .iter()
        .find(|location| location.header.name == key)
        .ok_or_else(|| Error::Msg(format!("missing adapter alpha control {key}")))?;
    let mut file = gen_core::load_activity::reader::open_with_phase(
        path,
        gen_core::LoadActivityPhase::Checking,
    )?;
    read_control_scalar_f32_at(&mut file, location, layout.file_len)
}

fn read_control_scalar_f32_at(
    file: &mut (impl std::io::Read + std::io::Seek),
    location: &gen_core::weightsmeta::SafetensorsTensorLocation,
    file_len: u64,
) -> Result<f32> {
    use gen_core::weightsmeta::Dtype as S;
    use std::io::SeekFrom;
    let key = &location.header.name;
    if key != "alpha" && !key.ends_with(".alpha") {
        return Err(Error::Unsupported(
            "bounded adapter control reader only accepts alpha keys".into(),
        ));
    }
    let count = location.header.element_count().map_err(Error::from)?;
    if count == 0 {
        return Err(Error::Msg(format!(
            "adapter alpha control {key} has {count} elements; scalar shape refused"
        )));
    }
    let width = match location.header.dtype {
        S::BOOL | S::U8 | S::I8 | S::F8_E4M3 | S::F8_E8M0 => 1usize,
        S::U16 | S::I16 | S::F16 | S::BF16 => 2,
        S::U32 | S::I32 | S::F32 => 4,
        S::U64 | S::I64 => 8,
        // Match the actual native safetensors reader, not a new tier conversion.
        S::F64 | S::F8_E5M2 => {
            return Err(Error::Unsupported(
                "native MLX cannot load this alpha control dtype".into(),
            ))
        }
    };
    let expected = count
        .checked_mul(width as u64)
        .ok_or_else(|| Error::Msg("adapter alpha control byte count overflow".into()))?;
    let end = location
        .file_offset
        .checked_add(width as u64)
        .ok_or_else(|| Error::Msg("adapter alpha control file offset overflow".into()))?;
    if expected != location.header.data_bytes
        || width as u64 > location.header.data_bytes
        || end > file_len
    {
        return Err(Error::Msg(
            "adapter alpha control shape/offset/length mismatch".into(),
        ));
    }
    let mut bytes = [0u8; 8];
    file.seek(SeekFrom::Start(location.file_offset))?;
    file.read_exact(&mut bytes[..width])?;
    let u16_bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let u32_bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    Ok(match location.header.dtype {
        S::BOOL => u8::from(bytes[0] != 0) as f32,
        S::U8 | S::F8_E4M3 | S::F8_E8M0 => bytes[0] as f32,
        S::I8 => (bytes[0] as i8) as f32,
        S::U16 => u16_bits as f32,
        S::I16 => (u16_bits as i16) as f32,
        S::U32 => u32_bits as f32,
        S::I32 => (u32_bits as i32) as f32,
        S::U64 => u64::from_le_bytes(bytes) as f32,
        S::I64 => i64::from_le_bytes(bytes) as f32,
        S::F32 => f32::from_bits(u32_bits),
        S::BF16 => f32::from_bits(u32::from(u16_bits) << 16),
        S::F16 => {
            let sign = u32::from(u16_bits & 0x8000) << 16;
            let exponent = (u16_bits >> 10) & 31;
            let fraction = u32::from(u16_bits & 1023);
            if exponent == 0 {
                let magnitude = fraction as f32 * 2.0_f32.powi(-24);
                if sign != 0 {
                    -magnitude
                } else {
                    magnitude
                }
            } else if exponent == 31 {
                f32::from_bits(sign | 0x7f80_0000 | (fraction << 13))
            } else {
                f32::from_bits(sign | ((u32::from(exponent) + 112) << 23) | (fraction << 13))
            }
        }
        S::F64 | S::F8_E5M2 => unreachable!("unsupported native dtype rejected before read"),
    })
}

/// Load and install every adapter in `specs` onto `host`, stacking in order. Each spec's file is
/// read, dispatched to the LoKr or PEFT-LoRA loader by its [`AdapterKind`], applied at `spec.scale`,
/// and its [`ApplyReport`] merged into the combined result — unmatched target paths are surfaced,
/// never silently dropped. `lora_strip_prefix` is the per-family namespace stripped from PEFT-LoRA
/// keys (e.g. `"transformer."`); it does not apply to LoKr (whose keys are bare module paths).
///
/// This is the load-time seam (sc-2534): a provider calls it inside `load()` with its model's
/// [`AdaptableHost`] while the model is still mutable. Empty `specs` is a no-op (empty report).
///
/// **Scope (sc-5285):** this fixed-prefix variant routes PEFT/diffusers LoRA, metadata-stamped LoKr,
/// and keyless third-party LyCORIS LoKr/LoHa. Unlike [`apply_adapter_specs_autoprefix`] it does NOT
/// detect BFL/ComfyUI fused→split or kohya-flattened files — both require walking the host module
/// tree (`bfl_targets()` / `kohya_table()`), which only the autoprefix path does. Callers that may
/// receive BFL or kohya files must use the autoprefix variant; here such a file would resolve no
/// targets and be reported as fully unmatched rather than applied.
/// iOS pre-load quantum label of an adapter (LoRA/LoKr/LoHa/diff-patch) file read.
pub const ADAPTER_LOAD_QUANTUM: &str = "adapter load";

pub fn apply_adapter_specs(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
    lora_strip_prefix: Option<&str>,
) -> Result<ApplyReport> {
    let mut combined = ApplyReport::default();
    for spec in specs {
        // iOS: header-only floor of the adapter file before it is eagerly read (no-op elsewhere).
        crate::ios_quantum::before_load(ADAPTER_LOAD_QUANTUM, std::slice::from_ref(&spec.path))?;
        let w = Weights::from_file(&spec.path)?;
        let report = match spec.kind {
            AdapterKind::Lokr => {
                // A keys-only third-party LyCORIS LoKr (kohya / ai-toolkit / lycoris-lib) carries
                // `lokr_*` keys but no `networkType` stamp, and its per-module `.alpha` scalars +
                // optional tucker `lokr_t2` are invisible to the peft parser — routing it to
                // `apply_lokr` would silently drop both and install a mis-scaled delta. Detect by
                // keys and route to the third-party applier, mirroring the `Lora` arm below and
                // the autoprefix dispatch (sc-9099).
                if !is_lokr(&w) && is_lokr_keys(&w) {
                    apply_lokr_thirdparty(host, &w, spec.scale)?
                } else {
                    apply_lokr(host, &w, spec.scale)?
                }
            }
            AdapterKind::Lora => {
                // The file's metadata is authoritative; a kind/metadata mismatch is a caller error
                // (the PEFT-LoRA loader would find no `lora_A/B` keys and apply nothing) — surface it.
                if is_lokr(&w) {
                    return Err(format!(
                        "adapter {} declared Lora but its metadata says networkType=lokr",
                        spec.path.display()
                    )
                    .into());
                }
                // A third-party LyCORIS LoKr (sc-3642) / LoHa (sc-3643) carries `lokr_*` / `hada_*`
                // keys but no `networkType` stamp, so a caller can't know to set a non-Lora kind —
                // detect + route by keys.
                if is_lokr_keys(&w) {
                    apply_lokr_thirdparty(host, &w, spec.scale)?
                } else if is_loha_keys(&w) {
                    apply_loha_thirdparty(host, &w, spec.scale)?
                } else {
                    apply_lora_peft(host, &w, spec.scale, lora_strip_prefix)?
                }
            }
        };
        // Materialize the factors this file contributed at load (sc-24245): left lazy, the first
        // forward's command buffers wait on the safetensors reads — past the GPU watchdog on a
        // cold page cache (see `mlx_gen_qwen_image::loader::load_transformer_with`).
        w.materialize_accessed()?;
        combined.applied += report.applied;
        combined.unmatched_paths.extend(report.unmatched_paths);
    }
    Ok(combined)
}

// `COMMON_LORA_PREFIXES` — the LoRA key namespace prefixes diffusers/peft adapter files use, tried
// in order; the first a key begins with is stripped. LoKr files are bare (no prefix); kohya
// `lora_unet_…` files flatten the module dots to underscores and resolve through a separate
// flattened→dotted table ([`apply_lora_kohya`], sc-2618), not this prefix strip. SceneWorks' trained
// LoRAs use `transformer.` (peft `save_lora_weights`) or `diffusion_model.` (sd-scripts export) —
// both observed on real files. Defined in gen-core (`weightsmeta`) and re-exported above.

/// The LoRA namespace prefix present in `w`'s keys, if any (see [`COMMON_LORA_PREFIXES`]).
pub fn detect_lora_prefix(w: &Weights) -> Option<&'static str> {
    wmeta::detect_lora_prefix(w.keys())
}

/// Host-derived lookup tables shared across one [`apply_adapter_specs_autoprefix`] call's specs.
/// Each is a model-tree walk, so it is built lazily and at most once — the first time a spec's
/// classification (or its apply arm) needs it.
#[derive(Default)]
struct HostTables {
    kohya: Option<BTreeMap<String, String>>,
    bfl: Option<Vec<BflTarget>>,
    bfl_lyc: Option<BTreeMap<String, Vec<BflLycorisTarget>>>,
}

impl HostTables {
    fn kohya(&mut self, host: &impl AdaptableHost) -> &BTreeMap<String, String> {
        self.kohya
            .get_or_insert_with(|| kohya_table(&host.adaptable_paths()))
    }

    fn bfl(&mut self, host: &impl AdaptableHost) -> &[BflTarget] {
        self.bfl.get_or_insert_with(|| host.bfl_targets())
    }

    fn bfl_lyc(&mut self, host: &impl AdaptableHost) -> &BTreeMap<String, Vec<BflLycorisTarget>> {
        if self.bfl_lyc.is_none() {
            let map = bfl_lycoris_module_map(self.bfl(host));
            self.bfl_lyc = Some(map);
        }
        self.bfl_lyc.as_ref().unwrap()
    }
}

/// The on-disk format of one adapter file, as resolved by [`classify_adapter_format`] — the single
/// routing truth for [`apply_adapter_specs_autoprefix`]'s dispatch (sc-9099). Variant order mirrors
/// the detection precedence:
///
/// 1. **Third-party LyCORIS keys** (`lokr_*` without a `networkType` stamp, or `hada_*`) — before
///    BFL-LoRA/kohya, because a kohya-flattened LyCORIS file also carries the `lora_unet_` prefix,
///    which `is_kohya` would otherwise claim and then apply nothing (sc-3642/sc-3643).
/// 2. **BFL/ComfyUI fused→split LoRA naming** — before kohya because it shares the `lora_unet_`
///    prefix (sc-2743). Skipped (with kohya) for a metadata-stamped LoKr, whose keys stay dotted.
/// 3. **kohya-flattened LoRA** (`lora_unet_…`).
/// 4. The spec's declared [`AdapterKind`]: a peft/metadata LoKr (BFL-named or bare) or a
///    PEFT/diffusers LoRA — where a `Lora` declaration against `networkType=lokr` metadata is a
///    caller error, surfaced as [`Self::LoraKindMismatch`].
///
/// Each LyCORIS format carries a BFL twin because a LyCORIS file can ship in BFL/ComfyUI fused
/// naming on a FLUX host (sc-8345); every other host has an empty BFL surface, so the `*Bfl`
/// variants never classify there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdapterFormat {
    /// Third-party LyCORIS LoKr (`lokr_*` keys, no `networkType` stamp) in BFL/ComfyUI fused naming.
    ThirdpartyLokrBfl,
    /// Third-party LyCORIS LoKr in bare / diffusers / kohya-flattened naming.
    ThirdpartyLokr,
    /// Third-party LyCORIS LoHa (`hada_*` keys) in BFL/ComfyUI fused naming.
    ThirdpartyLohaBfl,
    /// Third-party LyCORIS LoHa in bare / diffusers / kohya-flattened naming.
    ThirdpartyLoha,
    /// BFL/ComfyUI fused→split LoRA (sc-2743).
    BflLora,
    /// kohya / sd-scripts flattened LoRA (`lora_unet_…`).
    KohyaLora,
    /// Metadata-stamped (peft) LoKr in BFL/ComfyUI fused naming (sc-8345).
    PeftLokrBfl,
    /// Declared-`Lokr` fallback: a metadata-stamped or bare dotted-path LoKr.
    PeftLokr,
    /// PEFT/diffusers LoRA — the common fallback.
    PeftLora,
    /// Declared `Lora` but the file's metadata says `networkType=lokr` — a caller error (the
    /// metadata is authoritative), surfaced as a hard error by the dispatch.
    LoraKindMismatch,
}

/// The file routes available to an unfused projection host (no BFL fused-to-split mappings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnfusedAdapterFormat {
    ThirdpartyLokr,
    ThirdpartyLoha,
    KohyaLora,
    PeftLokr,
    PeftLora,
    LoraKindMismatch,
}

/// Header-only counterpart of the actual loader dispatch for an unfused host. No tensor read or
/// model construction is needed; callers must still validate their provider's identity stamps.
pub fn classify_unfused_adapter_format<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    network_type: Option<&str>,
    kind: AdapterKind,
) -> UnfusedAdapterFormat {
    let keys: Vec<&str> = keys.into_iter().collect();
    let stamped = wmeta::is_lokr_network_type(network_type);
    if !stamped && wmeta::keys_contain_lokr(keys.iter().copied()) {
        UnfusedAdapterFormat::ThirdpartyLokr
    } else if wmeta::keys_contain_loha(keys.iter().copied()) {
        UnfusedAdapterFormat::ThirdpartyLoha
    } else if !stamped && wmeta::keys_are_kohya(keys.iter().copied()) {
        UnfusedAdapterFormat::KohyaLora
    } else {
        match kind {
            AdapterKind::Lokr => UnfusedAdapterFormat::PeftLokr,
            AdapterKind::Lora if stamped => UnfusedAdapterFormat::LoraKindMismatch,
            AdapterKind::Lora => UnfusedAdapterFormat::PeftLora,
        }
    }
}

/// A dotted LoRA factor role, shared by the real PEFT loader and header inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoraFactorRole {
    Down,
    Up,
}

/// The actual unfused residual LoRA install's matrix gate (not the separate convolution merge
/// format). Shared with header normalization so rejected factors cannot become admitted facts.
pub fn validate_lora_shapes(path: &str, down: &[i32], up: &[i32]) -> Result<()> {
    if down.len() != 2 || up.len() != 2 {
        return Err(Error::Msg(format!(
            "lora adapter at '{path}' has non-2-D factors (down {:?}, up {:?})",
            down, up
        )));
    }
    Ok(())
}

/// Called ONLY when an alpha fold occurs. A zero stored rank without a fold is not newly refused.
pub fn validate_lora_alpha_rank(path: &str, rank: i32) -> Result<()> {
    if rank == 0 {
        return Err(Error::Msg(format!(
            "lora adapter at '{path}' has zero rank (empty down/up factor)"
        )));
    }
    Ok(())
}

/// A PEFT blob can document the stored factor rank but cannot override it. Check the
/// source rank before routing can split a fused factor into smaller target ranks.
pub fn validate_peft_factor_rank(
    path: &str,
    factor_rank: i32,
    declared_rank: Option<f32>,
) -> Result<()> {
    if let Some(declared) = declared_rank {
        if declared != factor_rank as f32 {
            return Err(Error::Msg(format!(
                "lora adapter at '{path}': lora_adapter_metadata declares rank {declared} \
                 but the lora_A factor is rank {factor_rank}; the shapes are authoritative, so the file is inconsistent"
            )));
        }
    }
    Ok(())
}

/// Reject ambiguous same-role aliases identically before runtime tensors or header facts are
/// installed. Report keys in lexical order, independent of the source HashMap's iteration order.
/// Separate files are separate stacks and intentionally do not share this claim map.
pub fn claim_lora_factor(
    claimed: &mut BTreeMap<(String, LoraFactorRole), String>,
    path: &str,
    role: LoraFactorRole,
    key: &str,
) -> Result<()> {
    if let Some(previous) = claimed.insert((path.to_owned(), role), key.to_owned()) {
        let (first, second) = if previous.as_str() < key {
            (previous.as_str(), key)
        } else {
            (key, previous.as_str())
        };
        let label = if role == LoraFactorRole::Down {
            "down/A"
        } else {
            "up/B"
        };
        return Err(Error::Msg(format!(
            "LoRA {label} factor for `{path}` is spelled twice (`{first}` and `{second}`); refusing an ambiguous apply"
        )));
    }
    Ok(())
}

pub fn peft_lora_factor<'a>(key: &'a str, prefix: &str) -> Option<(&'a str, LoraFactorRole)> {
    let rest = key.strip_prefix(prefix)?;
    for (suffix, role) in [
        (".lora_A.weight", LoraFactorRole::Down),
        (".lora_A.default.weight", LoraFactorRole::Down),
        (".lora_down.weight", LoraFactorRole::Down),
        (".lora_B.weight", LoraFactorRole::Up),
        (".lora_B.default.weight", LoraFactorRole::Up),
        (".lora_up.weight", LoraFactorRole::Up),
    ] {
        if let Some(path) = rest.strip_suffix(suffix) {
            return Some((path, role));
        }
    }
    None
}

/// Classify one adapter file for the autoprefix dispatch (sc-9099). A pure function of the file's
/// keys/metadata, the declared `kind`, and the host's kohya/BFL surface; `tables` caches the
/// host-tree walks across specs. See [`AdapterFormat`] for the precedence rationale.
fn classify_adapter_format(
    w: &Weights,
    kind: AdapterKind,
    host: &impl AdaptableHost,
    tables: &mut HostTables,
) -> AdapterFormat {
    // Unfused hosts (including Iris) share this exact header-only classifier with their pre-load
    // inventory. Fused-to-split BFL hosts retain their existing host-specific classification below.
    if tables.bfl(host).is_empty() {
        return match classify_unfused_adapter_format(w.keys(), w.metadata("networkType"), kind) {
            UnfusedAdapterFormat::ThirdpartyLokr => AdapterFormat::ThirdpartyLokr,
            UnfusedAdapterFormat::ThirdpartyLoha => AdapterFormat::ThirdpartyLoha,
            UnfusedAdapterFormat::KohyaLora => AdapterFormat::KohyaLora,
            UnfusedAdapterFormat::PeftLokr => AdapterFormat::PeftLokr,
            UnfusedAdapterFormat::PeftLora => AdapterFormat::PeftLora,
            UnfusedAdapterFormat::LoraKindMismatch => AdapterFormat::LoraKindMismatch,
        };
    }
    // The `networkType=lokr` stamp gates `lokr_*` keys: a stamped (peft) file routes by its stamp
    // (global metadata alpha/rank), a keys-only file by the third-party per-module derivation.
    let is_lokr_meta = is_lokr(w);
    if !is_lokr_meta && is_lokr_keys(w) {
        return if is_bfl_lycoris(w, tables.bfl_lyc(host)) {
            AdapterFormat::ThirdpartyLokrBfl
        } else {
            AdapterFormat::ThirdpartyLokr
        };
    }
    if is_loha_keys(w) {
        return if is_bfl_lycoris(w, tables.bfl_lyc(host)) {
            AdapterFormat::ThirdpartyLohaBfl
        } else {
            AdapterFormat::ThirdpartyLoha
        };
    }
    if !is_lokr_meta {
        if is_bfl(w, tables.bfl(host)) {
            return AdapterFormat::BflLora;
        }
        if is_kohya(w) {
            return AdapterFormat::KohyaLora;
        }
    }
    // No format-discriminating keys left — fall back to the spec's declared kind.
    match kind {
        AdapterKind::Lokr => {
            if is_lokr_meta && is_bfl_lycoris(w, tables.bfl_lyc(host)) {
                AdapterFormat::PeftLokrBfl
            } else {
                AdapterFormat::PeftLokr
            }
        }
        AdapterKind::Lora if is_lokr_meta => AdapterFormat::LoraKindMismatch,
        AdapterKind::Lora => AdapterFormat::PeftLora,
    }
}

/// [`apply_adapter_specs`] with per-file LoRA-prefix **auto-detection** ([`detect_lora_prefix`])
/// instead of a fixed prefix — the common provider path, since LoRA files vary
/// (`transformer.` / `diffusion_model.` / bare) while LoKr keys are bare. The host's key→module map
/// must match the (prefix-stripped) diffusers module paths.
pub fn apply_adapter_specs_autoprefix(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    let mut combined = ApplyReport::default();
    for report in apply_adapter_specs_autoprefix_reported(host, specs, None)? {
        combined.applied += report.applied;
        combined.unmatched_paths.extend(report.unmatched_paths);
    }
    Ok(combined)
}

/// Per-spec form of [`apply_adapter_specs_autoprefix`]. The host is mutated in the same input order
/// and the expensive host lookup tables are still shared across the batch; only the report reduction
/// is deferred so a strict batch caller can retain file attribution.
fn apply_adapter_specs_autoprefix_reported(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
    strict_model: Option<&str>,
) -> Result<Vec<ApplyReport>> {
    let mut tables = HostTables::default();
    let mut reports = Vec::with_capacity(specs.len());
    for spec in specs {
        // Load + classify the file once per spec (sc-4015); `classify_adapter_format` is the single
        // source of routing truth (sc-9099) — the arms below only fetch the table the applier needs
        // and apply.
        // iOS: header-only floor of the adapter file before it is eagerly read (no-op elsewhere).
        crate::ios_quantum::before_load(ADAPTER_LOAD_QUANTUM, std::slice::from_ref(&spec.path))?;
        let w = Weights::from_file(&spec.path)?;
        let report = apply_loaded_adapter(host, &mut tables, &w, spec, spec.scale)?;
        // Materialize the factors this file contributed at load (sc-24245): left lazy, the first
        // forward's command buffers wait on the safetensors reads — past the GPU watchdog on a
        // cold page cache (see `mlx_gen_qwen_image::loader::load_transformer_with`).
        w.materialize_accessed()?;
        if let Some(model) = strict_model {
            validate_strict_spec_report(model, spec, &report, false)?;
        }
        reports.push(report);
    }
    Ok(reports)
}

fn apply_loaded_adapter(
    host: &mut impl AdaptableHost,
    tables: &mut HostTables,
    w: &Weights,
    spec: &AdapterSpec,
    scale: f32,
) -> Result<ApplyReport> {
    let report = match classify_adapter_format(w, spec.kind, host, tables) {
        AdapterFormat::ThirdpartyLokrBfl => {
            let map = tables.bfl_lyc(host);
            apply_lokr_thirdparty_bfl(host, w, scale, map)?
        }
        AdapterFormat::ThirdpartyLokr => apply_lokr_thirdparty(host, w, scale)?,
        AdapterFormat::ThirdpartyLohaBfl => {
            let map = tables.bfl_lyc(host);
            apply_loha_thirdparty_bfl(host, w, scale, map)?
        }
        AdapterFormat::ThirdpartyLoha => apply_loha_thirdparty(host, w, scale)?,
        AdapterFormat::BflLora => {
            let targets = tables.bfl(host);
            apply_lora_bfl(host, w, scale, targets)?
        }
        AdapterFormat::KohyaLora => {
            let table = tables.kohya(host);
            apply_lora_kohya(host, w, scale, table)?
        }
        AdapterFormat::PeftLokrBfl => {
            let map = tables.bfl_lyc(host);
            apply_lokr_bfl(host, w, scale, map)?
        }
        AdapterFormat::PeftLokr => apply_lokr(host, w, scale)?,
        AdapterFormat::PeftLora => apply_lora_peft(host, w, scale, detect_lora_prefix(w))?,
        AdapterFormat::LoraKindMismatch => {
            return Err(format!(
                "adapter {} declared Lora but its metadata says networkType=lokr",
                spec.path.display()
            )
            .into());
        }
    };
    Ok(report)
}

/// One immutable, source-sealed adapter payload. Providers may reconstruct exact phase variants
/// without reopening the file or keeping every derived LoHa/LoKr matrix resident.
pub struct PhaseAdapterSource {
    weights: Weights,
    pin: gen_core::PinnedWeightsFile,
}

impl PhaseAdapterSource {
    pub fn load(pin: gen_core::PinnedWeightsFile) -> Result<Self> {
        let weights = pin.read_unchanged(|path| {
            crate::ios_quantum::before_load(ADAPTER_LOAD_QUANTUM, &[path.to_path_buf()])?;
            Weights::from_file(path)
        })?;
        Ok(Self { weights, pin })
    }

    /// Install the given strengths from this source. The caller binds each newly installed range
    /// after each variant resolves a target, as in the strict batch install.
    pub fn install_variants<H: AdaptableHost>(
        &self,
        host: &mut H,
        spec: &AdapterSpec,
        variants: &[PhaseAdapterScale],
        model: &str,
        mut bind: impl FnMut(&mut H, PhaseAdapterScale),
    ) -> Result<Vec<usize>> {
        self.pin.read_unchanged(|_| {
            let mut tables = HostTables::default();
            let mut applied = Vec::with_capacity(variants.len());
            for &key in variants {
                let report =
                    apply_loaded_adapter(host, &mut tables, &self.weights, spec, key.scale())?;
                validate_strict_spec_report(model, spec, &report, false)?;
                applied.push(report.applied);
                bind(host, key);
            }
            // The selected file data becomes resident under its original seal. Unrelated tensors
            // are never evaluated, just as in the normal strict adapter loader.
            self.weights.materialize_accessed()?;
            Ok(applied)
        })
    }
}

/// Provider-facing load-time adapter install: [`apply_adapter_specs_autoprefix`] plus a strict
/// no-silent-drop policy — errors if any file matched nothing, or if any adapter
/// target resolved to no module. `model` names the model in the error (e.g. `"z_image_turbo"`).
/// Both Z-Image and Qwen providers call this; the only per-family piece is the model's
/// `AdaptableHost` key→module map.
pub fn apply_adapters_strict(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
    model: &str,
) -> Result<ApplyReport> {
    apply_adapters_strict_inner(host, specs, model)
}

/// Diff-patch-aware strict install (sc-13825, MLX parity for candle sc-13726): fold any ComfyUI
/// `.diff`/`.diff_b` **diff-patch** deltas into the host's dense bases first ([`fold_diff_patch_adapters`]),
/// then run the ordinary low-rank residual pass, relaxing the zero-match guard by the count folded. The
/// two passes are disjoint by key suffix, so a mixed lightning file (both `.diff` and `lora_*`) has its
/// weight/bias deltas folded AND its low-rank factors stacked as residuals. Skipped / unmatched
/// diff-patch targets are surfaced on `stderr` **and** returned on
/// [`ApplyReport::diff_patch_unapplied`], so a provider can put a partial install in front of the user
/// instead of leaving it in an engine log (sc-15326); a file that folds nothing **and** matches no
/// low-rank target still errors via the combined guard. Krea's filter-bypass entry (and formerly
/// Krea Realtime's step-distill entry, retired in SW-F407).
///
/// A spec at **scale 0** folds nothing (sc-15265 — a disabled adapter is byte-identical to an
/// uninstalled one), but its resolved targets still relax the guard, so disabling a *pure* diff-patch
/// file does not turn into a "matched nothing" error.
pub fn apply_adapters_strict_with_diff_patch(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
    model: &str,
) -> Result<ApplyReport> {
    let mut combined = ApplyReport::default();
    for report in apply_adapters_strict_with_diff_patch_reported(host, specs, model)? {
        combined.applied += report.applied;
        combined.unmatched_paths.extend(report.unmatched_paths);
        combined
            .diff_patch_unapplied
            .extend(report.diff_patch_unapplied);
    }
    Ok(combined)
}

/// Per-spec report form of [`apply_adapters_strict_with_diff_patch`].
///
/// This preserves the batch install contract exactly: every spec's diff-patch deltas fold in input
/// order first, then every spec's low-rank residuals install in input order. A file containing no
/// recognized targets is an error. A wholly unsupported diff-patch file is reported as
/// unapplied without failing the load when another file in the same batch applies; the batch only
/// fails the zero-match guard when nothing across the entire batch lands.
pub fn apply_adapters_strict_with_diff_patch_reported(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
    model: &str,
) -> Result<Vec<ApplyReport>> {
    let diff_reports = fold_diff_patch_adapters_reported(host, specs)?;
    let skipped: Vec<&str> = diff_reports
        .iter()
        .flat_map(|report| report.skipped.iter().map(String::as_str))
        .collect();
    if !skipped.is_empty() {
        eprintln!(
            "{model} adapters: {} diff-patch target(s) skipped (shape-incompatible / a weight `.diff` \
             on a packed Linear / no base bias — coupled parts dropped, never half-applied): {:?}",
            skipped.len(),
            skipped
        );
    }
    let unmatched: Vec<&str> = diff_reports
        .iter()
        .flat_map(|report| report.unmatched.iter().map(String::as_str))
        .collect();
    if !unmatched.is_empty() {
        eprintln!(
            "{model} adapters: {} diff-patch target(s) matched no module, skipped: {:?}",
            unmatched.len(),
            unmatched
        );
    }

    let mut reports = apply_adapter_specs_autoprefix_reported(host, specs, None)?;
    debug_assert_eq!(reports.len(), diff_reports.len());
    for (report, diff) in reports.iter_mut().zip(diff_reports) {
        // Diff-patch deltas that resolved count toward the total install, so the returned report is
        // truthful. A scale-0 delta is included for the same reason the low-rank pass counts a scale-0
        // adapter as applied: the target matched and was accepted, it is simply inert.
        report.applied += diff.folded + diff.disabled;
        // Everything that did NOT land, carried to the provider so a partial install can reach the
        // user with its originating file intact.
        report.diff_patch_unapplied = diff.skipped;
        report.diff_patch_unapplied.extend(diff.unmatched);
    }

    for (spec, report) in specs.iter().zip(&reports) {
        validate_strict_spec_report(model, spec, report, true)?;
    }
    let applied: usize = reports.iter().map(|report| report.applied).sum();
    if !specs.is_empty() && applied == 0 {
        return Err(format!(
            "{model} adapters: no target modules matched across {} adapter file(s) — check the \
             format/prefix (expected diffusers/peft LoRA, kohya `lora_unet_` LoRA, BFL/ComfyUI \
             fused→split LoRA — for a host with a BFL surface — LoKr keys, or a ComfyUI/lightx2v \
             `<module>.diff`/`.diff_b` diff-patch)",
            specs.len()
        )
        .into());
    }
    Ok(reports)
}

fn specs_contain_non_commutative(specs: &[AdapterSpec]) -> Result<bool> {
    for spec in specs {
        let headers = wmeta::safetensors_path_tensor_headers(&spec.path)?;
        let meta = wmeta::safetensors_file_metadata(&spec.path)?;
        let kind = classify_adapter_weight_kind(
            headers.iter().map(|h| h.name.as_str()),
            Some(&meta),
            spec.kind,
        );
        if kind.is_non_commutative() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Core of [`apply_adapters_strict`]. Ordered folds and ordinary residuals enforce the
/// same per-file strictness.
fn apply_adapters_strict_inner(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
    model: &str,
) -> Result<ApplyReport> {
    if !specs.is_empty() && specs_contain_non_commutative(specs)? {
        let surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                model,
                "transformer",
                gen_core::adapter_routing::families::standard_dit_alias_table(
                    model,
                    &["lora_unet_", "lora_transformer_"],
                ),
                true,
            ));
        let (_plan, report) = apply_adapters_with_policy(host, &surface, model, specs, false)?;
        return Ok(report);
    }
    let mut combined = ApplyReport::default();
    for report in apply_adapter_specs_autoprefix_reported(host, specs, Some(model))? {
        combined.applied += report.applied;
    }
    Ok(combined)
}

/// Every requested file must contribute a matched target. The diff-patch-aware API additionally
/// permits explicitly reported unsupported deltas if another file contributes.
fn validate_strict_spec_report(
    model: &str,
    spec: &AdapterSpec,
    report: &ApplyReport,
    allow_reported_diff_patch: bool,
) -> Result<()> {
    if !report.unmatched_paths.is_empty() {
        return Err(format!(
            "{model} adapters: {} adapter target(s) in {} matched no module: {:?}",
            report.unmatched_paths.len(),
            spec.path.display(),
            report.unmatched_paths
        )
        .into());
    }
    if report.applied == 0 && (!allow_reported_diff_patch || report.diff_patch_unapplied.is_empty())
    {
        return Err(format!(
            "{model} adapters: no target modules matched in {} — check the adapter format and prefix",
            spec.path.display()
        )
        .into());
    }
    Ok(())
}

/// Expand pure-data [`AdapterAliasTable`] BFL/ComfyUI rules into concrete [`BflTarget`] entries
/// for a host with known block counts (`WGT-3`), replacing hand-written per-block BFL target loops
/// in family crates such as FLUX.1 and FLUX.2.
pub fn bfl_targets_from_alias_table(
    table: &AdapterAliasTable,
    block_counts: &[(&str, usize)],
    dotted_block_prefixes: &[&str],
    dotted_global_prefixes: &[&str],
    include_peft_ab_spellings: bool,
) -> Vec<BflTarget> {
    let mut grouped: BTreeMap<String, BflTarget> = BTreeMap::new();
    let push_spellings = |target: &mut BflTarget, stem: &str, is_kohya: bool| {
        let push_unique = |vec: &mut Vec<String>, key: String| {
            if !vec.contains(&key) {
                vec.push(key);
            }
        };
        push_unique(&mut target.up_keys, format!("{stem}.lora_up.weight"));
        push_unique(&mut target.down_keys, format!("{stem}.lora_down.weight"));
        if include_peft_ab_spellings && !is_kohya {
            push_unique(&mut target.up_keys, format!("{stem}.lora_B.weight"));
            push_unique(&mut target.down_keys, format!("{stem}.lora_A.weight"));
        }
        push_unique(&mut target.alpha_keys, format!("{stem}.alpha"));
    };

    for rule in &table.rules {
        match rule {
            AdapterAliasRule::ReplaceExact { from, to } => {
                if from.starts_with("lora_unet_") {
                    continue;
                }
                for &prefix in dotted_global_prefixes {
                    let entry = grouped.entry(to.clone()).or_insert_with(|| BflTarget {
                        target_path: to.clone(),
                        up_keys: Vec::new(),
                        down_keys: Vec::new(),
                        alpha_keys: Vec::new(),
                        up_slice: None,
                        down_slice: None,
                    });
                    push_spellings(entry, &format!("{prefix}{from}"), false);
                }
            }
            AdapterAliasRule::IndexedBlockAlias {
                source_template,
                outputs,
            } => {
                let is_kohya = source_template.starts_with("lora_unet_");
                let Some((_, count)) = block_counts
                    .iter()
                    .find(|(prefix, _)| source_template.contains(prefix))
                else {
                    continue;
                };
                for idx in 0..*count {
                    let idx_str = idx.to_string();
                    let raw_stem = source_template.replace("{i}", &idx_str);
                    for out in outputs {
                        let target_path = out.target_module.replace("{i}", &idx_str);
                        let up_slice = out
                            .up_slice
                            .as_ref()
                            .and_then(|s| super::LoraRowSlice::from_canonical(s).ok());
                        let down_slice = out
                            .down_slice
                            .as_ref()
                            .and_then(|s| super::LoraRowSlice::from_canonical(s).ok());
                        let entry =
                            grouped
                                .entry(target_path.clone())
                                .or_insert_with(|| BflTarget {
                                    target_path,
                                    up_keys: Vec::new(),
                                    down_keys: Vec::new(),
                                    alpha_keys: Vec::new(),
                                    up_slice,
                                    down_slice,
                                });
                        if is_kohya {
                            push_spellings(entry, &raw_stem, true);
                        } else {
                            for &prefix in dotted_block_prefixes {
                                push_spellings(entry, &format!("{prefix}{raw_stem}"), false);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    grouped.into_values().collect()
}

/// Swap the two equal halves along axis 0 of a 1-D or 2-D adapter factor (e.g. ComfyUI MiniMax-H3
/// `mlp.fc1` `[gate | value]` ↔ `[value | gate]`).
fn swap_leading_halves(t: &Array) -> Result<Array> {
    let n = t.shape().first().copied().unwrap_or(0);
    if n <= 0 || n % 2 != 0 {
        return Err(Error::Msg(format!(
            "adapter half_swap requires positive even leading axis, got shape {:?}",
            t.shape()
        )));
    }
    let half = n / 2;
    let (first, second) = if t.shape().len() == 1 {
        (t.try_index(0..half)?, t.try_index(half..n)?)
    } else {
        (t.try_index((0..half, ..))?, t.try_index((half..n, ..))?)
    };
    Ok(concatenate_axis(&[&second, &first], 0)?)
}

/// Apply `up_slice`, `down_slice` (including ComfyUI block-diagonal `up` column slice +
/// `alpha_divisor`), and `half_swap` for one [`ResolvedAdapterTarget`].
fn slice_and_orient_lora_factors(
    down: &Array,
    up: &Array,
    magnitude: Option<&Array>,
    alpha: Option<f32>,
    target: &ResolvedAdapterTarget,
) -> Result<(Array, Array, Option<Array>, Option<f32>)> {
    let mut up_out = match &target.up_slice {
        Some(slice) => apply_adapter_row_slice(up, slice)?,
        None => up.clone(),
    };
    let mut mag_out = match (magnitude, &target.up_slice) {
        (Some(m), Some(slice)) => Some(apply_adapter_row_slice(m, slice)?),
        (Some(m), None) => Some(m.clone()),
        (None, _) => None,
    };

    let orig_down_rank = usize::try_from(down.shape().first().copied().unwrap_or(0)).unwrap_or(0);
    let orig_up_rank = usize::try_from(up_out.shape().get(1).copied().unwrap_or(0)).unwrap_or(0);
    let mut alpha_out = alpha;
    let down_out = match &target.down_slice {
        Some(AdapterRowSlice::EqualChunkIfDivisible { count, index }) => {
            if *count > 0 && orig_down_rank.is_multiple_of(*count) {
                let sub_rank = orig_down_rank / *count;
                if orig_up_rank == sub_rank {
                    // BFL split-down: `down` is `[count*r, in]`, `up` is `[out, r]`.
                    apply_adapter_row_slice(
                        down,
                        &AdapterRowSlice::EqualChunk {
                            count: *count,
                            index: *index,
                        },
                    )?
                } else if orig_up_rank == orig_down_rank && target.alpha_divisor == Some(*count) {
                    // ComfyUI block-diagonal QKV (e.g. MiniMax-H3 `attn.qkv_proj`):
                    // `down` is `[count*r, in]`, `up` is `[count*out, count*r]`.
                    let start = i32::try_from(*index * sub_rank)
                        .map_err(|_| Error::Msg("down_slice rank start exceeds i32".into()))?;
                    let end = i32::try_from((*index + 1) * sub_rank)
                        .map_err(|_| Error::Msg("down_slice rank end exceeds i32".into()))?;
                    up_out = up_out.try_index((.., start..end))?;
                    alpha_out = alpha_out.map(|a| a / (*count as f32));
                    apply_adapter_row_slice(
                        down,
                        &AdapterRowSlice::EqualChunk {
                            count: *count,
                            index: *index,
                        },
                    )?
                } else {
                    // Shared `down`: keep unsliced and do not divide alpha.
                    down.clone()
                }
            } else {
                down.clone()
            }
        }
        Some(other) => {
            if let Some(div) = target.alpha_divisor.filter(|&d| d > 0) {
                alpha_out = alpha_out.map(|a| a / (div as f32));
            }
            apply_adapter_row_slice(down, other)?
        }
        None => {
            if let Some(div) = target.alpha_divisor.filter(|&d| d > 0) {
                alpha_out = alpha_out.map(|a| a / (div as f32));
            }
            down.clone()
        }
    };

    if target.half_swap {
        up_out = swap_leading_halves(&up_out)?;
        if let Some(m) = mag_out {
            mag_out = Some(swap_leading_halves(&m)?);
        }
    }

    Ok((down_out, up_out, mag_out, alpha_out))
}

fn before_ordered_fold(
    host: &impl AdaptableHost,
    path: &str,
    diff_patch: bool,
) -> Result<Option<&'static str>> {
    let Some((label, scratch)) = host.ordered_fold_scratch(path, diff_patch) else {
        return Ok(None);
    };
    crate::ios_quantum::before(label, scratch)?;
    Ok(Some(label))
}

fn finish_ordered_fold(
    host: &mut impl AdaptableHost,
    guarded: Option<&'static str>,
    paths: &[&str],
    (include_weight, include_bias): (bool, bool),
) -> Result<()> {
    let Some(label) = guarded else {
        return Ok(());
    };
    let mut outputs = Vec::new();
    for path in paths {
        let segs: Vec<_> = path.split('.').collect();
        if let Some(linear) = host.adaptable_mut(&segs) {
            if let Some((weight, bias)) = linear.dense_weight() {
                if include_weight {
                    outputs.push(weight.clone());
                }
                if include_bias {
                    outputs.extend(bias.cloned());
                }
            }
        } else if let Some(conv) = host.adaptable_conv_mut(&segs) {
            if include_weight {
                outputs.push(conv.weight().clone());
            }
        }
    }
    let refs: Vec<_> = outputs.iter().collect();
    crate::ios_quantum::finish(label, &refs)
}

/// Install a magnitude-free convolution-shaped LoRA. SDXL represents pointwise shortcuts
/// as Linear modules; share that fallback between plain LoRA and mixed DoRA checkpoints.
#[allow(clippy::too_many_arguments)]
fn apply_conv_lora_canonical(
    host: &mut impl AdaptableHost,
    path: &str,
    down: &Array,
    up: &Array,
    raw_alpha: Option<f32>,
    scale: f32,
    pass_scales: Option<&[f32]>,
    fold_into_dense: bool,
) -> Result<bool> {
    let segs: Vec<&str> = path.split('.').collect();
    let factor_rank = down.shape().first().copied().unwrap_or(0);
    validate_lora_alpha_rank(path, factor_rank)?;
    let rank = factor_rank as f32;
    let alpha = raw_alpha.unwrap_or(rank);
    let guarded = if fold_into_dense {
        before_ordered_fold(host, path, false)?
    } else {
        None
    };
    if let Some(conv) = host.adaptable_conv_mut(&segs) {
        let delta = conv_lora_delta(down, up, alpha, rank, scale)?;
        conv.merge_conv_delta(&delta)?;
        finish_ordered_fold(host, guarded, &[path], (true, false))?;
        return Ok(true);
    }
    if down.shape()[2..4] != [1, 1] || up.shape()[2..4] != [1, 1] {
        return Ok(false);
    }
    let Some(linear) = host.adaptable_mut(&segs) else {
        return Ok(false);
    };
    let down = down.reshape(&[down.shape()[0], down.shape()[1]])?;
    let up = up.reshape(&[up.shape()[0], up.shape()[1]])?;
    if fold_into_dense {
        linear.fold_dense_ordered(&[OrderedFoldOp::Lora {
            down,
            up,
            alpha,
            scale,
        }])?;
    } else {
        let a = down.t();
        let b = up.t().multiply(Array::from_slice(&[alpha / rank], &[1]))?;
        if let Some(ps) = pass_scales.filter(|ps| !ps.is_empty()) {
            linear.push_lora_per_pass(a, b, ps.to_vec());
        } else {
            linear.push(Adapter::Lora { a, b, scale });
        }
    }
    finish_ordered_fold(host, guarded, &[path], (true, false))?;
    Ok(true)
}

/// Apply a LoRA file resolved through [`CanonicalAdapterRouter`] (honoring `up_slice`,
/// `down_slice`, `half_swap`, and `alpha_divisor`), either folding directly into dense weights
/// (`fold_into_dense == true`, preserving strict order for mixed `[LoRA, DoRA/BoRA]` stacks and
/// `FusedMerge` plans) or installing live forward-time residuals (`fold_into_dense == false`,
/// honoring `ForwardResidual` plans and runtime `pass_scales`).
fn apply_lora_canonical(
    host: &mut impl AdaptableHost,
    w: &Weights,
    scale: f32,
    pass_scales: Option<&[f32]>,
    router: &CanonicalAdapterRouter,
    fold_into_dense: bool,
) -> Result<ApplyReport> {
    struct CanonicalLoraGroup {
        down: Option<(Array, String)>,
        up: Option<Array>,
        alpha: Option<f32>,
        target: ResolvedAdapterTarget,
    }
    let mut groups: BTreeMap<String, CanonicalLoraGroup> = BTreeMap::new();
    let mut claimed: BTreeMap<(String, LoraFactorRole), String> = BTreeMap::new();
    let mut report = ApplyReport::default();

    for key in w.keys().map(str::to_string).collect::<Vec<_>>() {
        let Some((stem, role)) = split_adapter_key(&key) else {
            continue;
        };
        let resolution = router.resolve_stem(stem);
        if !matches!(
            role,
            AdapterFactorRole::Down | AdapterFactorRole::Up | AdapterFactorRole::Alpha
        ) {
            continue;
        }
        let targets = match resolution {
            AdapterResolution::Foreign => continue,
            AdapterResolution::Unmatched => {
                report.unmatched_paths.push(key);
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        let tensor = w.require(&key)?;
        for target in targets {
            let path = target.canonical_module.clone();
            match role {
                AdapterFactorRole::Down => {
                    claim_lora_factor(&mut claimed, &path, LoraFactorRole::Down, &key)?;
                    let entry = groups.entry(path).or_insert_with(|| CanonicalLoraGroup {
                        down: None,
                        up: None,
                        alpha: None,
                        target: target.clone(),
                    });
                    entry.down = Some((tensor.clone(), stem.to_owned()));
                }
                AdapterFactorRole::Up => {
                    claim_lora_factor(&mut claimed, &path, LoraFactorRole::Up, &key)?;
                    let entry = groups.entry(path).or_insert_with(|| CanonicalLoraGroup {
                        down: None,
                        up: None,
                        alpha: None,
                        target: target.clone(),
                    });
                    entry.up = Some(tensor.clone());
                }
                AdapterFactorRole::Alpha => {
                    if let Some(new) = scalar_alpha(tensor)? {
                        let entry =
                            groups
                                .entry(path.clone())
                                .or_insert_with(|| CanonicalLoraGroup {
                                    down: None,
                                    up: None,
                                    alpha: None,
                                    target: target.clone(),
                                });
                        match entry.alpha {
                            Some(existing) if existing != new => {
                                return Err(Error::Msg(format!(
                                    "LoRA alpha conflict for `{path}`: {existing} vs {new}"
                                )));
                            }
                            _ => entry.alpha = Some(new),
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let cfg = wmeta::LoraAdapterMeta::from_metadata(w.metadata(wmeta::LORA_ADAPTER_METADATA_KEY));
    for (path, parts) in groups {
        let (Some((raw_down, source_path)), Some(raw_up)) = (parts.down, parts.up) else {
            continue;
        };
        let (cfg_alpha, cfg_rank) = cfg
            .as_ref()
            .map_or((None, None), |m| m.effective(&source_path));
        validate_peft_factor_rank(
            &path,
            raw_down.shape().first().copied().unwrap_or(0),
            cfg_rank,
        )?;
        let raw_alpha = parts.alpha.or(cfg_alpha);
        let segs: Vec<&str> = path.split('.').collect();
        if raw_down.shape().len() == 4 && raw_up.shape().len() == 4 {
            if apply_conv_lora_canonical(
                host,
                &path,
                &raw_down,
                &raw_up,
                raw_alpha,
                scale,
                pass_scales,
                fold_into_dense,
            )? {
                report.applied += 1;
            } else {
                report.unmatched_paths.push(path);
            }
            continue;
        }
        validate_lora_shapes(&path, raw_down.shape(), raw_up.shape())?;
        let (down, up, _, alpha_opt) =
            slice_and_orient_lora_factors(&raw_down, &raw_up, None, raw_alpha, &parts.target)?;
        let guarded = if fold_into_dense {
            before_ordered_fold(host, &path, false)?
        } else {
            None
        };
        let Some(linear) = host.adaptable_mut(&segs) else {
            report.unmatched_paths.push(path);
            continue;
        };
        let factor_rank_i32 = down.shape().first().copied().unwrap_or(0);
        if fold_into_dense {
            validate_lora_alpha_rank(&path, factor_rank_i32)?;
            let alpha = alpha_opt.unwrap_or(factor_rank_i32 as f32);
            linear.fold_dense_ordered(&[OrderedFoldOp::Lora {
                down,
                up,
                alpha,
                scale,
            }])?;
        } else {
            let a = down.t();
            let mut b = up.t();
            if let Some(alpha) = alpha_opt {
                validate_lora_alpha_rank(&path, factor_rank_i32)?;
                let rank = factor_rank_i32 as f32;
                b = b.multiply(Array::from_slice(&[alpha / rank], &[1]))?;
            }
            if let Some(ps) = pass_scales.filter(|ps| !ps.is_empty()) {
                linear.push_lora_per_pass(a, b, ps.to_vec());
            } else {
                linear.push(Adapter::Lora { a, b, scale });
            }
        }
        finish_ordered_fold(host, guarded, &[&path], (true, false))?;
        report.applied += 1;
    }
    Ok(report)
}

/// Fold a PEFT or third-party LyCORIS LoKr file into dense [`AdaptableLinear`](super::AdaptableLinear) targets via
/// [`CanonicalAdapterRouter`] in strict ordered-fold mode.
fn fold_lokr_canonical(
    host: &mut impl AdaptableHost,
    w: &Weights,
    scale: f32,
    router: &CanonicalAdapterRouter,
) -> Result<ApplyReport> {
    let mut report = ApplyReport::default();
    let peft_stamped = is_lokr(w);
    let (peft_rank, peft_alpha) = if peft_stamped {
        wmeta::parse_rank_alpha(w.metadata("rank"), w.metadata("alpha"))
    } else {
        (1.0, 1.0)
    };
    let groups = parse_lokr_thirdparty(w)?;
    for (raw_stem, g) in groups {
        let targets = match router.resolve_stem(&raw_stem) {
            AdapterResolution::Foreign => continue,
            AdapterResolution::Unmatched => {
                report.unmatched_paths.push(raw_stem);
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        for target in targets {
            let segs: Vec<&str> = target.canonical_module.split('.').collect();
            let guarded = before_ordered_fold(host, &target.canonical_module, false)?;
            let Some(linear) = host.adaptable_mut(&segs) else {
                report.unmatched_paths.push(target.canonical_module);
                continue;
            };
            let base_shape = linear.base_shape();
            let mut delta = if let Some(slice) = &target.up_slice {
                // A fused target describes rows of the full Kronecker product even when either
                // matrix is stored as two factors. The stamp changes scaling, not geometry.
                let out_rows = match (&g.w1, &g.w1_a, &g.w2, &g.w2_a) {
                    (Some(w1), _, Some(w2), _) => w1.shape()[0] * w2.shape()[0],
                    (Some(w1), _, _, Some(w2a)) => w1.shape()[0] * w2a.shape()[0],
                    (_, Some(w1a), Some(w2), _) => w1a.shape()[0] * w2.shape()[0],
                    (_, Some(w1a), _, Some(w2a)) => w1a.shape()[0] * w2a.shape()[0],
                    _ => base_shape[0],
                };
                let raw_delta = if peft_stamped {
                    let s = peft_alpha / peft_rank;
                    reconstruct_lokr_delta_scaled(
                        s,
                        &[out_rows, base_shape[1]],
                        g.w1.as_ref(),
                        g.w1_a.as_ref(),
                        g.w1_b.as_ref(),
                        g.w2.as_ref(),
                        g.t2.as_ref(),
                        g.w2_a.as_ref(),
                        g.w2_b.as_ref(),
                        Dtype::Float32,
                    )?
                } else {
                    g.delta(&[out_rows, base_shape[1]], Dtype::Float32)?
                };
                apply_adapter_row_slice(&raw_delta, slice)?
            } else if peft_stamped {
                reconstruct_lokr_delta(
                    peft_alpha,
                    peft_rank,
                    &base_shape,
                    g.w1.as_ref(),
                    g.w1_a.as_ref(),
                    g.w1_b.as_ref(),
                    g.w2.as_ref(),
                    g.w2_a.as_ref(),
                    g.w2_b.as_ref(),
                    Dtype::Float32,
                )?
            } else {
                g.delta(&base_shape, Dtype::Float32)?
            };
            if target.half_swap {
                delta = swap_leading_halves(&delta)?;
            }
            linear.fold_dense_ordered(&[OrderedFoldOp::AdditiveDelta { delta, scale }])?;
            finish_ordered_fold(host, guarded, &[&target.canonical_module], (true, false))?;
            report.applied += 1;
        }
    }
    Ok(report)
}

/// Fold a third-party LyCORIS LoHa file into dense [`AdaptableLinear`](super::AdaptableLinear) targets via
/// [`CanonicalAdapterRouter`] in strict ordered-fold mode.
fn fold_loha_canonical(
    host: &mut impl AdaptableHost,
    w: &Weights,
    scale: f32,
    router: &CanonicalAdapterRouter,
) -> Result<ApplyReport> {
    let mut report = ApplyReport::default();
    let groups = parse_loha_thirdparty(w)?;
    for (raw_stem, g) in groups {
        let targets = match router.resolve_stem(&raw_stem) {
            AdapterResolution::Foreign => continue,
            AdapterResolution::Unmatched => {
                report.unmatched_paths.push(raw_stem);
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        for target in targets {
            let segs: Vec<&str> = target.canonical_module.split('.').collect();
            let guarded = before_ordered_fold(host, &target.canonical_module, false)?;
            let Some(linear) = host.adaptable_mut(&segs) else {
                report.unmatched_paths.push(target.canonical_module);
                continue;
            };
            let base_shape = linear.base_shape();
            let mut delta = if let Some(slice) = &target.up_slice {
                let out_rows = g.w1_a.as_ref().map_or(base_shape[0], |a| a.shape()[0]);
                let raw_delta = g.delta(&[out_rows, base_shape[1]], Dtype::Float32)?;
                apply_adapter_row_slice(&raw_delta, slice)?
            } else {
                g.delta(&base_shape, Dtype::Float32)?
            };
            if target.half_swap {
                delta = swap_leading_halves(&delta)?;
            }
            linear.fold_dense_ordered(&[OrderedFoldOp::AdditiveDelta { delta, scale }])?;
            finish_ordered_fold(host, guarded, &[&target.canonical_module], (true, false))?;
            report.applied += 1;
        }
    }
    Ok(report)
}

/// Fold a **DoRA** adapter file into dense [`AdaptableLinear`](super::AdaptableLinear) targets resolved via
/// [`CanonicalAdapterRouter`] (`WGT-3`). Non-commutative: preserves exact call order.
/// Plain-LoRA layers inside a mixed DoRA+LoRA checkpoint (carrying `down` + `up` without a
/// magnitude vector) fall back cleanly to [`OrderedFoldOp::Lora`].
pub fn apply_dora_weights(
    host: &mut impl AdaptableHost,
    w: &Weights,
    scale: f32,
    router: &CanonicalAdapterRouter,
) -> Result<ApplyReport> {
    struct DoraParts {
        down: Option<(Array, String)>,
        up: Option<Array>,
        magnitude: Option<Array>,
        alpha: Option<f32>,
        target: ResolvedAdapterTarget,
    }
    let mut groups: BTreeMap<String, DoraParts> = BTreeMap::new();
    let mut report = ApplyReport::default();

    for key in w.keys().map(str::to_string).collect::<Vec<_>>() {
        let Some((stem, role)) = split_adapter_key(&key) else {
            continue;
        };
        let resolution = router.resolve_stem(stem);
        let targets = match resolution {
            AdapterResolution::Foreign => continue,
            AdapterResolution::Unmatched => {
                report.unmatched_paths.push(key);
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        let tensor = w.require(&key)?;
        for target in targets {
            let path = target.canonical_module.clone();
            let parts = groups.entry(path).or_insert_with(|| DoraParts {
                down: None,
                up: None,
                magnitude: None,
                alpha: None,
                target: target.clone(),
            });
            match role {
                AdapterFactorRole::Down => parts.down = Some((tensor.clone(), stem.to_owned())),
                AdapterFactorRole::Up => parts.up = Some(tensor.clone()),
                AdapterFactorRole::DoraMagnitude => parts.magnitude = Some(tensor.clone()),
                AdapterFactorRole::Alpha => {
                    if let Some(a) = scalar_alpha(tensor)? {
                        parts.alpha = Some(a);
                    }
                }
                _ => {}
            }
        }
    }

    let cfg = wmeta::LoraAdapterMeta::from_metadata(w.metadata(wmeta::LORA_ADAPTER_METADATA_KEY));
    for (path, parts) in groups {
        let (Some((raw_down, source_path)), Some(raw_up)) = (parts.down, parts.up) else {
            report.unmatched_paths.push(path);
            continue;
        };
        let (cfg_alpha, cfg_rank) = cfg
            .as_ref()
            .map_or((None, None), |m| m.effective(&source_path));
        validate_peft_factor_rank(
            &path,
            raw_down.shape().first().copied().unwrap_or(0),
            cfg_rank,
        )?;
        let segs: Vec<&str> = path.split('.').collect();
        if parts.magnitude.is_none() && raw_down.shape().len() == 4 && raw_up.shape().len() == 4 {
            if apply_conv_lora_canonical(
                host,
                &path,
                &raw_down,
                &raw_up,
                parts.alpha.or(cfg_alpha),
                scale,
                None,
                true,
            )? {
                report.applied += 1;
            } else {
                report.unmatched_paths.push(path);
            }
            continue;
        }
        let (down, up, magnitude, alpha_opt) = slice_and_orient_lora_factors(
            &raw_down,
            &raw_up,
            parts.magnitude.as_ref(),
            parts.alpha.or(cfg_alpha),
            &parts.target,
        )?;
        let alpha = alpha_opt.unwrap_or(down.shape().first().copied().unwrap_or(0) as f32);
        let guarded = before_ordered_fold(host, &path, false)?;
        let Some(linear) = host.adaptable_mut(&segs) else {
            report.unmatched_paths.push(path);
            continue;
        };
        let op = match magnitude {
            Some(magnitude) => OrderedFoldOp::Dora {
                down,
                up,
                magnitude,
                alpha,
                scale,
                eps: DEFAULT_DORA_EPS,
            },
            None => OrderedFoldOp::Lora {
                down,
                up,
                alpha,
                scale,
            },
        };
        linear.fold_dense_ordered(&[op])?;
        finish_ordered_fold(host, guarded, &[&path], (true, false))?;
        report.applied += 1;
    }
    Ok(report)
}

/// Fold a BoRA rotation over the reconstructed source projection. A fused source can mix output
/// rows across multiple destinations; applying its rotation independently to each destination
/// would change the model. Retain the exact slice of the folded source for replay on the same
/// checkpoint, then let subsequent adapters operate on the newly folded rows in file order.
fn fold_bora_targets(
    host: &mut impl AdaptableHost,
    targets: &[ResolvedAdapterTarget],
    op: OrderedFoldOp,
) -> Result<bool> {
    if targets.len() == 1 && targets[0].up_slice.is_none() && !targets[0].half_swap {
        let path: Vec<_> = targets[0].canonical_module.split('.').collect();
        let Some(linear) = host.adaptable_mut(&path) else {
            return Ok(false);
        };
        linear.fold_dense_ordered(&[op])?;
        return Ok(true);
    }

    let mut projections = Vec::with_capacity(targets.len());
    let mut total_rows = 0usize;
    for target in targets {
        let path: Vec<_> = target.canonical_module.split('.').collect();
        let Some(linear) = host.adaptable_mut(&path) else {
            return Ok(false);
        };
        let (weight, _) = linear.dense_weight().ok_or_else(|| {
            Error::Msg(format!(
                "BoRA: fused target {} has a packed base",
                target.canonical_module
            ))
        })?;
        let rows = usize::try_from(weight.shape()[0])
            .map_err(|_| Error::Msg("BoRA: invalid fused target rows".into()))?;
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| Error::Msg("BoRA: fused row count overflow".into()))?;
        let weight = if target.half_swap {
            swap_leading_halves(weight)?
        } else {
            weight.clone()
        };
        projections.push((target, weight, rows));
    }
    let mut rows = Vec::with_capacity(projections.len());
    for (target, weight, count) in projections {
        let (start, len) = match &target.up_slice {
            Some(slice) => slice
                .resolve_bounds(total_rows)
                .map_err(|error| Error::Msg(error.to_string()))?
                .ok_or_else(|| Error::Msg("BoRA: fused row slice is ambiguous".into()))?,
            None if targets.len() == 1 => (0, total_rows),
            None => {
                return Err(Error::Msg(
                    "BoRA: fused target is missing its output row slice".into(),
                ))
            }
        };
        if len != count {
            return Err(Error::Msg(
                "BoRA: fused row slice does not match target width".into(),
            ));
        }
        rows.push((start, target, weight, len));
    }
    rows.sort_by_key(|(start, _, _, _)| *start);
    let mut next = 0usize;
    for (start, _, _, len) in &rows {
        if *start != next {
            return Err(Error::Msg(
                "BoRA: fused row slices do not partition the source".into(),
            ));
        }
        next += *len;
    }
    if next != total_rows {
        return Err(Error::Msg(
            "BoRA: fused row slices do not cover the source".into(),
        ));
    }
    let weights: Vec<_> = rows.iter().map(|(_, _, weight, _)| weight).collect();
    if weights
        .windows(2)
        .any(|pair| pair[0].dtype() != pair[1].dtype() || pair[0].shape()[1] != pair[1].shape()[1])
    {
        return Err(Error::Msg(
            "BoRA: fused base weights have incompatible layouts".into(),
        ));
    }
    let fused = concatenate_axis(&weights, 0)?;
    let folded = super::fold_ordered_adapters(&fused, &[op])?;
    // Build every resulting slice before changing any of the target weights.
    let updates = rows
        .into_iter()
        .map(|(start, target, _, len)| {
            let start = i32::try_from(start)
                .map_err(|_| Error::Msg("BoRA: row offset exceeds i32".into()))?;
            let end = start
                .checked_add(
                    i32::try_from(len)
                        .map_err(|_| Error::Msg("BoRA: row length exceeds i32".into()))?,
                )
                .ok_or_else(|| Error::Msg("BoRA: row end exceeds i32".into()))?;
            let weight = folded.try_index((start..end, ..))?;
            let weight = if target.half_swap {
                swap_leading_halves(&weight)?
            } else {
                weight
            };
            Ok((target, weight))
        })
        .collect::<Result<Vec<_>>>()?;
    for (target, weight) in updates {
        let path: Vec<_> = target.canonical_module.split('.').collect();
        let linear = host
            .adaptable_mut(&path)
            .ok_or_else(|| Error::Msg("BoRA: fused destination disappeared".into()))?;
        linear.fold_dense_ordered(&[OrderedFoldOp::FusedBoraRows { weight }])?;
    }
    Ok(true)
}

/// Fold a **BoRA** adapter file into dense [`AdaptableLinear`](super::AdaptableLinear) targets resolved via
/// [`CanonicalAdapterRouter`] (`WGT-3`). Non-commutative: preserves exact call order.
pub fn apply_bora_weights(
    host: &mut impl AdaptableHost,
    w: &Weights,
    scale: f32,
    router: &CanonicalAdapterRouter,
) -> Result<ApplyReport> {
    #[derive(Default)]
    struct BoraParts {
        blocks: Option<Array>,
        bora_a: Option<Array>,
        bora_b: Option<Array>,
        local_scale: Option<f32>,
        targets: Vec<ResolvedAdapterTarget>,
    }
    let mut groups: BTreeMap<Vec<String>, BoraParts> = BTreeMap::new();
    let mut report = ApplyReport::default();

    for key in w.keys().map(str::to_string).collect::<Vec<_>>() {
        let Some((role, resolution)) = router.resolve_key(&key) else {
            continue;
        };
        let targets = match resolution {
            AdapterResolution::Foreign => continue,
            AdapterResolution::Unmatched => {
                report.unmatched_paths.push(key);
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        let tensor = w.require(&key)?;
        let target_groups = if targets.iter().any(|target| target.up_slice.is_some()) {
            vec![targets]
        } else {
            targets.into_iter().map(|target| vec![target]).collect()
        };
        for targets in target_groups {
            let paths = targets
                .iter()
                .map(|target| target.canonical_module.clone())
                .collect::<Vec<_>>();
            let parts = groups.entry(paths).or_insert_with(|| BoraParts {
                targets,
                ..Default::default()
            });
            match role {
                AdapterFactorRole::BoraBlock => parts.blocks = Some(tensor.clone()),
                AdapterFactorRole::BoraA => parts.bora_a = Some(tensor.clone()),
                AdapterFactorRole::BoraB => parts.bora_b = Some(tensor.clone()),
                AdapterFactorRole::BoraScale => {
                    parts.local_scale = scalar_alpha(tensor)?;
                }
                _ => {}
            }
        }
    }

    for (paths, parts) in groups {
        let eff_scale = scale * parts.local_scale.unwrap_or(1.0);
        let op = match (parts.blocks, parts.bora_a, parts.bora_b) {
            (Some(blocks), _, _) => OrderedFoldOp::Bora {
                blocks,
                scale: eff_scale,
            },
            (None, Some(bora_a), Some(bora_b)) => OrderedFoldOp::BoraLowRank {
                bora_a,
                bora_b,
                scale: eff_scale,
            },
            _ => {
                report.unmatched_paths.extend(paths);
                continue;
            }
        };
        let destinations: Vec<_> = paths.iter().map(String::as_str).collect();
        let guarded = before_ordered_fold(host, destinations[0], false)?;
        if fold_bora_targets(host, &parts.targets, op)? {
            finish_ordered_fold(host, guarded, &destinations, (true, false))?;
            report.applied += paths.len();
        } else {
            report.unmatched_paths.extend(paths);
        }
    }
    Ok(report)
}

/// Inspect adapter headers (without reading tensor payloads) and enforce [`AdapterSurface`]
/// install policy via [`resolve_adapter_install_policy`] (`WGT-3`, `DEC-13`).
pub fn enforce_adapter_install_policy(
    surface: &AdapterSurface,
    route_id: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
) -> Result<AdapterInstallPlan> {
    enforce_adapter_install_policy_with_moe(
        surface,
        route_id,
        specs,
        needs_runtime_scales,
        None,
        None,
    )
}

/// MoE-aware form of [`enforce_adapter_install_policy`], honoring [`gen_core::MoeExpert`]
/// filtering and [`gen_core::ExpertAdapterOrder`].
pub fn enforce_adapter_install_policy_with_moe(
    surface: &AdapterSurface,
    route_id: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
    moe_expert: Option<gen_core::MoeExpert>,
    expert_order: Option<gen_core::ExpertAdapterOrder>,
) -> Result<AdapterInstallPlan> {
    let mut detected_kinds = Vec::with_capacity(specs.len());
    for spec in specs {
        let headers = wmeta::safetensors_path_tensor_headers(&spec.path)?;
        let meta = wmeta::safetensors_file_metadata(&spec.path)?;
        let kind = classify_adapter_weight_kind(
            headers.iter().map(|h| h.name.as_str()),
            Some(&meta),
            spec.kind,
        );
        detected_kinds.push(kind);
    }
    let mut request =
        AdapterInstallRequest::from_specs(route_id, specs, &detected_kinds, needs_runtime_scales);
    if let Some(expert) = moe_expert {
        request = request.with_moe_expert(
            expert,
            expert_order.unwrap_or(gen_core::ExpertAdapterOrder::Request),
        );
    } else if let Some(order) = expert_order {
        request.expert_order = Some(order);
    }
    resolve_adapter_install_policy(surface, &request)
        .map_err(|err| Error::from(gen_core::Error::from(err)))
}

/// Inspect headers of `specs`, enforce [`AdapterSurface`] install policy via
/// [`resolve_adapter_install_policy`] (`WGT-3`, `DEC-13`), and apply adapters in deterministic
/// [`gen_core::OrderedAdapterFold`] order (routing `DoRA` / `BoRA` through ordered dense folds and
/// `LoRA` / `LoKr` / `LoHa` / `DiffPatch` through the shared MLX loader).
pub fn apply_adapters_with_policy(
    host: &mut impl AdaptableHost,
    surface: &AdapterSurface,
    route_id: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
) -> Result<(AdapterInstallPlan, ApplyReport)> {
    let plan = enforce_adapter_install_policy(surface, route_id, specs, needs_runtime_scales)?;

    let mut combined = ApplyReport::default();
    if plan.ordered_fold.steps.is_empty() {
        return Ok((plan, combined));
    }

    let host_surface = CanonicalAdapterSurface::from_module_paths(
        route_id,
        surface
            .routing
            .as_ref()
            .map_or("transformer", |r| r.target_component.as_str()),
        host.adaptable_paths(),
        false,
    );
    let alias_table = surface
        .routing
        .as_ref()
        .map(|r| r.alias_table.clone())
        .unwrap_or_else(|| {
            gen_core::adapter_routing::families::standard_dit_alias_table(
                route_id,
                &["lora_unet_", "lora_transformer_"],
            )
        });
    let router = CanonicalAdapterRouter::new(host_surface, alias_table, false);
    let mut tables = HostTables::default();
    let fold_into_dense = plan.ordered_fold.requires_strict_order
        || plan.effective_policy == AdapterInstallPolicy::FusedMerge;

    for step in &plan.ordered_fold.steps {
        let spec = &specs[step.request_slot];
        crate::ios_quantum::before_load(ADAPTER_LOAD_QUANTUM, std::slice::from_ref(&spec.path))?;
        if fold_into_dense {
            host.prepare_ordered_adapter(&spec.path, step.weight_kind, step.scale, &router)?;
        }
        let w = Weights::from_file(&spec.path)?;
        let report = match step.weight_kind {
            AdapterWeightKind::Dora => apply_dora_weights(host, &w, step.scale, &router)?,
            AdapterWeightKind::Bora => apply_bora_weights(host, &w, step.scale, &router)?,
            AdapterWeightKind::DiffPatch => {
                let diff = fold_diff_patch_adapters(host, std::slice::from_ref(spec))?;
                ApplyReport {
                    applied: diff.folded + diff.disabled,
                    unmatched_paths: diff.unmatched,
                    diff_patch_unapplied: diff.skipped,
                }
            }
            AdapterWeightKind::Lora => {
                if spec.kind == AdapterKind::Lora && is_lokr(&w) {
                    return Err(format!(
                        "adapter {} declared Lora but its metadata says networkType=lokr",
                        spec.path.display()
                    )
                    .into());
                }
                if spec.kind == AdapterKind::Lokr {
                    return Err(format!(
                        "adapter {} declared Lokr but carries no lokr_* factors or networkType=lokr",
                        spec.path.display()
                    )
                    .into());
                }
                let pass_scales = spec.pass_scales.as_deref().filter(|ps| !ps.is_empty());
                let mut rep = apply_lora_canonical(
                    host,
                    &w,
                    step.scale,
                    pass_scales,
                    &router,
                    fold_into_dense,
                )?;
                if keys_contain_diff_patch(w.keys()) {
                    let diff = fold_diff_patch_adapters(host, std::slice::from_ref(spec))?;
                    rep.applied += diff.folded + diff.disabled;
                    rep.diff_patch_unapplied.extend(diff.skipped);
                    rep.diff_patch_unapplied.extend(diff.unmatched);
                }
                rep
            }
            AdapterWeightKind::Lokr => {
                if spec.kind == AdapterKind::Lora && is_lokr(&w) {
                    return Err(format!(
                        "adapter {} declared Lora but its metadata says networkType=lokr",
                        spec.path.display()
                    )
                    .into());
                }
                if fold_into_dense {
                    fold_lokr_canonical(host, &w, step.scale, &router)?
                } else {
                    apply_loaded_adapter(host, &mut tables, &w, spec, step.scale)?
                }
            }
            AdapterWeightKind::Loha => {
                if fold_into_dense {
                    fold_loha_canonical(host, &w, step.scale, &router)?
                } else {
                    apply_loaded_adapter(host, &mut tables, &w, spec, step.scale)?
                }
            }
        };
        w.materialize_accessed()?;
        validate_strict_spec_report(route_id, spec, &report, true)?;
        combined.applied += report.applied;
        combined.unmatched_paths.extend(report.unmatched_paths);
        combined
            .diff_patch_unapplied
            .extend(report.diff_patch_unapplied);
    }

    if combined.applied == 0 {
        if let Some(spec) = specs.first() {
            validate_strict_spec_report(route_id, spec, &combined, false)?;
        }
    }
    Ok((plan, combined))
}

#[cfg(test)]
mod configured_header_tests;

#[cfg(test)]
mod alpha_control_tests;

#[cfg(test)]
mod tests;
