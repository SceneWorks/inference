//! The shared inference-side **adapter-merge skeleton** (sc-8998 / F-018).
//!
//! Every candle provider family (SDXL, Z-Image, Wan, Lens, SD3.5, Qwen-Image, Krea, SCAIL2) closes
//! its native-trainer loop the same way: load a trained LoRA/LoKr `.safetensors`, reconstruct the
//! weight delta at f32, and **fold it into the dense base weights** (`W += δ`) *before* the stock
//! model is built — a merge, not a forward-time residual, because the chaos-sensitive samplers make
//! `(W+δ)·x` and `W·x + δ·x` diverge by ~1 ULP into a visibly different image (see
//! `reconstruct_lora_delta`). Eight crates hand-copied the
//! same format-parsing / merge-report skeleton around that reconstruction; this module is its single
//! home (the delta reconstruction itself already lives in `train::lora`).
//!
//! ## What is shared here (byte-identical across the families)
//!
//! - `MergeReport` — merged / skipped-key tally, and its zero-match loud-error contract (a
//!   non-empty spec list that matches *nothing* is a format/prefix misconfiguration, surfaced loudly
//!   via `no_target_matched` rather than silently rendering an unadapted image).
//! - `Role` / `LoraTriple` — the `(down, up, alpha)` grouping of a LoRA target's factors.
//! - `AdapterFile` + `read_adapter` — read a `.safetensors` once (tensors via candle's loader,
//!   header `__metadata__` via the safetensors reader, which candle's `load` drops but LoKr's
//!   `rank`/`alpha` live in), plus `AdapterFile::declares_lokr`.
//! - `merge_into` — fold one `[out,in]` f32 delta into `{key}` (`W += δ` in f32), a missing or
//!   shape-mismatched base surfaced as skipped.
//! - `read_scalar` / `read_scalar_opt` — a per-target scalar (a LoRA `.alpha`, or any other
//!   1-element meta tensor), hardened against malformed third-party files (F-009 / sc-8989): a bad
//!   tensor is a typed `Err` naming the key and a caller-supplied `field` label (F-119 / sc-11208, so
//!   a non-`.alpha` scalar like `inject_offset` is not mislabelled), never a panic; `read_scalar_opt`
//!   additionally tolerates a size-0 tensor as `None`.
//! - `build_kohya_table` — the `flattened → dotted` disambiguation table from the base key set.
//! - `merge_diff_patch_file` + `has_diff_patch_keys` — the ComfyUI/lightx2v **diff-patch** fold
//!   (`‹stem›.diff` weight delta / `‹stem›.diff_b` bias delta → `W += scale·δ`), the rank-full case of
//!   the same additive fold; each family supplies only its `resolve_stem`. SCAIL2 (lightning) and Krea
//!   (the `text_fusion.projector` filter-bypass) share it verbatim.
//! - The whole **third-party LyCORIS** engine: `ThirdPartyLokr` / `ThirdPartyLoha` (per-module
//!   lycoris-scale reconstruction) + `parse_lokr_thirdparty` / `parse_loha_thirdparty` +
//!   `merge_one_thirdparty`. Untagged `lokr_*` / `hada_*` files carry no `networkType` stamp and
//!   derive rank/alpha/scale *per module*; SDXL, Qwen-Image and SCAIL2 share this verbatim.
//!
//! ## What stays per-family (the load-bearing drift the finding warns about)
//!
//! The **key → base-module resolution** is genuinely family-specific and MUST stay in each crate —
//! unifying it would change merge output. Each crate keeps a thin `classify_*` / `merge_*_file` /
//! `merge_adapters` shell built on these primitives, e.g.:
//!  - SDXL: `lora_unet_` kohya + original-SD/A1111 translation + **conv-layer** LoRA fusion.
//!  - SD3.5: kohya `lora_sd3` MMDiT-native → diffusers port with **fused-QKV row-slice** targets.
//!  - Krea: ai-toolkit native (`blocks`/`wq`/`mlp`) → diffusers rename.
//!  - Wan: bare + `diffusion_model.` prefixes, explicit text-encoder guard (no sc-5374 blob).
//!  - SCAIL2: no kohya table (bare/`transformer.`/`diffusion_model.` prefixes only).
//! The diff-patch *fold* itself is shared (above); only its `resolve_stem` stays per-family.
//! This is distinct from the deliberate per-crate `compute_loss_grads` trainer duplication (sc-7787),
//! which is intentionally NOT consolidated.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use candle_core::{safetensors as cst, DType, Device, Tensor};
use candle_nn::var_builder::TensorInfo;

use crate::gen_core::adapter_routing::{
    classify_adapter_weight_kind, keys_contain_diff_patch, resolve_adapter_install_policy,
    AdapterFactorRole, AdapterInstallPlan, AdapterInstallRequest, AdapterResolution,
    AdapterRowSlice, AdapterWeightKind, CanonicalAdapterRouter, CanonicalAdapterSurface,
    ResolvedAdapterTarget,
};
use crate::gen_core::route::{AdapterInstallPolicy, AdapterSurface};
use crate::gen_core::weightsmeta as wmeta;
use crate::gen_core::{AdapterSpec, ExpertAdapterOrder, MoeExpert};
use crate::quant::{
    apply_adapter_row_slice, fold_ordered_adapters, LokrFactors, OrderedFoldOp, DEFAULT_DORA_EPS,
};
use crate::train::lora::{
    conv_lora_delta, parse_lokr_metadata, reconstruct_loha_delta, reconstruct_lokr_delta,
    reconstruct_lora_delta, LoraAdapterMeta,
};
use crate::{CandleError, Result};

/// Outcome of merging adapter specs into a base tensor map: how many base weights were updated, and
/// how many keys fell outside the merge surface (text-encoder keys, a conv/tucker factor on a
/// Linear-only surface, or an unresolved module — surfaced, not silently dropped). The `merged`
/// count gates the zero-match loud error ([`no_target_matched`]); most call sites discard the
/// populated report (F-051 / sc-9035 ratified silent library-side merges — no per-merge stderr).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MergeReport {
    pub merged: usize,
    pub skipped_keys: usize,
}

/// Which factor a LoRA key carries. `to_out.0`'s `.0` is a path segment, so classification splits on
/// the `.lora_{down,up,A,B}.weight` / `.alpha` *suffix*, never a leading token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Down,
    Up,
    Alpha,
}

/// The grouped factors of one LoRA target: `A` `[rank, in]`, `B` `[out, rank]`, and an optional
/// per-target `.alpha` scalar. A crate collects these per resolved module path, then reconstructs the
/// delta once both legs are present (a half-pair is surfaced as skipped).
#[derive(Default)]
pub struct LoraTriple {
    pub down: Option<Tensor>,
    pub up: Option<Tensor>,
    pub alpha: Option<f32>,
}

/// A loaded adapter file: its tensors (CPU, native dtype) and the safetensors header `__metadata__`.
pub struct AdapterFile {
    pub tensors: HashMap<String, Tensor>,
    pub meta: HashMap<String, String>,
}

impl AdapterFile {
    /// Whether the file declares LoKr in its `networkType` metadata (the SceneWorks/PEFT stamp the
    /// candle trainer writes). A **third-party** LyCORIS LoKr has the `lokr_*` factors but **no**
    /// stamp — detected by keys instead (see [`parse_lokr_thirdparty`]).
    pub fn declares_lokr(&self) -> bool {
        wmeta::is_lokr_network_type(self.meta.get("networkType").map(String::as_str))
    }
}

/// The hard ceiling on an adapter `.safetensors` size, enforced before [`read_adapter`] buffers the
/// whole file into memory (F-078 / sc-9058). LoRA / LoKr / LoHa adapters are the tiny delta factors of
/// a model — real ones run MBs to low single-digit GBs even for a full-rank fold of a 32B DiT; nothing
/// legitimate approaches this. The cap turns a corrupt or malicious multi-tens-of-GB "adapter" (which
/// candle's loader would otherwise `std::fs::read` in full, driving the process OOM) into a clean,
/// descriptive `Err` naming the path, the cap, and the actual size — rejected on a cheap `fs::metadata`
/// stat, before a single byte is allocated. 8 GiB leaves generous headroom above any real adapter while
/// staying well under the memory a buffered read would demand for a hostile file. Base weights are
/// mmap'd, not buffered, so they are (correctly) unaffected by this.
pub const MAX_ADAPTER_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Read an adapter `.safetensors` once: tensors via candle's loader (CPU, native dtype), metadata via
/// the safetensors header reader (candle's `load` drops the header `__metadata__`, which LoKr's
/// `rank`/`alpha` live in).
///
/// The file is buffered whole (unlike the mmap'd base-weight paths), so its on-disk size is checked
/// against [`MAX_ADAPTER_BYTES`] *before* the allocation (F-078 / sc-9058): an over-cap file is a clean
/// `Err` naming the path, cap, and actual size, never an unbounded `std::fs::read` that could OOM the
/// process. Normal-sized adapters are unaffected — the byte-for-byte load path below is unchanged.
pub fn read_adapter(path: &Path) -> Result<AdapterFile> {
    read_adapter_capped(path, MAX_ADAPTER_BYTES).map(|(adapter, _, _)| adapter)
}

/// Return the already validated physical tensor layout with the decoded adapter, so lazy
/// consumers can refer to the same winning input keys and offsets without reparsing the file.
/// The offset is the start of the data region, relative to the beginning of the file.
pub fn read_adapter_with_layout(
    path: &Path,
) -> Result<(AdapterFile, u64, safetensors::tensor::Metadata)> {
    read_adapter_capped(path, MAX_ADAPTER_BYTES)
}

/// [`read_adapter`] with an explicit byte cap — the shared body; `read_adapter` passes
/// [`MAX_ADAPTER_BYTES`]. Factored out so the guard can be exercised with a tiny cap in tests without
/// crafting a multi-GB file (the fully-in-memory buffer read is exactly why the cap exists).
fn read_adapter_capped(
    path: &Path,
    max_bytes: u64,
) -> Result<(AdapterFile, u64, safetensors::tensor::Metadata)> {
    let size = std::fs::metadata(path)
        .map_err(|e| CandleError::Msg(format!("stat adapter {}: {e}", path.display())))?
        .len();
    if size > max_bytes {
        return Err(CandleError::Msg(format!(
            "adapter {} is {size} bytes, exceeding the {max_bytes}-byte cap; \
             refusing to buffer it into memory",
            path.display(),
        )));
    }
    let bytes = gen_core::__model_input_reader!(
std::fs::read(path),
"crates/media/candle-gen/candle-gen/src/train/merge.rs::read_adapter_capped::std::fs::read@8751",
ArtifactInput,
path,
|__model_input_path| std::fs::read(__model_input_path)
)
    .map_err(|e| CandleError::Msg(format!("read adapter {}: {e}", path.display())))?;
    let tensors = cst::load_buffer(&bytes, &Device::Cpu)?;
    let (header_bytes, md) = safetensors::SafeTensors::read_metadata(&bytes)
        .map_err(|e| CandleError::Msg(format!("read adapter metadata {}: {e}", path.display())))?;
    let meta = md.metadata().clone().unwrap_or_default();
    Ok((AdapterFile { tensors, meta }, 8 + header_bytes as u64, md))
}

/// Read a scalar tensor (`[]` or `[1]`) as `f32` — a per-target scalar read (a LoRA `.alpha`, or any
/// other 1-element meta tensor). A well-formed trainer / kohya scalar is always a finite 1-element
/// tensor; a **malformed / truncated third-party** file can ship a degenerate one (F-009 / sc-8989,
/// extended to non-adapter scalars in F-119 / sc-11208). Rather than panicking on the old
/// `to_vec1()[0]` index (a library-runtime crash triggerable by an untrusted file), this returns a
/// descriptive typed error naming `key` and the caller-supplied `field` label (so an `inject_offset`
/// meta tensor is not mislabelled `.alpha`) plus what was wrong (empty, multi-element, or non-finite).
/// Any dtype is accepted — the value is read after casting to f32. Callers with a size-0-tolerant
/// path use [`read_scalar_opt`] instead.
pub fn read_scalar(key: &str, field: &str, t: &Tensor) -> Result<f32> {
    read_scalar_opt(key, field, t)?.ok_or_else(|| {
        CandleError::Msg(format!(
            "scalar tensor `{key}` (`{field}`) is empty (0 elements); expected a finite scalar"
        ))
    })
}

/// Read a per-module scalar as `f32`, returning `None` for a size-0 (malformed) tensor rather than
/// panicking (F-009 / sc-8989) — third-party adapters store `alpha` in their compute dtype and may
/// ship a degenerate tensor. A **non-empty but malformed** tensor (more than one element, or a
/// non-finite value) is a descriptive typed error naming `key` and the caller-supplied `field` label,
/// never a panic or a silently-wrong scale. The candle twin of mlx-gen's `scalar_alpha`.
pub fn read_scalar_opt(key: &str, field: &str, t: &Tensor) -> Result<Option<f32>> {
    if t.elem_count() == 0 {
        return Ok(None);
    }
    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if vals.len() != 1 {
        return Err(CandleError::Msg(format!(
            "scalar tensor `{key}` (`{field}`) has {} elements, expected a scalar",
            vals.len()
        )));
    }
    let v = vals[0];
    if !v.is_finite() {
        return Err(CandleError::Msg(format!(
            "scalar tensor `{key}` (`{field}`) is non-finite ({v})"
        )));
    }
    Ok(Some(v))
}

/// An adapter's logical target. Checkpoint sources retain validated deltas until an operator
/// asks for them. A materialized coefficient map folds each delta immediately.
pub trait MergeTargets {
    fn target_info(&self, key: &str) -> Result<Option<TensorInfo>>;
    fn apply_matched(&mut self, key: &str, delta: &Tensor) -> Result<()>;
}

impl MergeTargets for HashMap<String, Tensor> {
    fn target_info(&self, key: &str) -> Result<Option<TensorInfo>> {
        Ok(self.get(key).map(|t| TensorInfo::dense(t.shape().clone())))
    }
    fn apply_matched(&mut self, key: &str, delta: &Tensor) -> Result<()> {
        let weight = self
            .get_mut(key)
            .ok_or_else(|| CandleError::Msg(format!("missing adapter target {key}")))?;
        *weight = (weight.to_dtype(DType::F32)? + delta.to_dtype(DType::F32)?)?;
        Ok(())
    }
}

pub struct CheckpointDeltas {
    base: candle_nn::VarBuilder<'static>,
    deltas: HashMap<String, Vec<Tensor>>,
    folded: HashMap<String, Tensor>,
}
impl CheckpointDeltas {
    pub fn new(base: candle_nn::VarBuilder<'static>) -> Self {
        Self {
            base,
            deltas: HashMap::new(),
            folded: HashMap::new(),
        }
    }
    pub fn into_var_builder(self) -> candle_nn::VarBuilder<'static> {
        crate::loader::adapter_var_builder(self.base, self.folded, self.deltas)
    }
}
impl MergeTargets for CheckpointDeltas {
    fn target_info(&self, key: &str) -> Result<Option<TensorInfo>> {
        if !self.base.contains_tensor(key) {
            return Ok(None);
        }
        if let Some(info) = self.base.tensor_info(key)? {
            return Ok(Some(info));
        }
        if let Some(op) = self.base.native_linear_weight(key)? {
            return Ok(Some(TensorInfo {
                shape: op.dims().into(),
                source_packed: true,
                padded_shape: None,
                dtype: None,
            }));
        }
        let cpu = self.base.clone().set_device(Device::Cpu);
        Ok(Some(TensorInfo::dense(
            cpu.get_unchecked(key)?.shape().clone(),
        )))
    }
    fn apply_matched(&mut self, key: &str, delta: &Tensor) -> Result<()> {
        // A native bias can carry more precision than the model's activation dtype. Let
        // the constructor select its epilogue dtype before applying the bias deltas.
        if key.ends_with(".bias")
            || self
                .target_info(key)?
                .is_some_and(|info| info.source_packed || info.padded_shape.is_some())
        {
            self.deltas
                .entry(key.to_owned())
                .or_default()
                .push(delta.to_dtype(DType::F32)?);
            return Ok(());
        }
        if !self.folded.contains_key(key) {
            let host = self.base.clone().set_device(Device::Cpu);
            self.folded
                .insert(key.to_owned(), host.get_unchecked_dtype(key, DType::F32)?);
        }
        self.folded.apply_matched(key, delta)
    }
}

/// Merge `delta` (`[out, in]`, expected f32) into the base weight at `key`, computing `W += δ` in f32
/// (the stored f32 sum is cast to the model load dtype when the loader serves it). A missing key or a
/// shape-mismatched base (e.g. a 4-D conv weight under a 2-D Linear delta) is surfaced as skipped,
/// never a hard error. The `delta.to_dtype(F32)` is defensive — the [`super::lora`] reconstructors
/// already return f32, so it is an idempotent no-op that keeps the merged bytes identical whether the
/// caller pre-cast or not.
pub fn merge_into(
    base: &mut impl MergeTargets,
    key: &str,
    delta: &Tensor,
    report: &mut MergeReport,
) -> Result<()> {
    if !base
        .target_info(key)?
        .is_some_and(|info| info.matches(delta.shape()))
    {
        report.skipped_keys += 1;
        return Ok(());
    }
    base.apply_matched(key, delta)?;
    report.merged += 1;
    Ok(())
}

/// Build the kohya `flattened → dotted` lookup table from the base model's weight keys
/// (`{dotted}.weight`), keeping only tensors whose rank is in `dims` (`&[2]` for a Linear-only DiT
/// surface, `&[2, 4]` to also admit 4-D conv stems for the SDXL conv-LoRA surface, sc-5225). The
/// `_`-flattening diffusers uses is ambiguous — its own module names contain `_` — so resolving a
/// kohya stem against the real key set is what disambiguates it (the candle analog of a vendored
/// `named_modules()` walk).
pub fn build_kohya_table(
    base: &HashMap<String, Tensor>,
    dims: &[usize],
) -> BTreeMap<String, String> {
    base.iter()
        .filter_map(|(k, t)| {
            let dotted = k.strip_suffix(".weight")?;
            dims.contains(&t.dims().len())
                .then(|| (dotted.replace('.', "_"), dotted.to_string()))
        })
        .collect()
}

/// The shared zero-match loud error: a non-empty spec list that folded **no** target is a format /
/// prefix misconfiguration, so the caller hard-errors (the worker then falls back rather than render
/// an unadapted image silently). `family` is the crate tag, `expected` the per-family key-form hint.
pub fn no_target_matched(family: &str, expected: &str, file_count: usize) -> CandleError {
    CandleError::Msg(format!(
        "{family}: no adapter target modules matched across {file_count} file(s) — {expected}"
    ))
}

// ---- ComfyUI / lightx2v diff-patch (full-weight/bias deltas) -------------------------------------
//
// The ComfyUI "diff patch" mechanism (`comfy/lora.py`): a `‹weight-key›.diff` is a **full-rank weight
// delta** applied `W += strength·diff`, and `‹weight-key›.diff_b` its **bias delta** `b += strength·
// diff_b`. It is the degenerate, already-materialized case of the same additive fold [`merge_into`]
// applies to a *reconstructed* LoRA/LoKr delta — the only per-type difference is that δ is handed over
// raw instead of rebuilt from `B·A` / the Kronecker factors — plus a bias channel low-rank adapters
// cannot express. lightx2v "lightning" step-distill files and the community Krea "filter-bypass"
// (`text_fusion.projector.diff`) both ship in this format. Shared verbatim by SCAIL2 and Krea; each
// family supplies only its `resolve_stem` (prefix-strip / native rename), exactly as its `classify_*`
// does for the low-rank keys.

/// One module's diff-patch deltas: a full-rank weight delta and/or a bias delta, grouped by resolved
/// dotted module path.
#[derive(Default)]
struct DiffPatch {
    diff: Option<Tensor>,   // weight delta, base-shaped
    diff_b: Option<Tensor>, // bias delta, base-shaped
}

/// Fold a file's ComfyUI/lightx2v **diff-patch** tensors into `base` at `scale`: `‹stem›.diff` →
/// `W += scale·diff`, `‹stem›.diff_b` → `b += scale·diff_b`, at the safetensors-key level.
/// `resolve_stem` maps a suffix-stripped key to the base dotted module path (each family's prefix-strip
/// + native rename — the same resolution its low-rank `classify_*` performs).
///
/// **Module-coupled shape-aware skip:** a `.diff` whose shape does not match the base weight (a
/// cross-architecture or out-of-surface delta) is skipped as a *whole module* — its coupled `.diff_b`
/// dropped too, so a stem is never half-patched — and surfaced in `report`, never a hard error. This
/// mirrors ComfyUI's own warn-and-skip and [`merge_into`]'s missing/mismatched-base guard. A no-op for
/// a file carrying no `.diff`/`.diff_b`.
pub fn merge_diff_patch_file(
    base: &mut impl MergeTargets,
    af: &AdapterFile,
    scale: f32,
    resolve_stem: impl Fn(&str) -> String,
    report: &mut MergeReport,
) -> Result<()> {
    let mut groups: BTreeMap<String, DiffPatch> = BTreeMap::new();
    for (key, t) in &af.tensors {
        if let Some(stem) = key.strip_suffix(".diff_b") {
            groups.entry(resolve_stem(stem)).or_default().diff_b = Some(t.clone());
        } else if let Some(stem) = key.strip_suffix(".diff") {
            groups.entry(resolve_stem(stem)).or_default().diff = Some(t.clone());
        }
    }

    for (path, g) in groups {
        // Apply at `scale`; the sum is computed in f32 inside `merge_into`.
        let scaled = |t: &Tensor| -> Result<Tensor> {
            Ok(t.to_dtype(DType::F32)?.affine(scale as f64, 0.0)?)
        };
        match &g.diff {
            Some(diff) => {
                let wkey = format!("{path}.weight");
                let base_ok = base
                    .target_info(&wkey)?
                    .is_some_and(|info| info.matches(diff.shape()));
                if !base_ok {
                    // Cross-architecture (or out-of-surface) weight delta: skip the whole module,
                    // dropping its coupled bias delta too (surfaced, never a half-patch).
                    report.skipped_keys += 1;
                    if g.diff_b.is_some() {
                        report.skipped_keys += 1;
                    }
                    continue;
                }
                merge_into(base, &wkey, &scaled(diff)?, report)?;
                if let Some(db) = &g.diff_b {
                    merge_into(base, &format!("{path}.bias"), &scaled(db)?, report)?;
                }
            }
            None => {
                // Bias-only diff-patch (no weight delta on this module).
                if let Some(db) = &g.diff_b {
                    merge_into(base, &format!("{path}.bias"), &scaled(db)?, report)?;
                }
            }
        }
    }
    Ok(())
}

/// `true` if any tensor key in the `.safetensors` at `path` is a diff-patch delta (`.diff`/`.diff_b`)
/// — the structural marker of a ComfyUI/lightx2v diff-patch file (a worker reads this to route the
/// step-distill / bypass recipe before loading tensor data).
///
/// Reads **only** the safetensors header — the 8-byte little-endian header length followed by exactly
/// that many JSON bytes — never the (potentially hundreds-of-MB) tensor data. The tensor names live
/// entirely in that JSON header, so classifying a bundle costs one small read. A read / parse error
/// propagates (the caller decides the fallback).
pub fn has_diff_patch_keys(path: &Path) -> Result<bool> {
    read_safetensors_header_keys(path)?
        .into_iter()
        .try_fold(false, |acc, name| {
            Ok(acc || name.ends_with(".diff") || name.ends_with(".diff_b"))
        })
}

/// Read only the safetensors header of `path` and return its tensor names (the JSON object keys, minus
/// the reserved `__metadata__` entry). Never touches the tensor data bytes: the length prefix and the
/// header go through gen-core's one bounded header reader
/// ([`wmeta::read_safetensors_header`], capped at [`wmeta::MAX_SAFETENSORS_HEADER`]), then just that
/// slice is deserialized. Malformed / truncated files surface as a clean `Err` (no panic).
fn read_safetensors_header_keys(path: &Path) -> Result<Vec<String>> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| CandleError::Msg(format!("open adapter {}: {e}", path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|e| CandleError::Msg(format!("stat adapter {}: {e}", path.display())))?
        .len();
    let (header, _) = wmeta::read_safetensors_header(&mut file, file_len, path)
        .map_err(|e| CandleError::Msg(format!("read adapter header {}: {e}", path.display())))?;

    // The header is a JSON object mapping tensor name -> {dtype, shape, offsets}, plus an optional
    // reserved `__metadata__` string map. We only need the key set.
    let obj: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)
        .map_err(|e| CandleError::Msg(format!("parse adapter header {}: {e}", path.display())))?;
    Ok(obj.into_keys().filter(|k| k != "__metadata__").collect())
}

// ---- Third-party LyCORIS LoKr / LoHa (sc-5225) ---------------------------------------------------
//
// kohya / ai-toolkit / lycoris-lib LoKr (`lokr_*`) and LoHa (`hada_*`) files ship the decomposition
// factors but NOT the `networkType=lokr` stamp `AdapterFile::declares_lokr` keys off, and derive
// rank/alpha/scale **per module** (vs the PEFT path's one global pair). The `wmeta` layer does the
// string/metadata logic (key detection, suffix tables, flattened→dotted resolution); this module
// owns the per-module factor grouping + the lycoris scale rule, reconstructing with the shared f32
// math in [`super::lora`]. **Linear-only** to match mlx-gen: a factor resolving to a 4-D conv weight
// — including the lycoris conv/tucker (`lokr_t2` / `hada_t1` / `hada_t2`) forms — is surfaced as
// skipped, never mis-merged.

/// One module's third-party LoKr factors (full `w1`/`w2`, low-rank `_a`/`_b`, optional per-module
/// `.alpha`). The tucker `lokr_t2` factor is conv-only and out of the Linear surface, so it is ignored.
#[derive(Default)]
pub struct ThirdPartyLokr {
    pub w1: Option<Tensor>,
    pub w1_a: Option<Tensor>,
    pub w1_b: Option<Tensor>,
    pub w2: Option<Tensor>,
    pub w2_a: Option<Tensor>,
    pub w2_b: Option<Tensor>,
    pub alpha: Option<f32>,
}

impl ThirdPartyLokr {
    /// The factorization rank (`lora_dim`): `lokr_w1_a` is `[shape0, dim]`; else the non-tucker
    /// `lokr_w2_a` is `[shape0, dim]`. `None` when **both** factors are full — lycoris then forces
    /// `alpha = lora_dim` ⇒ scale 1, so rank is unused.
    fn rank(&self) -> Option<f32> {
        if let Some(a) = &self.w1_a {
            return Some(a.dims()[1] as f32);
        }
        self.w2_a.as_ref().map(|a| a.dims()[1] as f32)
    }

    /// LyCORIS `scale = alpha / lora_dim` (alpha defaulting to `lora_dim`), EXCEPT both-full forces
    /// scale 1 (`LokrModule.__init__`: `if use_w1 and use_w2: alpha = lora_dim`).
    fn lycoris_scale(&self) -> f32 {
        match self.rank() {
            None => 1.0,
            Some(r) => self.alpha.unwrap_or(r) / r,
        }
    }

    /// Reconstruct this module's `[out, in]` delta (lycoris per-module scale × `user_scale` baked in),
    /// via the shared [`reconstruct_lokr_delta`] (lycoris scale as `alpha` over `rank = 1.0`).
    pub fn delta(
        &self,
        base_shape: impl Into<Option<(usize, usize)>>,
        user_scale: f32,
    ) -> Result<Tensor> {
        reconstruct_lokr_delta(
            self.w1.as_ref(),
            self.w1_a.as_ref(),
            self.w1_b.as_ref(),
            self.w2.as_ref(),
            self.w2_a.as_ref(),
            self.w2_b.as_ref(),
            self.lycoris_scale(),
            1.0,
            user_scale,
            base_shape,
        )
    }

    /// This module as the structured Kronecker residual ([`LokrFactors`], `y = w1·X·w2ᵀ`, never the
    /// `[out, in]` delta) with the same `lycoris scale × user_scale` [`Self::delta`] bakes in, or
    /// `None` when its factors do not decompose `base_shape` (the caller folds [`Self::delta`]).
    pub fn structured(
        &self,
        base_shape: (usize, usize),
        user_scale: f32,
    ) -> Result<Option<LokrFactors>> {
        LokrFactors::build(
            self.lycoris_scale() as f64 * user_scale as f64,
            base_shape,
            self.w1.as_ref(),
            self.w1_a.as_ref(),
            self.w1_b.as_ref(),
            self.w2.as_ref(),
            None,
            self.w2_a.as_ref(),
            self.w2_b.as_ref(),
        )
    }
}

/// One module's third-party LoHa factors — two low-rank Hadamard pairs + an optional per-module
/// `.alpha`. The tucker `hada_t1`/`hada_t2` factors are conv-only and ignored (Linear surface).
#[derive(Default)]
pub struct ThirdPartyLoha {
    pub w1_a: Option<Tensor>,
    pub w1_b: Option<Tensor>,
    pub w2_a: Option<Tensor>,
    pub w2_b: Option<Tensor>,
    pub alpha: Option<f32>,
}

impl ThirdPartyLoha {
    /// rank (`lora_dim`) = `hada_w1_b.shape[0]` (lycoris stores `hada_w1_b` as `[lora_dim, …]`).
    fn rank(&self) -> Option<f32> {
        self.w1_b.as_ref().map(|b| b.dims()[0] as f32)
    }

    /// LyCORIS `scale = alpha / lora_dim` (alpha defaulting to `lora_dim`). LoHa is always decomposed
    /// (no both-full case), so — unlike LoKr — there is no forced-1 branch.
    fn lycoris_scale(&self) -> f32 {
        match self.rank() {
            None => 1.0,
            Some(r) => self.alpha.unwrap_or(r) / r,
        }
    }

    /// The fully effective multiplier [`Self::delta`] applies: lycoris `alpha/rank` × `user_scale`.
    pub fn scale(&self, user_scale: f32) -> f32 {
        self.lycoris_scale() * user_scale
    }

    /// Reconstruct this module's `[out, in]` Hadamard delta (lycoris scale × `user_scale` baked in).
    /// Errors if a `hada_w1/w2` `a`/`b` leg is missing (a conv-tucker-only module never reaches here —
    /// it resolves to a 4-D base and skips first).
    pub fn delta(
        &self,
        base_shape: impl Into<Option<(usize, usize)>>,
        user_scale: f32,
    ) -> Result<Tensor> {
        let (w1_a, w1_b, w2_a, w2_b) = match (&self.w1_a, &self.w1_b, &self.w2_a, &self.w2_b) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => {
                return Err(CandleError::Msg(
                    "loha: a hada_w1/w2 a/b factor is missing".into(),
                ))
            }
        };
        reconstruct_loha_delta(w1_a, w1_b, w2_a, w2_b, self.scale(user_scale), base_shape)
    }
}

/// Group a third-party LoKr file's tensors by raw module key (the part before `.lokr_*`/`.alpha`). The
/// raw key is whatever the trainer wrote — a `<PREFIX>_<flattened.path>` (kohya/lycoris) or a dotted
/// path — resolved to a base module path by the caller before merge.
pub fn parse_lokr_thirdparty(af: &AdapterFile) -> Result<BTreeMap<String, ThirdPartyLokr>> {
    let mut groups: BTreeMap<String, ThirdPartyLokr> = BTreeMap::new();
    for (key, t) in &af.tensors {
        if let Some(raw) = key.strip_suffix(".alpha") {
            if let Some(a) = read_scalar_opt(key, "alpha", t)? {
                groups.entry(raw.to_string()).or_default().alpha = Some(a);
            }
            continue;
        }
        if let Some((path, factor)) = wmeta::split_factor_key(key, &wmeta::LOKR_TP_SUFFIXES) {
            let g = groups.entry(path.to_string()).or_default();
            match factor {
                "lokr_w1" => g.w1 = Some(t.clone()),
                "lokr_w1_a" => g.w1_a = Some(t.clone()),
                "lokr_w1_b" => g.w1_b = Some(t.clone()),
                "lokr_w2" => g.w2 = Some(t.clone()),
                "lokr_w2_a" => g.w2_a = Some(t.clone()),
                "lokr_w2_b" => g.w2_b = Some(t.clone()),
                "lokr_t2" => {} // tucker (conv-only) — out of the Linear surface; module skips below.
                _ => {}
            }
        }
    }
    Ok(groups)
}

/// Group a third-party LoHa file's tensors by raw module key (the part before `.hada_*`/`.alpha`).
pub fn parse_loha_thirdparty(af: &AdapterFile) -> Result<BTreeMap<String, ThirdPartyLoha>> {
    let mut groups: BTreeMap<String, ThirdPartyLoha> = BTreeMap::new();
    for (key, t) in &af.tensors {
        if let Some(raw) = key.strip_suffix(".alpha") {
            if let Some(a) = read_scalar_opt(key, "alpha", t)? {
                groups.entry(raw.to_string()).or_default().alpha = Some(a);
            }
            continue;
        }
        if let Some((path, factor)) = wmeta::split_factor_key(key, &wmeta::LOHA_TP_SUFFIXES) {
            let g = groups.entry(path.to_string()).or_default();
            match factor {
                "hada_w1_a" => g.w1_a = Some(t.clone()),
                "hada_w1_b" => g.w1_b = Some(t.clone()),
                "hada_w2_a" => g.w2_a = Some(t.clone()),
                "hada_w2_b" => g.w2_b = Some(t.clone()),
                "hada_t1" | "hada_t2" => {} // tucker (conv-only) — module skips at the shape gate.
                _ => {}
            }
        }
    }
    Ok(groups)
}

/// Merge one reconstructed `[out, in]` delta into the base at the **already-resolved** Linear module
/// `path` (`W += δ`). Shared by the third-party LoKr + LoHa paths: Linear-only shape gate →
/// reconstruct → merge. `path == None` (an unresolved key), a missing weight, or a 4-D (conv) target
/// is surfaced as skipped, never mis-merged. Each family resolves the raw key to `path` its own way
/// (kohya table + original-SD for SDXL, bare `strip_lora_prefix` for the DiT families).
pub fn merge_one_thirdparty(
    base: &mut HashMap<String, Tensor>,
    path: Option<&str>,
    delta_at: impl FnOnce((usize, usize)) -> Result<Tensor>,
    report: &mut MergeReport,
) -> Result<()> {
    merge_source_thirdparty(
        base,
        path,
        |shape| {
            delta_at(shape.ok_or_else(|| {
                CandleError::Msg("dense adapter target has no matrix geometry".into())
            })?)
        },
        report,
    )
}

/// A source without declared axes validates the factors' natural shape against its storage
/// geometry now and against the architecture's actual projection when constructing the model.
pub fn merge_source_thirdparty(
    base: &mut impl MergeTargets,
    path: Option<&str>,
    delta_at: impl FnOnce(Option<(usize, usize)>) -> Result<Tensor>,
    report: &mut MergeReport,
) -> Result<()> {
    let Some(path) = path else {
        report.skipped_keys += 1;
        return Ok(());
    };
    let base_key = format!("{path}.weight");
    let Some(w) = base.target_info(&base_key)? else {
        report.skipped_keys += 1;
        return Ok(());
    };
    if w.shape.dims().len() != 2 {
        report.skipped_keys += 1; // Linear-only surface (the conv surface is LoRA-only)
        return Ok(());
    }
    let delta = delta_at(w.declared_matrix()?)?;
    merge_into(base, &base_key, &delta, report)
}

// ---- Canonical install policy & deterministic ordered fold (DoRA / BoRA) (`WGT-3`, `DEC-13`) ----

/// Swap the two equal halves along axis 0 of a 1-D or 2-D tensor (e.g. ComfyUI MiniMax-H3
/// `mlp.fc1` `[gate | value]` ↔ `[value | gate]`).
pub(crate) fn swap_leading_halves(t: &Tensor) -> Result<Tensor> {
    let n = t.dims().first().copied().unwrap_or(0);
    if n == 0 || !n.is_multiple_of(2) {
        return Err(CandleError::Msg(format!(
            "adapter half_swap requires positive even leading axis, got shape {:?}",
            t.dims()
        )));
    }
    let half = n / 2;
    let first = t.narrow(0, 0, half)?;
    let second = t.narrow(0, half, half)?;
    Ok(Tensor::cat(&[&second, &first], 0)?.contiguous()?)
}

/// Apply `up_slice`, `down_slice` (including ComfyUI block-diagonal `up` column slice +
/// `alpha_divisor`), and `half_swap` for one [`ResolvedAdapterTarget`].
pub(crate) fn slice_and_orient_lora_factors(
    down: &Tensor,
    up: &Tensor,
    magnitude: Option<&Tensor>,
    alpha: Option<f32>,
    target: &ResolvedAdapterTarget,
) -> Result<(Tensor, Tensor, Option<Tensor>, Option<f32>)> {
    let mut up_out = match &target.up_slice {
        Some(slice) => apply_adapter_row_slice(up, slice)?,
        None => up.clone(),
    };
    let mut mag_out = match (magnitude, &target.up_slice) {
        (Some(m), Some(slice)) => Some(apply_adapter_row_slice(m, slice)?),
        (Some(m), None) => Some(m.clone()),
        (None, _) => None,
    };

    let orig_down_rank = down.dims().first().copied().unwrap_or(0);
    let orig_up_rank = up_out.dims().get(1).copied().unwrap_or(0);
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
                    up_out = up_out
                        .narrow(1, *index * sub_rank, sub_rank)?
                        .contiguous()?;
                    alpha_out = alpha_out.map(|a| a / (*count as f32));
                    apply_adapter_row_slice(
                        down,
                        &AdapterRowSlice::EqualChunk {
                            count: *count,
                            index: *index,
                        },
                    )?
                } else {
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

fn map_routing_err(err: gen_core::AdapterRoutingError) -> CandleError {
    match err {
        gen_core::AdapterRoutingError::AdaptersUnsupportedOnRoute { .. }
        | gen_core::AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute { .. }
        | gen_core::AdapterRoutingError::NonCommutativeRuntimeScalesUnsupported { .. } => {
            CandleError::Unsupported(err.to_string())
        }
        other => CandleError::Msg(other.to_string()),
    }
}

/// Inspect adapter headers (without reading tensor payloads) and enforce [`AdapterSurface`] install
/// policy via [`resolve_adapter_install_policy`]. Merge-only routes refuse runtime scales
/// structurally with [`CandleError::Unsupported`] (`DEC-13`); residual-capable routes return an
/// [`AdapterInstallPlan`] declaring [`gen_core::InstallPolicySwitch::SwitchedToResidualForRuntimeScales`].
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

/// MoE-aware form of [`enforce_adapter_install_policy`], honoring [`MoeExpert`] filtering and
/// [`ExpertAdapterOrder`].
pub fn enforce_adapter_install_policy_with_moe(
    surface: &AdapterSurface,
    route_id: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
    moe_expert: Option<MoeExpert>,
    expert_order: Option<ExpertAdapterOrder>,
) -> Result<AdapterInstallPlan> {
    let mut detected_kinds = Vec::with_capacity(specs.len());
    for spec in specs {
        let headers = wmeta::safetensors_path_tensor_headers(&spec.path)
            .map_err(|e| CandleError::Msg(e.to_string()))?;
        let meta = wmeta::safetensors_file_metadata(&spec.path)
            .map_err(|e| CandleError::Msg(e.to_string()))?;
        detected_kinds.push(classify_adapter_weight_kind(
            headers.iter().map(|h| h.name.as_str()),
            Some(&meta),
            spec.kind,
        ));
    }
    let mut request =
        AdapterInstallRequest::from_specs(route_id, specs, &detected_kinds, needs_runtime_scales);
    if let Some(expert) = moe_expert {
        request =
            request.with_moe_expert(expert, expert_order.unwrap_or(ExpertAdapterOrder::Request));
    } else if let Some(order) = expert_order {
        request.expert_order = Some(order);
    }
    resolve_adapter_install_policy(surface, &request).map_err(map_routing_err)
}

/// Apply an ordered sequence of [`OrderedFoldOp`]s (including non-commutative `DoRA` / `BoRA`)
/// onto a dense base weight map entry in place (`WGT-3`).
pub fn fold_ordered_into(
    base: &mut HashMap<String, Tensor>,
    key: &str,
    ops: &[OrderedFoldOp],
    report: &mut MergeReport,
) -> Result<()> {
    let Some(weight) = base.get_mut(key) else {
        report.skipped_keys += 1;
        return Ok(());
    };
    if weight.rank() != 2 {
        report.skipped_keys += 1;
        return Ok(());
    }
    *weight = fold_ordered_adapters(weight, ops)?;
    report.merged += 1;
    Ok(())
}

/// Fold one **DoRA** [`AdapterFile`] into a dense base map via [`CanonicalAdapterRouter`],
/// preserving deterministic execution order (`WGT-3`). Plain-LoRA targets in a mixed DoRA+LoRA
/// file (carrying `down` + `up` without a magnitude vector) fall back cleanly to
/// [`OrderedFoldOp::Lora`].
pub fn merge_dora_file(
    base: &mut HashMap<String, Tensor>,
    af: &AdapterFile,
    scale: f32,
    router: &CanonicalAdapterRouter,
    report: &mut MergeReport,
) -> Result<()> {
    struct DoraParts {
        down: Option<Tensor>,
        up: Option<Tensor>,
        magnitude: Option<Tensor>,
        alpha: Option<f32>,
        target: ResolvedAdapterTarget,
    }
    let mut groups: BTreeMap<String, DoraParts> = BTreeMap::new();
    for (key, tensor) in &af.tensors {
        let Some((role, resolution)) = router.resolve_key(key) else {
            report.skipped_keys += 1;
            continue;
        };
        let targets = match resolution {
            AdapterResolution::Foreign | AdapterResolution::Unmatched => {
                report.skipped_keys += 1;
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        for target in targets {
            let parts = groups
                .entry(target.canonical_module.clone())
                .or_insert_with(|| DoraParts {
                    down: None,
                    up: None,
                    magnitude: None,
                    alpha: None,
                    target: target.clone(),
                });
            match role {
                AdapterFactorRole::Down => parts.down = Some(tensor.clone()),
                AdapterFactorRole::Up => parts.up = Some(tensor.clone()),
                AdapterFactorRole::DoraMagnitude => parts.magnitude = Some(tensor.clone()),
                AdapterFactorRole::Alpha => {
                    parts.alpha = Some(read_scalar(key, "alpha", tensor)?);
                }
                _ => report.skipped_keys += 1,
            }
        }
    }
    let meta_cfg = LoraAdapterMeta::from_file_metadata(&af.meta);
    for (module, parts) in groups {
        let (Some(raw_down), Some(raw_up)) = (parts.down, parts.up) else {
            report.skipped_keys += 1;
            continue;
        };
        let (meta_alpha, meta_rank) = meta_cfg
            .as_ref()
            .map_or((None, None), |m| m.effective(&module));
        let (down, up, magnitude, alpha_opt) = slice_and_orient_lora_factors(
            &raw_down,
            &raw_up,
            parts.magnitude.as_ref(),
            parts.alpha.or(meta_alpha),
            &parts.target,
        )?;
        let factor_rank = down.dims().first().copied().unwrap_or(0) as f32;
        let rank = meta_rank.unwrap_or(factor_rank);
        let alpha = alpha_opt.unwrap_or(rank);
        let base_key = format!("{module}.weight");
        let (dn, un) = (down.dims().len(), up.dims().len());
        if magnitude.is_none() && dn == 4 && un == 4 {
            let Some(w) = base.get(&base_key) else {
                report.skipped_keys += 1;
                continue;
            };
            if w.rank() != 4 {
                report.skipped_keys += 1;
                continue;
            }
            let delta = conv_lora_delta(&down, &up, alpha, rank, scale)?;
            merge_into(base, &base_key, &delta, report)?;
            continue;
        }
        let effective_alpha = if factor_rank > 0.0 && rank > 0.0 && rank != factor_rank {
            ((f64::from(alpha) / f64::from(rank)) * f64::from(factor_rank)) as f32
        } else {
            alpha
        };
        let op = match magnitude {
            Some(magnitude) => OrderedFoldOp::Dora {
                down,
                up,
                magnitude,
                alpha: effective_alpha,
                scale,
                eps: DEFAULT_DORA_EPS,
            },
            None => OrderedFoldOp::Lora {
                down,
                up,
                alpha: effective_alpha,
                scale,
            },
        };
        fold_ordered_into(base, &base_key, &[op], report)?;
    }
    Ok(())
}

/// Fold one **BoRA** [`AdapterFile`] into a dense base map via [`CanonicalAdapterRouter`],
/// preserving deterministic execution order (`WGT-3`).
pub fn merge_bora_file(
    base: &mut HashMap<String, Tensor>,
    af: &AdapterFile,
    scale: f32,
    router: &CanonicalAdapterRouter,
    report: &mut MergeReport,
) -> Result<()> {
    #[derive(Default)]
    struct BoraParts {
        blocks: Option<Tensor>,
        bora_a: Option<Tensor>,
        bora_b: Option<Tensor>,
        local_scale: Option<f32>,
    }
    let mut groups: BTreeMap<String, BoraParts> = BTreeMap::new();
    for (key, tensor) in &af.tensors {
        let Some((role, resolution)) = router.resolve_key(key) else {
            report.skipped_keys += 1;
            continue;
        };
        let targets = match resolution {
            AdapterResolution::Foreign | AdapterResolution::Unmatched => {
                report.skipped_keys += 1;
                continue;
            }
            AdapterResolution::Matched(t) => t,
        };
        for target in targets {
            let parts = groups.entry(target.canonical_module).or_default();
            match role {
                AdapterFactorRole::BoraBlock => parts.blocks = Some(tensor.clone()),
                AdapterFactorRole::BoraA => parts.bora_a = Some(tensor.clone()),
                AdapterFactorRole::BoraB => parts.bora_b = Some(tensor.clone()),
                AdapterFactorRole::BoraScale => {
                    parts.local_scale = Some(read_scalar(key, "bora_scale", tensor)?);
                }
                _ => report.skipped_keys += 1,
            }
        }
    }
    for (module, parts) in groups {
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
                report.skipped_keys += 1;
                continue;
            }
        };
        let base_key = format!("{module}.weight");
        fold_ordered_into(base, &base_key, &[op], report)?;
    }
    Ok(())
}

fn merge_lokr_canonical(
    base: &mut HashMap<String, Tensor>,
    af: &AdapterFile,
    scale: f32,
    router: &CanonicalAdapterRouter,
    report: &mut MergeReport,
) -> Result<()> {
    let peft_stamped = af.declares_lokr();
    let (peft_rank, peft_alpha) = if peft_stamped {
        parse_lokr_metadata(
            af.meta.get("rank").map(String::as_str),
            af.meta.get("alpha").map(String::as_str),
        )?
    } else {
        (1.0, 1.0)
    };
    let groups = parse_lokr_thirdparty(af)?;
    for (raw_stem, tp) in groups {
        let AdapterResolution::Matched(targets) = router.resolve_stem(&raw_stem) else {
            report.skipped_keys += 1;
            continue;
        };
        for target in targets {
            let base_key = format!("{}.weight", target.canonical_module);
            let Some(base_shape) = base
                .get(&base_key)
                .filter(|w| w.rank() == 2)
                .map(|w| (w.dims()[0], w.dims()[1]))
            else {
                report.skipped_keys += 1;
                continue;
            };
            let shape_arg = target.up_slice.is_none().then_some(base_shape);
            let mut delta = if peft_stamped {
                reconstruct_lokr_delta(
                    tp.w1.as_ref(),
                    tp.w1_a.as_ref(),
                    tp.w1_b.as_ref(),
                    tp.w2.as_ref(),
                    tp.w2_a.as_ref(),
                    tp.w2_b.as_ref(),
                    peft_alpha,
                    peft_rank,
                    scale,
                    shape_arg,
                )?
            } else {
                tp.delta(shape_arg, scale)?
            };
            if let Some(slice) = &target.up_slice {
                delta = apply_adapter_row_slice(&delta, slice)?;
            }
            if target.half_swap {
                delta = swap_leading_halves(&delta)?;
            }
            merge_into(base, &base_key, &delta, report)?;
        }
    }
    Ok(())
}

fn merge_loha_canonical(
    base: &mut HashMap<String, Tensor>,
    af: &AdapterFile,
    scale: f32,
    router: &CanonicalAdapterRouter,
    report: &mut MergeReport,
) -> Result<()> {
    let groups = parse_loha_thirdparty(af)?;
    for (raw_stem, tp) in groups {
        let AdapterResolution::Matched(targets) = router.resolve_stem(&raw_stem) else {
            report.skipped_keys += 1;
            continue;
        };
        for target in targets {
            let base_key = format!("{}.weight", target.canonical_module);
            let Some(base_shape) = base
                .get(&base_key)
                .filter(|w| w.rank() == 2)
                .map(|w| (w.dims()[0], w.dims()[1]))
            else {
                report.skipped_keys += 1;
                continue;
            };
            let shape_arg = target.up_slice.is_none().then_some(base_shape);
            let mut delta = tp.delta(shape_arg, scale)?;
            if let Some(slice) = &target.up_slice {
                delta = apply_adapter_row_slice(&delta, slice)?;
            }
            if target.half_swap {
                delta = swap_leading_halves(&delta)?;
            }
            merge_into(base, &base_key, &delta, report)?;
        }
    }
    Ok(())
}

fn merge_diff_patch_canonical(
    base: &mut HashMap<String, Tensor>,
    af: &AdapterFile,
    scale: f32,
    router: &CanonicalAdapterRouter,
    report: &mut MergeReport,
) -> Result<()> {
    merge_diff_patch_file(
        base,
        af,
        scale,
        |stem| {
            router
                .resolve_stem(stem)
                .single_module()
                .map(str::to_string)
                .unwrap_or_else(|| stem.to_string())
        },
        report,
    )
}

/// Policy-enforcing dense merge (`WGT-3`, `DEC-13`): inspects headers, resolves [`AdapterInstallPlan`]
/// (refusing runtime scales on merge-only routes structurally AND refusing `ForwardResidual` plans
/// so runtime `pass_scales` are never silently baked into uniform weights), and executes LoRA,
/// LoKr, LoHa, DiffPatch, DoRA, and BoRA files in deterministic [`gen_core::OrderedAdapterFold`]
/// order through [`CanonicalAdapterRouter`].
pub fn merge_adapters_with_policy(
    base: &mut HashMap<String, Tensor>,
    surface: &AdapterSurface,
    route_id: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
) -> Result<(AdapterInstallPlan, MergeReport)> {
    let plan = enforce_adapter_install_policy(surface, route_id, specs, needs_runtime_scales)?;
    if plan.effective_policy == AdapterInstallPolicy::ForwardResidual
        && (!plan.ordered_fold.steps.is_empty() || needs_runtime_scales)
    {
        return Err(CandleError::Unsupported(format!(
            "{route_id}: merge_adapters_with_policy cannot execute a ForwardResidual plan \
             (runtime/per-phase scales require forward-time residual installation, not dense merge)"
        )));
    }
    let mut report = MergeReport::default();
    if plan.ordered_fold.steps.is_empty() {
        return Ok((plan, report));
    }

    let logical_keys: Vec<&str> = base.keys().map(String::as_str).collect();
    let canonical_surface = CanonicalAdapterSurface::from_logical_keys(
        route_id,
        surface
            .routing
            .as_ref()
            .map_or("transformer", |r| r.target_component.as_str()),
        logical_keys,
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
    let router = CanonicalAdapterRouter::new(canonical_surface, alias_table, true);

    for step in &plan.ordered_fold.steps {
        let spec = &specs[step.request_slot];
        let before = report.merged;
        let af = read_adapter(&spec.path)?;
        match step.weight_kind {
            AdapterWeightKind::Dora => {
                merge_dora_file(base, &af, step.scale, &router, &mut report)?;
            }
            AdapterWeightKind::Bora => {
                merge_bora_file(base, &af, step.scale, &router, &mut report)?;
            }
            AdapterWeightKind::Lora => {
                let mut triples: BTreeMap<String, (LoraTriple, ResolvedAdapterTarget)> =
                    BTreeMap::new();
                for (key, tensor) in &af.tensors {
                    let Some((role, resolution)) = router.resolve_key(key) else {
                        report.skipped_keys += 1;
                        continue;
                    };
                    if !matches!(
                        role,
                        AdapterFactorRole::Down | AdapterFactorRole::Up | AdapterFactorRole::Alpha
                    ) {
                        continue;
                    }
                    let AdapterResolution::Matched(targets) = resolution else {
                        report.skipped_keys += 1;
                        continue;
                    };
                    for target in targets {
                        let entry = triples
                            .entry(target.canonical_module.clone())
                            .or_insert_with(|| (LoraTriple::default(), target.clone()));
                        match role {
                            AdapterFactorRole::Down => entry.0.down = Some(tensor.clone()),
                            AdapterFactorRole::Up => entry.0.up = Some(tensor.clone()),
                            AdapterFactorRole::Alpha => {
                                entry.0.alpha = Some(read_scalar(key, "alpha", tensor)?);
                            }
                            _ => {}
                        }
                    }
                }
                let meta_cfg = LoraAdapterMeta::from_file_metadata(&af.meta);
                for (module, (triple, target)) in triples {
                    let (Some(raw_down), Some(raw_up)) = (triple.down, triple.up) else {
                        report.skipped_keys += 1;
                        continue;
                    };
                    let (meta_alpha, meta_rank) = meta_cfg
                        .as_ref()
                        .map_or((None, None), |m| m.effective(&module));
                    let (down, up, _, alpha_opt) = slice_and_orient_lora_factors(
                        &raw_down,
                        &raw_up,
                        None,
                        triple.alpha.or(meta_alpha),
                        &target,
                    )?;
                    let rank = meta_rank.unwrap_or_else(|| down.dims()[0] as f32);
                    let alpha = alpha_opt.unwrap_or(rank);
                    let base_key = format!("{module}.weight");
                    let (dn, un) = (down.dims().len(), up.dims().len());
                    if dn == 4 && un == 4 {
                        let Some(w) = base.get(&base_key) else {
                            report.skipped_keys += 1;
                            continue;
                        };
                        if w.rank() != 4 {
                            report.skipped_keys += 1;
                            continue;
                        }
                        let delta = conv_lora_delta(&down, &up, alpha, rank, step.scale)?;
                        merge_into(base, &base_key, &delta, &mut report)?;
                        continue;
                    }
                    if dn != 2 || un != 2 {
                        report.skipped_keys += 1;
                        continue;
                    }
                    let delta = reconstruct_lora_delta(&down, &up, alpha, rank, step.scale)?;
                    merge_into(base, &base_key, &delta, &mut report)?;
                }
                if keys_contain_diff_patch(af.tensors.keys().map(String::as_str)) {
                    merge_diff_patch_canonical(base, &af, step.scale, &router, &mut report)?;
                }
            }
            AdapterWeightKind::Lokr => {
                merge_lokr_canonical(base, &af, step.scale, &router, &mut report)?;
            }
            AdapterWeightKind::Loha => {
                merge_loha_canonical(base, &af, step.scale, &router, &mut report)?;
            }
            AdapterWeightKind::DiffPatch => {
                merge_diff_patch_canonical(base, &af, step.scale, &router, &mut report)?;
            }
        }
        if report.merged == before {
            return Err(CandleError::Msg(format!(
                "{route_id}: adapter #{} `{}` matched no target modules in ordered fold",
                step.request_slot + 1,
                spec.path.display(),
            )));
        }
    }
    Ok((plan, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t2(data: &[f32], r: usize, c: usize) -> Tensor {
        Tensor::from_vec(data.to_vec(), (r, c), &Device::Cpu).unwrap()
    }

    fn base_map() -> HashMap<String, Tensor> {
        let dev = Device::Cpu;
        let mut m = HashMap::new();
        m.insert(
            "attn.to_q.weight".into(),
            Tensor::zeros((4, 4), DType::F16, &dev).unwrap(),
        );
        m.insert(
            "conv.weight".into(),
            Tensor::zeros((4, 4, 3, 3), DType::F16, &dev).unwrap(),
        );
        m
    }

    #[test]
    fn checkpoint_fold_preserves_f32_source_precision() -> Result<()> {
        let key = "attn.to_q.weight";
        let base = HashMap::from([(key.to_owned(), t2(&[1.0 + 1.0 / 256.0], 1, 1))]);
        let vb = candle_nn::VarBuilder::from_tensors(base, DType::BF16, &Device::Cpu);
        let mut targets = CheckpointDeltas::new(vb);
        let delta = t2(&[1.0 / 512.0], 1, 1);
        let mut report = MergeReport::default();

        merge_into(&mut targets, key, &delta, &mut report)?;

        let weight = targets.into_var_builder().get_unchecked(key)?;
        assert_eq!(
            weight.to_dtype(DType::F32)?.to_vec2::<f32>()?,
            [[1.0 + 1.0 / 128.0]]
        );
        assert_eq!(report.merged, 1);
        Ok(())
    }

    /// `merge_into` folds a shape-matched f32 delta and counts it; a missing or shape-mismatched key
    /// is surfaced as skipped, never an error. Base is zero so the merged weight IS the delta.
    #[test]
    fn merge_into_folds_and_skips() {
        let mut map = base_map();
        let delta = t2(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
            4,
            4,
        );
        let mut report = MergeReport::default();
        merge_into(&mut map, "attn.to_q.weight", &delta, &mut report).unwrap();
        assert_eq!(
            report,
            MergeReport {
                merged: 1,
                skipped_keys: 0
            }
        );
        let got = map["attn.to_q.weight"].to_dtype(DType::F32).unwrap();
        let diff = (got - &delta)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-4);

        // missing key → skipped.
        let mut report = MergeReport::default();
        merge_into(&mut map, "nope.weight", &delta, &mut report).unwrap();
        assert_eq!(
            report,
            MergeReport {
                merged: 0,
                skipped_keys: 1
            }
        );

        // shape mismatch (4-D conv base vs 2-D delta) → skipped, conv untouched.
        let mut report = MergeReport::default();
        merge_into(&mut map, "conv.weight", &delta, &mut report).unwrap();
        assert_eq!(
            report,
            MergeReport {
                merged: 0,
                skipped_keys: 1
            }
        );
        assert_eq!(map["conv.weight"].dims(), &[4, 4, 3, 3]);
    }

    /// A scale-0 third-party merge is byte-exact with the base (`δ·0 = 0`): the merged weight equals
    /// the original. Proves the scale composes multiplicatively through `merge_one_thirdparty`.
    #[test]
    fn scale_zero_thirdparty_is_base() {
        let dev = Device::Cpu;
        let base_q = Tensor::randn(0f32, 1f32, (4, 4), &dev).unwrap();
        let mut map = HashMap::new();
        map.insert(
            "attn.to_q.weight".to_string(),
            base_q.to_dtype(DType::F16).unwrap(),
        );
        let g = ThirdPartyLokr {
            w1: Some(t2(&[1.0, 0.0, 0.0, 1.0], 2, 2)),
            w2: Some(t2(&[0.5, 0.3, -0.2, 0.4], 2, 2)),
            ..Default::default()
        };
        let mut report = MergeReport::default();
        merge_one_thirdparty(
            &mut map,
            Some("attn.to_q"),
            |bs| g.delta(bs, 0.0),
            &mut report,
        )
        .unwrap();
        assert_eq!(report.merged, 1, "the target still 'merges' a zero delta");
        let merged = map["attn.to_q.weight"].to_dtype(DType::F32).unwrap();
        let original = base_q
            .to_dtype(DType::F16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert_eq!(
            (merged - original)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
            0.0,
            "scale-0 merge must be byte-exact with the base"
        );
    }

    /// An unresolved third-party key (`path == None`) and a conv (4-D) target both skip, never merge.
    #[test]
    fn merge_one_thirdparty_gates_unresolved_and_conv() {
        let mut map = base_map();
        let g = ThirdPartyLokr {
            w1: Some(t2(&[1.0], 1, 1)),
            w2: Some(t2(&[1.0], 1, 1)),
            ..Default::default()
        };
        // Unresolved.
        let mut report = MergeReport::default();
        merge_one_thirdparty(&mut map, None, |bs| g.delta(bs, 1.0), &mut report).unwrap();
        assert_eq!(
            report,
            MergeReport {
                merged: 0,
                skipped_keys: 1
            }
        );
        // Conv target (4-D) is Linear-only ⇒ skipped.
        let mut report = MergeReport::default();
        merge_one_thirdparty(&mut map, Some("conv"), |bs| g.delta(bs, 1.0), &mut report).unwrap();
        assert_eq!(
            report,
            MergeReport {
                merged: 0,
                skipped_keys: 1
            }
        );
    }

    /// `build_kohya_table` disambiguates the ambiguous `_`-flattening against the real key set, and
    /// `dims` gates which base tensors join (2-D Linear only vs +4-D conv, sc-5225).
    #[test]
    fn build_kohya_table_dims_gate() {
        let map = base_map();
        let linear_only = build_kohya_table(&map, &[2]);
        assert_eq!(
            linear_only.get("attn_to_q").map(String::as_str),
            Some("attn.to_q")
        );
        assert!(
            !linear_only.contains_key("conv"),
            "conv is 4-D, excluded from a 2-D table"
        );
        let with_conv = build_kohya_table(&map, &[2, 4]);
        assert_eq!(with_conv.get("conv").map(String::as_str), Some("conv"));
    }

    /// A well-formed 1-element `.alpha` reads the exact stored value, byte-for-byte, through both the
    /// panicking-free `read_scalar` and the size-0-tolerant `read_scalar_opt` (regression guard: the
    /// F-009 / sc-8989 hardening must NOT change values for good adapters). A scalar-shaped (`[]`)
    /// tensor reads identically to a `[1]` one.
    #[test]
    fn read_scalar_well_formed_exact() {
        let one = t2(&[7.5], 1, 1);
        assert_eq!(read_scalar("m.alpha", "alpha", &one).unwrap(), 7.5);
        assert_eq!(
            read_scalar_opt("m.alpha", "alpha", &one).unwrap(),
            Some(7.5)
        );
        // A rank-0 scalar tensor (`[]`) — the other well-formed on-disk shape.
        let scalar = Tensor::new(3.25f32, &Device::Cpu).unwrap();
        assert_eq!(read_scalar("m.alpha", "alpha", &scalar).unwrap(), 3.25);
        // Non-f32 dtype (e.g. a compute-dtype alpha) casts cleanly, no panic.
        let as_i64 = Tensor::new(4i64, &Device::Cpu).unwrap();
        assert_eq!(read_scalar("m.alpha", "alpha", &as_i64).unwrap(), 4.0);
    }

    /// A malformed `.alpha` from an untrusted third-party file yields a clean, descriptive `Err`
    /// naming the offending key — never a panic (F-009 / sc-8989). Covers size-0, multi-element, and
    /// non-finite. `read_scalar_opt` still maps size-0 → `None` (its size-0-tolerant contract) but
    /// rejects the other two.
    #[test]
    fn read_scalar_malformed_errs_not_panics() {
        // Size-0: `read_scalar` errors (naming the key); `read_scalar_opt` tolerates it as None.
        let empty = Tensor::from_vec(Vec::<f32>::new(), (0,), &Device::Cpu).unwrap();
        let err = read_scalar("blk.0.alpha", "alpha", &empty)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("blk.0.alpha") && err.contains("empty"),
            "got: {err}"
        );
        assert_eq!(
            read_scalar_opt("blk.0.alpha", "alpha", &empty).unwrap(),
            None
        );

        // Multi-element: both variants error (a scalar was expected).
        let two = t2(&[1.0, 2.0], 1, 2);
        for got in [
            read_scalar("blk.0.alpha", "alpha", &two)
                .unwrap_err()
                .to_string(),
            read_scalar_opt("blk.0.alpha", "alpha", &two)
                .unwrap_err()
                .to_string(),
        ] {
            assert!(
                got.contains("blk.0.alpha") && got.contains("2 elements"),
                "got: {got}"
            );
        }

        // Non-finite (NaN / Inf): both variants error rather than merge a poisoned scale.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let t = t2(&[bad], 1, 1);
            let got = read_scalar("blk.0.alpha", "alpha", &t)
                .unwrap_err()
                .to_string();
            assert!(
                got.contains("blk.0.alpha") && got.contains("non-finite"),
                "got: {got}"
            );
            assert!(read_scalar_opt("blk.0.alpha", "alpha", &t).is_err());
        }
    }

    /// F-119 (sc-11208): the error message names the caller-supplied `field`, so a non-`.alpha` scalar
    /// (e.g. a control-branch `meta.inject_offset` tensor) is NOT mislabelled `.alpha`. Regression guard
    /// for the hardcoded label the reviewer flagged.
    #[test]
    fn read_scalar_names_the_field_label() {
        let empty = Tensor::from_vec(Vec::<f32>::new(), (0,), &Device::Cpu).unwrap();
        let err = read_scalar("meta.inject_offset", "inject_offset", &empty)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("inject_offset") && !err.contains("alpha"),
            "message must name the field, not `.alpha`: {err}"
        );
        // The alpha callers still surface `alpha` in the label.
        let two = t2(&[1.0, 2.0], 1, 2);
        let a = read_scalar("m.beta", "alpha", &two)
            .unwrap_err()
            .to_string();
        assert!(a.contains("alpha"), "got: {a}");
    }

    /// `declares_lokr` reads the `networkType=lokr` stamp via the wmeta helper; an untagged file is not
    /// declared (routed by keys instead).
    #[test]
    fn declares_lokr_reads_stamp() {
        let stamped = AdapterFile {
            tensors: HashMap::new(),
            meta: HashMap::from([("networkType".to_string(), "lokr".to_string())]),
        };
        assert!(stamped.declares_lokr());
        let untagged = AdapterFile {
            tensors: HashMap::new(),
            meta: HashMap::new(),
        };
        assert!(!untagged.declares_lokr());
    }

    /// The lycoris both-full LoKr forces scale 1 (rank unused); a decomposed leg yields `alpha/dim`.
    #[test]
    fn thirdparty_lokr_lycoris_scale_rule() {
        let both_full = ThirdPartyLokr {
            w1: Some(t2(&[1.0], 1, 1)),
            w2: Some(t2(&[1.0], 1, 1)),
            ..Default::default()
        };
        assert_eq!(both_full.lycoris_scale(), 1.0);
        // w1_a [out, dim=4], alpha 8 ⇒ scale 2.0.
        let decomposed = ThirdPartyLokr {
            w1_a: Some(Tensor::zeros((4, 4), DType::F32, &Device::Cpu).unwrap()),
            w1_b: Some(Tensor::zeros((4, 4), DType::F32, &Device::Cpu).unwrap()),
            w2: Some(t2(&[1.0], 1, 1)),
            alpha: Some(8.0),
            ..Default::default()
        };
        assert_eq!(decomposed.lycoris_scale(), 2.0);
    }

    /// A unique per-process temp path so parallel test binaries don't collide.
    fn tmp_adapter(tmp: &tempfile::TempDir, tag: &str) -> std::path::PathBuf {
        tmp.path().join(format!(
            "candle_gen_merge_{tag}_{}_{:?}.safetensors",
            std::process::id(),
            std::thread::current().id(),
        ))
    }

    /// Write a tiny well-formed `.safetensors` (one small tensor) to `path`.
    fn write_tiny_adapter(path: &Path) {
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert("m.lora_down.weight".to_string(), t2(&[1.0, 2.0], 1, 2));
        cst::save(&m, path).unwrap();
    }

    /// A normal-sized adapter loads its tensors under the size cap (F-078 / sc-9058): the guard is a
    /// no-op for legitimate files — same bytes, same tensor map.
    #[test]
    fn read_adapter_loads_normal_file_under_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp_adapter(&tmp, "normal");
        write_tiny_adapter(&path);
        // Real entry (8 GiB cap) and an explicit small-but-sufficient cap both load identically.
        let af = read_adapter(&path).unwrap();
        assert!(af.tensors.contains_key("m.lora_down.weight"));
        let (capped, _, _) = read_adapter_capped(&path, MAX_ADAPTER_BYTES).unwrap();
        assert_eq!(capped.tensors.len(), af.tensors.len());
        std::fs::remove_file(&path).ok();
    }

    /// An over-cap adapter is a clean, descriptive `Err` — not an OOM, not a panic — naming the path,
    /// the cap, and the actual size, BEFORE the file is buffered into memory (F-078 / sc-9058). Uses a
    /// tiny (1-byte) cap against a small real file so no GBs are allocated.
    #[test]
    fn read_adapter_over_cap_errs_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp_adapter(&tmp, "overcap");
        write_tiny_adapter(&path);
        let size = std::fs::metadata(&path).unwrap().len();
        assert!(size > 1, "fixture must exceed the 1-byte test cap");
        let err = match read_adapter_capped(&path, 1) {
            Ok(_) => panic!("over-cap adapter must be rejected, not loaded"),
            Err(e) => e.to_string(),
        };
        std::fs::remove_file(&path).ok();
        assert!(err.contains("adapter"), "message names the subject: {err}");
        assert!(
            err.contains(&size.to_string()),
            "message names the actual size ({size}): {err}"
        );
        assert!(err.contains("cap"), "message names the cap: {err}");
        assert!(
            err.contains(&path.display().to_string())
                || err.contains(path.file_name().unwrap().to_str().unwrap()),
            "message names the path: {err}"
        );
    }

    /// A missing adapter path is a clean stat `Err`, not a panic (the cap check stats first).
    #[test]
    fn read_adapter_missing_path_errs() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp_adapter(&tmp, "does_not_exist_xyz");
        std::fs::remove_file(&path).ok();
        let err = match read_adapter(&path) {
            Ok(_) => panic!("missing adapter must error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("stat adapter"), "got: {err}");
    }

    /// The shared zero-match error carries the family tag, hint, and file count.
    #[test]
    fn no_target_matched_formats() {
        let e = no_target_matched("wan", "expected PEFT keys", 3).to_string();
        assert!(e.contains("wan:"));
        assert!(e.contains("across 3 file(s)"));
        assert!(e.contains("expected PEFT keys"));
    }

    /// Write a `.safetensors`-format file whose JSON header declares `names` (each a tiny F32 scalar)
    /// but whose data section is **deliberately omitted** (only the leading header bytes are written).
    /// A correct header-only reader classifies such a file successfully; a whole-file reader (or one
    /// that validates the data buffer) would fail — so the crafted truncation is the assertion that
    /// [`has_diff_patch_keys`] never touches the tensor data.
    fn write_header_only_safetensors(path: &Path, names: &[&str]) {
        use std::io::Write;

        // Each tensor is a 4-byte F32 scalar laid out back-to-back; the header carries only the offsets.
        let mut header = serde_json::Map::new();
        for (i, name) in names.iter().enumerate() {
            let start = i * 4;
            let end = start + 4;
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [1],
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&header_bytes).unwrap();
        // NB: no tensor-data bytes are written — the file is truncated right after the header.
    }

    /// A file carrying a `.diff` (and `.diff_b`) key is flagged as a ComfyUI/lightx2v diff-patch, and
    /// one without is not — reading only the header (the file is truncated after it, so any whole-file /
    /// data-validating read would error instead).
    #[test]
    fn has_diff_patch_keys_reads_only_header() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();

        let lightning = dir.join("lightning.safetensors");
        write_header_only_safetensors(
            &lightning,
            &[
                "diffusion_model.txtfusion.projector.diff",
                "diffusion_model.blocks.0.self_attn.q.diff_b",
                "diffusion_model.blocks.0.ffn.0.lora_down.weight",
            ],
        );
        assert!(
            has_diff_patch_keys(&lightning).unwrap(),
            "diff-patch keys present must classify true"
        );

        let plain = dir.join("plain_lora.safetensors");
        write_header_only_safetensors(
            &plain,
            &[
                "blocks.0.self_attn.q.lora_down.weight",
                "blocks.0.self_attn.q.lora_up.weight",
                "blocks.0.self_attn.q.alpha",
            ],
        );
        assert!(
            !has_diff_patch_keys(&plain).unwrap(),
            "no diff-patch keys must classify false"
        );

        // The reserved `__metadata__` entry is not a tensor and must never be mistaken for a key.
        let with_meta = dir.join("with_meta.safetensors");
        {
            use std::io::Write;
            let header = serde_json::json!({
                "__metadata__": { "format": "pt" },
                "blocks.0.self_attn.q.lora_down.weight": {
                    "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
                },
            });
            let hb = serde_json::to_vec(&header).unwrap();
            let mut f = std::fs::File::create(&with_meta).unwrap();
            f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&hb).unwrap();
        }
        assert_eq!(
            read_safetensors_header_keys(&with_meta).unwrap(),
            vec!["blocks.0.self_attn.q.lora_down.weight".to_string()],
            "__metadata__ must be filtered out of the tensor-name set"
        );
    }

    /// Malformed / truncated headers surface as a clean `Err`, not a panic: a file shorter than the
    /// 8-byte length prefix, and a length prefix that promises more header bytes than exist.
    #[test]
    fn has_diff_patch_keys_malformed_is_err_not_panic() {
        use std::io::Write;
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();

        // (a) Fewer than 8 bytes total — cannot even read the header length.
        let too_short = dir.join("short.safetensors");
        std::fs::File::create(&too_short)
            .unwrap()
            .write_all(&[0u8, 1, 2])
            .unwrap();
        assert!(has_diff_patch_keys(&too_short).is_err());

        // (b) Header length claims 4096 bytes but the file has none after the prefix.
        let truncated = dir.join("truncated.safetensors");
        std::fs::File::create(&truncated)
            .unwrap()
            .write_all(&4096u64.to_le_bytes())
            .unwrap();
        assert!(has_diff_patch_keys(&truncated).is_err());

        // (c) A non-existent path.
        assert!(has_diff_patch_keys(&dir.join("nope.safetensors")).is_err());
    }

    #[test]
    fn merge_adapters_with_policy_executes_ordered_dora_bora_and_enforces_dec13() -> Result<()> {
        use gen_core::{
            adapter_routing::families, AdapterInstallPolicy, AdapterKind, CanonicalAdapterRouting,
            InstallPolicySwitch,
        };

        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let dora_path = tmp.path().join("dora_native.safetensors");
        let dora_tensors = HashMap::from([
            (
                "diffusion_model.blocks.0.self_attn.q.lora_down.weight".to_string(),
                t2(&[0.5, -0.25], 1, 2),
            ),
            (
                "diffusion_model.blocks.0.self_attn.q.lora_up.weight".to_string(),
                t2(&[0.5, 0.75], 2, 1),
            ),
            (
                "diffusion_model.blocks.0.self_attn.q.lora_magnitude_vector".to_string(),
                Tensor::from_vec(vec![3.0f32, 5.0], 2, &dev)?,
            ),
        ]);
        cst::save(&dora_tensors, &dora_path)?;

        let bora_path = tmp.path().join("bora_kohya.safetensors");
        let bora_tensors = HashMap::from([(
            "lora_unet_blocks_0_attn1_to_q.bora_block.weight".to_string(),
            Tensor::from_vec(vec![0.0f32, -1.0, 1.0, 0.0], (1, 2, 2), &dev)?,
        )]);
        cst::save(&bora_tensors, &bora_path)?;

        let make_base = || {
            HashMap::from([(
                "blocks.0.attn1.to_q.weight".to_string(),
                t2(&[1.0, 2.0, 3.0, 4.0], 2, 2),
            )])
        };

        let routing = CanonicalAdapterRouting::new(
            "wan-candle",
            "transformer",
            families::wan_diffusers_alias_table(),
            false,
        );
        let merge_only = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge)
            .with_routing(routing.clone());

        // 1. Merge-only refuses per-phase pass_scales with DEC-13 Unsupported.
        let lora_path = tmp.path().join("lora_native.safetensors");
        let lora_tensors = HashMap::from([
            (
                "diffusion_model.blocks.0.self_attn.q.lora_down.weight".to_string(),
                t2(&[1.0, -0.5], 1, 2),
            ),
            (
                "diffusion_model.blocks.0.self_attn.q.lora_up.weight".to_string(),
                t2(&[2.0, -1.0], 2, 1),
            ),
        ]);
        cst::save(&lora_tensors, &lora_path)?;

        let phased_lora = AdapterSpec::new(lora_path.clone(), 1.0, AdapterKind::Lora)
            .with_pass_scales(vec![1.0, 0.5]);
        let mut base_refused = make_base();
        let err = merge_adapters_with_policy(
            &mut base_refused,
            &merge_only,
            "wan2_2_ti2v_5b",
            std::slice::from_ref(&phased_lora),
            false,
        )
        .unwrap_err();
        assert!(matches!(err, CandleError::Unsupported(_)), "got {err:?}");

        // 2. Phased DoRA is refused structurally (DEC-13) even on a switchable route.
        let mut sw_routing = routing;
        sw_routing.supports_residual_switch = true;
        let switchable = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge)
            .with_routing(sw_routing);
        let phased_dora = AdapterSpec::new(dora_path.clone(), 1.0, AdapterKind::Lora)
            .with_pass_scales(vec![1.0, 0.5]);
        let err_dora =
            enforce_adapter_install_policy(&switchable, "wan2_2_ti2v_5b", &[phased_dora], false)
                .unwrap_err();
        assert!(
            matches!(err_dora, CandleError::Unsupported(_)),
            "phased DoRA must be structurally refused, got {err_dora:?}"
        );

        // 3. Phased LoRA on switchable route switches to ForwardResidual in policy, AND
        // `merge_adapters_with_policy` refuses `ForwardResidual` (never silently bakes weights!).
        let plan_sw = enforce_adapter_install_policy(
            &switchable,
            "wan2_2_ti2v_5b",
            std::slice::from_ref(&phased_lora),
            false,
        )?;
        assert_eq!(
            plan_sw.effective_policy,
            AdapterInstallPolicy::ForwardResidual
        );
        assert_eq!(
            plan_sw.policy_switch,
            InstallPolicySwitch::SwitchedToResidualForRuntimeScales
        );
        let mut base_fr = make_base();
        let err_fr = merge_adapters_with_policy(
            &mut base_fr,
            &switchable,
            "wan2_2_ti2v_5b",
            std::slice::from_ref(&phased_lora),
            false,
        )
        .unwrap_err();
        assert!(
            matches!(err_fr, CandleError::Unsupported(_)),
            "merge_adapters_with_policy must refuse ForwardResidual plans, got {err_fr:?}"
        );

        // 4. Ordered DoRA + BoRA dense fold: deterministic & non-commutative.
        let s_dora = AdapterSpec::new(dora_path, 1.0, AdapterKind::Lora);
        let s_bora = AdapterSpec::new(bora_path, 1.0, AdapterKind::Lora);

        let mut base_ab = make_base();
        let (plan_ab, rep_ab) = merge_adapters_with_policy(
            &mut base_ab,
            &merge_only,
            "wan2_2_ti2v_5b",
            &[s_dora.clone(), s_bora.clone()],
            false,
        )?;
        assert_eq!(rep_ab.merged, 2);
        assert!(plan_ab.ordered_fold.requires_strict_order);
        assert_eq!(
            plan_ab.policy_switch,
            InstallPolicySwitch::PreservedRouteDefault
        );

        let mut base_ba = make_base();
        let (plan_ba, rep_ba) = merge_adapters_with_policy(
            &mut base_ba,
            &merge_only,
            "wan2_2_ti2v_5b",
            &[s_bora, s_dora],
            false,
        )?;
        assert_eq!(rep_ba.merged, 2);
        assert!(plan_ba.ordered_fold.requires_strict_order);

        let v_ab = base_ab["blocks.0.attn1.to_q.weight"]
            .flatten_all()?
            .to_vec1::<f32>()?;
        let v_ba = base_ba["blocks.0.attn1.to_q.weight"]
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff = v_ab
            .iter()
            .zip(v_ba.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 0.5,
            "ordered DoRA+BoRA fold must be non-commutative on Candle, max_diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn merge_adapters_with_policy_handles_lokr_loha_diffpatch_dora_order_and_minimax_h3_parity(
    ) -> Result<()> {
        use gen_core::{
            adapter_routing::families, AdapterInstallPolicy, AdapterKind, CanonicalAdapterRouting,
        };

        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;

        // 1. Ordered LoKr + LoHa + DiffPatch + DoRA on a single target.
        let lokr_path = tmp.path().join("lokr.safetensors");
        let lokr_tensors = HashMap::from([
            (
                "blocks.0.attn1.to_q.lokr_w1".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
            ),
            ("blocks.0.attn1.to_q.lokr_w2".to_string(), t2(&[0.5], 1, 1)),
        ]);
        safetensors::serialize_to_file(
            lokr_tensors.into_iter().collect::<Vec<_>>(),
            Some(HashMap::from([
                ("networkType".to_string(), "lokr".to_string()),
                ("rank".to_string(), "1".to_string()),
                ("alpha".to_string(), "1".to_string()),
            ])),
            &lokr_path,
        )
        .unwrap();

        let loha_path = tmp.path().join("loha.safetensors");
        let loha_tensors = HashMap::from([
            (
                "blocks.0.attn1.to_q.hada_w1_a".to_string(),
                t2(&[1.0, 1.0], 2, 1),
            ),
            (
                "blocks.0.attn1.to_q.hada_w1_b".to_string(),
                t2(&[1.0, 0.0], 1, 2),
            ),
            (
                "blocks.0.attn1.to_q.hada_w2_a".to_string(),
                t2(&[2.0, 2.0], 2, 1),
            ),
            (
                "blocks.0.attn1.to_q.hada_w2_b".to_string(),
                t2(&[1.0, 0.0], 1, 2),
            ),
        ]);
        cst::save(&loha_tensors, &loha_path)?;

        let diff_path = tmp.path().join("diff.safetensors");
        let diff_tensors = HashMap::from([(
            "diffusion_model.blocks.0.self_attn.q.diff".to_string(),
            t2(&[0.25, 0.25, 0.25, 0.25], 2, 2),
        )]);
        cst::save(&diff_tensors, &diff_path)?;

        let dora_path = tmp.path().join("dora.safetensors");
        let dora_tensors = HashMap::from([
            (
                "blocks.0.attn1.to_q.lora_down.weight".to_string(),
                t2(&[0.5, 0.5], 1, 2),
            ),
            (
                "blocks.0.attn1.to_q.lora_up.weight".to_string(),
                t2(&[1.0, -1.0], 2, 1),
            ),
            (
                "blocks.0.attn1.to_q.lora_magnitude_vector".to_string(),
                Tensor::from_vec(vec![3.0f32, 4.0], 2, &dev)?,
            ),
        ]);
        cst::save(&dora_tensors, &dora_path)?;

        let wan_surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge)
            .with_routing(CanonicalAdapterRouting::new(
                "wan-candle",
                "transformer",
                families::wan_diffusers_alias_table(),
                false,
            ));

        let specs_1 = vec![
            AdapterSpec::new(lokr_path.clone(), 1.0, AdapterKind::Lokr),
            AdapterSpec::new(loha_path.clone(), 1.0, AdapterKind::Lora),
            AdapterSpec::new(diff_path.clone(), 1.0, AdapterKind::Lora),
            AdapterSpec::new(dora_path.clone(), 1.0, AdapterKind::Lora),
        ];
        let specs_2 = vec![
            AdapterSpec::new(dora_path, 1.0, AdapterKind::Lora),
            AdapterSpec::new(lokr_path, 1.0, AdapterKind::Lokr),
            AdapterSpec::new(loha_path, 1.0, AdapterKind::Lora),
            AdapterSpec::new(diff_path, 1.0, AdapterKind::Lora),
        ];

        let mut base1 = HashMap::from([(
            "blocks.0.attn1.to_q.weight".to_string(),
            t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
        )]);
        let (plan1, rep1) =
            merge_adapters_with_policy(&mut base1, &wan_surface, "wan", &specs_1, false)?;
        assert_eq!(rep1.merged, 4);
        assert!(plan1.ordered_fold.requires_strict_order);

        let mut base2 = HashMap::from([(
            "blocks.0.attn1.to_q.weight".to_string(),
            t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
        )]);
        let (_plan2, rep2) =
            merge_adapters_with_policy(&mut base2, &wan_surface, "wan", &specs_2, false)?;
        assert_eq!(rep2.merged, 4);

        let v1 = base1["blocks.0.attn1.to_q.weight"]
            .flatten_all()?
            .to_vec1::<f32>()?;
        let v2 = base2["blocks.0.attn1.to_q.weight"]
            .flatten_all()?
            .to_vec1::<f32>()?;
        let diff = v1
            .iter()
            .zip(v2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff > 0.25,
            "ordered [LoKr, LoHa, DiffPatch, DoRA] vs [DoRA, LoKr, LoHa, DiffPatch] must differ, diff={diff}"
        );

        // 2. ComfyUI MiniMax-H3 `attn.qkv_proj` (alpha_divisor=3) + `mlp.fc1` (half_swap=true) parity!
        let comfy_path = tmp.path().join("h3_comfy.safetensors");
        let comfy_tensors = HashMap::from([
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2),
            ),
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_up.weight".to_string(),
                t2(
                    &[
                        2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0,
                        0.0, 0.0, 0.0,
                    ],
                    6,
                    3,
                ),
            ),
            (
                "diffusion_model.blocks.0.attn.qkv_proj.alpha".to_string(),
                Tensor::from_vec(vec![6.0f32], 1, &dev)?,
            ),
            (
                "diffusion_model.blocks.0.mlp.fc1.lora_down.weight".to_string(),
                t2(&[1.0, 0.0], 1, 2),
            ),
            (
                "diffusion_model.blocks.0.mlp.fc1.lora_up.weight".to_string(),
                t2(&[10.0, 20.0, 30.0, 40.0], 4, 1),
            ),
        ]);
        cst::save(&comfy_tensors, &comfy_path)?;

        let h3_surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge)
            .with_routing(CanonicalAdapterRouting::new(
                "minimax-h3-candle",
                "transformer",
                families::minimax_h3_alias_table(),
                false,
            ));
        let mut h3_base = HashMap::from([
            (
                "transformer_blocks.0.attn.to_q.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
            ),
            (
                "transformer_blocks.0.attn.to_k.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
            ),
            (
                "transformer_blocks.0.attn.to_v.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
            ),
            (
                "transformer_blocks.0.ff.net.0.proj.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0], 4, 2),
            ),
        ]);
        let (_plan_h3, rep_h3) = merge_adapters_with_policy(
            &mut h3_base,
            &h3_surface,
            "minimax_h3",
            &[AdapterSpec::new(comfy_path, 1.0, AdapterKind::Lora)],
            false,
        )?;
        assert_eq!(rep_h3.merged, 4);
        assert_eq!(
            h3_base["transformer_blocks.0.attn.to_q.weight"]
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![5.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            h3_base["transformer_blocks.0.attn.to_k.weight"]
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![1.0, 6.0, 0.0, 1.0]
        );
        assert_eq!(
            h3_base["transformer_blocks.0.attn.to_v.weight"]
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![9.0, 8.0, 0.0, 1.0]
        );
        assert_eq!(
            h3_base["transformer_blocks.0.ff.net.0.proj.weight"]
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![31.0, 0.0, 40.0, 1.0, 12.0, 0.0, 20.0, 2.0]
        );

        // 3. Mixed DoRA + plain-LoRA checkpoint applies BOTH layers (plain-LoRA layer is not dropped).
        let mixed_path = tmp.path().join("mixed_dora_lora.safetensors");
        let mixed_tensors = HashMap::from([
            (
                "transformer_blocks.0.attn.to_q.lora_down.weight".to_string(),
                t2(&[1.0, 0.0], 1, 2),
            ),
            (
                "transformer_blocks.0.attn.to_q.lora_up.weight".to_string(),
                t2(&[1.0, 0.0], 2, 1),
            ),
            (
                "transformer_blocks.0.attn.to_q.lora_magnitude_vector".to_string(),
                Tensor::from_vec(vec![4.0f32, 2.0], 2, &dev)?,
            ),
            (
                "transformer_blocks.0.attn.to_k.lora_down.weight".to_string(),
                t2(&[0.0, 1.0], 1, 2),
            ),
            (
                "transformer_blocks.0.attn.to_k.lora_up.weight".to_string(),
                t2(&[5.0, 0.0], 2, 1),
            ),
        ]);
        cst::save(&mixed_tensors, &mixed_path)?;
        let mut mixed_base = HashMap::from([
            (
                "transformer_blocks.0.attn.to_q.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
            ),
            (
                "transformer_blocks.0.attn.to_k.weight".to_string(),
                t2(&[1.0, 0.0, 0.0, 1.0], 2, 2),
            ),
        ]);
        let (_plan_m, rep_m) = merge_adapters_with_policy(
            &mut mixed_base,
            &h3_surface,
            "minimax_h3",
            &[AdapterSpec::new(mixed_path, 1.0, AdapterKind::Lora)],
            false,
        )?;
        assert_eq!(rep_m.merged, 2);
        assert_eq!(
            mixed_base["transformer_blocks.0.attn.to_k.weight"]
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![1.0, 5.0, 0.0, 1.0]
        );
        let q_vals = mixed_base["transformer_blocks.0.attn.to_q.weight"]
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!((q_vals[0] - 4.0).abs() < 1e-3, "got {q_vals:?}");
        assert!((q_vals[3] - 2.0).abs() < 1e-3, "got {q_vals:?}");
        Ok(())
    }

    #[test]
    fn merge_adapters_with_policy_scales_magnitude_only_dora_continuously() -> Result<()> {
        use crate::gen_core::{adapter_routing::families, AdapterKind, CanonicalAdapterRouting};
        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let dora_path = tmp.path().join("mag_only_dora.safetensors");
        cst::save(
            &HashMap::from([
                (
                    "transformer_blocks.0.attn.to_q.lora_down.weight".to_string(),
                    t2(&[0.0], 1, 1),
                ),
                (
                    "transformer_blocks.0.attn.to_q.lora_up.weight".to_string(),
                    t2(&[0.0], 1, 1),
                ),
                (
                    "transformer_blocks.0.attn.to_q.lora_magnitude_vector".to_string(),
                    Tensor::from_vec(vec![2.0f32], 1, &dev)?,
                ),
            ]),
            &dora_path,
        )?;
        let surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge).with_routing(
            CanonicalAdapterRouting::new(
                "dora-strength-test",
                "transformer",
                families::standard_dit_alias_table("dora-strength-test", &["lora_unet_"]),
                false,
            ),
        );
        let w_dora = 2.0f32 / (1.0 + DEFAULT_DORA_EPS);
        for (strength, expected) in [
            (0.0f32, 1.0f32),
            (0.001f32, 1.0 + 0.001 * (w_dora - 1.0)),
            (0.5f32, 1.0 + 0.5 * (w_dora - 1.0)),
            (1.0f32, w_dora),
        ] {
            let mut base = HashMap::from([(
                "transformer_blocks.0.attn.to_q.weight".to_string(),
                t2(&[1.0], 1, 1),
            )]);
            let (_plan, rep) = merge_adapters_with_policy(
                &mut base,
                &surface,
                "dora-strength-test",
                &[AdapterSpec::new(
                    dora_path.clone(),
                    strength,
                    AdapterKind::Lora,
                )],
                false,
            )?;
            assert_eq!(rep.merged, 1);
            let got = base["transformer_blocks.0.attn.to_q.weight"]
                .flatten_all()?
                .to_vec1::<f32>()?[0];
            assert!(
                (got - expected).abs() < 1e-5,
                "magnitude-only DoRA at strength={strength}: got {got}, expected {expected}"
            );
        }
        Ok(())
    }
}
