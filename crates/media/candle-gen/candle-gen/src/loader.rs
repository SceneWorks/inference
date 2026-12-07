//! Shared sorted-`.safetensors` → unsafe-mmap loader (sc-8999 / F-019).
//!
//! Nearly every provider crate re-implemented the same idiom: list a snapshot component directory,
//! keep the `.safetensors` entries, sort them into a deterministic shard order, error with a crafted
//! message if none are found, then `unsafe { VarBuilder::from_mmaped_safetensors(..) }` them into a
//! [`VarBuilder`]. It was duplicated ~34 times, with error-string drift and one behavioral drift
//! (flux2's single-file control checkpoint skipped the "no .safetensors" check — a missing file
//! surfaced as a raw mmap error instead of the crafted message). Consolidating gives the workspace one
//! audited `unsafe` mmap seam (also aids sc-9048): shard handling, error text, and the SAFETY invariant
//! live here ([`mmap_var_builder`], [`mmap_safetensors`], [`mmap_safetensors_multi`]), and
//! `scripts/check-workspace.py` fails any production candle-gen `MmapedSafetensors::new/multi` /
//! `from_mmaped_safetensors` site outside this module (sc-27279).
//!
//! Two entry shapes cover every call site:
//! - Directory of shards ([`sorted_safetensors`] / [`load_sorted_mmap`] / [`component_vb`]) — a
//!   diffusers component subdir (`transformer/`, `vae/`, `text_encoder/`, …) that always holds ≥1
//!   `.safetensors` shard.
//! - A path that is *either* a single `.safetensors` file *or* a directory of shards
//!   ([`resolve_weight_files`] / [`load_path_mmap`]) — control / IP-adapter checkpoints that ship as a
//!   lone file or a sharded dir.
//!
//! ## Shard ordering invariant (load-bearing)
//! The shard order is a lexical [`slice::sort`] of the resolved paths, reproduced *exactly* from the
//! call sites this replaced. When the same tensor key appears in more than one shard (rare, but real
//! for some re-exported checkpoints) the *last* shard in this order wins inside candle's
//! `from_mmaped_safetensors`. Do NOT change the sort key (e.g. to a numeric shard index): it would
//! silently pick a different shard's copy of a duplicated key and corrupt weight loading.

pub use candle_checkpoint::{MappedWeights, ProjectionSource, SourceView};

pub(crate) mod adapter_projection;
/// Generator-owned, bounded RAM buffers for staged checkpoint loads.
pub mod host_cache;
use adapter_projection::{AdapterProjection, DeltaView};

/// Map checkpoint names and structural row/reshape views before tensor I/O.
pub fn remap_file_var_builder(
    file: &Path,
    dtype: DType,
    dev: &Device,
    mapping: impl FnMut(&str, &[usize]) -> Result<Vec<SourceView>>,
) -> Result<VarBuilder<'static>> {
    remap_file_var_builder_with_source(file, dtype, dev, mapping).map(|(builder, _)| builder)
}

/// Return the format admission decision made by the projection reader that owns these views.
pub fn remap_file_var_builder_with_source(
    file: &Path,
    dtype: DType,
    dev: &Device,
    mapping: impl FnMut(&str, &[usize]) -> Result<Vec<SourceView>>,
) -> Result<(VarBuilder<'static>, bool)> {
    remap_file_var_builder_with_source_cancelable(
        file,
        dtype,
        dev,
        &crate::gen_core::CancelFlag::new(),
        mapping,
    )
}

/// Cancellation-aware counterpart of [`remap_file_var_builder_with_source`]: polls `cancel` before
/// mmap and at every tensor-mapping boundary (`WGT-5`).
pub fn remap_file_var_builder_with_source_cancelable(
    file: &Path,
    dtype: DType,
    dev: &Device,
    cancel: &crate::gen_core::CancelFlag,
    mut mapping: impl FnMut(&str, &[usize]) -> Result<Vec<SourceView>>,
) -> Result<(VarBuilder<'static>, bool)> {
    cancel.check_or(|| CandleError::Canceled)?;
    let st = mmap_safetensors(file)?;
    let mut guard = crate::gen_core::weight_plan::BatchCancelGuard::new(cancel);
    let mut views = std::collections::BTreeMap::new();
    for (name, tensor) in st.tensors() {
        guard.checkpoint_or(|| CandleError::Canceled)?;
        let outputs = mapping(&name, tensor.shape())?;
        if !outputs.is_empty() {
            views.insert(name, outputs);
        }
    }
    guard.checkpoint_or(|| CandleError::Canceled)?;
    let files = [file.to_owned()];
    let builder =
        candle_checkpoint::remapped_var_builder_with_source(st, &files, dtype, dev, views)?;
    guard.commit();
    #[cfg(feature = "model-inference-proof")]
    gen_core::model_input_proof::record_reader_paths(
        "candle-gen::loader::remap_file_var_builder",
        gen_core::model_input_proof::InputRole::ModelWeights,
        &files,
    );
    Ok(builder)
}
use std::path::{Path, PathBuf};

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

use crate::{CandleError, Result};

/// Adapt group-64 affine matrices to the stock diffusers VAE. All other projections keep the
/// shared checkpoint backend, including descriptor-backed matrices in a mixed-format component.
pub fn dequantized_vae_vb(
    files: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    dequantized_vae_vb_cancelable(files, dtype, device, &crate::gen_core::CancelFlag::new())
}

/// Cancellation-aware counterpart of [`dequantized_vae_vb`]: polls `cancel` at every tensor
/// dequantization boundary via [`crate::gen_core::weight_plan::BatchCancelGuard`] while letting
/// `MmapedSafetensors::multi` (`candle-core::safetensors_progress`) remain the sole per-shard byte
/// progress emitter, releasing partial host tensors on cancel (`WGT-2`, `WGT-5`).
pub fn dequantized_vae_vb_cancelable(
    files: &[PathBuf],
    dtype: DType,
    device: &Device,
    cancel: &crate::gen_core::CancelFlag,
) -> Result<VarBuilder<'static>> {
    cancel.check_or(|| CandleError::Canceled)?;
    let st = mmap_safetensors_multi(files)?;
    let mut guard = crate::gen_core::weight_plan::BatchCancelGuard::new(cancel);
    let mut views = std::collections::BTreeMap::new();
    let mut overrides = std::collections::HashMap::new();
    for (key, view) in st.tensors() {
        guard.checkpoint_or(|| CandleError::Canceled)?;
        if key.ends_with(".scales") || key.ends_with(".biases") {
            continue;
        }
        if let Some(base) = key.strip_suffix(".weight") {
            let scales = format!("{base}.scales");
            // A Candle-native GGML tier (SW-7285) stores the VAE's quantized matrices as GGML
            // blocks (`U8 [out, in / 32, block_bytes]`); the stock diffusers VAE is dense, so the
            // blocks dequantize once on the host — the same grid the affine triple decodes to.
            let stored = DType::try_from(view.dtype()).ok().and_then(|dtype| {
                crate::quant::stored_ggml::stored_block_geometry(dtype, view.shape())
            });
            if let Some((ggml, ..)) = stored {
                crate::quant::stored_ggml::validate_stored(
                    "vae",
                    base,
                    (ggml, 0, 0),
                    st.get(&scales).is_ok(),
                    None,
                )
                .map_err(|e| CandleError::Msg(e.to_string()))?;
                let bytes = view.data().len() as u64;
                let blocks = st.load(&key, &Device::Cpu)?;
                let weight = crate::quant::stored_ggml::qtensor_from_stored(&blocks, &Device::Cpu)?
                    .dequantize(&Device::Cpu)?
                    .to_dtype(dtype)?;
                overrides.insert(key, weight);
                guard.checkpoint_batch_or(bytes, || CandleError::Canceled)?;
                continue;
            }
            if st.get(&scales).is_ok() {
                let bytes = view.data().len() as u64;
                let codes = st.load(&key, &Device::Cpu)?;
                if codes.dtype() != DType::U32 {
                    return Err(CandleError::Msg(format!(
                        "VAE {key}: affine scales require U32 codes"
                    )));
                }
                let scales = st.load(&scales, &Device::Cpu)?.to_dtype(DType::F32)?;
                let biases = st
                    .load(&format!("{base}.biases"), &Device::Cpu)?
                    .to_dtype(DType::F32)?;
                let weight =
                    crate::quant::dequant_vae_grid(&codes, &scales, &biases)?.to_dtype(dtype)?;
                overrides.insert(key, weight);
                guard.checkpoint_batch_or(bytes, || CandleError::Canceled)?;
                continue;
            }
        }
        views.insert(key.clone(), vec![SourceView::Whole(key)]);
    }
    guard.checkpoint_or(|| CandleError::Canceled)?;
    let source = candle_checkpoint::remapped_var_builder(st, files, dtype, device, views)?;
    guard.commit();
    Ok(overlay_var_builder(source, overrides))
}

/// Replace only the dense operands that a coefficient-folding adapter actually changed.
/// Every untouched key still resolves from the original checkpoint and native operand backend.
pub fn overlay_var_builder(
    base: VarBuilder<'static>,
    overrides: std::collections::HashMap<String, candle_core::Tensor>,
) -> VarBuilder<'static> {
    adapter_var_builder(base, overrides, Default::default())
}

/// Bind logical adapter deltas at the consumer. A coefficient request folds on the host;
/// a native projection request attaches the same deltas to the immutable source operation.
pub(crate) fn adapter_var_builder(
    base: VarBuilder<'static>,
    overrides: std::collections::HashMap<String, candle_core::Tensor>,
    deltas: std::collections::HashMap<String, Vec<candle_core::Tensor>>,
) -> VarBuilder<'static> {
    use candle_core::{Result as CoreResult, Shape, Tensor};
    use candle_nn::var_builder::SimpleBackend;
    use std::sync::Arc;
    type Native = Arc<dyn candle_nn::linear::NativeLinearWeight>;
    struct Overlay {
        base: VarBuilder<'static>,
        overrides: std::collections::HashMap<String, Tensor>,
        deltas: std::collections::HashMap<String, Vec<Tensor>>,
    }
    impl Overlay {
        fn read(
            &self,
            key: &str,
            dtype: DType,
            dev: &Device,
            read: impl FnOnce(&VarBuilder<'_>, DType) -> CoreResult<Tensor>,
        ) -> CoreResult<Tensor> {
            if let Some(deltas) = self.deltas.get(key) {
                let host = self.base.clone().set_device(Device::Cpu);
                let weight = read(&host, dtype)?;
                let mut value = weight.to_dtype(DType::F32)?;
                for delta in deltas {
                    value = (value + delta)?;
                }
                return value.to_dtype(dtype)?.to_device(dev);
            }
            read(&self.base.clone().set_device(dev.clone()), dtype)
        }
    }
    impl SimpleBackend for Overlay {
        fn tensor_info(&self, key: &str) -> CoreResult<Option<candle_nn::var_builder::TensorInfo>> {
            match self.overrides.get(key) {
                Some(t) => Ok(Some(candle_nn::var_builder::TensorInfo::stored(
                    t.shape().clone(),
                    t.dtype(),
                ))),
                None => self.base.tensor_info(key),
            }
        }
        fn get_unchecked(&self, key: &str, dtype: DType, dev: &Device) -> CoreResult<Tensor> {
            if let Some(t) = self.overrides.get(key) {
                return t.to_dtype(dtype)?.to_device(dev);
            }
            self.read(key, dtype, dev, |vb, stored| {
                // An adapter supplies logical axes even when the producer records only padded storage.
                match self.deltas.get(key).and_then(|deltas| deltas.first()) {
                    Some(delta) => vb.get_with_hints_dtype(
                        delta.shape().clone(),
                        key,
                        candle_nn::Init::Const(0.),
                        stored,
                    ),
                    None => vb.get_unchecked_dtype(key, stored),
                }
            })
        }
        fn get(
            &self,
            shape: Shape,
            key: &str,
            init: candle_nn::Init,
            dtype: DType,
            dev: &Device,
        ) -> CoreResult<Tensor> {
            if self.overrides.contains_key(key) {
                return SimpleBackend::get(&self.overrides, shape, key, init, dtype, dev);
            }
            self.read(key, dtype, dev, |vb, stored| {
                vb.get_with_hints_dtype(shape, key, init, stored)
            })
        }
        fn contains_tensor(&self, key: &str) -> bool {
            self.overrides.contains_key(key) || self.base.contains_tensor(key)
        }
        fn native_linear_weight(
            &self,
            key: &str,
            shape: Option<(usize, usize)>,
            dtype: DType,
            dev: &Device,
        ) -> CoreResult<Option<Native>> {
            if self.overrides.contains_key(key) {
                return Ok(None);
            }
            let deltas = self.deltas.get(key).map(Vec::as_slice);
            let shape = shape.or_else(|| deltas?.first()?.dims2().ok());
            let op = self
                .base
                .clone()
                .set_device(dev.clone())
                .to_dtype(dtype)
                .native_linear_weight_with_shape(key, shape)?;
            AdapterProjection::bind(op, deltas, DeltaView::Matrix)
        }
        fn native_linear_weight_transposed(
            &self,
            key: &str,
            shape: (usize, usize),
            dtype: DType,
            dev: &Device,
        ) -> CoreResult<Option<Native>> {
            if self.overrides.contains_key(key) {
                return Ok(None);
            }
            let op = self
                .base
                .clone()
                .set_device(dev.clone())
                .to_dtype(dtype)
                .native_linear_weight_transposed(key, shape)?;
            AdapterProjection::bind(
                op,
                self.deltas.get(key).map(Vec::as_slice),
                DeltaView::Transposed,
            )
        }
        fn native_linear_weight_flattened(
            &self,
            key: &str,
            shape: &[usize],
            dtype: DType,
            dev: &Device,
        ) -> CoreResult<Option<Native>> {
            if self.overrides.contains_key(key) {
                return Ok(None);
            }
            let op = self
                .base
                .clone()
                .set_device(dev.clone())
                .to_dtype(dtype)
                .native_linear_weight_flattened(key, shape)?;
            AdapterProjection::bind(
                op,
                self.deltas.get(key).map(Vec::as_slice),
                DeltaView::Flattened,
            )
        }
    }
    let dev = base.device().clone();
    let dtype = base.dtype();
    VarBuilder::from_backend(
        Box::new(Overlay {
            base,
            overrides,
            deltas,
        }),
        dtype,
        dev,
    )
}

/// The deterministic, sorted list of every `*.safetensors` file directly under `dir`.
///
/// `label` prefixes the error text (e.g. `"flux"`, `"z-image control"`) so callers keep their
/// crafted, provider-specific diagnostics. Errors if `dir` cannot be read or holds no
/// `.safetensors`.
///
/// The sort is a plain lexical [`slice::sort`] — see the module docs for why this ordering is
/// load-bearing and must not change.
///
/// Hidden entries are skipped ([`gen_core::weightsmeta::is_hidden_file`]): a macOS AppleDouble
/// sidecar (`._model.safetensors`) carries the `.safetensors` extension and sorts *ahead* of the
/// real shard, so an extension-only filter would hand it to the mmap first (SceneWorks#1333).
pub fn sorted_safetensors(dir: &Path, label: &str) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| CandleError::Msg(format!("{label}: read {}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .filter(|p| !gen_core::weightsmeta::is_hidden_file(p))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(CandleError::Msg(format!(
            "{label}: no .safetensors found in {}",
            dir.display()
        )));
    }
    Ok(files)
}

/// mmap a [`VarBuilder`] at `dtype`/`device` over every `.safetensors` shard in `dir`
/// (deterministically sorted; errors if the dir is unreadable or empty). This is the shared body the
/// story calls `component_vb(dir, dtype, device, label)`.
pub fn load_sorted_mmap(
    dir: &Path,
    dtype: DType,
    device: &Device,
    label: &str,
) -> Result<VarBuilder<'static>> {
    load_sorted_mmap_cancelable(
        dir,
        dtype,
        device,
        label,
        &crate::gen_core::CancelFlag::new(),
    )
}

/// Cancellation-aware counterpart of [`load_sorted_mmap`]: checks `cancel` before scanning and
/// registers the exact sorted shard set with [`crate::gen_core::LoadActivityContext`] before
/// mapping (`WGT-2`, `WGT-5`).
pub fn load_sorted_mmap_cancelable(
    dir: &Path,
    dtype: DType,
    device: &Device,
    label: &str,
    cancel: &crate::gen_core::CancelFlag,
) -> Result<VarBuilder<'static>> {
    cancel.check_or(|| CandleError::Canceled)?;
    let files = sorted_safetensors(dir, label)?;
    cancel.check_or(|| CandleError::Canceled)?;
    let activity = crate::gen_core::LoadActivityContext::capture();
    let inventory: Vec<(PathBuf, u64)> = files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| (p.clone(), m.len())))
        .collect();
    if !inventory.is_empty() {
        activity.register_files(inventory);
    }
    mmap_var_builder(&files, dtype, device)
}

/// mmap a [`VarBuilder`] over the snapshot component subdir `sub` under `root` (i.e.
/// `load_sorted_mmap(&root.join(sub), ..)`, but with a "missing component dir" check that names the
/// snapshot root — the shape the majority of providers use for `transformer/`, `vae/`,
/// `text_encoder/`, …).
pub fn component_vb(
    root: &Path,
    sub: &str,
    dtype: DType,
    device: &Device,
    label: &str,
) -> Result<VarBuilder<'static>> {
    component_vb_cancelable(
        root,
        sub,
        dtype,
        device,
        label,
        &crate::gen_core::CancelFlag::new(),
    )
}

/// Cancellation-aware counterpart of [`component_vb`].
pub fn component_vb_cancelable(
    root: &Path,
    sub: &str,
    dtype: DType,
    device: &Device,
    label: &str,
    cancel: &crate::gen_core::CancelFlag,
) -> Result<VarBuilder<'static>> {
    cancel.check_or(|| CandleError::Canceled)?;
    let dir = root.join(sub);
    if !dir.is_dir() {
        return Err(CandleError::Msg(format!(
            "{label}: snapshot missing the {sub}/ component directory (at {})",
            root.display()
        )));
    }
    load_sorted_mmap_cancelable(&dir, dtype, device, label, cancel)
}

/// Resolve a checkpoint `path` that is *either* a single `.safetensors` file *or* a directory of
/// sharded `.safetensors` into the sorted file list to mmap.
///
/// This is the file-or-dir shape used by control / IP-adapter checkpoints. Crucially, unlike the
/// pre-consolidation flux2 copy, a **missing** single-file path yields the crafted `label`-prefixed
/// "not found" error here (the caller's message), not a raw mmap failure downstream (fixes the F-019
/// flux2 drift).
pub fn resolve_weight_files(path: &Path, label: &str) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        // A dir must hold ≥1 shard; reuse the same sorted/error-if-empty semantics.
        return sorted_safetensors(path, label);
    }
    Err(CandleError::Msg(format!(
        "{label}: no .safetensors at {} (expected a .safetensors file or a dir of shards)",
        path.display()
    )))
}

/// mmap a [`VarBuilder`] over a file-or-dir checkpoint `path` at `dtype`/`device`
/// ([`resolve_weight_files`] + mmap).
pub fn load_path_mmap(
    path: &Path,
    dtype: DType,
    device: &Device,
    label: &str,
) -> Result<VarBuilder<'static>> {
    let files = resolve_weight_files(path, label)?;
    mmap_var_builder(&files, dtype, device)
}

/// mmap a single `.safetensors` `file` and materialize **only** the tensor named `name`, cast to
/// `dtype` and placed on `device`. `label` prefixes the crafted "missing tensor" error so callers keep
/// their provider-specific diagnostics.
///
/// This is the header-only counterpart to [`mmap_var_builder`] for the F-010 pattern: several call
/// sites called `candle_core::safetensors::load(file, device)` — which materializes **every** tensor of
/// a CLIP checkpoint on the device — solely to extract one head tensor (e.g. `text_projection.weight`),
/// costing ~1.4–1.7 GB of transient VRAM and a second full disk read. Safetensors keeps the tensor
/// index in the file header, so an mmap lets us read a single view and load just its bytes; the peak
/// footprint drops to that one tensor.
///
/// The returned tensor is **byte-identical** to `safetensors::load(file, device)?.get(name)?
/// .to_dtype(dtype)?`: the view is loaded at its stored dtype onto `device`, then cast to `dtype`
/// (skipping the cast when it already matches, so no redundant copy).
pub fn load_one_tensor(
    file: &Path,
    name: &str,
    dtype: DType,
    device: &Device,
    label: &str,
) -> Result<candle_core::Tensor> {
    let st = mmap_safetensors(file)?;
    load_from(&st, file, name, dtype, device, label)
}

/// Shared body of [`load_one_tensor`] / [`load_one_tensor_sharded`]: materialize `name` from the
/// already-mapped `st` (backed by `file`, used only for the error text), cast to `dtype`.
fn load_from(
    st: &MmapedSafetensors,
    file: &Path,
    name: &str,
    dtype: DType,
    device: &Device,
    label: &str,
) -> Result<candle_core::Tensor> {
    // Craft the label-prefixed missing-key message rather than surfacing candle's raw error, matching
    // the F-019 loader style and the messages the pre-consolidation call sites produced.
    if st.get(name).is_err() {
        return Err(CandleError::Msg(format!(
            "{label}: tensor `{name}` missing from {}",
            file.display()
        )));
    }
    let t = st.load(name, device)?;
    if t.dtype() == dtype {
        Ok(t)
    } else {
        Ok(t.to_dtype(dtype)?)
    }
}

/// Shard-aware [`load_one_tensor`]: locate the single shard in `files` whose header carries `name`
/// (a header-only probe, no tensor bytes read) and materialize just that one tensor from it.
///
/// The single-file [`load_one_tensor`] is the F-010 fast path for the common snapshot that ships the
/// whole checkpoint in one file. When a snapshot is resharded across several `*.safetensors` (the
/// F-037 / sc-9021 fallback), the head tensor lives in exactly one of them; this scans the shard list
/// in order and reads it from the first shard that has it, preserving the header-only footprint. The
/// probing mapping is reused for the load (sc-27375), so each shard is mapped at most once.
pub fn load_one_tensor_sharded(
    files: &[PathBuf],
    name: &str,
    dtype: DType,
    device: &Device,
    label: &str,
) -> Result<candle_core::Tensor> {
    load_one_tensor_sharded_cancelable(
        files,
        name,
        dtype,
        device,
        label,
        &crate::gen_core::CancelFlag::new(),
    )
}

/// Cancellation-aware counterpart of [`load_one_tensor_sharded`]: checks `cancel` at every shard
/// boundary before mapping the next shard (`WGT-5`).
pub fn load_one_tensor_sharded_cancelable(
    files: &[PathBuf],
    name: &str,
    dtype: DType,
    device: &Device,
    label: &str,
    cancel: &crate::gen_core::CancelFlag,
) -> Result<candle_core::Tensor> {
    for file in files {
        cancel.check_or(|| CandleError::Canceled)?;
        let st = mmap_safetensors(file)?;
        if st.get(name).is_ok() {
            cancel.check_or(|| CandleError::Canceled)?;
            return load_from(&st, file, name, dtype, device, label);
        }
    }
    Err(CandleError::Msg(format!(
        "{label}: tensor `{name}` missing from all {} shard(s)",
        files.len()
    )))
}

/// Memory-map one `.safetensors` `file` as a raw [`MmapedSafetensors`] (header parsed, no tensor
/// bytes read) for callers that need per-tensor access rather than a [`VarBuilder`]. Returns candle's
/// own `Result` so both candle-`Result` and [`CandleError`] callers can `?` it.
///
/// This and [`mmap_safetensors_multi`] are the raw-mapping halves of the audited mmap surface; see
/// [`mmap_var_builder`] for the safety invariant they share.
pub fn mmap_safetensors(file: &Path) -> candle_core::Result<MmapedSafetensors> {
    if let Some(source) = host_cache::load_active(&[file])? {
        return Ok(source);
    }
    // SAFETY: see `mmap_var_builder` — the mapped weight file must not be truncated or modified by
    // any process while the mapping is live; that residual risk is accepted, not prevented.
    unsafe { MmapedSafetensors::new(file) }
}

/// Memory-map a set of `.safetensors` shards as one [`MmapedSafetensors`] (later shards win on a
/// duplicated key, as in [`mmap_var_builder`]). Same safety invariant as [`mmap_safetensors`].
pub fn mmap_safetensors_multi<P: AsRef<Path>>(
    files: &[P],
) -> candle_core::Result<MmapedSafetensors> {
    if let Some(source) = host_cache::load_active(files)? {
        return Ok(source);
    }
    // SAFETY: see `mmap_var_builder` — the mapped weight files must not be truncated or modified by
    // any process while the mapping is live; that residual risk is accepted, not prevented.
    unsafe { MmapedSafetensors::multi(files) }
}

/// The audited `unsafe` mmap seam for [`VarBuilder`]s: build a `'static` [`VarBuilder`] over the
/// already-resolved shard `files` at `dtype`/`device`.
///
/// # SAFETY
/// `VarBuilder::from_mmaped_safetensors` memory-maps each file and hands out tensors that borrow the
/// mapping for the process lifetime. The invariant this relies on is that **no process truncates or
/// modifies a mapped file while the mapping is live**. Weight files are caller-provisioned (models at
/// arbitrary user paths must load), so this process neither owns nor can enforce that: an external
/// writer that truncates a mapped file makes the next page fault raise `SIGBUS`. That residual risk
/// is accepted, exactly as candle and `safetensors` accept it on every mmap load; integrity checks
/// such as `gen_core`'s `ArtifactSeal::ensure_unchanged` narrow the window but cannot close it. We
/// never write to or truncate a file we have mapped.
///
/// Together with [`mmap_safetensors`] / [`mmap_safetensors_multi`] this is the only place the
/// invariant is stated: `scripts/check-workspace.py` rejects any other production candle-gen mmap
/// site (sc-27279). Header-only probes read with `gen_core::safetensors_path_tensor_headers` instead.
pub fn mmap_var_builder(
    files: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    mmap_var_builder_with_geometry(files, dtype, device, false)
}
pub fn mmap_var_builder_with_geometry(
    files: &[PathBuf],
    dtype: DType,
    device: &Device,
    legacy_convrot: bool,
) -> Result<VarBuilder<'static>> {
    // SAFETY: see the function-level doc — no process may truncate or modify the mapped files while
    // the mapping is live (accepted residual risk). Standard candle loading path.
    __model_proof_inspect!(
        Ok(candle_checkpoint::mmap_var_builder_with_geometry(
            files,
            dtype,
            device,
            legacy_convrot
        )?),
        |_| {
            gen_core::model_input_proof::record_reader_paths(
                "candle-gen::loader::mmap_var_builder",
                gen_core::model_input_proof::InputRole::ModelWeights,
                files,
            );
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    /// Write a single-tensor `.safetensors` file holding `name -> [value]` (f32).
    fn write_st(path: &Path, name: &str, value: f32) {
        let t = Tensor::new(&[value], &Device::Cpu).unwrap();
        let mut map = std::collections::HashMap::new();
        map.insert(name.to_string(), t);
        candle_core::safetensors::save(&map, path).unwrap();
    }

    /// SW-7285: a Candle-native GGML VAE (the FLUX.1 / Z-Image tiers quantize the mid-block
    /// attention matrices) loads through the dense diffusers VAE seam: each stored GGML block
    /// dequantizes to the dense `[out, in]` grid the MLX triple decodes to, a dense leaf passes
    /// through untouched, and a block stored beside a `.scales` sibling is refused. No forward runs.
    #[test]
    fn dequantized_vae_vb_dequantizes_stored_ggml_blocks() {
        use crate::quant::{pack_mlx_affine, repack_packed_weight_uncached, MLX_GROUP_SIZE};
        let tmp = tempfile::tempdir().unwrap();
        let dense = Tensor::arange(0f32, (8 * 128) as f32, &Device::Cpu)
            .unwrap()
            .reshape((8, 128))
            .unwrap()
            .affine(0.003, -1.0)
            .unwrap();
        for bits in [4usize, 8] {
            let (wq, s, b) = pack_mlx_affine(&dense, bits, MLX_GROUP_SIZE).unwrap();
            let grid = crate::quant::dequant_vae_grid(&wq, &s, &b).unwrap();
            let qt =
                repack_packed_weight_uncached(&wq, &s, &b, MLX_GROUP_SIZE, &Device::Cpu).unwrap();
            let stored = crate::candle_layers::llm_projection::to_ggml_block_tensor(&qt).unwrap();
            let path = tmp.path().join(format!("vae-{bits}.safetensors"));
            let norm = Tensor::ones(8, DType::F32, &Device::Cpu).unwrap();
            candle_core::safetensors::save(
                &std::collections::HashMap::from([
                    ("mid.attn.to_q.weight".to_owned(), stored.clone()),
                    ("mid.norm.weight".to_owned(), norm.clone()),
                ]),
                &path,
            )
            .unwrap();
            let vb =
                dequantized_vae_vb(std::slice::from_ref(&path), DType::F32, &Device::Cpu).unwrap();
            let weight = vb.get((8, 128), "mid.attn.to_q.weight").unwrap();
            let diff = (weight - &grid)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                diff < 2e-2,
                "q{bits}: stored blocks decode to the triple's grid ({diff})"
            );
            let n = vb.get(8, "mid.norm.weight").unwrap();
            assert_eq!(n.to_vec1::<f32>().unwrap(), norm.to_vec1::<f32>().unwrap());

            let (_, s, _) = pack_mlx_affine(&dense, bits, MLX_GROUP_SIZE).unwrap();
            let both = tmp.path().join(format!("both-{bits}.safetensors"));
            candle_core::safetensors::save(
                &std::collections::HashMap::from([
                    ("mid.attn.to_q.weight".to_owned(), stored),
                    ("mid.attn.to_q.scales".to_owned(), s),
                ]),
                &both,
            )
            .unwrap();
            let err = dequantized_vae_vb(std::slice::from_ref(&both), DType::F32, &Device::Cpu)
                .err()
                .expect("both forms refused")
                .to_string();
            assert!(err.contains("never both"), "{err}");
        }
    }

    fn tmp_dir(tmp: &tempfile::TempDir, tag: &str) -> PathBuf {
        let d = tmp.path().join(format!("candle_gen_loader_test_{tag}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sorted_is_lexical_not_numeric() {
        let tmp = tempfile::tempdir().unwrap();
        // The sort must be lexical over the full path — the load-bearing shard order. With numeric
        // shard indices `2 < 10`, but lexically `"...-00010..." < "...-00002..."` is FALSE, so the
        // zero-padded diffusers names sort correctly; a *non*-padded scheme sorts lexically (10<2),
        // which is exactly the ordering `from_mmaped_safetensors` will see. Assert the raw sort order.
        let dir = tmp_dir(&tmp, "lexical");
        for n in [
            "model-2.safetensors",
            "model-10.safetensors",
            "model-1.safetensors",
        ] {
            write_st(&dir.join(n), "w", 0.0);
        }
        let files = sorted_safetensors(&dir, "test").unwrap();
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        // Plain lexical order: "1" < "10" < "2".
        assert_eq!(
            names,
            vec![
                "model-1.safetensors",
                "model-10.safetensors",
                "model-2.safetensors"
            ]
        );

        // Zero-padded shard names (the diffusers convention) sort into true numeric order.
        let dir2 = tmp_dir(&tmp, "padded");
        for n in [
            "model-00002-of-00010.safetensors",
            "model-00010-of-00010.safetensors",
            "model-00001-of-00010.safetensors",
        ] {
            write_st(&dir2.join(n), "w", 0.0);
        }
        let padded: Vec<String> = sorted_safetensors(&dir2, "test")
            .unwrap()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            padded,
            vec![
                "model-00001-of-00010.safetensors",
                "model-00002-of-00010.safetensors",
                "model-00010-of-00010.safetensors",
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn ignores_non_safetensors_and_errors_when_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp_dir(&tmp, "empty");
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("model.bin"), b"x").unwrap();
        let err = sorted_safetensors(&dir, "myprov").unwrap_err();
        assert!(
            matches!(err, CandleError::Msg(m) if m.contains("myprov") && m.contains("no .safetensors"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shard_key_union_loads() {
        let tmp = tempfile::tempdir().unwrap();
        // Two shards, disjoint keys — the union must be visible through the VarBuilder.
        let dir = tmp_dir(&tmp, "union");
        write_st(
            &dir.join("model-00001-of-00002.safetensors"),
            "a.weight",
            1.0,
        );
        write_st(
            &dir.join("model-00002-of-00002.safetensors"),
            "b.weight",
            2.0,
        );
        let vb = load_sorted_mmap(&dir, DType::F32, &Device::Cpu, "test").unwrap();
        assert!(vb.contains_tensor("a.weight"));
        assert!(vb.contains_tensor("b.weight"));
        let a = vb.get(1, "a.weight").unwrap();
        let b = vb.get(1, "b.weight").unwrap();
        assert_eq!(a.to_vec1::<f32>().unwrap(), vec![1.0]);
        assert_eq!(b.to_vec1::<f32>().unwrap(), vec![2.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_weight_files_single_file_and_dir_and_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp_dir(&tmp, "fileordir");
        // Single-file path.
        let single = dir.join("checkpoint.safetensors");
        write_st(&single, "w", 3.0);
        assert_eq!(
            resolve_weight_files(&single, "ctl").unwrap(),
            vec![single.clone()]
        );

        // Dir-of-shards path.
        let sub = dir.join("shards");
        std::fs::create_dir_all(&sub).unwrap();
        write_st(&sub.join("a.safetensors"), "w", 0.0);
        write_st(&sub.join("b.safetensors"), "w", 0.0);
        assert_eq!(resolve_weight_files(&sub, "ctl").unwrap().len(), 2);

        // Missing path → crafted, label-prefixed error (the F-019 flux2 fix: not a raw mmap failure).
        let missing = dir.join("nope.safetensors");
        let err = resolve_weight_files(&missing, "ctl").unwrap_err();
        assert!(
            matches!(err, CandleError::Msg(m) if m.contains("ctl") && m.contains("no .safetensors"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_one_tensor_reads_named_only_and_errors_on_missing() {
        let tmp = tempfile::tempdir().unwrap();
        // A multi-tensor file: the helper must return exactly the named tensor (byte-identical to a
        // full load + get + to_dtype) and never depend on the other tensors being materialized.
        let dir = tmp_dir(&tmp, "one_tensor");
        let file = dir.join("checkpoint.safetensors");
        let mut map = std::collections::HashMap::new();
        map.insert(
            "text_projection.weight".to_string(),
            Tensor::new(&[1.0f32, 2.0, 3.0], &Device::Cpu).unwrap(),
        );
        map.insert(
            "unused.big".to_string(),
            Tensor::new(&[9.0f32, 9.0, 9.0, 9.0], &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&map, &file).unwrap();

        // The named tensor comes back with its value + shape intact.
        let t = load_one_tensor(
            &file,
            "text_projection.weight",
            DType::F32,
            &Device::Cpu,
            "prov",
        )
        .unwrap();
        assert_eq!(t.dims(), &[3]);
        assert_eq!(t.to_vec1::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);

        // Byte-identical to the old full-load path.
        let full = candle_core::safetensors::load(&file, &Device::Cpu).unwrap();
        let reference = full
            .get("text_projection.weight")
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert_eq!(
            t.to_vec1::<f32>().unwrap(),
            reference.to_vec1::<f32>().unwrap()
        );

        // A missing name yields the crafted, label-prefixed error (not candle's raw message).
        let err =
            load_one_tensor(&file, "nope.weight", DType::F32, &Device::Cpu, "prov").unwrap_err();
        assert!(
            matches!(err, CandleError::Msg(m) if m.contains("prov") && m.contains("nope.weight")),
            "expected a crafted missing-tensor error"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_one_tensor_sharded_finds_the_owning_shard_and_errors_when_absent() {
        let tmp = tempfile::tempdir().unwrap();
        // Two shards, each holding a different tensor: the helper probes headers and reads the named
        // tensor from whichever shard owns it — the resharded-snapshot path (F-037 × F-010).
        let dir = tmp_dir(&tmp, "one_tensor_sharded");
        let a = dir.join("model-00001-of-00002.safetensors");
        let b = dir.join("model-00002-of-00002.safetensors");
        write_st(&a, "text_model.embed.weight", 1.0);
        write_st(&b, "text_projection.weight", 7.0);
        let files = sorted_safetensors(&dir, "prov").unwrap();

        // Lives in the SECOND (non-first) shard — found regardless of scan position, with value intact.
        let t = load_one_tensor_sharded(
            &files,
            "text_projection.weight",
            DType::F32,
            &Device::Cpu,
            "prov",
        )
        .unwrap();
        assert_eq!(t.to_vec1::<f32>().unwrap(), vec![7.0]);

        // The requested dtype is honored on the owning-shard read: the f32 fixture is coerced to F16.
        let t16 = load_one_tensor_sharded(
            &files,
            "text_projection.weight",
            DType::F16,
            &Device::Cpu,
            "prov",
        )
        .unwrap();
        assert_eq!(t16.dtype(), DType::F16);
        assert_eq!(
            t16.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
            vec![7.0]
        );

        // Absent from every shard → crafted, label-prefixed error naming the key.
        let err = load_one_tensor_sharded(&files, "nope.weight", DType::F32, &Device::Cpu, "prov")
            .unwrap_err();
        assert!(
            matches!(err, CandleError::Msg(m) if m.contains("prov") && m.contains("nope.weight")),
            "expected a crafted missing-tensor error across shards"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn component_vb_missing_subdir_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp_dir(&tmp, "component");
        match component_vb(&dir, "transformer", DType::F32, &Device::Cpu, "prov") {
            Err(CandleError::Msg(m)) => {
                assert!(m.contains("prov") && m.contains("transformer/"), "got: {m}")
            }
            _ => panic!("expected a crafted missing-subdir error"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SceneWorks#1333: a macOS AppleDouble sidecar (`._model.safetensors`) has extension
    /// `safetensors` and sorts *before* the real shard, so an extension-only filter would mmap it
    /// first. It must not appear in the shard list. Sidecars ride into Linux/Windows checkouts via
    /// Mac-authored zips and copied HF caches, so this is not a macOS-only concern.
    #[test]
    fn sorted_safetensors_skips_appledouble_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp_dir(&tmp, "appledouble");
        write_st(&dir.join("model.safetensors"), "blk.weight", 1.0);
        // Real AppleDouble header: magic 0x00051607, version 0x00020000.
        std::fs::write(
            dir.join("._model.safetensors"),
            [0x00, 0x05, 0x16, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00],
        )
        .unwrap();

        let files = sorted_safetensors(&dir, "prov").unwrap();
        assert_eq!(
            files.len(),
            1,
            "sidecar leaked into the shard list: {files:?}"
        );
        assert_eq!(files[0].file_name().unwrap(), "model.safetensors");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A dir holding *only* a sidecar has no shards — the crafted "no .safetensors" error must fire
    /// rather than a raw mmap failure on the sidecar's bogus header.
    #[test]
    fn sorted_safetensors_with_only_a_sidecar_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp_dir(&tmp, "only_sidecar");
        std::fs::write(dir.join("._model.safetensors"), [0x00, 0x05, 0x16, 0x07]).unwrap();

        match sorted_safetensors(&dir, "prov") {
            Err(CandleError::Msg(m)) => assert!(m.contains("no .safetensors"), "got: {m}"),
            _ => panic!("expected the crafted no-shards error"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn safetensors_header_and_file_len(path: &Path) -> (u64, u64) {
        let raw = std::fs::read(path).unwrap();
        let header_len = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap());
        (header_len, raw.len() as u64)
    }

    #[test]
    fn dequantized_vae_and_remapped_loaders_cancel_at_tensor_boundaries_and_recover() {
        use crate::quant::{pack_mlx_affine, repack_packed_weight_uncached, MLX_GROUP_SIZE};
        use std::sync::{Arc, Mutex};

        let tmp = tempfile::tempdir().unwrap();
        let vae_dir = tmp.path().join("vae");
        std::fs::create_dir_all(&vae_dir).unwrap();
        let dense = Tensor::arange(0f32, (8 * 128) as f32, &Device::Cpu)
            .unwrap()
            .reshape((8, 128))
            .unwrap()
            .affine(0.003, -1.0)
            .unwrap();
        let (wq, s, b) = pack_mlx_affine(&dense, 4, MLX_GROUP_SIZE).unwrap();
        let qt = repack_packed_weight_uncached(&wq, &s, &b, MLX_GROUP_SIZE, &Device::Cpu).unwrap();
        let stored = crate::candle_layers::llm_projection::to_ggml_block_tensor(&qt).unwrap();
        let shard0 = vae_dir.join("vae-00001-of-00002.safetensors");
        let shard1 = vae_dir.join("vae-00002-of-00002.safetensors");
        candle_core::safetensors::save(
            &std::collections::HashMap::from([
                ("mid.attn0.weight".to_owned(), stored.clone()),
                ("mid.attn1.weight".to_owned(), stored.clone()),
            ]),
            &shard0,
        )
        .unwrap();
        candle_core::safetensors::save(
            &std::collections::HashMap::from([("mid.attn2.weight".to_owned(), stored)]),
            &shard1,
        )
        .unwrap();
        let (h0, len0) = safetensors_header_and_file_len(&shard0);
        let (h1, len1) = safetensors_header_and_file_len(&shard1);
        let headers_total = h0 + h1;
        let files_total = len0 + len1;

        let files = vec![shard0.clone(), shard1.clone()];
        // Request 1: trigger cancel strictly AFTER both shard headers are parsed AND after tensor 0
        // is loaded from disk (headers_total < component_bytes_read < files_total).
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let sink = events.clone();
            let cancel = crate::gen_core::CancelFlag::new();
            let trigger = cancel.clone();
            let _observer = crate::gen_core::LoadActivityObserver::new(move |ev| {
                if ev.as_ref().is_some_and(|a| {
                    a.component_bytes_read > headers_total && a.component_bytes_read < files_total
                }) {
                    trigger.cancel();
                }
                crate::lock_recover(&sink).push(ev);
            });

            let err = dequantized_vae_vb_cancelable(&files, DType::F32, &Device::Cpu, &cancel)
                .err()
                .expect("mid-tensor cancel must abort dequantized_vae_vb");
            assert!(
                matches!(err, CandleError::Canceled),
                "expected Canceled, got {err}"
            );
            let observed = crate::lock_recover(&events);
            assert_eq!(
                observed.last(),
                Some(&None),
                "cancelled VAE load must clear LoadActivity"
            );
            let max_comp = observed
                .iter()
                .flatten()
                .map(|a| a.component_bytes_read)
                .max()
                .unwrap_or(0);
            assert!(
                max_comp > headers_total && max_comp < files_total,
                "VAE cancel must happen strictly after tensor 0 ({headers_total} < {max_comp} < {files_total})"
            );
        }

        // Request 2: fresh request (`LoadActivityObserver` + `CancelFlag`) completes cleanly with
        // monotonic, non-overshooting per-shard and component progress (zero ~2x double-counting).
        let fresh = crate::gen_core::CancelFlag::new();
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let sink = events.clone();
            let _observer = crate::gen_core::LoadActivityObserver::new(move |ev| {
                crate::lock_recover(&sink).push(ev)
            });
            let vb = dequantized_vae_vb_cancelable(&files, DType::F32, &Device::Cpu, &fresh)
                .expect("subsequent 2-shard VAE load must succeed");
            assert!(vb.contains_tensor("mid.attn0.weight"));
            assert!(vb.contains_tensor("mid.attn1.weight"));
            assert!(vb.contains_tensor("mid.attn2.weight"));
            let observed = crate::lock_recover(&events);
            assert_eq!(observed.last(), Some(&None));
            let comp_bytes: Vec<u64> = observed
                .iter()
                .flatten()
                .map(|a| a.component_bytes_read)
                .collect();
            assert!(!comp_bytes.is_empty());
            assert!(
                comp_bytes.windows(2).all(|w| w[0] <= w[1]),
                "VAE component_bytes_read regressed: {comp_bytes:?}"
            );
            assert_eq!(comp_bytes.last(), Some(&files_total));
            for a in observed.iter().flatten() {
                let expected_file_len = if a.file.ends_with("vae-00001-of-00002.safetensors") {
                    len0
                } else {
                    len1
                };
                assert_eq!(a.total_bytes, Some(expected_file_len));
                assert!(a.bytes_read <= expected_file_len);
                assert_eq!(a.component_total_bytes, Some(files_total));
                assert!(a.component_bytes_read <= files_total);
            }
        }

        // Remap loader cancels between tensor mappings and recovers on next request.
        let cancel_remap = crate::gen_core::CancelFlag::new();
        let mut mapped = 0usize;
        let err_remap = remap_file_var_builder_with_source_cancelable(
            &shard0,
            DType::F32,
            &Device::Cpu,
            &cancel_remap,
            |name, _| {
                mapped += 1;
                if mapped == 1 {
                    cancel_remap.cancel();
                }
                Ok(vec![SourceView::Whole(name.to_owned())])
            },
        )
        .err()
        .expect("mid-mapping cancel must abort remap loader");
        assert!(matches!(err_remap, CandleError::Canceled));
        assert_eq!(
            mapped, 1,
            "remap loader must stop after tensor 0 without mapping tensor 1"
        );
        let (vb2, _) = remap_file_var_builder_with_source_cancelable(
            &shard0,
            DType::F32,
            &Device::Cpu,
            &fresh,
            |name, _| Ok(vec![SourceView::Whole(name.to_owned())]),
        )
        .expect("subsequent remap load succeeds");
        assert!(vb2.contains_tensor("mid.attn0.weight"));
    }
}
