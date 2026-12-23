//! Weight loading — safetensors → MLX arrays by dotted key, plus file metadata, with a
//! dtype helper. No torch dependency: reads safetensors directly via mlx-rs.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mlx_rs::{Array, Dtype};

use crate::{Error, Result};

/// Create lazy file-backed arrays on MLX's CPU stream even inside a scoped GPU default.
/// The default safetensors wrapper honors task-local streams, but `Load` has no Metal
/// implementation. Keep payload reads lazy; callers drain them at their admitted consume boundary.
#[allow(clippy::type_complexity)]
pub fn load_safetensors_on_cpu(
    path: impl AsRef<Path>,
) -> Result<(HashMap<String, Array>, HashMap<String, String>)> {
    Ok(mlx_llm::load_progress::load_with_metadata(path)?)
}

/// A loaded set of named tensors (dotted keys, e.g. `"layers.0.attention.to_q.weight"`)
/// plus the file's string metadata (e.g. a LoKr adapter's `networkType` / `alpha` / `rank`).
#[derive(Clone)]
pub struct Weights {
    tensors: HashMap<String, Array>,
    metadata: HashMap<String, String>,
    pub(crate) source_reads: mlx_layers::source::SourceReads,
    accessed: RefCell<std::collections::HashSet<String>>,
    planned_convrot: HashMap<String, gen_core::convrot_int8::ConvRotInt8>,
    planned_fp8: HashMap<String, mlx_layers::fp8::Fp8Linear>,
    native_deltas: HashMap<String, Vec<Array>>,
}

impl Weights {
    /// Build weights from an already materialized tensor map.
    pub fn from_map(tensors: HashMap<String, Array>) -> Self {
        Self {
            tensors,
            metadata: HashMap::new(),
            source_reads: Default::default(),
            accessed: RefCell::new(std::collections::HashSet::new()),
            planned_convrot: HashMap::new(),
            planned_fp8: HashMap::new(),
            native_deltas: HashMap::new(),
        }
    }

    /// Keep the producer dtype and shard declarations when a provider owns an already verified
    /// byte view and has copied the selected tensors into MLX arrays.
    pub fn from_source_map(
        mut tensors: HashMap<String, Array>,
        paths: &[PathBuf],
        declarations: &[String],
    ) -> Result<Self> {
        let source_reads = mlx_layers::source::prepare_sources(&mut tensors, paths, declarations)?;
        Ok(Self {
            source_reads,
            ..Self::from_map(tensors)
        })
    }
    /// Construct a header-backed pricing view without registering materialization against a live model.
    pub fn from_pricing_map(
        mut tensors: HashMap<String, Array>,
        plan: Option<&gen_core::LogicalWeightPlan>,
    ) -> Result<Self> {
        if let Some(plan) = plan {
            mlx_layers::source::bind_source_layout(&mut tensors, plan, |_| false)?;
        }
        Ok(Self::from_map(tensors))
    }

    /// Transfer the same measured source rows when a media pipeline delegates its encoder to MLX LLM.
    pub fn into_language_weights(self) -> mlx_llm::primitives::Weights {
        let reads = self.source_reads.clone();
        mlx_llm::primitives::Weights::from_observed_map(self.into_tensors(), reads)
    }
    /// A component remap shares the physical source's receipt and rotation handles.
    pub fn component_view(&self) -> Self {
        Self {
            metadata: self.metadata.clone(),
            source_reads: self.source_reads.clone(),
            ..Self::empty()
        }
    }

    /// Copy the selected array handles and retain their logical operators and load receipts.
    /// Component splits may rename keys, including companions of encodings handled by other layers.
    pub fn select_renamed(&self, mut select: impl FnMut(&str) -> Option<String>) -> Self {
        let mut dest = self.component_view();
        for key in self.keys() {
            let Some(target) = select(key) else { continue };
            self.copy_renamed_to(&mut dest, key, &target);
        }
        dest
    }

    fn copy_renamed_to(&self, dest: &mut Self, from: &str, to: &str) {
        let array = self.get(from).expect("selected tensor is present");
        dest.tensors.insert(to.to_owned(), array.clone());
        dest.alias_source_row(from, to);
        if let Some(source) = self.projection_base_for_key(from) {
            let target = to
                .strip_suffix(".weight")
                .or_else(|| to.strip_suffix("_weight"))
                .unwrap_or(to);
            for suffix in [".comfy_quant", ".weight_scale", ".input_scale"] {
                if let Some(array) = self.tensors.get(&format!("{source}{suffix}")) {
                    dest.tensors
                        .insert(format!("{target}{suffix}"), array.clone());
                }
            }
            if let Some(deltas) = self.native_deltas.get(source) {
                dest.native_deltas.insert(target.to_owned(), deltas.clone());
            }
            if let Some(projection) = self.planned_fp8(source) {
                dest.planned_fp8
                    .insert(target.to_owned(), projection.clone());
            }
            if let Some(geometry) = self.planned_convrot(source) {
                dest.planned_convrot.insert(target.to_owned(), geometry);
            }
        }
    }

    fn projection_base_for_key<'a>(&self, key: &'a str) -> Option<&'a str> {
        key.strip_suffix(".weight")
            .or_else(|| key.strip_suffix("_weight"))
            .or_else(|| {
                (self.tensors.contains_key(&format!("{key}.comfy_quant"))
                    || self.planned_fp8.contains_key(key)
                    || self.planned_convrot.contains_key(key))
                .then_some(key)
            })
    }

    /// Consume a selected window without detaching its native operators or physical-source facts.
    /// A selected projection owns its generated descriptors and scales even when those keys were
    /// absent from the file header used to plan the window. Array handles move without a payload
    /// copy; the source map releases the entire selected group before the caller materializes it.
    pub fn take_renamed(&mut self, keys: &[(String, String)]) -> Result<Self> {
        let mut mapping = std::collections::BTreeMap::<String, String>::new();
        let mut targets = HashMap::<String, String>::new();
        let mut add = |from: String, to: String| -> Result<()> {
            if !self.tensors.contains_key(&from) {
                return Err(Error::MissingTensor(from));
            }
            if let Some(previous) = mapping.insert(from.clone(), to.clone()) {
                if previous != to {
                    return Err(Error::Msg(format!("conflicting tensor remap for {from}")));
                }
            }
            if let Some(previous) = targets.insert(to.clone(), from.clone()) {
                if previous != from {
                    return Err(Error::Msg(format!("conflicting tensor sources for {to}")));
                }
            }
            Ok(())
        };
        for (from, to) in keys {
            add(from.clone(), to.clone())?;
            if let Some(source) = self.projection_base_for_key(from) {
                let target = to
                    .strip_suffix(".weight")
                    .or_else(|| to.strip_suffix("_weight"))
                    .unwrap_or(to);
                for suffix in [".comfy_quant", ".weight_scale", ".input_scale"] {
                    let companion = format!("{source}{suffix}");
                    if self.tensors.contains_key(&companion) {
                        add(companion, format!("{target}{suffix}"))?;
                    }
                }
            }
        }
        let mut dest = self.component_view();
        for (from, to) in &mapping {
            self.copy_renamed_to(&mut dest, from, to);
        }
        for from in mapping.keys() {
            self.remove(from);
        }
        Ok(dest)
    }

    /// Retain the complete physical matrix once when a family splits contiguous output rows.
    pub fn insert_split_projection(
        &mut self,
        key: &str,
        p: mlx_layers::NativeProjection,
        targets: &[String],
    ) -> Result<()> {
        let rows = p.shape()[0];
        let parts = i32::try_from(targets.len()).unwrap_or(0);
        if parts == 0 || rows % parts != 0 {
            return Err(Error::Msg(format!(
                "{key}: {rows} rows cannot be divided across {parts} projections"
            )));
        }
        p.materialize()?;
        let width = rows / parts;
        for (index, target) in targets.iter().enumerate() {
            let lo = index as i32 * width;
            self.insert_source_projection(target, p.slice_rows(lo, lo + width)?)?;
        }
        Ok(())
    }

    pub fn alias_source_row(&mut self, from: &str, to: &str) {
        self.source_reads.alias(from, to);
    }

    /// Supply the model's output/input axes for a block-padded matrix. A producer's
    /// explicit geometry must agree, and the shape must reproduce the physical 32-padded grid.
    pub fn declare_projection_shape(&mut self, base: &str, shape: [i32; 2]) -> Result<()> {
        let key = format!("{base}.weight");
        let Some(row) = self.source_reads.get(&key) else {
            return Ok(());
        };
        let Some((stored, declared)) = row.mxfp8_geometry() else {
            return Ok(());
        };
        if shape.iter().any(|d| *d <= 0) {
            return Err(Error::Msg(format!(
                "{key}: non-positive model projection shape {shape:?}"
            )));
        }
        let shape = shape.map(|dim| dim as usize);
        if gen_core::mxfp8_padded_shape(shape) != stored || declared.is_some_and(|d| d != shape) {
            return Err(Error::Msg(format!("{key}: model geometry {shape:?} conflicts with MXFP8 storage {stored:?} or declared {declared:?}")));
        }
        // A full-precision declaration already decoded the payload. Its cast/crop belongs to the
        // logical dense materialization; retain its representation rather than rebinding it.
        let dk = format!("{base}.comfy_quant");
        if let Some(descriptor) = self.tensors.get_mut(&dk) {
            *descriptor = mlx_layers::fp8::descriptor_array(
                gen_core::ComfyQuantFormat::Mxfp8,
                false,
                Some(&shape),
            );
        } else if let Some(a) = self.tensors.get_mut(&key) {
            use mlx_rs::ops::indexing::IndexOp;
            *a = a.index((..shape[0] as i32, ..shape[1] as i32));
        }
        Ok(())
    }

    /// Bind a potentially nonstandard source name before an architecture renames or splits it.
    pub fn source_projection(&self, key: &str) -> Result<Option<mlx_layers::NativeProjection>> {
        let base = key
            .strip_suffix(".weight")
            .or_else(|| key.strip_suffix("_weight"))
            .unwrap_or(key);
        if !self.tensors.contains_key(&format!("{base}.comfy_quant"))
            && self.planned_fp8(base).is_none()
            && self.planned_convrot(base).is_none()
        {
            return Ok(None);
        }
        mlx_layers::NativeProjection::from_key(self, base, key, false)
    }

    /// Apply an adapter in logical coefficient space. Dense targets fold at their original dtype.
    /// A native matrix keeps its source operands and binds each floating delta at construction.
    pub fn merge_projection_delta(
        &mut self,
        base: &str,
        delta_at: impl FnOnce(&[i32]) -> Result<Array>,
    ) -> Result<()> {
        let key = format!("{base}.weight");
        if mlx_layers::NativeProjection::is_declared(self, base, &key) {
            if let Some(p) = mlx_layers::NativeProjection::from_weights(self, base, false)? {
                let shape = p.shape();
                let delta = delta_at(&shape)?;
                mlx_layers::adapters::AdaptableLinear::validate_native_delta(&shape, &delta)?;
                // Finish this adapter's reconstruction while its factors are resident. The
                // model's first forward should only apply the prepared residual to its input.
                delta.eval()?;
                self.native_deltas
                    .entry(base.to_owned())
                    .or_default()
                    .push(delta);
                return Ok(());
            }
        }
        let weight = self.require(&key)?;
        if !weight.dtype().is_float() && weight.dtype() != Dtype::Float64 {
            return Err(Error::Msg(format!(
                "{key}: cannot fold an adapter into {:?} storage; a packed projection needs its additive adapter path",
                weight.dtype()
            )));
        }
        let delta = delta_at(weight.shape())?;
        let merged = mlx_rs::ops::add(weight, &delta.as_dtype(weight.dtype())?)?;
        self.insert(key, merged);
        Ok(())
    }

    pub fn insert_source_projection(
        &mut self,
        key: &str,
        projection: mlx_layers::NativeProjection,
    ) -> Result<()> {
        let base = key.strip_suffix(".weight").ok_or_else(|| {
            Error::Msg(format!("native projection target {key} must name a weight"))
        })?;
        match projection {
            mlx_layers::NativeProjection::GlimmerInt4(_) => {
                return Err("cannot remap a Glimmer INT4 source into a media model".into())
            }
            mlx_layers::NativeProjection::Fp8(p) => {
                let input = matches!(
                    p.format,
                    gen_core::comfy_quant::ComfyQuantFormat::Float8E4M3Fn
                        | gen_core::comfy_quant::ComfyQuantFormat::Float8E5M2
                );
                self.insert_fp8(base, p, true, input);
            }
            mlx_layers::NativeProjection::ConvRot(p) => {
                self.source_reads
                    .rotation(p.descriptor().rotation_group, || p.rotation().clone());
                self.insert_convrot(base, p.descriptor(), p.codes().clone(), p.scales().clone());
            }
        }
        Ok(())
    }

    /// An empty weights container — for building small in-memory fixtures (e.g. checkpoint-remap unit
    /// tests that assert `remap_*_keys` produces the aliased names without a real snapshot).
    pub fn empty() -> Self {
        Self {
            tensors: HashMap::new(),
            metadata: HashMap::new(),
            source_reads: Default::default(),
            accessed: RefCell::new(std::collections::HashSet::new()),
            planned_convrot: HashMap::new(),
            planned_fp8: HashMap::new(),
            native_deltas: HashMap::new(),
        }
    }

    /// Load a single `.safetensors` file (tensors + metadata).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_projection_layout(path, |_| false)
    }
    /// Cancellation-aware counterpart of [`Self::from_file`]. Checks `cancel` before opening
    /// and after reading headers/tensors, releasing acquired arrays on cancellation (`WGT-5`).
    pub fn from_file_cancelable(
        path: impl AsRef<Path>,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::from_file_with_layout_cancelable(path, |_| false, |_, _| Dtype::Bfloat16, cancel)
    }
    pub fn from_file_with_projection_layout(
        path: impl AsRef<Path>,
        expert_key: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::from_file_with_layout(path, expert_key, |_, _| Dtype::Bfloat16)
    }
    pub fn from_file_with_layout(
        path: impl AsRef<Path>,
        expert_key: impl Fn(&str) -> bool,
        dense_dtype: impl Fn(&str, &HashMap<String, Array>) -> Dtype,
    ) -> Result<Self> {
        Self::from_file_with_layout_cancelable(
            path,
            expert_key,
            dense_dtype,
            &gen_core::CancelFlag::new(),
        )
    }
    pub fn from_file_with_layout_cancelable(
        path: impl AsRef<Path>,
        expert_key: impl Fn(&str) -> bool,
        dense_dtype: impl Fn(&str, &HashMap<String, Array>) -> Dtype,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        cancel.check_or(|| Error::Canceled)?;
        let (mut tensors, metadata) = Self::read_file(path.as_ref())?;
        cancel.check_or(|| Error::Canceled)?;
        let declarations: Vec<_> = metadata
            .get("_quantization_metadata")
            .cloned()
            .into_iter()
            .collect();
        let source_reads = mlx_layers::source::prepare_sources_with_layout(
            &mut tensors,
            &[path.as_ref().to_owned()],
            &declarations,
            expert_key,
            dense_dtype,
        )?;
        cancel.check_or(|| Error::Canceled)?;
        Ok(Self {
            source_reads,
            tensors,
            metadata,
            accessed: RefCell::new(std::collections::HashSet::new()),
            planned_convrot: HashMap::new(),
            planned_fp8: HashMap::new(),
            native_deltas: HashMap::new(),
        })
    }

    #[allow(clippy::type_complexity)]
    fn read_file(path: &Path) -> Result<(HashMap<String, Array>, HashMap<String, String>)> {
        #[cfg(feature = "model-inference-proof")]
        let __input_path = path;
        let (tensors, metadata) = gen_core::__model_input_reader!(
load_safetensors_on_cpu(path),
"crates/media/mlx-gen/src/weights.rs::from_file::Array::load_safetensors_with_metadata@1543",
TensorInput,
path,
|__model_input_path| load_safetensors_on_cpu(__model_input_path)
)?;
        #[cfg(feature = "model-inference-proof")]
        gen_core::model_input_proof::record_model_weight_paths(
            "mlx-gen::Weights::from_file",
            &[__input_path],
        );
        Ok((tensors, metadata))
    }

    /// A component may use a fixed subset of a shard set. Each shard passes through the same
    /// physical file reader and source receipt, then the selected rows bind as a single checkpoint
    /// so an authoritative declaration or scale can live on a different shard.
    pub fn from_selected_files(
        paths: &[PathBuf],
        include: impl Fn(&Path, &str) -> bool,
    ) -> Result<Self> {
        Self::from_selected_files_cancelable(paths, &gen_core::CancelFlag::new(), include)
    }

    /// Cancellation-aware counterpart of [`Self::from_selected_files`]: polls `cancel` at every
    /// shard and tensor boundary, releasing partially loaded tensors on cancellation (`WGT-5`).
    pub fn from_selected_files_cancelable(
        paths: &[PathBuf],
        cancel: &gen_core::CancelFlag,
        include: impl Fn(&Path, &str) -> bool,
    ) -> Result<Self> {
        let mut guard = gen_core::weight_plan::BatchCancelGuard::new(cancel);
        guard.checkpoint_or(|| Error::Canceled)?;
        mlx_llm::load_progress::register_files(paths);
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        let mut tables = Vec::new();
        let mut excluded = std::collections::HashSet::new();
        for path in paths {
            guard.checkpoint_or(|| Error::Canceled)?;
            let (shard, meta) = Self::read_file(path)?;
            tables.extend(meta.get("_quantization_metadata").cloned());
            metadata.extend(meta);
            for (key, a) in shard {
                guard.checkpoint_or(|| Error::Canceled)?;
                if !include(path, &key) {
                    excluded.insert(key.clone());
                }
                if tensors.insert(key.clone(), a).is_some() {
                    return Err(Error::Msg(format!(
                        "duplicate key {key} in {}",
                        path.display()
                    )));
                }
            }
        }
        guard.checkpoint_or(|| Error::Canceled)?;
        let selected_weights: std::collections::HashSet<_> = tensors
            .keys()
            .filter(|key| key.ends_with(".weight") && !excluded.contains(*key))
            .filter_map(|key| key.strip_suffix(".weight").map(str::to_owned))
            .collect();
        tensors.retain(|key, _| {
            !excluded.contains(key)
                || gen_core::checkpoint_codec::projection_companion_base(key)
                    .is_some_and(|base| selected_weights.contains(base))
        });
        let mut weights = Self::from_source_map(tensors, paths, &tables)?;
        weights.metadata = metadata;
        guard.commit();
        Ok(weights)
    }

    /// Evaluate every retained array before a mutation-sensitive source read is considered complete.
    ///
    /// MLX safetensors loads and the remap/cast operations layered on top of them are lazy. A caller
    /// that only constructs a [`Weights`] value inside `PinnedWeightsFile::read_unchanged` would
    /// otherwise run the post-read fingerprint check before the file-backed graph had consumed its
    /// payload. Provider loaders call this after their final normalization so both source arrays and
    /// derived casts/dequantizations are materialized while the pin guard is still active.
    ///
    /// Materializing is also the load boundary at which the GPU's view of every fresh buffer is
    /// verified against the CPU's ([`crate::coherence`], sc-22414), before any graph consumes it.
    ///
    /// Evaluation is batched at [`Self::MATERIALIZE_BATCH_BYTES`] in sorted-key order so a cold
    /// multi-gigabyte checkpoint never becomes one submission.
    pub fn materialize(&self) -> Result<()> {
        self.materialize_cancelable(&gen_core::CancelFlag::new())
    }

    /// Cancellation-aware counterpart of [`Self::materialize`]: polls `cancel` at every
    /// [`Self::MATERIALIZE_BATCH_BYTES`] batch boundary so multi-gigabyte materializations abort
    /// promptly without submitting remaining batches (`WGT-5`).
    pub fn materialize_cancelable(&self, cancel: &gen_core::CancelFlag) -> Result<()> {
        let mut named: Vec<(&str, &Array)> = self
            .tensors
            .iter()
            .map(|(key, array)| (key.as_str(), array))
            .collect();
        Self::materialize_and_verify_cancelable(&mut named, cancel)?;
        for (key, array) in named {
            cancel.check_or(|| Error::Canceled)?;
            self.source_reads.materialized(key, array)?;
        }
        Ok(())
    }

    /// Upper bound on the bytes one [`Self::materialize`] / [`Self::materialize_accessed`] batch
    /// evaluates at once.
    pub const MATERIALIZE_BATCH_BYTES: usize = 512 * 1024 * 1024;

    fn materialize_and_verify(named: &mut [(&str, &Array)]) -> Result<()> {
        Self::materialize_and_verify_cancelable(named, &gen_core::CancelFlag::new())
    }

    fn materialize_and_verify_cancelable(
        named: &mut [(&str, &Array)],
        cancel: &gen_core::CancelFlag,
    ) -> Result<()> {
        let mut guard = gen_core::weight_plan::BatchCancelGuard::new(cancel);
        guard.checkpoint_or(|| Error::Canceled)?;
        named.sort_unstable_by_key(|(key, _)| *key);
        let mut start = 0;
        let mut bytes = 0usize;
        for end in 0..named.len() {
            bytes = bytes.saturating_add(named[end].1.nbytes());
            if bytes >= Self::MATERIALIZE_BATCH_BYTES {
                guard.checkpoint_or(|| Error::Canceled)?;
                Self::materialize_batch(&named[start..=end])?;
                guard.checkpoint_batch_or(bytes as u64, || Error::Canceled)?;
                start = end + 1;
                bytes = 0;
            }
        }
        if start < named.len() {
            guard.checkpoint_or(|| Error::Canceled)?;
            Self::materialize_batch(&named[start..])?;
            guard.checkpoint_batch_or(bytes as u64, || Error::Canceled)?;
        }
        guard.commit();
        Ok(())
    }

    /// Every materialize path evaluates through here. The batch's pending safetensors reads are
    /// evaluated first, on their own: MLX runs a `Load` on its CPU stream, and evaluating a derived
    /// array (a GPU-stream cast/transpose/remap) over an unread `Load` makes the Metal command
    /// buffer wait on the disk read — on a slow or external drive past the GPU watchdog
    /// (`kIOGPUCommandBufferCallbackErrorTimeout`; sd3, ideogram and seedvr2 in the sc-24245
    /// campaign). Reading the loads first means the GPU only ever sees resident inputs.
    fn materialize_batch(batch: &[(&str, &Array)]) -> Result<()> {
        let bytes = || {
            batch.iter().fold(0usize, |total, (_, array)| {
                total.saturating_add(array.nbytes())
            })
        };
        crate::ios_quantum::diagnostic_load_stage(0, bytes);
        mlx_rs::transforms::eval_pending_loads(batch.iter().map(|(_, array)| *array))?;
        crate::ios_quantum::diagnostic_load_stage(1, bytes);
        mlx_rs::transforms::eval(batch.iter().map(|(_, array)| *array))?;
        crate::ios_quantum::diagnostic_load_stage(2, bytes);
        crate::coherence::verify_gpu_view(batch.iter().copied())?;
        crate::ios_quantum::diagnostic_load_stage(3, bytes);
        Ok(())
    }

    /// Evaluate only tensors read through [`Self::get`] / [`Self::require`] since the last drain.
    /// Block-window loaders use this before [`Self::remove_accessed`] so the source bytes for the
    /// current window are consumed under its immutable-file guard without evaluating the rest of the
    /// checkpoint and defeating bounded residency.
    ///
    /// Like [`Self::materialize`], this verifies the GPU's view of each window's fresh buffers
    /// against the CPU's before the window's blocks consume them (sc-22414).
    pub fn materialize_accessed(&self) -> Result<()> {
        self.materialize_accessed_cancelable(&gen_core::CancelFlag::new())
    }

    /// Cancellation-aware counterpart of [`Self::materialize_accessed`].
    pub fn materialize_accessed_cancelable(&self, cancel: &gen_core::CancelFlag) -> Result<()> {
        let accessed = self.accessed.borrow();
        let mut named: Vec<(&str, &Array)> = accessed
            .iter()
            .filter_map(|key| self.tensors.get(key).map(|array| (key.as_str(), array)))
            .collect();
        Self::materialize_and_verify_cancelable(&mut named, cancel)?;
        for (key, array) in named {
            cancel.check_or(|| Error::Canceled)?;
            self.source_reads.materialized(key, array)?;
        }
        Ok(())
    }

    /// [`Self::materialize`]'s evaluate-and-verify pass over arrays that have already **left** a
    /// map — the same batching and the same sc-22414 GPU-view check, for a loader whose source
    /// handles must be verified later than its build (a resident DiT verifies its block bodies only
    /// after the AdaLN eviction, so the check never raises the phase peak).
    pub fn materialize_named<'a>(named: &mut [(&'a str, &'a Array)]) -> Result<()> {
        Self::materialize_and_verify(named)
    }

    /// Cancellation-aware counterpart of [`Self::materialize_named`].
    pub fn materialize_named_cancelable<'a>(
        named: &mut [(&'a str, &'a Array)],
        cancel: &gen_core::CancelFlag,
    ) -> Result<()> {
        Self::materialize_and_verify_cancelable(named, cancel)
    }

    /// Handle copies of every tensor read through [`Self::get`] / [`Self::require`] so far that is
    /// still in the map, in sorted-key order. `Array` is refcounted, so these are the **same
    /// buffers** the built model holds — retaining them adds no bytes, and a loader can hand them
    /// to [`Self::materialize_named`] at the point in its residency schedule where the load must be
    /// verified without changing what is resident.
    pub fn accessed_entries(&self) -> Vec<(String, Array)> {
        let accessed = self.accessed.borrow();
        let mut named: Vec<(String, Array)> = accessed
            .iter()
            .filter_map(|key| {
                self.tensors
                    .get(key)
                    .map(|array| (key.clone(), array.clone()))
            })
            .collect();
        named.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        named
    }

    /// Load an FP8-capable safetensors file, preserving native projection codes.
    ///
    /// Non-projection tensors take the dense representation selected by the logical source plan.
    pub fn from_file_with_fp8(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_fp8_filter(path, |_| true)
    }

    /// Cancellation-aware counterpart of [`Self::from_file_with_fp8`].
    pub fn from_file_with_fp8_cancelable(
        path: impl AsRef<Path>,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::from_file_with_fp8_filter_cancelable(path, cancel, |_| true)
    }

    /// Load only the selected tensors from an fp8-capable safetensors file.
    ///
    /// Filtering happens on tensor names before any MLX array is created. Component-staged loaders
    /// use this for fused checkpoints so a text-only phase never transiently materializes the
    /// transformer or VAE.
    pub fn from_file_with_fp8_filter(
        path: impl AsRef<Path>,
        include: impl FnMut(&str) -> bool,
    ) -> Result<Self> {
        Self::from_file_with_fp8_filter_cancelable(path, &gen_core::CancelFlag::new(), include)
    }

    /// Cancellation-aware counterpart of [`Self::from_file_with_fp8_filter`]: polls `cancel`
    /// before mmap, after header parsing, and at every tensor decode boundary via
    /// [`gen_core::weight_plan::BatchCancelGuard`], clearing `LoadActivity` and releasing partial
    /// arrays on cancellation (`WGT-2`, `WGT-5`).
    pub fn from_file_with_fp8_filter_cancelable(
        path: impl AsRef<Path>,
        cancel: &gen_core::CancelFlag,
        mut include: impl FnMut(&str) -> bool,
    ) -> Result<Self> {
        cancel.check_or(|| Error::Canceled)?;
        #[cfg(feature = "model-inference-proof")]
        let __input_path = path.as_ref();
        let file = gen_core::__model_input_choose!(
            std::fs::File::open(path.as_ref()),
            std::fs::File::open(__input_path)
        )?;
        // SAFETY: the mapping is read-only and remains alive until every borrowed
        // TensorView has been copied into MLX-owned array storage below.
        let bytes = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let context = gen_core::LoadActivityContext::capture();
        context.reset_file(path.as_ref());
        let progress = context.file(
            gen_core::LoadActivityPhase::Loading,
            path.as_ref(),
            Some(bytes.len() as u64),
        );
        let safe = safetensors_fp8::SafeTensors::deserialize(&bytes).map_err(|error| {
            Error::from(format!("loading {}: {error}", path.as_ref().display()))
        })?;
        // deserialize has read the length prefix and JSON header, without touching tensor payloads.
        let header_len =
            u64::from_le_bytes(bytes[..8].try_into().expect("validated length prefix"));
        progress.add_bytes(8 + header_len);
        let mut guard = gen_core::weight_plan::BatchCancelGuard::new(cancel);
        guard.checkpoint_or(|| Error::Canceled)?;
        let mut tensors = HashMap::new();
        let selected: std::collections::HashSet<_> = safe
            .names()
            .into_iter()
            .filter(|k| include(k))
            .map(|k| k.to_string())
            .collect();
        for (name, view) in safe.tensors() {
            guard.checkpoint_or(|| Error::Canceled)?;
            let companion = gen_core::checkpoint_codec::projection_companion_base(&name)
                .is_some_and(|base| selected.contains(&format!("{base}.weight")));
            if !selected.contains(&name) && !companion {
                continue;
            }
            let shape: Vec<i32> = view
                .shape()
                .iter()
                .map(|&dim| {
                    i32::try_from(dim).map_err(|_| {
                        Error::Msg(format!(
                            "loading {}: tensor {name:?} dimension {dim} exceeds MLX i32 shape range",
                            path.as_ref().display()
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            let value = if matches!(
                view.dtype(),
                safetensors_fp8::Dtype::F8_E4M3 | safetensors_fp8::Dtype::F8_E5M2
            ) {
                let elements = shape.iter().try_fold(1i32, |count, &dim| {
                    count.checked_mul(dim).ok_or_else(|| {
                        Error::Msg(format!(
                            "loading {}: fp8 tensor {name:?} element count exceeds MLX's i32 \
                             Array::from_slice range",
                            path.as_ref().display()
                        ))
                    })
                })?;
                if elements as usize != view.data().len() {
                    return Err(Error::Msg(format!(
                        "loading {}: fp8 tensor {name:?} shape describes {elements} elements but \
                         stores {} bytes",
                        path.as_ref().display(),
                        view.data().len()
                    )));
                }
                Array::from_slice(view.data(), &shape)
            } else {
                let dtype = match view.dtype() {
                    safetensors_fp8::Dtype::BOOL => Dtype::Bool,
                    safetensors_fp8::Dtype::U8 | safetensors_fp8::Dtype::F8_E8M0 => Dtype::Uint8,
                    safetensors_fp8::Dtype::U16 => Dtype::Uint16,
                    safetensors_fp8::Dtype::U32 => Dtype::Uint32,
                    safetensors_fp8::Dtype::U64 => Dtype::Uint64,
                    safetensors_fp8::Dtype::I8 => Dtype::Int8,
                    safetensors_fp8::Dtype::I16 => Dtype::Int16,
                    safetensors_fp8::Dtype::I32 => Dtype::Int32,
                    safetensors_fp8::Dtype::I64 => Dtype::Int64,
                    safetensors_fp8::Dtype::F16 => Dtype::Float16,
                    safetensors_fp8::Dtype::BF16 => Dtype::Bfloat16,
                    safetensors_fp8::Dtype::F32 => Dtype::Float32,
                    safetensors_fp8::Dtype::F64 => Dtype::Float64,
                    other => {
                        return Err(Error::Msg(format!(
                            "loading {}: unsupported tensor dtype {other:?}",
                            path.as_ref().display()
                        )))
                    }
                };
                // MLX copies the TensorView bytes into its own array storage.
                unsafe {
                    Array::from_raw_data(
                        view.data().as_ptr().cast::<std::ffi::c_void>(),
                        &shape,
                        dtype,
                    )
                }
            };
            progress.add_bytes(view.data().len() as u64);
            guard.checkpoint_batch_or(view.data().len() as u64, || Error::Canceled)?;
            tensors.insert(name.to_owned(), value);
        }
        guard.commit();
        #[cfg(feature = "model-inference-proof")]
        gen_core::model_input_proof::record_reader_paths(
            "mlx-gen::Weights::from_file_with_fp8_filter",
            gen_core::model_input_proof::InputRole::ModelWeights,
            &[__input_path],
        );
        let declarations = gen_core::safetensors_path_quantization_metadata(path.as_ref())?
            .into_iter()
            .collect::<Vec<_>>();
        let source_reads = mlx_layers::source::prepare_sources(
            &mut tensors,
            &[path.as_ref().to_owned()],
            &declarations,
        )?;
        Ok(Self {
            source_reads,
            tensors,
            metadata: HashMap::new(),
            accessed: RefCell::new(std::collections::HashSet::new()),
            planned_convrot: HashMap::new(),
            planned_fp8: HashMap::new(),
            native_deltas: HashMap::new(),
        })
    }

    /// Load and merge every `.safetensors` file under `dir` (sharded checkpoints). Keys
    /// across shards are disjoint, so a plain merge reconstructs the full tensor set
    /// without parsing the index — no torch, no shard map needed.
    ///
    /// Hidden entries are skipped: macOS AppleDouble sidecars (`._model.safetensors`) carry the
    /// `.safetensors` extension but are not shards, and sort ahead of the real file — see
    /// [`gen_core::weightsmeta::is_hidden_file`].
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dir_with_projection_layout(dir, |_| false)
    }
    /// Cancellation-aware counterpart of [`Self::from_dir`].
    pub fn from_dir_cancelable(
        dir: impl AsRef<Path>,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::from_dir_with_layout_cancelable(dir, |_| false, |_, _| Dtype::Bfloat16, cancel)
    }
    pub fn from_dir_with_projection_layout(
        dir: impl AsRef<Path>,
        expert_key: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::from_dir_with_layout(dir, expert_key, |_, _| Dtype::Bfloat16)
    }
    pub fn from_dir_with_layout(
        dir: impl AsRef<Path>,
        expert_key: impl Fn(&str) -> bool,
        dense_dtype: impl Fn(&str, &HashMap<String, Array>) -> Dtype,
    ) -> Result<Self> {
        Self::from_dir_with_layout_cancelable(
            dir,
            expert_key,
            dense_dtype,
            &gen_core::CancelFlag::new(),
        )
    }
    fn from_dir_with_layout_cancelable(
        dir: impl AsRef<Path>,
        expert_key: impl Fn(&str) -> bool,
        dense_dtype: impl Fn(&str, &HashMap<String, Array>) -> Dtype,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        cancel.check_or(|| Error::Canceled)?;
        let dir = dir.as_ref();
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .filter(|p| !gen_core::weightsmeta::is_hidden_file(p))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no .safetensors files in {}", dir.display()).into());
        }
        Self::from_paths_with_projection_layout_cancelable(
            &files,
            dir,
            expert_key,
            dense_dtype,
            cancel,
        )
    }

    /// Load a previously selected shard set with the same disjoint-key and metadata behavior as
    /// [`Self::from_dir`]. The caller chooses and validates the complete path list before loading.
    pub fn from_paths(files: &[PathBuf], source_dir: &Path) -> Result<Self> {
        Self::from_paths_with_projection_layout_cancelable(
            files,
            source_dir,
            |_| false,
            |_, _| Dtype::Bfloat16,
            &gen_core::CancelFlag::new(),
        )
    }
    /// Cancellation-aware counterpart of [`Self::from_paths`]: checks `cancel` at every shard and
    /// tensor merge boundary, dropping partial tensors on cancellation (`WGT-5`).
    pub fn from_paths_cancelable(
        files: &[PathBuf],
        source_dir: &Path,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::from_paths_with_projection_layout_cancelable(
            files,
            source_dir,
            |_| false,
            |_, _| Dtype::Bfloat16,
            cancel,
        )
    }
    fn from_paths_with_projection_layout_cancelable(
        files: &[PathBuf],
        source_dir: &Path,
        expert_key: impl Fn(&str) -> bool,
        dense_dtype: impl Fn(&str, &HashMap<String, Array>) -> Dtype,
        cancel: &gen_core::CancelFlag,
    ) -> Result<Self> {
        let mut guard = gen_core::weight_plan::BatchCancelGuard::new(cancel);
        guard.checkpoint_or(|| Error::Canceled)?;
        if files.is_empty() {
            return Err(format!("no .safetensors files in {}", source_dir.display()).into());
        }
        mlx_llm::load_progress::register_files(files);
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        let mut declarations = Vec::new();
        for f in files {
            guard.checkpoint_or(|| Error::Canceled)?;
            // Name the offending file: the underlying mlx-c error carries only its own C++ source
            // location, so a corrupt/foreign file in a shard dir was previously undiagnosable.
            let (t, m) = gen_core::__model_input_reader!(
load_safetensors_on_cpu(f),
"crates/media/mlx-gen/src/weights.rs::from_paths::Array::load_safetensors_with_metadata@13609",
TensorInput,
f,
|__model_input_path| load_safetensors_on_cpu(__model_input_path)
)
            .map_err(|e| Error::from(format!("loading shard {}: {e}", f.display())))?;
            // Shards are expected to be disjoint; a key collision means the shard set is wrong (e.g.
            // a stray extra file in the dir) and a plain `extend` would silently let the later shard
            // win, loading a partially-wrong tensor set. Surface it instead (F-032). Metadata is
            // descriptive (per-shard `__metadata__`), so a later-wins merge there is benign.
            for (k, v) in t {
                guard.checkpoint_or(|| Error::Canceled)?;
                if tensors.insert(k.clone(), v).is_some() {
                    return Err(format!(
                        "duplicate tensor key `{k}` across shards in {} (non-disjoint shard set)",
                        source_dir.display()
                    )
                    .into());
                }
            }
            declarations.extend(m.get("_quantization_metadata").cloned());
            metadata.extend(m);
        }
        guard.checkpoint_or(|| Error::Canceled)?;
        #[cfg(feature = "model-inference-proof")]
        gen_core::model_input_proof::record_model_weight_paths(
            "mlx-gen::Weights::from_paths",
            files,
        );
        let source_reads = mlx_layers::source::prepare_sources_with_layout(
            &mut tensors,
            files,
            &declarations,
            expert_key,
            dense_dtype,
        )?;
        guard.checkpoint_or(|| Error::Canceled)?;
        guard.commit();
        Ok(Self {
            source_reads,
            tensors,
            metadata,
            accessed: RefCell::new(std::collections::HashSet::new()),
            planned_convrot: HashMap::new(),
            planned_fp8: HashMap::new(),
            native_deltas: HashMap::new(),
        })
    }

    /// Inspect an array's metadata without consuming its loader key. This borrows the original
    /// handle: it neither records access, clones a key/array, nor evaluates a lazy tensor.
    pub fn peek(&self, key: &str) -> Option<&Array> {
        self.tensors.get(key)
    }

    pub fn get(&self, key: &str) -> Option<&Array> {
        let value = self.tensors.get(key)?;
        self.accessed.borrow_mut().insert(key.to_owned());
        Some(value)
    }

    /// Get a tensor by key, returning an error (not panicking) when it is absent.
    pub fn require(&self, key: &str) -> Result<&Array> {
        let value = self
            .tensors
            .get(key)
            .ok_or_else(|| Error::MissingTensor(key.to_string()))?;
        self.accessed.borrow_mut().insert(key.to_owned());
        Ok(value)
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub(crate) fn insert_convrot(
        &mut self,
        base: &str,
        geometry: gen_core::convrot_int8::ConvRotInt8,
        codes: Array,
        scales: Array,
    ) {
        self.insert(format!("{base}.weight"), codes);
        self.insert(format!("{base}.weight_scale"), scales);
        self.planned_convrot.insert(base.to_owned(), geometry);
    }

    pub(crate) fn insert_fp8(
        &mut self,
        base: &str,
        p: mlx_layers::fp8::Fp8Linear,
        has_scale: bool,
        has_input: bool,
    ) {
        self.insert(format!("{base}.weight"), p.codes().clone());
        if has_scale {
            self.insert(format!("{base}.weight_scale"), p.scales().clone());
        }
        if has_input {
            self.insert(format!("{base}.input_scale"), p.input_scale().clone());
        }
        self.planned_fp8.insert(base.to_owned(), p);
    }

    pub(crate) fn planned_fp8(&self, base: &str) -> Option<&mlx_layers::fp8::Fp8Linear> {
        self.planned_fp8.get(base)
    }

    /// Whether a physical companion belongs to a validated native projection in this map.
    pub fn is_native_companion(&self, key: &str) -> bool {
        key.strip_suffix(".weight_scale").is_some_and(|base| {
            self.planned_convrot.contains_key(base) || self.planned_fp8.contains_key(base)
        }) || key
            .strip_suffix(".input_scale")
            .is_some_and(|base| self.planned_fp8.contains_key(base))
    }

    pub(crate) fn planned_convrot(
        &self,
        base: &str,
    ) -> Option<gen_core::convrot_int8::ConvRotInt8> {
        self.planned_convrot.get(base).copied()
    }

    /// Insert (or overwrite) a tensor under `key`. Used by checkpoint remapping (diffusers →
    /// internal names + conv-weight transposes) when loading real weights.
    pub fn insert(&mut self, key: impl Into<String>, tensor: Array) {
        let key = key.into();
        Self::invalidate_projection_deltas(&mut self.native_deltas, &key);
        if let Some(base) = key
            .strip_suffix(".weight")
            .or_else(|| key.strip_suffix(".weight_scale"))
            .or_else(|| key.strip_suffix(".input_scale"))
        {
            self.planned_convrot.remove(base);
            self.planned_fp8.remove(base);
        }
        self.tensors.insert(key, tensor);
    }

    /// Copy the tensor at `from` to the new key `to` (no-op if `from` is absent). A convenience
    /// for the identity-but-renamed entries in a checkpoint→internal mapping.
    pub fn alias(&mut self, from: &str, to: &str) {
        let deltas = self
            .projection_base_for_key(from)
            .and_then(|base| self.native_deltas.get(base))
            .cloned();
        self.alias_tensor(from, to);
        if let Some(deltas) = deltas {
            let dest = to
                .strip_suffix(".weight")
                .or_else(|| to.strip_suffix("_weight"))
                .unwrap_or(to);
            self.native_deltas.insert(dest.to_owned(), deltas);
        }
    }

    fn alias_tensor(&mut self, from: &str, to: &str) {
        if let Some(t) = self.tensors.get(from).cloned() {
            self.source_reads.alias(from, to);
            if let Some(source) = self.projection_base_for_key(from) {
                let dest = to
                    .strip_suffix(".weight")
                    .or_else(|| to.strip_suffix("_weight"))
                    .unwrap_or(to);
                for suffix in [".comfy_quant", ".weight_scale", ".input_scale"] {
                    if let Some(array) = self.tensors.get(&format!("{source}{suffix}")).cloned() {
                        self.tensors.insert(format!("{dest}{suffix}"), array);
                    }
                }
                if let Some(fp8) = self.planned_fp8(source).cloned() {
                    let scaled = self.tensors.contains_key(&format!("{source}.weight_scale"));
                    let input = self.tensors.contains_key(&format!("{source}.input_scale"));
                    self.insert_fp8(dest, fp8, scaled, input);
                    return;
                }
                if let Some(geometry) = self.planned_convrot(source) {
                    if let Some(scale) =
                        self.tensors.get(&format!("{source}.weight_scale")).cloned()
                    {
                        self.insert_convrot(dest, geometry, t, scale);
                        return;
                    }
                }
            }
            self.insert(to, t);
        }
    }

    fn invalidate_projection_deltas(deltas: &mut HashMap<String, Vec<Array>>, key: &str) {
        if deltas.is_empty() {
            return;
        }
        let base = gen_core::checkpoint_codec::projection_companion_base(key)
            .or_else(|| key.strip_suffix(".weight"))
            .or_else(|| key.strip_suffix("_weight"))
            .unwrap_or(key);
        deltas.remove(base);
    }

    /// Remove and return the tensor at `key` (`None` if absent). Lets a **consuming** loader release
    /// each source tensor from the map as soon as it has been copied/quantized into the built model, so
    /// the source and the growing built model don't both stay resident — bounding the load-time
    /// unified-memory transient to ~the built size (sc-11030; the gpt-oss encoder is otherwise a
    /// 13 GB-source + 21/63 GB-built spike). MLX returns the dropped buffer to its reuse pool.
    pub fn remove(&mut self, key: &str) -> Option<Array> {
        if self.tensors.contains_key(key) {
            Self::invalidate_projection_deltas(&mut self.native_deltas, key);
        }
        if let Some(base) = key
            .strip_suffix(".weight")
            .or_else(|| key.strip_suffix(".weight_scale"))
            .or_else(|| key.strip_suffix(".input_scale"))
        {
            self.planned_convrot.remove(base);
            self.planned_fp8.remove(base);
        }
        self.tensors.remove(key)
    }

    /// Drop every tensor whose key starts with `prefix` (e.g. `"model.layers.7."` once layer 7 is
    /// built). The companion to [`remove`](Self::remove) for a whole sub-module's source tensors.
    pub fn remove_prefix(&mut self, prefix: &str) {
        self.tensors.retain(|key, _| {
            if key.starts_with(prefix) {
                Self::invalidate_projection_deltas(&mut self.native_deltas, key);
                false
            } else {
                true
            }
        });
        self.planned_fp8
            .retain(|base, _| self.tensors.contains_key(&format!("{base}.weight")));
        self.planned_convrot.retain(|base, _| {
            self.tensors.contains_key(&format!("{base}.weight"))
                && self.tensors.contains_key(&format!("{base}.weight_scale"))
        });
    }

    /// Remove every tensor successfully read through [`require`](Self::require) since the previous
    /// call. A consuming loader can then reject any requested-prefix key left behind, which makes an
    /// omitted constructor read observable instead of hiding it behind wholesale prefix deletion.
    pub fn remove_accessed(&mut self) {
        let accessed = std::mem::take(self.accessed.get_mut());
        for key in accessed {
            self.remove(&key);
        }
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Every stored key that has **not** been read through [`get`](Self::get)/[`require`](Self::require)
    /// so far — the complement of `remove_accessed`'s tracking set. A loader-conformance test builds a
    /// candidate weight map, constructs the model against it, then asserts this is empty to prove no
    /// tensor was silently ignored (sc-18758: e.g. a config that says `ff_bias:false` must not merely
    /// skip *requiring* the bias — a test wants to also confirm nothing else in the map went unread).
    pub fn unused_keys(&self) -> Vec<&str> {
        let accessed = self.accessed.borrow();
        self.tensors
            .keys()
            .map(String::as_str)
            .filter(|k| !accessed.contains(*k))
            .collect()
    }

    /// Export raw checkpoint tensors, excluding runtime adapters, metadata and access bookkeeping.
    /// Keep the `Weights` view through model construction when applying projection deltas.
    /// The logical-weight reader uses this to unify the ordinary lazy loader with its fp8-view
    /// loader, which never has metadata to begin with.
    pub fn into_tensors(mut self) -> HashMap<String, Array> {
        for (base, fp8) in self.planned_fp8 {
            let shape = fp8.shape();
            let desc = if fp8.format == gen_core::comfy_quant::ComfyQuantFormat::Mxfp8 {
                format!(
                    r#"{{"format":"mxfp8","orig_shape":[{},{}]}}"#,
                    shape[0], shape[1]
                )
            } else {
                format!(r#"{{"format":"{}"}}"#, fp8.format.as_str())
            };
            self.tensors
                .entry(format!("{base}.weight_scale"))
                .or_insert_with(|| fp8.scales().clone());
            self.tensors.insert(
                format!("{base}.comfy_quant"),
                Array::from_slice(desc.as_bytes(), &[desc.len() as i32]),
            );
        }
        for (base, geometry) in self.planned_convrot {
            self.tensors
                .entry(format!("{base}.comfy_quant"))
                .or_insert_with(|| {
                    mlx_layers::convrot_int8::descriptor_array(geometry.rotation_group)
                });
        }
        self.tensors
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Cast every tensor to `dtype` in place — mirrors the way a reference loader downcasts the
    /// whole checkpoint at load (e.g. the vendored SDXL `_load_safetensor_weights(..., float16=True)`
    /// applies `v.astype(mx.float16)` to every tensor). A no-op when `dtype` already matches.
    pub fn cast_all(&mut self, dtype: Dtype) -> Result<()> {
        self.cast_matching(dtype, |_| true)
    }

    /// Physical arrays owned by native projections. Eager loaders can evaluate or cast
    /// each dense tensor separately while leaving the weight and its scales byte-exact.
    pub fn native_tensor_keys(&self) -> std::collections::HashSet<String> {
        self.tensors
            .keys()
            .filter_map(|key| key.strip_suffix(".comfy_quant"))
            .chain(self.planned_convrot.keys().map(String::as_str))
            .chain(self.planned_fp8.keys().map(String::as_str))
            .flat_map(|base| {
                [
                    "",
                    ".weight",
                    "_weight",
                    ".bias",
                    ".weight_scale",
                    ".input_scale",
                    ".comfy_quant",
                ]
                .into_iter()
                .map(move |suffix| format!("{base}{suffix}"))
            })
            .filter(|key| self.tensors.contains_key(key))
            .collect()
    }

    /// Cast tensors selected by key while preserving every unselected tensor verbatim.
    /// This is useful for mixed-storage modules whose large projection/embedding weights use a
    /// compact dtype while norms, packed codes, scales, and unrelated subtrees retain theirs.
    pub fn cast_matching(
        &mut self,
        dtype: Dtype,
        mut selected: impl FnMut(&str) -> bool,
    ) -> Result<()> {
        let native = self.native_tensor_keys();
        for (key, value) in &mut self.tensors {
            if !native.contains(key) && selected(key) && value.dtype() != dtype {
                *value = value.as_dtype(dtype)?;
            }
        }
        Ok(())
    }

    /// Cast every **dense floating** tensor to `dtype`, leaving an affine quantization pack exactly
    /// as stored: integer codes are not floating, and a pack's `{base}.scales` / `{base}.biases`
    /// companions keep the dtype the quantizer wrote them at (the dequantize kernel reads them at
    /// that width).
    ///
    /// This is the load-time downcast for a **pre-quantized** snapshot, which [`Self::cast_all`] must
    /// never touch (it would corrupt the u32 codes and re-round the scales). Skipping the cast
    /// outright is the other wrong answer: a packed snapshot still carries dense convolutions, norms
    /// and embeddings, and a producer that wrote those at f32 would leave them resident — and
    /// running — at twice the width a dense load of the same model gets (sc-26268: the published
    /// `illustrious-xl-v2` q4 U-Net carries 1.33 GB of f32 dense leaves where `sdxl` q4 has 0.67 GB
    /// at f16). Reads only dtypes and key names, so no tensor is evaluated or marked accessed.
    pub fn cast_unpacked_floats(&mut self, dtype: Dtype) -> Result<()> {
        for (key, value) in &mut self.tensors {
            let floating = matches!(
                value.dtype(),
                Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 | Dtype::Float64
            );
            let pack_companion = key.ends_with(".scales")
                || key.ends_with(".biases")
                || key.ends_with(".weight_scale")
                || key.ends_with(".input_scale");
            if floating && !pack_companion && value.dtype() != dtype {
                *value = value.as_dtype(dtype)?;
            }
        }
        Ok(())
    }
}

/// Cast to a target compute dtype (e.g. bf16, mirroring mflux's torch_convert downcast). A thin
/// `as_dtype` passthrough — kept as a named helper so call sites read as an explicit downcast (and
/// `as_dtype` itself no-ops when the dtype already matches) (F-089).
pub fn to_dtype(a: &Array, dtype: Dtype) -> Result<Array> {
    Ok(a.as_dtype(dtype)?)
}

/// Upcast to `f32`. The common case of [`to_dtype`] — providers that pin reductions/preprocessing
/// to f32 (e.g. scail2's CLIP/preprocess islands) call this so the intent reads at the use site.
pub fn to_f32(a: &Array) -> Result<Array> {
    Ok(a.as_dtype(Dtype::Float32)?)
}

/// Build a dotted tensor key from a `prefix` and a leaf `name`, collapsing the empty-prefix case
/// (so a root module addresses `"weight"`, a nested one `"blocks.0.weight"`). The Rust analogue of
/// the fork's `f"{prefix}.{name}"` key assembly — shared so provider loaders/text-encoders that
/// walk `tree_flatten`-style names don't each re-spell it.
pub fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

impl mlx_layers::MlxWeightSource for Weights {
    fn peek(&self, key: &str) -> Option<&Array> {
        Weights::peek(self, key)
    }
    fn require(&self, key: &str) -> Result<&Array> {
        Weights::require(self, key)
    }
    fn observation(&self, key: &str) -> Option<mlx_layers::source::Observation> {
        self.source_reads.get(key)
    }
    fn native_projection_deltas(&self, base: &str) -> &[Array] {
        self.native_deltas.get(base).map_or(&[], Vec::as_slice)
    }
    fn planned_fp8(&self, base: &str) -> Option<&mlx_layers::fp8::Fp8Linear> {
        self.planned_fp8(base)
    }
    fn get(&self, key: &str) -> Option<&Array> {
        self.get(key)
    }
    fn convrot_rotation(&self, group: usize, build: impl FnOnce() -> Array) -> Array {
        self.source_reads.rotation(group, build)
    }
    fn planned_geometry(&self, base: &str) -> Option<gen_core::convrot_int8::ConvRotInt8> {
        self.planned_convrot(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constructor and handle metadata only. Neither projection nor adapter forward is evaluated.
    #[test]
    fn native_adapter_deltas_follow_projection_remaps_and_replacements() {
        use mlx_layers::adapters::Adapter;
        use mlx_layers::{ComfyQuantFormat, MlxWeightSource};

        let mut w = Weights::empty();
        let fp8 = mlx_layers::fp8::Fp8Linear::new(
            ComfyQuantFormat::Mxfp8,
            Array::from_slice(&[0x38u8; 32 * 32], &[32, 32]),
            Some(Array::from_slice(&[127u8; 512], &[128, 4])),
            None,
            &[3, 2],
            None,
        )
        .unwrap();
        w.insert_source_projection("p.weight", mlx_layers::NativeProjection::Fp8(fp8))
            .unwrap();
        w.insert("p.scale_weight", Array::from_f32(1.0));
        for v in [1.0f32, 2.0] {
            w.merge_projection_delta("p", |shape| {
                assert_eq!(shape, &[3, 2]);
                Ok(Array::from_slice(&[v; 6], shape))
            })
            .unwrap();
        }
        assert!(w
            .merge_projection_delta("p", |_| Ok(Array::from_f32(7.0)))
            .is_err());
        assert_eq!(w.native_projection_deltas("p").len(), 2);
        w.alias("p.weight", "alias.weight");
        let mut selected =
            w.select_renamed(|key| (key == "alias.weight").then(|| "part.weight".into()));
        let taken = selected
            .take_renamed(&[("part.weight".into(), "final.weight".into())])
            .unwrap();
        assert!(selected.native_projection_deltas("part").is_empty());
        let layer = mlx_layers::quant::lin(&taken, "final", false, 64).unwrap();
        assert_eq!(layer.base_shape(), [3, 2]);
        assert_eq!(layer.fp8_base().unwrap().codes().shape(), &[32, 32]);
        let residuals = layer
            .adapters()
            .iter()
            .map(|a| match a {
                Adapter::Lokr { delta, scale } => {
                    assert_eq!(*scale, 1.0);
                    delta.as_slice::<f32>()[0]
                }
                _ => panic!("expected a logical coefficient delta"),
            })
            .collect::<Vec<_>>();
        assert_eq!(residuals, [1.0, 2.0]);
        let via_native = mlx_layers::quant::native_lin(&taken, "final", false)
            .unwrap()
            .unwrap();
        assert_eq!(via_native.adapters().len(), 2);
        w.remove_prefix("alias.");
        assert!(w.native_projection_deltas("alias").is_empty());
        assert_eq!(w.native_projection_deltas("p").len(), 2);
        let mut legacy = w.clone();
        legacy.alias("p.weight", "p.scale.weight");
        legacy.insert("p.scale_weight", Array::from_f32(2.0));
        assert!(legacy.native_projection_deltas("p").is_empty());
        assert_eq!(legacy.native_projection_deltas("p.scale").len(), 2);

        w.insert("p.weight_scale", Array::from_f32(1.0));
        assert!(w.native_projection_deltas("p").is_empty());
        w.insert("raw.weight", Array::from_slice(&[7u8; 6], &[3, 2]));
        assert!(w
            .merge_projection_delta("raw", |_| panic!("raw code fold reached adapter math"))
            .is_err());
    }

    /// Layout/handle bookkeeping only: no evaluation, operator construction or learned work.
    #[test]
    fn native_component_windows_keep_companions_observations_and_constructor_reads() {
        use gen_core::checkpoint_codec::*;
        use gen_core::weightsmeta::{Dtype as Stored, SafetensorsTensorHeader};
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let descriptor =
            br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64,"per_row":true}"#;
        let headers = [
            SafetensorsTensorHeader {
                name: "source.weight".into(),
                dtype: Stored::I8,
                shape: vec![2, 64],
                data_bytes: 128,
            },
            SafetensorsTensorHeader {
                name: "source.weight_scale".into(),
                dtype: Stored::F32,
                shape: vec![2, 1],
                data_bytes: 8,
            },
            SafetensorsTensorHeader {
                name: "source.bias".into(),
                dtype: Stored::F32,
                shape: vec![2],
                data_bytes: 8,
            },
            SafetensorsTensorHeader {
                name: "source.comfy_quant".into(),
                dtype: Stored::U8,
                shape: vec![descriptor.len()],
                data_bytes: descriptor.len() as u64,
            },
        ];
        let codecs = CheckpointCodecRegistry::new(
            DENSE_CODECS
                .iter()
                .chain(COMFY_QUANT_CODECS.iter())
                .copied(),
        )
        .unwrap();
        let plan = compile_logical_weight_plan(
            &headers,
            &BTreeMap::from([("source.comfy_quant".into(), descriptor.to_vec())]),
            &IdentityKeyMapping,
            &codecs,
            &SourceCodecResidency,
        )
        .unwrap();
        let mut source = Weights::from_map(HashMap::from([
            (
                "source.weight".into(),
                Array::from_slice(&[1i8; 128], &[2, 64]),
            ),
            (
                "source.weight_scale".into(),
                Array::from_slice(&[1.2345f32, 2.3456], &[2, 1]),
            ),
            (
                "source.bias".into(),
                Array::from_slice(&[0.12345f32, 0.23456], &[2]),
            ),
            (
                "source.comfy_quant".into(),
                Array::from_slice(descriptor, &[descriptor.len() as i32]),
            ),
        ]));
        source.source_reads = mlx_layers::source::SourceReads::new(Arc::new(plan), &[]);
        source
            .metadata
            .insert("producer".into(), "layout-control".into());
        assert!(source.native_tensor_keys().contains("source.bias"));

        // A physical-header selector may name only the matrix. Normalized companions still
        // travel with it, including when the destination architecture names a bare parameter.
        let selected = source.select_renamed(|key| (key == "source.weight").then(|| "bare".into()));
        assert_eq!(selected.metadata("producer"), Some("layout-control"));
        assert!(selected.source_reads.get("bare").is_some());
        assert!(selected.native_tensor_keys().contains("bare"));
        assert_eq!(
            selected.peek("bare.weight_scale").unwrap().dtype(),
            Dtype::Float32
        );
        assert_eq!(
            selected.unused_keys().len(),
            3,
            "selection is not constructor consumption"
        );

        let count = source.len();
        assert!(source
            .take_renamed(&[("missing.weight".into(), "target.weight".into())])
            .is_err());
        assert_eq!(
            source.len(),
            count,
            "a refused window leaves the source intact"
        );
        assert!(source
            .take_renamed(&[
                ("source.weight".into(), "target.weight".into()),
                ("source.bias".into(), "target.weight".into()),
            ])
            .is_err());
        assert_eq!(source.len(), count);

        let window = source
            .take_renamed(&[
                ("source.weight".into(), "target.weight".into()),
                ("source.bias".into(), "target.bias".into()),
            ])
            .unwrap();
        assert!(
            source.is_empty(),
            "the old window releases codes, scales and descriptors together"
        );
        assert!(window.source_reads.get("target.weight").is_some());
        assert_eq!(window.peek("target.weight").unwrap().dtype(), Dtype::Int8);
        assert_eq!(
            window.peek("target.weight_scale").unwrap().dtype(),
            Dtype::Float32
        );
        assert_eq!(window.peek("target.bias").unwrap().dtype(), Dtype::Float32);
        assert_eq!(window.unused_keys().len(), 4);
        window.require("target.weight").unwrap();
        assert_eq!(window.unused_keys().len(), 3);
        assert!(window.unused_keys().contains(&"target.comfy_quant"));
    }

    /// CPU reader only: no model, learned operation, coherence probe, or GPU evaluation.
    #[test]
    fn lazy_weight_reads_keep_request_component_and_selected_shard_totals() {
        use std::io::Write;
        use std::sync::{Arc, Mutex};
        let dir = tempfile::tempdir().unwrap();
        let component_dir = dir.path().join("unfamiliar_component");
        std::fs::create_dir(&component_dir).unwrap();
        let files: Vec<_> = (0..2)
            .map(|index| {
                let path = component_dir.join(format!("model-{index}.safetensors"));
                let header = format!(
                    r#"{{"w{index}":{{"dtype":"U8","shape":[65536],"data_offsets":[0,65536]}}}}"#
                );
                let mut file = std::fs::File::create(&path).unwrap();
                file.write_all(&(header.len() as u64).to_le_bytes())
                    .unwrap();
                file.write_all(header.as_bytes()).unwrap();
                file.write_all(&vec![3; 65536]).unwrap();
                path
            })
            .collect();
        let total: u64 = files
            .iter()
            .map(|p| std::fs::metadata(p).unwrap().len())
            .sum();
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let observer =
            gen_core::LoadActivityObserver::new(move |event| output.lock().unwrap().push(event));
        let source_context = gen_core::LoadActivityContext::capture()
            .with_components([(component_dir.clone(), "transformer".to_owned())]);
        let source_scope = source_context.install();
        let weights = Weights::from_paths(&files, &component_dir).unwrap();
        drop(source_scope);
        assert!(events
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .all(|event| event.bytes_read < event.total_bytes.unwrap()));
        drop(observer);
        let initial_events = events.lock().unwrap().len();
        let unrelated_events = Arc::new(Mutex::new(Vec::new()));
        let output = unrelated_events.clone();
        let _unrelated =
            gen_core::LoadActivityObserver::new(move |event| output.lock().unwrap().push(event));
        mlx_rs::transforms::eval_pending_loads(weights.tensors.values()).unwrap();
        assert_eq!(
            events.lock().unwrap().len(),
            initial_events,
            "the creating job receives no later payload reports"
        );
        let events = unrelated_events.lock().unwrap();
        let reports: Vec<_> = events.iter().flatten().collect();
        assert!(!reports.is_empty());
        assert!(reports.iter().all(|event| event.component == "transformer"));
        assert!(reports
            .iter()
            .all(|event| event.component_total_bytes == Some(total)));
        assert_eq!(
            reports.iter().map(|event| event.component_bytes_read).max(),
            Some(2 * 65536),
            "only payload bytes were read by the evaluating job"
        );
        for file in &files {
            assert_eq!(
                reports
                    .iter()
                    .filter(|event| &event.file == file)
                    .map(|event| event.bytes_read)
                    .max(),
                Some(65536)
            );
        }
        assert_eq!(
            events.last(),
            Some(&None),
            "completed reads clear the loading phase"
        );
    }

    #[test]
    fn peek_borrows_without_consuming_or_changing_array_identity() {
        #[cfg(target_os = "macos")]
        const CHILD: &str = "MLX_WEIGHTS_PEEK_CPU_CHILD";
        #[cfg(target_os = "macos")]
        const DONE: &str = "MLX_WEIGHTS_PEEK_CPU_DONE";
        #[cfg(target_os = "macos")]
        {
            const FQN: &str =
                "weights::tests::peek_borrows_without_consuming_or_changing_array_identity";
            if std::env::var(CHILD).as_deref() != Ok(FQN) {
                let dir = tempfile::tempdir().unwrap();
                let marker = dir.path().join("done");
                assert!(marker.is_absolute() && !marker.exists());
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", FQN, "--nocapture", "--test-threads=1"])
                    .env(CHILD, FQN)
                    .env(DONE, &marker)
                    .status()
                    .unwrap();
                assert!(status.success(), "weights peek CPU child failed");
                assert_eq!(std::fs::read(marker).unwrap().as_slice(), b"ok");
                return;
            }
            let marker = std::path::PathBuf::from(std::env::var(DONE).unwrap());
            assert!(marker.is_absolute() && !marker.exists());
            mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
            assert_eq!(
                mlx_rs::Device::try_default().unwrap(),
                mlx_rs::Device::cpu()
            );
            assert_eq!(
                unsafe { mlx_sys::mlx_set_default_stream(mlx_rs::Stream::cpu().as_ptr()) },
                0
            );
            assert_eq!(
                mlx_rs::Stream::new().get_index().unwrap(),
                mlx_rs::Stream::cpu().get_index().unwrap()
            );
            assert!(crate::ios_quantum::quantum_metal_guard::forbid_metal());
            assert!(crate::ios_quantum::quantum_metal_guard::metal_forbidden());
        }
        let mut weights = Weights::empty();
        weights.insert("w", Array::from_slice(&[1i32], &[]));
        assert!(weights.peek("missing").is_none());
        let inspected = weights.peek("w").unwrap();
        assert!(std::ptr::eq(inspected, weights.peek("w").unwrap()));
        assert_eq!(weights.unused_keys(), ["w"]);
        assert!(std::ptr::eq(inspected, weights.get("w").unwrap()));
        assert!(weights.unused_keys().is_empty());
        assert!(weights.get("missing").is_none());
        #[cfg(target_os = "macos")]
        {
            assert_eq!(
                unsafe { mlx_sys::mlx_synchronize(mlx_rs::Stream::cpu().as_ptr()) },
                0
            );
            std::fs::write(std::env::var(DONE).unwrap(), b"ok").unwrap();
        }
    }

    #[test]
    fn cpu_file_and_shard_ingestion_stays_lazy_until_the_io_boundary() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("weights.safetensors");
            let source = Array::from_slice(&[1.0f32, -2.0, 3.0, 4.0], &[2, 2]);
            let metadata = HashMap::from([("networkType".to_owned(), "lora".to_owned())]);
            Array::save_safetensors([("weight", &source)], Some(&metadata), &path).unwrap();
            let single = Weights::from_file(&path).unwrap();
            let shards = Weights::from_paths(std::slice::from_ref(&path), root.path()).unwrap();
            for loaded in [single, shards] {
                let raw = loaded.require("weight").unwrap();
                assert!(
                    !is_available(raw),
                    "generic weight construction eagerly read a payload"
                );
                assert_eq!(loaded.metadata("networkType"), Some("lora"));
                mlx_rs::transforms::eval_pending_loads([raw]).unwrap();
                assert!(is_available(raw));
                assert_eq!(raw.try_as_slice::<f32>().unwrap(), &[1.0, -2.0, 3.0, 4.0]);
            }
        });
    }

    #[test]
    fn round_trip_file_with_metadata() {
        // Per-process scratch dir (matching `mlx_gen_appledouble_{pid}` below) — a fixed `$TMPDIR`
        // name races a second concurrent `cargo test`.
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let path = dir.join("w.safetensors");

        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let mut meta = HashMap::new();
        meta.insert("networkType".to_string(), "lokr".to_string());
        Array::save_safetensors(vec![("blk.weight", &a)], Some(&meta), &path).unwrap();

        let w = Weights::from_file(&path).unwrap();
        assert_eq!(w.len(), 1);
        assert!(w.get("blk.weight").is_some());
        assert!(w.require("blk.weight").is_ok());
        assert!(w.require("missing").is_err());
        assert_eq!(w.metadata("networkType"), Some("lokr"));
    }

    #[test]
    fn fp8_capable_filter_materializes_only_selected_tensor_names() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let path = dir.join("components.safetensors");
        let text = Array::from_slice(&[1.0f32], &[1]);
        let transformer = Array::from_slice(&[2.0f32], &[1]);
        Array::save_safetensors(
            vec![
                ("text_encoder.weight", &text),
                ("transformer.weight", &transformer),
            ],
            None,
            &path,
        )
        .unwrap();

        let weights =
            Weights::from_file_with_fp8_filter(&path, |name| name.starts_with("text_encoder"))
                .unwrap();
        assert_eq!(weights.keys().collect::<Vec<_>>(), ["text_encoder.weight"]);
    }

    #[test]
    fn to_dtype_casts_to_bf16() {
        let a = Array::from_slice(&[1.0f32, 2.0], &[2]);
        assert_eq!(
            to_dtype(&a, Dtype::Bfloat16).unwrap().dtype(),
            Dtype::Bfloat16
        );
    }

    #[test]
    fn cast_matching_only_casts_selected_tensors() {
        let mut w = Weights::empty();
        w.insert(
            "language_model.layers.0.mlp.weight",
            Array::from_slice(&[1.0f32], &[1]),
        );
        w.insert(
            "language_model.layers.0.norm.weight",
            Array::from_slice(&[1.0f32], &[1]),
        );

        w.cast_matching(Dtype::Bfloat16, |key| key.contains("mlp"))
            .unwrap();

        assert_eq!(
            w.require("language_model.layers.0.mlp.weight")
                .unwrap()
                .dtype(),
            Dtype::Bfloat16
        );
        assert_eq!(
            w.require("language_model.layers.0.norm.weight")
                .unwrap()
                .dtype(),
            Dtype::Float32
        );
    }

    /// sc-26268: a packed snapshot's dense leaves follow the compute dtype; the affine pack (u32
    /// codes, `.scales`, `.biases`) is preserved verbatim. Dtype-only — no array is evaluated.
    #[test]
    fn cast_unpacked_floats_casts_dense_leaves_and_preserves_the_pack() {
        let mut w = Weights::empty();
        w.insert("conv_in.weight", Array::from_slice(&[1.0f32], &[1]));
        w.insert("norm.bias", Array::from_slice(&[1.0f32], &[1]));
        w.insert("proj.weight", Array::from_slice(&[7u32], &[1]));
        w.insert(
            "proj.scales",
            Array::from_slice(&[1.0f32], &[1])
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
        w.insert(
            "proj.biases",
            Array::from_slice(&[1.0f32], &[1])
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
        w.insert("proj.bias", Array::from_slice(&[1.0f32], &[1]));

        w.cast_unpacked_floats(Dtype::Float16).unwrap();

        let dtype = |key: &str| w.require(key).unwrap().dtype();
        assert_eq!(dtype("conv_in.weight"), Dtype::Float16);
        assert_eq!(dtype("norm.bias"), Dtype::Float16);
        assert_eq!(
            dtype("proj.bias"),
            Dtype::Float16,
            "a packed linear's dense bias casts"
        );
        assert_eq!(dtype("proj.weight"), Dtype::Uint32, "codes are never cast");
        assert_eq!(
            dtype("proj.scales"),
            Dtype::Bfloat16,
            "scales keep stored width"
        );
        assert_eq!(
            dtype("proj.biases"),
            Dtype::Bfloat16,
            "biases keep stored width"
        );
    }

    /// SceneWorks#1333 regression: `boogu_image` failed to load because its `mllm/` dir held a macOS
    /// AppleDouble sidecar next to the real shard. `._model.safetensors` has extension `safetensors`
    /// and sorts first, so `from_dir` opened it and mlx-c rejected its magic bytes with
    /// `[load_safetensors] Invalid json header length`. The sidecar must be skipped.
    #[test]
    fn from_dir_skips_appledouble_sidecar() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();

        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        Array::save_safetensors(
            vec![("blk.weight", &a)],
            None,
            dir.join("model.safetensors"),
        )
        .unwrap();
        // Real AppleDouble header (magic 0x00051607, version 0x00020000).
        std::fs::write(
            dir.join("._model.safetensors"),
            [0x00, 0x05, 0x16, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00],
        )
        .unwrap();

        let w = Weights::from_dir(&dir).expect("sidecar must be skipped, not loaded");
        assert_eq!(w.len(), 1);
        assert!(w.get("blk.weight").is_some());
    }

    /// A genuinely corrupt *shard* still errors — and the message now names the file, which the bare
    /// mlx-c error (a C++ source location) did not.
    #[test]
    fn from_dir_error_names_the_offending_shard() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        std::fs::write(dir.join("model.safetensors"), [0x00, 0x05, 0x16, 0x07]).unwrap();

        let err = match Weights::from_dir(&dir) {
            Ok(_) => panic!("a corrupt shard must not load"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("model.safetensors"), "unexpected: {err}");
    }

    /// `accessed_entries` returns exactly the read keys that are still mapped — a key read and then
    /// removed is not reported, an unread key never is — as refcounted handles of the same buffers.
    /// MUTATION: report every key (drop the `accessed` filter) — RED on the unread key.
    #[test]
    fn accessed_entries_are_the_read_keys_still_in_the_map() {
        let mut w = Weights::empty();
        w.insert("b.weight", Array::from_slice(&[1.0f32, 2.0], &[2]));
        w.insert("a.weight", Array::from_slice(&[3.0f32], &[1]));
        w.insert("unread.weight", Array::from_f32(9.0));
        w.insert("gone.weight", Array::from_f32(4.0));
        w.require("b.weight").unwrap();
        w.get("a.weight").unwrap();
        w.require("gone.weight").unwrap();
        w.remove("gone.weight");

        let entries = w.accessed_entries();
        let keys: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["a.weight", "b.weight"], "sorted, read, still mapped");
        assert_eq!(entries[1].1.as_slice::<f32>(), &[1.0, 2.0]);

        let mut named: Vec<(&str, &Array)> = entries.iter().map(|(k, a)| (k.as_str(), a)).collect();
        Weights::materialize_named(&mut named).unwrap();
    }

    #[test]
    fn remove_accessed_leaves_one_omitted_constructor_key_as_a_discriminator() {
        let mut w = Weights::empty();
        w.insert("vae.block.small.weight", Array::from_f32(1.0));
        w.insert("vae.block.small.bias", Array::from_f32(0.0));
        w.require("vae.block.small.weight").unwrap();
        // Mutation: constructor forgot the bias read. Exact access-draining must leave it visible.
        w.remove_accessed();
        assert!(w.get("vae.block.small.weight").is_none());
        assert!(w.get("vae.block.small.bias").is_some());
        assert_eq!(
            w.keys().filter(|key| key.starts_with("vae.block.")).count(),
            1
        );
    }

    fn is_available(a: &Array) -> bool {
        let mut available = false;
        let status = unsafe { mlx_sys::_mlx_array_is_available(&mut available, a.as_ptr()) };
        assert_eq!(status, 0);
        available
    }

    /// sc-24245: a derived (GPU-stream cast + transpose) array over a lazy safetensors `Load`,
    /// stored under an accessed key, materializes to the right values with its source read.
    #[test]
    fn materialize_accessed_evaluates_a_derived_array_over_a_lazy_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.safetensors");
        let source = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        Array::save_safetensors(vec![("w", &source)], None, &path).unwrap();

        let mut w = Weights::from_file(&path).unwrap();
        let raw = w.require("w").unwrap().clone();
        let derived = raw
            .as_dtype(Dtype::Float16)
            .unwrap()
            .transpose_axes(&[1, 0])
            .unwrap();
        w.insert("w", derived);
        assert!(!is_available(&raw));

        w.materialize_accessed().unwrap();
        let derived = w.require("w").unwrap();
        assert!(is_available(&raw));
        assert!(is_available(derived));
        let expected = Array::from_slice(&[1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2]);
        assert_eq!(derived.as_dtype(Dtype::Float32).unwrap(), expected);
    }

    #[test]
    fn fp8_filter_and_sharded_loads_cancel_at_tensor_and_shard_boundaries_and_recover() {
        use std::sync::{Arc, Mutex};
        let dir = tempfile::tempdir().unwrap();
        let shard1 = dir.path().join("model-00001-of-00002.safetensors");
        let shard2 = dir.path().join("model-00002-of-00002.safetensors");
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let b = Array::from_slice(&[5.0f32, 6.0, 7.0, 8.0], &[2, 2]);
        Array::save_safetensors(vec![("a.weight", &a), ("b.weight", &b)], None, &shard1).unwrap();
        Array::save_safetensors(vec![("c.weight", &a)], None, &shard2).unwrap();

        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let _observer =
            gen_core::LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));

        // 1. Mid-tensor-decode cancellation in `from_file_with_fp8_filter_cancelable`:
        // cancel fires as soon as the first tensor's bytes are reported -> second tensor is not loaded.
        let cancel_fp8 = gen_core::CancelFlag::new();
        let mut seen_keys = 0usize;
        let err = Weights::from_file_with_fp8_filter_cancelable(&shard1, &cancel_fp8, |_| {
            seen_keys += 1;
            if seen_keys == 2 {
                cancel_fp8.cancel();
            }
            true
        })
        .err()
        .expect("cancelled fp8 load must fail");
        assert!(
            matches!(err, Error::Canceled),
            "expected Canceled, got {err}"
        );
        assert_eq!(
            events.lock().unwrap().last(),
            Some(&None),
            "cancelled fp8 load must clear LoadActivity"
        );

        // Subsequent request with a fresh CancelFlag succeeds cleanly!
        let fresh = gen_core::CancelFlag::new();
        let loaded = Weights::from_file_with_fp8_filter_cancelable(&shard1, &fresh, |_| true)
            .expect("subsequent fp8 load must succeed");
        assert_eq!(loaded.len(), 2);

        // 2. Mid-shard cancellation in `from_selected_files_cancelable`:
        let cancel_shard = gen_core::CancelFlag::new();
        let err_shard = Weights::from_selected_files_cancelable(
            &[shard1.clone(), shard2.clone()],
            &cancel_shard,
            |path, _| {
                if path == shard1 {
                    cancel_shard.cancel();
                }
                true
            },
        )
        .err()
        .expect("cancelled sharded load must fail");
        assert!(matches!(err_shard, Error::Canceled));

        // Subsequent sharded load + cancelable materialize succeed cleanly.
        let loaded_dir =
            Weights::from_dir_cancelable(dir.path(), &fresh).expect("subsequent dir load succeeds");
        assert_eq!(loaded_dir.len(), 3);

        // Pre-cancelled materialize refuses before submitting batches; fresh materialize succeeds.
        let cancel_mat = gen_core::CancelFlag::new();
        cancel_mat.cancel();
        assert!(matches!(
            loaded_dir.materialize_cancelable(&cancel_mat),
            Err(Error::Canceled)
        ));
        loaded_dir
            .materialize_cancelable(&fresh)
            .expect("subsequent materialize succeeds");
    }
}
