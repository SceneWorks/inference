//! A small safetensors key→`Tensor` map for non-`VarBuilder` weight loads — the candle twin of
//! `mlx_gen::weights::Weights` (sc-5491).
//!
//! Most pipelines build the stock UNet/VAE/DiT through a `VarBuilder`, but several loads want a raw
//! key→`Tensor` map (cast to the compute dtype on load) instead: the SDXL IP-Adapter Resampler mixes
//! a learned-`latents` tensor with fused-projection Linears, the ControlNet adds per-residual
//! zero-convs, and the FLUX-family IP-Adapter / PuLID EVA-CLIP towers load the same way. Because that
//! surface is shared across unrelated provider crates (SDXL, FLUX, PuLID), it lives here in the
//! `candle-gen` core crate rather than in any one pipeline crate (F-060, sc-9044) — `candle-gen-sdxl`
//! re-exports it from its old `weights` path for source compatibility.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{safetensors as cst, DType, Tensor};

use crate::candle_core::Device;
use crate::{CandleError, Result};

/// Coerce a loaded tensor to the compute `dtype`, but only when it is a FLOATING tensor.
///
/// Integer buffers — e.g. the CLIP image encoder's I64 `position_ids` (`h94/IP-Adapter`
/// `models/image_encoder`) — are left as-is: casting an int index buffer to f16 is meaningless, and
/// on CUDA (sm_120) the int→f16 cast kernel isn't compiled, so `to_dtype` there fails with
/// `DriverError(CUDA_ERROR_NOT_FOUND, "named symbol not found")` (sc-5488). The consumers here only
/// `require()` the float weights, so an untouched buffer is simply never read.
fn coerce_float(v: Tensor, dtype: DType) -> Result<Tensor> {
    let is_float = matches!(
        v.dtype(),
        DType::F16 | DType::BF16 | DType::F32 | DType::F64
    );
    if is_float && v.dtype() != dtype {
        Ok(v.to_dtype(dtype)?)
    } else {
        Ok(v)
    }
}

/// I8 weights have no signed-byte Candle dtype; keep their bits for the integer projection.
fn load_map_tensor(
    st: &cst::MmapedSafetensors,
    key: &str,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let view = st.get(key)?;
    if view.dtype() == safetensors::Dtype::I8 && key.ends_with(".weight") {
        return Ok(Tensor::from_raw_buffer(
            view.data(),
            DType::U8,
            view.shape(),
            device,
        )?);
    }
    if key.ends_with(".weight_scale") {
        return Ok(st.load(key, device)?);
    }
    coerce_float(st.load(key, device)?, dtype)
}

/// A loaded checkpoint weight map (every tensor coerced to the requested compute dtype on load).
#[derive(Clone)]
pub struct Weights {
    map: HashMap<String, Tensor>,
    source: Option<(candle_checkpoint::ProjectionSource, Device, DType)>,
    encoded_keys: std::collections::BTreeSet<String>,
    companion_keys: std::collections::BTreeSet<String>,
    pub(crate) projection_resources: std::sync::Arc<ProjectionResources>,
    /// The device the set is *destined for* when some tensors were deliberately left on the host
    /// (see [`Weights::from_files_filtered_host_packed`], and any set holding stored GGML block
    /// tensors, which every constructor keeps on the host). `None` otherwise.
    target: Option<Device>,
    projection_window_device: Option<Device>,
}

/// Decode a little-endian F32 plane into its `f32` values, for value-validating native scale and
/// codebook operands directly off the mmap without materializing a `Tensor` copy.
fn f32_le_planes(bytes: &[u8]) -> Vec<f32> {
    cst::read_source_bytes(bytes, |bytes| {
        bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect()
    })
}
impl candle_layers::CandleWeightSource for Weights {
    fn contains(&self, key: &str) -> bool {
        Weights::contains(self, key)
    }

    fn require(&self, key: &str) -> Result<Tensor> {
        Weights::require(self, key)
    }

    fn native_linear(&self, base: &str, bias: bool) -> Result<Option<candle_nn::Linear>> {
        Weights::native_linear(self, base, bias)
    }

    fn projection_resources(&self) -> &ProjectionResources {
        &self.projection_resources
    }

    fn host_packed_target(&self) -> Option<&Device> {
        Weights::host_packed_target(self)
    }

    fn int8_context(&self, device: &Device) -> Result<candle_quant_kernels::Int8Context> {
        Weights::int8_context(self, device)
    }

    fn convrot_rotation(&self, group: usize, device: &Device) -> Result<Tensor> {
        Weights::convrot_rotation(self, group, device)
    }
}

impl Weights {
    /// The device this weight set is resident on — every constructor loads all tensors onto one
    /// `device`, so any tensor's device answers for the set. `None` only for an empty map.
    ///
    /// Added for sc-12274: a loader that wants **one** shared per-device resource for the whole trunk
    /// (e.g. `candle_gen::quant::Nvfp4Context`, one cuBLASLt handle instead of one per projection)
    /// needs the device up front, before it starts fetching individual weights.
    pub fn device(&self) -> Option<&Device> {
        self.source
            .as_ref()
            .map(|(_, dev, _)| dev)
            .or_else(|| self.map.values().next().map(|t| t.device()))
    }

    /// Load every tensor from a `.safetensors` file onto `device`, casting to `dtype` (f16 in
    /// production, f32 for CPU parity), matching how `mlx-gen-sdxl` casts the IP-Adapter bundle to the
    /// UNet dtype before building.
    pub fn from_file(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        Self::from_file_cancelable(path, device, dtype, &crate::gen_core::CancelFlag::new())
    }

    /// Cancellation-aware counterpart of [`Self::from_file`].
    pub fn from_file_cancelable(
        path: &Path,
        device: &Device,
        dtype: DType,
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::load_selected_cancelable(
            &[path],
            device,
            dtype,
            &[""],
            false,
            "candle-gen::Weights::from_file",
            cancel,
        )
    }

    /// Load and MERGE every `.safetensors` file in `files` into one weight map, in the given order
    /// (each tensor coerced to `dtype` exactly like [`from_file`](Self::from_file)).
    ///
    /// A key that appears in more than one shard is a HARD ERROR (naming the key + offending shard) —
    /// not a silent last-file-wins overwrite. In a normal sharded checkpoint every tensor lives in
    /// exactly one shard, so a cross-shard duplicate is abnormal (a mis-sharded / double-listed
    /// checkpoint, or a stray `.safetensors` polluting the dir); letting a stray file shadow the real
    /// weights with no diagnostic is exactly the footgun F-064 (sc-9050) closed for the sibling
    /// `candle-gen-sam3` / `candle-gen-depth` loaders, so `from_files` mirrors that policy.
    ///
    /// Callers pass a deterministically sorted shard list (see
    /// [`crate::loader::sorted_safetensors`]); this is the shard-aware path for snapshots that
    /// ship the checkpoint across multiple `*.safetensors` instead of a single file (F-037, sc-9021).
    pub fn from_files(files: &[impl AsRef<Path>], device: &Device, dtype: DType) -> Result<Self> {
        Self::from_files_cancelable(files, device, dtype, &crate::gen_core::CancelFlag::new())
    }

    /// Cancellation-aware counterpart of [`Self::from_files`].
    pub fn from_files_cancelable(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::load_selected_cancelable(
            files,
            device,
            dtype,
            &[""],
            false,
            "candle-gen::Weights::from_files",
            cancel,
        )
    }

    /// Load only the tensors whose key starts with one of `prefixes`, via a header-only mmap
    /// (sc-8990 / F-010), casting floats to `dtype` exactly as [`from_file`](Self::from_file).
    ///
    /// The `openai/clip-vit-large-patch14` snapshot ships the *full* `CLIPModel` in one file, so the
    /// image embedder's old `from_file` materialized the entire checkpoint — including the unused
    /// `text_model.*` tower — on the device. Restricting to the needed prefixes (`vision_model.` +
    /// `visual_projection.`) drops that transient. Each retained tensor is byte-identical to what
    /// `from_file` would have produced for the same key.
    pub fn from_file_filtered(
        path: &Path,
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
    ) -> Result<Self> {
        Self::from_file_filtered_cancelable(
            path,
            device,
            dtype,
            prefixes,
            &crate::gen_core::CancelFlag::new(),
        )
    }

    /// Cancellation-aware counterpart of [`Self::from_file_filtered`].
    pub fn from_file_filtered_cancelable(
        path: &Path,
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::load_selected_cancelable(
            &[path],
            device,
            dtype,
            prefixes,
            false,
            "candle-gen::Weights::from_file_filtered",
            cancel,
        )
    }

    /// Shard-aware [`from_file_filtered`](Self::from_file_filtered): apply the same header-only,
    /// prefix-restricted read to EVERY `.safetensors` in `files` and merge the results, so a resharded
    /// snapshot whose prefix-matched tensors are split across shards loads their full union (F-037,
    /// sc-9021) while still never materializing the unmatched towers (sc-8990 / F-010).
    ///
    /// Duplicate-key policy matches [`from_files`](Self::from_files): a key present in more than one
    /// shard is a HARD ERROR, not a silent last-file-wins overwrite (F-064, sc-9050).
    pub fn from_files_filtered(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
    ) -> Result<Self> {
        Self::from_files_filtered_cancelable(
            files,
            device,
            dtype,
            prefixes,
            &crate::gen_core::CancelFlag::new(),
        )
    }

    /// Cancellation-aware counterpart of [`Self::from_files_filtered`].
    pub fn from_files_filtered_cancelable(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::load_selected_cancelable(
            files,
            device,
            dtype,
            prefixes,
            false,
            "candle-gen::Weights::from_files_filtered",
            cancel,
        )
    }

    /// [`from_files_filtered`](Self::from_files_filtered) that keeps every MLX packed affine triple
    /// (`{base}.weight` u32 codes + `{base}.scales` + `{base}.biases`, detected by the `.scales`
    /// sibling) **on the host** and puts everything else on `device` (sc-26691).
    ///
    /// Repacking a triple into its GGML block layout is host work (`quant::repack`), so uploading the
    /// triple to a CUDA device only for the repack to copy it straight back made a 24 B-weight q4 text
    /// encoder load at ~40 MB/s. The consumer ([`crate::quant::linear_from_weights_gs`], the packed
    /// loaders) uploads only the final repacked buffer to [`host_packed_target`](Self::host_packed_target).
    /// Tensor values are identical to `from_files_filtered`; only their residency differs, so a
    /// caller must reach packed triples through a packed-aware loader and take the destination from
    /// `host_packed_target`, not from a tensor.
    pub fn from_files_filtered_host_packed(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
    ) -> Result<Self> {
        Self::from_files_filtered_host_packed_cancelable(
            files,
            device,
            dtype,
            prefixes,
            &crate::gen_core::CancelFlag::new(),
        )
    }

    /// Cancellation-aware counterpart of [`Self::from_files_filtered_host_packed`].
    pub fn from_files_filtered_host_packed_cancelable(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        Self::load_selected_cancelable(
            files,
            device,
            dtype,
            prefixes,
            true,
            "candle-gen::Weights::from_files_filtered_host_packed",
            cancel,
        )
    }

    /// Load a single `.safetensors` file onto `device`, coercing float tensors to `dtype` except
    /// keys for which `key_dtype(key)` returns `Some(override_dtype)` (e.g. keeping tiny norms and
    /// coordinate-regression heads in F32 inside a BF16 checkpoint in a single mmap pass).
    pub fn from_file_with_key_dtype(
        path: &Path,
        device: &Device,
        dtype: DType,
        key_dtype: impl Fn(&str) -> Option<DType>,
    ) -> Result<Self> {
        Self::from_files_with_key_dtype(&[path], device, dtype, key_dtype)
    }

    /// Shard-aware counterpart of [`Self::from_file_with_key_dtype`].
    pub fn from_files_with_key_dtype(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        key_dtype: impl Fn(&str) -> Option<DType>,
    ) -> Result<Self> {
        let paths: Vec<_> = files.iter().map(|p| p.as_ref().to_path_buf()).collect();
        let st = crate::loader::mmap_safetensors_multi(&paths)?;
        let proof_site = if paths.len() == 1 {
            "candle-gen::Weights::from_file"
        } else {
            "candle-gen::Weights::from_files"
        };
        Self::from_selected_source(
            st,
            &paths,
            device,
            dtype,
            &[""],
            false,
            proof_site,
            || Ok(()),
            None,
            Some(&key_dtype),
        )
    }

    /// Read ordinary operands on the host at their compute width before placing them one at a time.
    /// Encoded projections keep the source plan for the final execution device.
    pub fn from_files_filtered_staged(
        files: &[std::path::PathBuf],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        place: impl Fn(Tensor) -> Result<Tensor>,
    ) -> Result<Self> {
        let st = crate::loader::mmap_safetensors_multi(files)?;
        Self::from_selected_source(
            st,
            files,
            device,
            dtype,
            prefixes,
            false,
            "candle-gen::Weights::from_files_filtered_staged",
            || Ok(()),
            Some(&place),
            None,
        )
    }

    fn load_selected_cancelable(
        files: &[impl AsRef<Path>],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        host_packed: bool,
        proof_site: &'static str,
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        cancel.check_or(|| CandleError::Canceled)?;
        let paths: Vec<_> = files.iter().map(|p| p.as_ref().to_path_buf()).collect();
        let st = crate::loader::mmap_safetensors_multi(&paths)?;
        Self::from_selected_source(
            st,
            &paths,
            device,
            dtype,
            prefixes,
            host_packed,
            proof_site,
            || cancel.check_or(|| CandleError::Canceled),
            None,
            None,
        )
    }

    /// Load exact verified memory buffers supplied by the provider. Reading headers, scales and
    /// weights never reopens those paths, which identify receipts and their original pins only.
    pub fn from_authenticated_buffers(
        files: &[std::path::PathBuf],
        buffers: impl IntoIterator<Item = candle_core::Result<Vec<u8>>>,
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        check: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        let st = cst::MmapedSafetensors::from_buffers(buffers)?;
        Self::from_selected_source(
            st,
            files,
            device,
            dtype,
            prefixes,
            false,
            "candle-gen::Weights::from_authenticated_buffers",
            check,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn from_selected_source(
        st: cst::MmapedSafetensors,
        paths: &[std::path::PathBuf],
        device: &Device,
        dtype: DType,
        prefixes: &[&str],
        host_packed: bool,
        proof_site: &'static str,
        mut check: impl FnMut() -> Result<()>,
        place_staged: Option<&dyn Fn(Tensor) -> Result<Tensor>>,
        key_dtype: Option<&dyn Fn(&str) -> Option<DType>>,
    ) -> Result<Self> {
        let mut names = std::collections::BTreeSet::new();
        let mut execution_metadata = std::collections::BTreeSet::new();
        let mut packed_bases = std::collections::HashSet::new();
        let mut stored_blocks = false;
        for (key, view) in st.tensors() {
            check()?;
            if !prefixes.iter().any(|prefix| key.starts_with(prefix)) {
                continue;
            }
            if gen_core::checkpoint_codec::checkpoint_execution_metadata(
                &key,
                &format!("{:?}", view.dtype()),
                view.shape(),
                view.data(),
            )
            .map_err(|error| CandleError::Msg(error.to_string()))?
            {
                if !execution_metadata.insert(key.clone()) {
                    return Err(CandleError::Msg(format!(
                        "duplicate execution metadata {key:?}"
                    )));
                }
                continue;
            }
            if !names.insert(key.clone()) {
                return Err(CandleError::Msg(format!(
                    "duplicate tensor key {key:?} while merging shards {paths:?}"
                )));
            }
            if host_packed {
                if let Some(base) = key.strip_suffix(".scales") {
                    packed_bases.insert(base.to_owned());
                }
            }
            // A stored GGML block tensor (a Candle-native pre-quantized tier) is already in its
            // device format, and every consumer builds it into a `QTensor` on the set's
            // destination. It stays on the host under EVERY constructor so its one upload is that
            // final buffer — never a device copy that `from_ggml_block_tensor` reads straight back
            // (two device copies while the set is alive).
            if let Some(base) = key.strip_suffix(".weight") {
                if candle_layers::llm_projection::ggml_block_storage(
                    view.dtype() == safetensors::Dtype::U8,
                    view.shape(),
                )
                .is_some()
                {
                    packed_bases.insert(base.to_owned());
                    stored_blocks = true;
                }
            }
        }
        check()?;
        let source =
            candle_checkpoint::ProjectionSource::from_mapped_selected(st, paths, device, |key| {
                prefixes.iter().any(|prefix| key.starts_with(prefix))
                    && !execution_metadata.contains(key)
            })?;
        let mmap = match &source {
            Ok(src) => src.mmap(),
            Err(st) => st,
        };
        let mut weights = Self::from_map(HashMap::new());
        if let Ok(src) = &source {
            weights.companion_keys.extend(
                src.reader()
                    .plan()
                    .companions
                    .iter()
                    .map(|c| c.physical_key.clone()),
            );
        }
        // `MmapedSafetensors::{new,multi}` + `st.load` already register every shard and report
        // exact per-shard byte ranges via `candle-core::safetensors_progress`; avoid opening a
        // duplicate tracker here so multi-shard loads never double-count or thrash `total_bytes`.
        for key in names {
            check()?;
            if weights.companion_keys.contains(&key) {
                continue;
            }
            if source
                .as_ref()
                .is_ok_and(|src| src.reader().planned(&key).is_some())
            {
                weights.encoded_keys.insert(key);
                continue;
            }
            let host = key.rsplit_once('.').is_some_and(|(base, suffix)| {
                matches!(suffix, "weight" | "scales" | "biases") && packed_bases.contains(base)
            });
            let base_dtype = key_dtype.and_then(|f| f(&key)).unwrap_or(dtype);
            let dtype = key
                .strip_suffix(".bias")
                .and_then(|base| {
                    source
                        .as_ref()
                        .ok()?
                        .reader()
                        .projection_bias_dtype(&format!("{base}.weight"))
                })
                .unwrap_or(base_dtype);
            let t = if host {
                load_map_tensor(mmap, &key, &Device::Cpu, dtype)?
            } else if let Some(place) = place_staged {
                place(load_map_tensor(mmap, &key, &Device::Cpu, dtype)?)?
            } else {
                load_map_tensor(mmap, &key, device, dtype)?
            };
            check()?;
            weights.map.insert(key, t);
        }
        weights.source = source.ok().map(|src| (src, device.clone(), dtype));
        // A host-resident stored block names its destination explicitly, as a host-packed triple
        // does; every other tensor is already on `device`, so the target is the same device the
        // tensors themselves name.
        weights.target = (host_packed || stored_blocks).then(|| device.clone());
        #[cfg(feature = "model-inference-proof")]
        gen_core::model_input_proof::record_reader_paths(
            proof_site,
            gen_core::model_input_proof::InputRole::ModelWeights,
            paths,
        );
        let _ = proof_site;
        Ok(weights)
    }

    /// Split a fused output matrix without changing its source codec or reading it again.
    /// Native codes/scales follow the shared logical row transform; dense matrices use views.
    pub fn split_projection_rows(&mut self, key: &str, targets: &[String]) -> Result<()> {
        if targets.is_empty()
            || targets.iter().any(|target| self.contains(target))
            || targets
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != targets.len()
        {
            return Err(CandleError::Msg(format!(
                "{key}: invalid or colliding projection targets"
            )));
        }
        if self.encoded_keys.contains(key) {
            let (source, dev, dtype) = self.source.as_ref().expect("encoded projection source");
            let source = source.split_projection_rows(key, targets)?;
            self.encoded_keys.remove(key);
            self.encoded_keys.extend(targets.iter().cloned());
            self.source = Some((source, dev.clone(), *dtype));
        } else {
            let weight = self.require(key)?;
            let (rows, _) = weight.dims2()?;
            if !rows.is_multiple_of(targets.len()) {
                return Err(CandleError::Msg(format!(
                    "{key}: uneven projection row split"
                )));
            }
            let width = rows / targets.len();
            for (index, target) in targets.iter().enumerate() {
                self.map
                    .insert(target.clone(), weight.narrow(0, index * width, width)?);
            }
            self.map.remove(key);
        }
        Ok(())
    }

    /// Build a stock Linear through the same projection route used by VarBuilder.
    pub fn linear(&self, base: &str, bias: bool) -> Result<candle_nn::Linear> {
        if let Some(layer) = self.native_linear(base, bias)? {
            return Ok(layer);
        }
        let weight = self.require(&format!("{base}.weight"))?;
        let b = bias
            .then(|| self.require(&format!("{base}.bias")))
            .transpose()?;
        Ok(candle_nn::Linear::new(weight, b))
    }

    /// Source-encoded weights have a non-affine checkpoint format.
    pub fn is_affine_codes(&self, key: &str) -> bool {
        self.map.get(key).is_some_and(|t| t.dtype() == DType::U32)
    }

    /// Replace one module operand without rebuilding other immutable native projections.
    pub fn replace_tensor(&mut self, key: String, value: Tensor) {
        self.encoded_keys.remove(&key);
        self.companion_keys.remove(&key);
        self.map.insert(key, value);
    }

    pub fn source_format_id(&self, key: &str) -> Option<&'static str> {
        if !self.encoded_keys.contains(key) {
            return None;
        }
        self.source
            .as_ref()?
            .0
            .reader()
            .planned(key)
            .map(|row| row.codec_id)
    }
    pub fn materialized_bytes(&self, key: &str) -> Result<u64> {
        if self.encoded_keys.contains(key) {
            if let Some((source, _, _)) = &self.source {
                return source.reader().materialized_bytes(key).ok_or_else(|| {
                    CandleError::Msg(format!(
                        "{key}: checkpoint operand has not been materialized"
                    ))
                });
            }
        }
        let tensor = self.require(key)?;
        Ok((tensor.elem_count() * tensor.dtype().size_in_bytes()) as u64)
    }

    /// Physical descriptors/scale planes are consumed by the logical source and excluded from module key counts.
    pub fn is_checkpoint_companion(&self, key: &str) -> bool {
        self.companion_keys.contains(key)
    }
    /// Construct a checkpoint projection with the same codec as VarBuilder consumers.
    pub fn native_linear(&self, base: &str, bias: bool) -> Result<Option<candle_nn::Linear>> {
        let Some((_, _, dtype)) = &self.source else {
            return Ok(None);
        };
        self.native_linear_shaped(base, bias, None, *dtype)
    }

    /// Prepare native FP8 operands on the host for byte-preserving windows on this device.
    pub fn stage_projection_windows(&mut self, device: &Device) {
        if self.device().is_some_and(Device::is_cpu) {
            self.projection_window_device = Some(device.clone());
        }
    }

    /// Construct the encoded matrix at the consumer's logical size and compute dtype.
    /// MXFP8's tile padding alone cannot identify either logical dimension.
    pub fn native_linear_shaped(
        &self,
        base: &str,
        bias: bool,
        shape: Option<(usize, usize)>,
        dtype: DType,
    ) -> Result<Option<candle_nn::Linear>> {
        use candle_nn::var_builder::SimpleBackend;
        let key = format!("{base}.weight");
        if !self.encoded_keys.contains(&key) {
            return Ok(None);
        }
        let (source, device, _) = self.source.as_ref().expect("owned projection source");
        let bias_dtype = source.reader().projection_bias_dtype(&key).unwrap_or(dtype);
        let b = bias
            .then(|| self.read_dense_with_shape(&format!("{base}.bias"), None, bias_dtype))
            .transpose()?;
        let op = match &self.projection_window_device {
            Some(destination) => source.host_fp8_linear(&key, shape, dtype, destination)?,
            None => source.native_linear_weight(&key, shape, dtype, device)?,
        };
        let layer = match op {
            Some(op) => candle_nn::Linear::from_native(op, b),
            None => candle_nn::Linear::new(self.read_dense_with_shape(&key, shape, dtype)?, b),
        };
        let dims = layer.weight_dims()?;
        if shape.is_some_and(|expected| dims != expected) {
            return Err(CandleError::Msg(format!(
                "{key}: expected matrix {shape:?}, got {dims:?}"
            )));
        }
        Ok(Some(layer))
    }

    /// Load an operator's coefficient view at its consuming precision, cropping MX padding.
    pub fn read_dense_with_shape(
        &self,
        key: &str,
        shape: Option<(usize, usize)>,
        dtype: DType,
    ) -> Result<Tensor> {
        let tensor = if self.encoded_keys.contains(key) {
            let (source, device, _) = self.source.as_ref().expect("owned projection source");
            source
                .reader()
                .read_dense_with_shape(key, shape, dtype, device)?
        } else {
            self.require(key)?.to_dtype(dtype)?
        };
        if shape.is_some_and(|(n, k)| tensor.dims() != [n, k]) {
            return Err(CandleError::Msg(format!(
                "{key}: expected matrix {shape:?}, got {:?}",
                tensor.dims()
            )));
        }
        Ok(tensor)
    }

    /// The destination device of a [`from_files_filtered_host_packed`](Self::from_files_filtered_host_packed)
    /// set, whose packed triples sit on the host so the triple's own tensors cannot name it — and of
    /// any set carrying stored GGML block tensors, which every constructor keeps on the host for the
    /// same reason (SW-7285). `None` otherwise — consumers then keep using the weight tensor's
    /// device.
    pub fn host_packed_target(&self) -> Option<&Device> {
        self.target.as_ref()
    }

    /// Fetch a required tensor, erroring (not panicking) when a checkpoint is missing a key.
    pub fn require(&self, key: &str) -> Result<Tensor> {
        if self.companion_keys.contains(key) {
            let (src, device, _) = self.source.as_ref().expect("owned companion source");
            let view = src.mmap().get(key)?;
            if view.dtype() == safetensors::Dtype::F8_E8M0 {
                return Ok(cst::read_tensor_bytes(&view, |bytes| {
                    Tensor::from_raw_buffer(bytes, DType::U8, view.shape(), device)
                })?);
            }
            return Ok(src.mmap().load(key, device)?);
        }
        if self.encoded_keys.contains(key) {
            if let Some((src, device, dtype)) = &self.source {
                return Ok(src.reader().read_dense(key, *dtype, device)?);
            }
        }
        self.map
            .get(key)
            .cloned()
            .ok_or_else(|| CandleError::Msg(format!("missing tensor: {key}")))
    }

    /// Whether `key` is present (e.g. the ControlNet's optional `encoder_hid_proj`).
    pub fn contains(&self, key: &str) -> bool {
        self.map.contains_key(key)
            || self.encoded_keys.contains(key)
            || self.companion_keys.contains(key)
    }

    /// Iterate the tensor keys (drives the `ip_adapter.{n}` index discovery in the SDXL
    /// `load_ip_kv_pairs` loader).
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.map
            .keys()
            .chain(self.encoded_keys.iter())
            .chain(self.companion_keys.iter())
    }

    /// Build directly from an in-memory map — tests (including cross-crate ones, e.g. the FLUX
    /// IP-Adapter image-encoder fixtures, sc-5872) construct synthetic weights without a file, and a
    /// caller can assemble a checkpoint programmatically.
    /// Preserve the encoded operands when transferring this selected component to another
    /// constructor API. Ordinary tensors keep their provider-selected compute dtype.
    pub fn into_checkpoint_parts(
        self,
    ) -> (
        HashMap<String, Tensor>,
        Option<candle_checkpoint::ProjectionSource>,
    ) {
        (self.map, self.source.map(|(s, _, _)| s))
    }

    pub fn into_var_builder(self, dtype: DType, device: &Device) -> candle_nn::VarBuilder<'static> {
        if let Some((source, _, _)) = &self.source {
            return source
                .clone()
                .selected_var_builder(self.keys().cloned(), dtype, device);
        }
        candle_nn::VarBuilder::from_tensors(self.map, dtype, device)
    }

    pub fn from_map(map: HashMap<String, Tensor>) -> Self {
        Self {
            map,
            source: None,
            encoded_keys: Default::default(),
            companion_keys: Default::default(),
            projection_resources: Default::default(),
            target: None,
            projection_window_device: None,
        }
    }

    /// Native INT8-aware shard loading. Candle has no signed-byte dtype; preserve an I8
    /// weight's exact two's-complement bytes as U8, not an 8x I64/dense floating expansion.
    /// All floating operands retain their stored dtype, including F32 heads, timestep tables,
    /// BF16 reduced projections and F16 folded biases. Compute conversion belongs to the
    /// projection, not the checkpoint reader; one read preserves source identity and precision.
    pub fn from_files_native_int8(files: &[impl AsRef<Path>], device: &Device) -> Result<Self> {
        Self::from_files_native_int8_cancelable(files, device, &crate::gen_core::CancelFlag::new())
    }

    /// Cancellation-aware counterpart of [`Self::from_files_native_int8`]: polls `cancel` at every
    /// shard, descriptor-validation, and tensor-load boundary while reporting truthful byte
    /// progress (`WGT-2`, `WGT-5`).
    pub fn from_files_native_int8_cancelable(
        files: &[impl AsRef<Path>],
        device: &Device,
        cancel: &crate::gen_core::CancelFlag,
    ) -> Result<Self> {
        cancel.check_or(|| CandleError::Canceled)?;
        // Register the complete shard inventory once (matching `MmapedSafetensors::multi`) so
        // `candle-core::safetensors_progress` aggregates truthful component totals across all
        // shards without double-counting.
        crate::gen_core::LoadActivityContext::capture().register_files(files.iter().filter_map(
            |p| {
                std::fs::metadata(p.as_ref())
                    .ok()
                    .map(|m| (p.as_ref().to_path_buf(), m.len()))
            },
        ));
        // Header/descriptor/scale pass first: no tensor, CUDA handle or rotation is allocated
        // until every native projection is validated, even when companions live in other shards.
        let mut stores = Vec::with_capacity(files.len());
        let mut headers = HashMap::new();
        for (index, path) in files.iter().enumerate() {
            cancel.check_or(|| CandleError::Canceled)?;
            let st = crate::loader::mmap_safetensors(path.as_ref())?;
            for (key, view) in st.tensors() {
                cancel.check_or(|| CandleError::Canceled)?;
                if key.ends_with(".comfy_quant")
                    && (view.dtype() != safetensors::Dtype::U8
                        || view.shape().len() != 1
                        || view.data().len() > gen_core::convrot_int8::MAX_DESCRIPTOR_BYTES)
                {
                    return Err(CandleError::Msg(format!(
                        "{key}: descriptor must be a bounded U8 vector"
                    )));
                }
                if headers
                    .insert(key.clone(), (index, view.dtype(), view.shape().to_vec()))
                    .is_some()
                {
                    return Err(CandleError::Msg(format!("duplicate tensor key {key:?}")));
                }
            }
            stores.push(st);
        }
        // H3's immutable mixed-precision loader keeps F32 heads, F16 biases and the
        // W4A8/INT8 value validators below. Route checkpoint FP8 matrices to the same
        // logical source as stock VarBuilder instead of casting FP8 or consuming its scales twice.
        let fp8_parameters: std::collections::HashSet<_> = headers
            .iter()
            .filter(|(key, (_, dtype, _))| {
                matches!(
                    dtype,
                    safetensors::Dtype::F8_E4M3 | safetensors::Dtype::F8_E5M2
                ) && key.as_str() != "scaled_fp8"
                    && gen_core::checkpoint_codec::projection_companion_base(key).is_none()
            })
            .map(|(key, _)| key.as_str())
            .collect();
        let fp8_bases: std::collections::HashSet<_> = fp8_parameters
            .iter()
            .filter_map(|key| key.strip_suffix(".weight").map(str::to_owned))
            .collect();
        let mut source_bases = fp8_bases.clone();
        for (key, (di, _, _)) in headers.iter().filter(|(k, _)| k.ends_with(".comfy_quant")) {
            if key
                .rsplit_once('.')
                .is_some_and(|(base, _)| fp8_bases.contains(base))
            {
                continue;
            }
            let base = key.trim_end_matches(".comfy_quant");
            let payload = stores[*di].get(key)?;
            let declared: serde_json::Value =
                cst::read_tensor_bytes(&payload, |bytes| serde_json::from_slice(bytes))
                    .map_err(|e| CandleError::Msg(format!("{key}: {e}")))?;
            let is_w4a8 = declared.get("format").and_then(serde_json::Value::as_str)
                == Some("asym_w4a8_int8");
            if is_w4a8 {
                // W4A8 (sc-26685): two int4 codes per I8 byte, F8_E4M3 per-group s_rel, F32
                // per-channel s_channel, and a F32[16] codebook. The F8 payload is preserved as
                // raw bytes (U8) exactly like the I8 codes — never a generic floating coercion.
                let s_rel = format!("{base}.weight_s_rel");
                let s_channel = format!("{base}.weight_s_channel");
                let codebook = format!("{base}.weight_codebook");
                let weight = format!("{base}.weight");
                let (_, wd, ws) = headers
                    .get(&weight)
                    .ok_or_else(|| CandleError::Msg(format!("{key}: missing weight")))?;
                let (sri, srd, srs) = headers
                    .get(&s_rel)
                    .ok_or_else(|| CandleError::Msg(format!("{key}: missing weight_s_rel")))?;
                let (sci, scd, scs) = headers
                    .get(&s_channel)
                    .ok_or_else(|| CandleError::Msg(format!("{key}: missing weight_s_channel")))?;
                let (cbi, cbd, cbs) = headers
                    .get(&codebook)
                    .ok_or_else(|| CandleError::Msg(format!("{key}: missing weight_codebook")))?;
                if *wd != safetensors::Dtype::I8
                    || *srd != safetensors::Dtype::F8_E4M3
                    || *scd != safetensors::Dtype::F32
                    || *cbd != safetensors::Dtype::F32
                {
                    return Err(CandleError::Msg(format!(
                        "{key}: native W4A8 requires I8 weight, F8_E4M3 weight_s_rel, F32 \
                         weight_s_channel and F32 weight_codebook"
                    )));
                }
                if headers.contains_key(&format!("{base}.scales"))
                    || headers.contains_key(&format!("{base}.biases"))
                    || headers.contains_key(&format!("{base}.weight_scale"))
                    || headers.contains_key(&format!("{base}.weight_correction"))
                {
                    return Err(CandleError::Msg(format!(
                        "{key}: contradictory affine / ConvRot / W4A8 operands"
                    )));
                }
                let descriptor = cst::read_tensor_bytes(&payload, |data| {
                    gen_core::w4a8_int8::W4A8Int8::parse(data, ws, srs, scs, cbs)
                })
                .map_err(CandleError::Msg)?;
                cst::read_tensor_bytes(&stores[*sri].get(&s_rel)?, |bytes| {
                    descriptor.validate_s_rel(bytes)
                })
                .map_err(CandleError::Msg)?;
                descriptor
                    .validate_s_channel(&f32_le_planes(stores[*sci].get(&s_channel)?.data()))
                    .map_err(CandleError::Msg)?;
                descriptor
                    .validate_codebook(&f32_le_planes(stores[*cbi].get(&codebook)?.data()))
                    .map_err(CandleError::Msg)?;
                continue;
            }
            let weight = format!("{base}.weight");
            let scale = format!("{base}.weight_scale");
            let (_, wd, ws) = headers
                .get(&weight)
                .ok_or_else(|| CandleError::Msg(format!("{key}: missing weight")))?;
            let (si, sd, ss) = headers
                .get(&scale)
                .ok_or_else(|| CandleError::Msg(format!("{key}: missing weight_scale")))?;
            if *wd != safetensors::Dtype::I8 || *sd != safetensors::Dtype::F32 {
                return Err(CandleError::Msg(format!(
                    "{key}: native ConvRot requires original I8 storage and F32 scales"
                )));
            }
            if headers.contains_key(&format!("{base}.scales"))
                || headers.contains_key(&format!("{base}.biases"))
            {
                return Err(CandleError::Msg(format!(
                    "{key}: contradictory affine and ConvRot operands"
                )));
            }
            let descriptor = cst::read_tensor_bytes(&payload, |data| {
                gen_core::convrot_int8::ConvRotInt8::parse(data, ws, ss)
            })
            .map_err(CandleError::Msg)?;
            source_bases.insert(base.to_owned());
            let scales = stores[*si].get(&scale)?;
            descriptor
                .validate_scale_values(f32_le_planes(scales.data()))
                .map_err(CandleError::Msg)?;
        }
        let in_source = |key: &str| {
            fp8_parameters.contains(key)
                || key
                    .rsplit_once('.')
                    .is_some_and(|(base, _)| source_bases.contains(base))
        };
        let mut weights = Self::from_map(HashMap::new());
        if !source_bases.is_empty() || !fp8_parameters.is_empty() {
            let paths: Vec<_> = files.iter().map(|p| p.as_ref().to_owned()).collect();
            let st = crate::loader::mmap_safetensors_multi(&paths)?;
            let source = candle_checkpoint::ProjectionSource::from_mapped_selected(
                st, &paths, device, in_source,
            )?
            .ok()
            .ok_or_else(|| CandleError::Msg("source checkpoint has no logical rows".into()))?;
            weights.encoded_keys.extend(
                source
                    .reader()
                    .plan()
                    .tensors
                    .iter()
                    .map(|row| row.logical_key.clone()),
            );
            weights.companion_keys.extend(
                source
                    .reader()
                    .plan()
                    .companions
                    .iter()
                    .map(|row| row.physical_key.clone()),
            );
            weights.source = Some((source, device.clone(), DType::BF16));
        }
        for (key, (_, stored_dtype, _)) in &headers {
            if weights.companion_keys.contains(key)
                || key
                    .rsplit_once('.')
                    .is_some_and(|(base, _)| fp8_bases.contains(base))
            {
                continue;
            }
            let native = (key.ends_with(".weight") && *stored_dtype == safetensors::Dtype::I8)
                || key.ends_with(".weight_scale")
                || key.ends_with(".weight_s_rel")
                || key.ends_with(".weight_s_channel")
                || key.ends_with(".weight_codebook");
            if native {
                let base = key.rsplit_once('.').expect("suffix above contains a dot").0;
                if !headers.contains_key(&format!("{base}.comfy_quant")) {
                    return Err(CandleError::Msg(format!(
                        "{key}: native INT8/W4A8 requires .comfy_quant"
                    )));
                }
            }
        }
        weights
            .map
            .reserve(headers.len() - weights.encoded_keys.len());
        let mut guard = crate::gen_core::weight_plan::BatchCancelGuard::new(cancel);
        for st in &stores {
            for (key, view) in st.tensors() {
                guard.checkpoint_or(|| CandleError::Canceled)?;
                if weights.encoded_keys.contains(&key) || weights.companion_keys.contains(&key) {
                    continue;
                }
                let byte_len = view.data().len() as u64;
                // A stored GGML block tensor (a Candle-native pre-quantized tier) stays on the
                // host: its consumer builds the device `QTensor` from these bytes, so uploading
                // them first would hold every projection on the device twice until the map drops.
                let stored_ggml = key.ends_with(".weight")
                    && candle_layers::llm_projection::ggml_block_storage(
                        view.dtype() == safetensors::Dtype::U8,
                        view.shape(),
                    )
                    .is_some();
                let tensor = if view.dtype() == safetensors::Dtype::I8 {
                    Tensor::from_raw_buffer(view.data(), DType::U8, view.shape(), device)?
                } else if stored_ggml {
                    weights.target = Some(device.clone());
                    st.load(&key, &Device::Cpu)?
                } else {
                    st.load(&key, device)?
                };
                guard.checkpoint_batch_or(byte_len, || CandleError::Canceled)?;
                weights.map.insert(key, tensor);
            }
        }
        guard.commit();
        Ok(weights)
    }

    pub fn int8_context(&self, device: &Device) -> Result<crate::quant::Int8Context> {
        Ok(self.projection_resources.int8_context(device)?)
    }
    pub fn convrot_rotation(&self, group: usize, device: &Device) -> Result<Tensor> {
        Ok(self.projection_resources.convrot_rotation(group, device)?)
    }
}

pub use candle_quant_kernels::convrot_int8::ProjectionResources;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn write_st(path: &Path, name: &str, value: f32) {
        let t = Tensor::new(&[value], &Device::Cpu).unwrap();
        let mut m = HashMap::new();
        m.insert(name.to_string(), t);
        candle_core::safetensors::save(&m, path).unwrap();
    }

    fn scratch_dir(tmp: &tempfile::TempDir, tag: &str) -> PathBuf {
        let d = tmp.path().join(format!("candle_gen_weights_test_{tag}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// `from_files` merges every shard into one map — the UNION of disjoint keys is visible (the
    /// shard-aware path for F-037).
    #[test]
    fn from_files_merges_disjoint_shards() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "merge");
        let a = dir.join("model-00001-of-00002.safetensors");
        let b = dir.join("model-00002-of-00002.safetensors");
        write_st(&a, "a.weight", 1.0);
        write_st(&b, "b.weight", 2.0);
        let w = Weights::from_files(&[a, b], &Device::Cpu, DType::F32).unwrap();
        assert_eq!(
            w.require("a.weight").unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0]
        );
        assert_eq!(
            w.require("b.weight").unwrap().to_vec1::<f32>().unwrap(),
            vec![2.0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A key present in more than one shard is a HARD ERROR naming the key — not a silent
    /// last-file-wins overwrite (align with the F-064 / sc-9050 duplicate-key policy that the sibling
    /// sam3/depth loaders enforce). A stray or mis-sharded file must not silently shadow real weights.
    #[test]
    fn from_files_errors_on_duplicate() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "dup");
        let first = dir.join("a.safetensors");
        let last = dir.join("b.safetensors");
        write_st(&first, "shared", 10.0);
        write_st(&last, "shared", 20.0);
        match Weights::from_files(&[first, last], &Device::Cpu, DType::F32) {
            Err(CandleError::Msg(m)) => assert!(
                m.contains("duplicate tensor key") && m.contains("shared"),
                "expected a duplicate-key error naming the key, got: {m}"
            ),
            Err(e) => panic!("expected a duplicate-key CandleError::Msg, got: {e}"),
            Ok(_) => panic!("expected a duplicate-key error, but from_files succeeded"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn native_int8_loader_preserves_all_source_float_precisions() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("mixed.safetensors");
        let device = Device::Cpu;
        let source = Tensor::new(&[1.0001f32, -0.1234567, -0.0], &device).unwrap();
        let mut map = HashMap::new();
        for (name, dtype) in [
            ("head", DType::F32),
            ("projection", DType::BF16),
            ("bias", DType::F16),
        ] {
            map.insert(name.to_owned(), source.to_dtype(dtype).unwrap());
        }
        cst::save(&map, &file).unwrap();
        let loaded = Weights::from_files_native_int8(&[file], &device).unwrap();
        for (name, original) in map {
            let actual = loaded.require(&name).unwrap();
            assert_eq!(actual.dtype(), original.dtype(), "{name}");
            let bits = |tensor: &Tensor| {
                tensor
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&actual), bits(&original), "{name}");
        }
    }

    /// `from_file_filtered` materializes only the prefix-matched keys (byte-identical to `from_file`
    /// for those keys) and drops everything else — e.g. the unused CLIP text tower for the image path.
    #[test]
    fn from_file_filtered_keeps_only_matching_prefixes() {
        let dev = Device::Cpu;
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let file = dir.join("model.safetensors");

        let mut map = HashMap::new();
        map.insert(
            "vision_model.post_layernorm.weight".to_string(),
            Tensor::new(&[1.0f32, 2.0], &dev).unwrap(),
        );
        map.insert(
            "visual_projection.weight".to_string(),
            Tensor::new(&[3.0f32, 4.0], &dev).unwrap(),
        );
        map.insert(
            "text_model.embeddings.token_embedding.weight".to_string(),
            Tensor::new(&[9.0f32, 9.0], &dev).unwrap(),
        );
        cst::save(&map, &file).unwrap();

        let w = Weights::from_file_filtered(
            &file,
            &dev,
            DType::F32,
            &["vision_model.", "visual_projection."],
        )
        .unwrap();

        // Kept: the two vision-side prefixes, values intact.
        assert!(w.contains("vision_model.post_layernorm.weight"));
        assert_eq!(
            w.require("visual_projection.weight")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![3.0, 4.0]
        );
        // Dropped: the unused text tower is never materialized.
        assert!(!w.contains("text_model.embeddings.token_embedding.weight"));
    }

    /// `from_files_filtered` unions the prefix-matched keys across shards (F-037 × F-010) and still
    /// drops the unmatched tower; a cross-shard duplicate is the same hard error as `from_files`.
    #[test]
    fn from_files_filtered_unions_shards_and_drops_unmatched() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "filter_shards");
        let a = dir.join("model-00001-of-00002.safetensors");
        let b = dir.join("model-00002-of-00002.safetensors");
        // Vision tensors split across two shards; a text-tower tensor (co-resident in shard b) that
        // must be dropped. `write_st` writes a single-tensor file, so shard b is saved directly.
        write_st(&a, "vision_model.a.weight", 1.0);
        let mut mb = HashMap::new();
        mb.insert(
            "visual_projection.weight".to_string(),
            Tensor::new(&[2.0f32], &Device::Cpu).unwrap(),
        );
        mb.insert(
            "text_model.dead.weight".to_string(),
            Tensor::new(&[9.0f32], &Device::Cpu).unwrap(),
        );
        cst::save(&mb, &b).unwrap();

        let w = Weights::from_files_filtered(
            &[a, b],
            &Device::Cpu,
            DType::F32,
            &["vision_model.", "visual_projection."],
        )
        .unwrap();
        assert_eq!(
            w.require("vision_model.a.weight")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1.0]
        );
        assert!(w.contains("visual_projection.weight"));
        assert!(!w.contains("text_model.dead.weight"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// sc-26691: the host-packed loader returns the same tensor values as `from_files_filtered`,
    /// records the destination, and (on CPU, where residency cannot differ) still unions shards.
    #[test]
    fn host_packed_loader_matches_filtered_values_and_records_target() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "host_packed");
        let a = dir.join("a.safetensors");
        let mut m = HashMap::new();
        m.insert(
            "lm.q.weight".to_string(),
            Tensor::new(&[0x1234_5678u32, 7], &Device::Cpu).unwrap(),
        );
        m.insert(
            "lm.q.scales".to_string(),
            Tensor::new(&[0.5f32], &Device::Cpu).unwrap(),
        );
        m.insert(
            "lm.q.biases".to_string(),
            Tensor::new(&[0.25f32], &Device::Cpu).unwrap(),
        );
        m.insert(
            "lm.n.weight".to_string(),
            Tensor::new(&[3.0f32], &Device::Cpu).unwrap(),
        );
        m.insert(
            "other.x".to_string(),
            Tensor::new(&[9.0f32], &Device::Cpu).unwrap(),
        );
        cst::save(&m, &a).unwrap();
        let hp =
            Weights::from_files_filtered_host_packed(&[&a], &Device::Cpu, DType::F32, &["lm."])
                .unwrap();
        let plain =
            Weights::from_files_filtered(&[&a], &Device::Cpu, DType::F32, &["lm."]).unwrap();
        assert!(hp.host_packed_target().is_some() && plain.host_packed_target().is_none());
        assert!(!hp.contains("other.x"));
        for k in ["lm.q.weight", "lm.q.scales", "lm.q.biases", "lm.n.weight"] {
            let (x, y) = (hp.require(k).unwrap(), plain.require(k).unwrap());
            assert_eq!(x.dtype(), y.dtype());
            assert_eq!(x.to_vec1::<f32>().ok(), y.to_vec1::<f32>().ok(), "{k}");
        }
        assert_eq!(
            hp.require("lm.q.weight").unwrap().to_vec1::<u32>().unwrap(),
            vec![0x1234_5678, 7]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SW-7285: a stored GGML block tensor stays on the host under EVERY constructor, which then
    /// names the set's destination, so the shared packed loaders upload only the final `QTensor`
    /// (never a device copy of the blocks read straight back). The residency itself cannot differ
    /// on a CPU-only host; what this pins is the classification, the recorded destination, and that
    /// the shared loader builds the projection on it.
    #[test]
    fn stored_ggml_blocks_stay_on_the_host_with_an_explicit_destination() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "stored_host");
        let a = dir.join("a.safetensors");
        let blocks = Tensor::zeros((8, 4, 34), DType::U8, &Device::Cpu).unwrap();
        let mut m = HashMap::new();
        m.insert("p.weight".to_string(), blocks);
        m.insert(
            "n.weight".to_string(),
            Tensor::new(&[3.0f32], &Device::Cpu).unwrap(),
        );
        cst::save(&m, &a).unwrap();
        for w in [
            Weights::from_files(&[&a], &Device::Cpu, DType::F32).unwrap(),
            Weights::from_files_filtered(&[&a], &Device::Cpu, DType::F32, &[""]).unwrap(),
        ] {
            assert!(w.host_packed_target().is_some_and(Device::is_cpu));
            let stored = w.require("p.weight").unwrap();
            assert!(stored.device().is_cpu());
            assert_eq!(
                (stored.dtype(), stored.dims()),
                (DType::U8, &[8, 4, 34][..])
            );
            let q = crate::quant::linear_from_weights(&w, "p", false).unwrap();
            assert_eq!(
                q.quant_dtype(),
                Some(candle_core::quantized::GgmlDType::Q8_0)
            );
        }
        // A set with no stored block keeps the ordinary contract: no explicit destination.
        let b = dir.join("b.safetensors");
        cst::save(
            &HashMap::from([(
                "n.weight".to_string(),
                Tensor::new(&[3.0f32], &Device::Cpu).unwrap(),
            )]),
            &b,
        )
        .unwrap();
        assert!(Weights::from_files(&[&b], &Device::Cpu, DType::F32)
            .unwrap()
            .host_packed_target()
            .is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cross-shard DUPLICATE under a matched prefix is a HARD ERROR naming the key — the same F-064
    /// (sc-9050) policy `from_files` enforces, extended to the filtered/header-only path.
    #[test]
    fn from_files_filtered_errors_on_cross_shard_duplicate() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "filter_dup");
        let a = dir.join("model-00001-of-00002.safetensors");
        let b = dir.join("model-00002-of-00002.safetensors");
        // Same matched-prefix key in BOTH shards → must not silently last-file-wins.
        write_st(&a, "vision_model.shared.weight", 1.0);
        write_st(&b, "vision_model.shared.weight", 2.0);
        match Weights::from_files_filtered(&[a, b], &Device::Cpu, DType::F32, &["vision_model."]) {
            Err(CandleError::Msg(m)) => assert!(
                m.contains("duplicate tensor key") && m.contains("vision_model.shared.weight"),
                "expected a duplicate-key error naming the key, got: {m}"
            ),
            Err(e) => panic!("expected a duplicate-key CandleError::Msg, got: {e}"),
            Ok(_) => panic!("expected a duplicate-key error, but from_files_filtered succeeded"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn safetensors_header_and_file_len(path: &Path) -> (u64, u64) {
        let raw = std::fs::read(path).unwrap();
        let header_len = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap());
        (header_len, raw.len() as u64)
    }

    #[test]
    fn weights_cancelable_aborts_at_tensor_boundary_clears_activity_and_recovers() {
        use std::sync::{Arc, Mutex};
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("model.safetensors");
        let t0 = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0], &Device::Cpu).unwrap();
        let t1 = Tensor::new(&[5.0f32, 6.0, 7.0, 8.0], &Device::Cpu).unwrap();
        cst::save(
            &HashMap::from([("a.weight".to_string(), t0), ("b.weight".to_string(), t1)]),
            &file,
        )
        .unwrap();
        let (header_len, file_len) = safetensors_header_and_file_len(&file);
        assert_eq!(file_len, header_len + 32);

        // Trigger cancel strictly AFTER header parse AND after tensor 0 loads (header_len < bytes_read < file_len).
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let cancel = crate::gen_core::CancelFlag::new();
        let trigger = cancel.clone();
        let _observer = crate::gen_core::LoadActivityObserver::new(move |ev| {
            if ev
                .as_ref()
                .is_some_and(|a| a.bytes_read > header_len && a.bytes_read < file_len)
            {
                trigger.cancel();
            }
            crate::lock_recover(&sink).push(ev);
        });

        let err = Weights::from_file_cancelable(&file, &Device::Cpu, DType::F32, &cancel)
            .err()
            .expect("mid-tensor cancel must abort Weights::from_file_cancelable");
        assert!(
            matches!(err, CandleError::Canceled),
            "expected Canceled, got {err}"
        );
        {
            let observed = crate::lock_recover(&events);
            assert_eq!(
                observed.last(),
                Some(&None),
                "cancelled load must clear LoadActivity"
            );
            let max_bytes = observed
                .iter()
                .flatten()
                .map(|a| a.bytes_read)
                .max()
                .unwrap_or(0);
            assert!(
                max_bytes > header_len && max_bytes < file_len,
                "cancel must occur strictly between tensor 0 and tensor 1 ({header_len} < {max_bytes} < {file_len})"
            );
        }

        // Recovery run with a fresh CancelFlag succeeds with monotonic, bounded progress.
        crate::lock_recover(&events).clear();
        let fresh = crate::gen_core::CancelFlag::new();
        let loaded = Weights::from_file_cancelable(&file, &Device::Cpu, DType::F32, &fresh)
            .expect("subsequent load with fresh CancelFlag must succeed");
        assert!(loaded.contains("a.weight"));
        assert!(loaded.contains("b.weight"));
        {
            let observed = crate::lock_recover(&events);
            assert_eq!(observed.last(), Some(&None));
            let bytes: Vec<u64> = observed.iter().flatten().map(|a| a.bytes_read).collect();
            assert!(
                bytes.windows(2).all(|w| w[0] <= w[1]),
                "recovery bytes_read regressed: {bytes:?}"
            );
            assert_eq!(bytes.last(), Some(&file_len));
            for a in observed.iter().flatten() {
                assert_eq!(a.total_bytes, Some(file_len));
                assert!(a.bytes_read <= file_len);
                if let Some(comp_total) = a.component_total_bytes {
                    assert!(a.component_bytes_read <= comp_total);
                }
            }
        }
    }

    #[test]
    fn two_shard_candle_weights_cancel_mid_tensor_and_never_double_count() {
        use std::sync::{Arc, Mutex};
        let tmp = tempfile::tempdir().unwrap();
        let comp_dir = tmp.path().join("transformer");
        std::fs::create_dir_all(&comp_dir).unwrap();
        let shard0 = comp_dir.join("model-00001-of-00002.safetensors");
        let shard1 = comp_dir.join("model-00002-of-00002.safetensors");

        let t0 = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0], &Device::Cpu).unwrap();
        let t1 = Tensor::new(&[5.0f32, 6.0, 7.0, 8.0], &Device::Cpu).unwrap();
        let t2 = Tensor::new(&[9.0f32, 10.0, 11.0, 12.0], &Device::Cpu).unwrap();
        let t3 = Tensor::new(&[13.0f32, 14.0, 15.0, 16.0], &Device::Cpu).unwrap();
        cst::save(
            &HashMap::from([("a.weight".to_string(), t0), ("b.weight".to_string(), t1)]),
            &shard0,
        )
        .unwrap();
        cst::save(
            &HashMap::from([("c.weight".to_string(), t2), ("d.weight".to_string(), t3)]),
            &shard1,
        )
        .unwrap();

        let (h0, len0) = safetensors_header_and_file_len(&shard0);
        let (h1, len1) = safetensors_header_and_file_len(&shard1);
        let headers_total = h0 + h1;
        let files_total = len0 + len1;

        // Exercise both `Weights::from_files_cancelable` and `Weights::from_files_native_int8_cancelable`
        // across 2 shards: mid-tensor cancel strictly after headers + tensor 0, then full recovery
        // asserting monotonicity and zero ~2x component overshoot.
        for mode in ["from_files", "native_int8"] {
            // Request 1: cancel mid-tensor strictly after headers + tensor 0.
            {
                let events = Arc::new(Mutex::new(Vec::new()));
                let sink = events.clone();
                let cancel = crate::gen_core::CancelFlag::new();
                let trigger = cancel.clone();
                let _observer = crate::gen_core::LoadActivityObserver::new(move |ev| {
                    if ev.as_ref().is_some_and(|a| {
                        a.component_bytes_read > headers_total
                            && a.component_bytes_read < files_total
                    }) {
                        trigger.cancel();
                    }
                    crate::lock_recover(&sink).push(ev);
                });

                let err = match mode {
                    "from_files" => Weights::from_files_cancelable(
                        &[&shard0, &shard1],
                        &Device::Cpu,
                        DType::F32,
                        &cancel,
                    )
                    .err(),
                    _ => Weights::from_files_native_int8_cancelable(
                        &[&shard0, &shard1],
                        &Device::Cpu,
                        &cancel,
                    )
                    .err(),
                }
                .expect("2-shard mid-tensor cancel must abort");
                assert!(
                    matches!(err, CandleError::Canceled),
                    "{mode}: expected Canceled, got {err}"
                );
                let observed = crate::lock_recover(&events);
                assert_eq!(observed.last(), Some(&None), "{mode}: must clear activity");
                let max_comp = observed
                    .iter()
                    .flatten()
                    .map(|a| a.component_bytes_read)
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_comp > headers_total && max_comp < files_total,
                    "{mode}: cancel must occur after headers + tensor 0 ({headers_total} < {max_comp} < {files_total})"
                );
            }

            // Request 2: fresh request (`LoadActivityObserver` + `CancelFlag`) recovers cleanly
            // across both shards with strictly monotonic, non-overshooting component progress.
            {
                let events = Arc::new(Mutex::new(Vec::new()));
                let sink = events.clone();
                let _observer = crate::gen_core::LoadActivityObserver::new(move |ev| {
                    crate::lock_recover(&sink).push(ev);
                });
                let fresh = crate::gen_core::CancelFlag::new();
                let loaded = match mode {
                    "from_files" => Weights::from_files_cancelable(
                        &[&shard0, &shard1],
                        &Device::Cpu,
                        DType::F32,
                        &fresh,
                    )
                    .expect("2-shard recovery must succeed"),
                    _ => Weights::from_files_native_int8_cancelable(
                        &[&shard0, &shard1],
                        &Device::Cpu,
                        &fresh,
                    )
                    .expect("2-shard native_int8 recovery must succeed"),
                };
                assert!(loaded.contains("a.weight"));
                assert!(loaded.contains("b.weight"));
                assert!(loaded.contains("c.weight"));
                assert!(loaded.contains("d.weight"));

                let observed = crate::lock_recover(&events);
                assert_eq!(observed.last(), Some(&None), "{mode}: must clear activity");
                let comp_bytes: Vec<u64> = observed
                    .iter()
                    .flatten()
                    .map(|a| a.component_bytes_read)
                    .collect();
                assert!(
                    !comp_bytes.is_empty(),
                    "{mode}: recovery must emit progress"
                );
                assert!(
                    comp_bytes.windows(2).all(|w| w[0] <= w[1]),
                    "{mode}: component_bytes_read regressed: {comp_bytes:?}"
                );
                assert_eq!(
                    comp_bytes.last(),
                    Some(&files_total),
                    "{mode}: component_bytes_read must equal exact 2-shard sum (no ~2x double-count)"
                );
                for a in observed.iter().flatten() {
                    let expected_file_len = if a.file.ends_with("model-00001-of-00002.safetensors")
                    {
                        len0
                    } else {
                        len1
                    };
                    assert_eq!(
                        a.total_bytes,
                        Some(expected_file_len),
                        "{mode}: total_bytes must match active shard size without thrashing"
                    );
                    assert!(
                        a.bytes_read <= expected_file_len,
                        "{mode}: bytes_read ({}) must not exceed shard size ({expected_file_len})",
                        a.bytes_read
                    );
                    assert_eq!(
                        a.component_total_bytes,
                        Some(files_total),
                        "{mode}: component_total_bytes must equal 2-shard sum"
                    );
                    assert!(
                        a.component_bytes_read <= files_total,
                        "{mode}: component_bytes_read ({}) must not exceed component_total_bytes ({files_total})",
                        a.component_bytes_read
                    );
                }
            }
        }
    }
}
