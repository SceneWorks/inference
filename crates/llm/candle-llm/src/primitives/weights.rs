//! Safetensors weight loading.
//!
//! [`Weights`] is a flat name → `Tensor` map loaded from a single file or a sharded HF snapshot
//! directory (`model-00001-of-0000N.safetensors`, …) onto a chosen [`Device`]. Models look tensors
//! up by their HF key via [`Weights::require`] / [`Weights::get`]. The Candle port of `mlx-llm`'s
//! `Weights` (Candle reads safetensors into device tensors directly).

use candle_checkpoint::ProjectionSource;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use candle_core::safetensors::{Load, MmapedSafetensors};
use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::primitives::quant::ggml_block_storage;
use core_llm::qwen4::is_table_tensor;

/// Register the exact selected checkpoint files on the active [`load_progress::LoadActivityContext`]
/// so component-level byte totals and cumulative bytes are populated consistently across single-file
/// and sharded safetensors loads (XL-2 axis 3). A file counts as the bytes the load reads of it.
fn register_load_activity_files(files: &[PathBuf]) {
    load_progress::LoadActivityContext::capture().register_files(files.iter().filter_map(|path| {
        crate::provider::loaded_file_bytes(path)
            .ok()
            .map(|bytes| (path.clone(), bytes))
    }));
}

#[inline]
fn check_load_canceled() -> Result<()> {
    core_llm::check_load_canceled().map_err(|_| Error::Canceled)
}

/// The order in which a test's plain tensors were loaded, and the switch back to the order of the
/// hash map that an index of a file is.
#[cfg(test)]
pub(crate) mod load_order {
    use std::cell::{Cell, RefCell};

    thread_local! {
        static HASHED: Cell<bool> = const { Cell::new(false) };
        static NAMES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    /// Whether later loads on this thread take the order of a new hash map.
    pub(crate) fn set_hashed(hashed: bool) {
        HASHED.set(hashed);
    }

    pub(super) fn apply<T>(stored: Vec<(String, T)>) -> Vec<(String, T)> {
        if !HASHED.get() {
            return stored;
        }
        let hashed: std::collections::HashMap<_, _> = stored.into_iter().collect();
        hashed.into_iter().collect()
    }

    pub(super) fn record(name: &str) {
        NAMES.with_borrow_mut(|names| names.push(name.to_owned()));
    }

    /// The tensors loaded on this thread since the last call.
    pub(crate) fn take() -> Vec<String> {
        NAMES.take()
    }
}

/// Whether `name` is part of a ModelOpt NVFP4 projection triple (SW-7099) that
/// [`Weights::from_dir`] keeps on the host: a companion scale ([`core_llm::modelopt::is_companion`])
/// or a rank-2 U8 `.weight` (packed E2M1 codes — a dense projection is never U8, and a stored GGML
/// block tensor is rank 3).
pub(crate) fn modelopt_host_tensor(name: &str, is_u8: bool, shape: &[usize]) -> bool {
    core_llm::modelopt::is_companion(name)
        || (is_u8 && shape.len() == 2 && name.ends_with(".weight"))
}

/// A loaded set of named weight tensors, plus the device they live on.
pub struct Weights {
    tensors: HashMap<String, Tensor>,
    device: Device,
    /// A prepared tier's GGML blocks, still in their files.
    blocks: HashMap<String, BlockRow>,
    /// The files `blocks` are read from, where no `source` holds them.
    mapped: Option<MmapedSafetensors>,
    encoded: HashMap<String, EncodedRow>,
    source: Option<ProjectionSource>,
    /// Pre-resolved native projection operators bridged from a `VarBuilder` or `candle_gen::Weights`
    /// without materializing dense float coefficients.
    native_weights: HashMap<String, std::sync::Arc<dyn candle_nn::linear::NativeLinearWeight>>,
    native_census: std::sync::Mutex<super::ProjectionCensus>,
    /// The directory the files were read from.
    snapshot_dir: Option<PathBuf>,
}

#[cfg(test)]
thread_local! {
    /// The most bytes of stored blocks a [`Weights`] of this thread has held at once.
    pub(crate) static MOST_BLOCK_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One stored GGML block tensor, read onto the host when it is first asked for.
struct BlockRow {
    key: String,
    shape: Vec<usize>,
    read: OnceLock<Tensor>,
}

// Models may address a logical key through a different prefix (e.g. a companion MTP head).
// Keep the original reader key and placement with the row. Only coefficient consumers decode it.
struct EncodedRow {
    key: String,
    model_shape: Option<[usize; 2]>,
    device: Device,
    dense: OnceLock<Tensor>,
}

impl std::fmt::Debug for Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Weights")
            .field("tensors", &self.len())
            .field("blocks", &self.blocks.len())
            .field("encoded", &self.encoded.len())
            .field("native_weights", &self.native_weights.len())
            .field("device", &self.device)
            .finish()
    }
}

/// The `*.safetensors` files of a snapshot to map. A Qwen4 lookup table is read row by row from its
/// own files (SW-7389), so when the index names one, the files are those
/// [`core_llm::qwen4::weight_shards`] lists: a file that holds nothing but the table is never mapped,
/// and cutting or removing it cannot fault a load or a step through a mapping.
fn snapshot_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)
            .map_err(|e| Error::Msg(format!("{}: {e}", index.display())))?;
        if value["weight_map"]
            .as_object()
            .is_some_and(|map| map.keys().any(|name| is_table_tensor(name)))
        {
            return core_llm::qwen4::weight_shards(dir).map_err(|e| Error::Msg(e.to_string()));
        }
    }
    let mut shards: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    if shards.is_empty() {
        return Err(Error::Msg(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    shards.sort();
    Ok(shards)
}

impl Weights {
    /// Construct directly from an in-memory map (used by converters and tests).
    pub fn from_map(tensors: HashMap<String, Tensor>, device: Device) -> Self {
        Self {
            tensors,
            device,
            blocks: HashMap::new(),
            mapped: None,
            encoded: HashMap::new(),
            source: None,
            native_weights: HashMap::new(),
            native_census: Default::default(),
            snapshot_dir: None,
        }
    }

    /// Construct from an in-memory map alongside pre-resolved checkpoint-native projections
    /// (e.g. FP8 or ConvRot operators queried from a `VarBuilder`) so projection loaders keep the
    /// native operator intact without forcing dense float materialization.
    pub fn from_map_with_native(
        tensors: HashMap<String, Tensor>,
        native_weights: HashMap<String, std::sync::Arc<dyn candle_nn::linear::NativeLinearWeight>>,
        device: Device,
    ) -> Self {
        Self {
            tensors,
            device,
            blocks: HashMap::new(),
            mapped: None,
            encoded: HashMap::new(),
            source: None,
            native_weights,
            native_census: Default::default(),
            snapshot_dir: None,
        }
    }

    /// Free the host copies of the stored GGML blocks read so far. Asking for one again reads it again.
    pub(crate) fn release_blocks(&mut self) {
        for row in self.blocks.values_mut() {
            row.read = OnceLock::new();
        }
    }

    /// Remove a loaded tensor by key, releasing its backing storage once a caller has copied or
    /// fused it into a new tensor (SW-7358 per-layer load-memory discipline).
    pub(crate) fn remove_tensor(&mut self, name: &str) -> Option<Tensor> {
        self.tensors.remove(name)
    }

    /// Adopt a pre-authenticated provider component without forcing its stored projections
    /// through a dense coefficient map.
    pub fn from_checkpoint_parts(
        tensors: HashMap<String, Tensor>,
        source: Option<ProjectionSource>,
        device: Device,
    ) -> Self {
        let mut out = Self::from_map(tensors, device);
        if let Some(source) = source {
            out.encoded = Self::encoded_rows(&source, &out.device, None);
            out.source = Some(source);
        }
        out
    }

    /// Load every tensor from a single `.safetensors` file onto `device`.
    pub fn from_file(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let weights = Self::mapped(&[path.to_owned()], device, None, false, &|_| false)?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "candle-llm::primitives::Weights::from_file",
            crate::model_input_proof::InputRole::ModelWeights,
            &[path],
        );
        Ok(weights)
    }

    /// Load one shard onto the host with [`Weights::from_dir`]'s placement rules — a ModelOpt
    /// NVFP4 triple as raw bytes (E4M3 scales as U8 codes). The ModelOpt converter reads shards
    /// through this (SW-7099).
    pub fn from_file_host_raw(path: impl AsRef<Path>) -> Result<Self> {
        // Snapshot conversion operates on physical bytes, without interpreting source metadata.
        check_load_canceled()?;
        let path = path.as_ref();
        register_load_activity_files(&[path.to_path_buf()]);
        let mapped = unsafe { MmapedSafetensors::new(path)? };
        Ok(Self::from_map(
            Self::plain_tensors(&mapped, &Device::Cpu, None, true, &is_table_tensor)?,
            Device::Cpu,
        ))
    }

    /// Cooperative-cancel counterpart to [`Self::from_file`].
    pub fn from_file_with_cancel(
        path: impl AsRef<Path>,
        device: &Device,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        let _guard = core_llm::install_load_cancel(cancel.cloned());
        Self::from_file(path, device)
    }

    /// Cooperative-cancel counterpart to [`Self::from_dir`].
    pub fn from_dir_with_cancel(
        dir: impl AsRef<Path>,
        device: &Device,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        let _guard = core_llm::install_load_cancel(cancel.cloned());
        Self::from_dir(dir, device)
    }

    /// Load and merge every `*.safetensors` shard in a snapshot directory onto `device`.
    ///
    /// A prepared tier's stored GGML block tensors (sc-19375: `U8` `[.., rows, blocks,
    /// block_bytes]`, see [`from_ggml_block_tensor`](crate::primitives::quant::from_ggml_block_tensor))
    /// stay in their files until they are asked for, and are then read onto the **host**: the loader
    /// rebuilds each as a `QTensor` on `device` straight from those bytes, so a copy of them on
    /// `device` would only be a second, transient device residency of every quantized projection.
    /// `Self::release_blocks` frees what has been read. Load admission prices them accordingly.
    pub fn from_dir(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        Self::from_dir_without(dir, device, |_| false)
    }

    /// [`Self::from_dir`] that leaves the tensors `skip` names in their files.
    pub(crate) fn from_dir_without(
        dir: impl AsRef<Path>,
        device: &Device,
        skip: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let shards = snapshot_shards(dir.as_ref())?;
        Self::from_shards_without(shards, device, &skip)
    }

    pub(crate) fn from_shards(shards: Vec<std::path::PathBuf>, device: &Device) -> Result<Self> {
        Self::from_shards_without(shards, device, &|_| false)
    }

    pub(crate) fn from_shards_without(
        shards: Vec<std::path::PathBuf>,
        device: &Device,
        skip: &dyn Fn(&str) -> bool,
    ) -> Result<Self> {
        let weights = Self::mapped(&shards, device, None, true, skip)?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "candle-llm::primitives::Weights::from_dir",
            crate::model_input_proof::InputRole::ModelWeights,
            &shards,
        );
        Ok(weights)
    }

    /// Load a snapshot directory **pipeline-sharded**: each tensor is placed on the device chosen by
    /// `place` (keyed by its HF name), so a model too large for one GPU can be split across several
    /// without ever staging the whole thing on a single card. Each shard file is read to host memory,
    /// its tensors are moved to their target devices, and the host copy is dropped — so peak *device*
    /// memory is per-GPU-shard and peak *host* memory is one shard file. `device` records the model's
    /// home device (where embeddings / the first layer live); it is the value [`Weights::device`]
    /// reports and the decoder treats as its input device.
    pub fn from_dir_sharded(
        dir: impl AsRef<Path>,
        device: Device,
        place: impl Fn(&str) -> Device,
    ) -> Result<Self> {
        let shards = snapshot_shards(dir.as_ref())?;
        let weights = Self::mapped(&shards, &device, Some(&place), false, &|_| false)?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "candle-llm::primitives::Weights::from_dir_sharded",
            crate::model_input_proof::InputRole::ModelWeights,
            &shards,
        );
        Ok(weights)
    }

    /// ModelOpt uses row-major NVFP4 block scales and already has its own native importer.
    /// Preserve its original byte layout alongside any independently described checkpoint rows.
    pub(crate) fn checkpoint_source(
        files: &[PathBuf],
        device: &Device,
    ) -> Result<std::result::Result<ProjectionSource, MmapedSafetensors>> {
        // SAFETY: the caller holds the checkpoint immutable for the lifetime of its loaded weights.
        let mapped = unsafe { MmapedSafetensors::multi(files)? };
        let modelopt = mapped
            .tensors()
            .into_iter()
            .filter_map(|(name, view)| {
                let stem = name.strip_suffix(".weight")?;
                if view.shape().len() == 2
                    && DType::try_from(view.dtype()).ok() == Some(DType::U8)
                    && mapped.get(&format!("{stem}.comfy_quant")).is_err()
                    && mapped
                        .get(&format!("{stem}.weight_scale"))
                        .ok()
                        .is_some_and(|s| {
                            s.shape().len() == 2
                                && (DType::try_from(s.dtype()).ok() == Some(DType::F8E4M3)
                                    || (DType::try_from(s.dtype()).ok() == Some(DType::U8)
                                        && mapped.get(&format!("{stem}.weight_scale_2")).is_ok()))
                        })
                {
                    Some(name)
                } else {
                    None
                }
            })
            .collect::<std::collections::HashSet<_>>();
        Ok(ProjectionSource::from_mapped_selected(
            mapped,
            files,
            device,
            |name| !modelopt.contains(name),
        )?)
    }

    fn mapped(
        files: &[PathBuf],
        device: &Device,
        place: Option<&dyn Fn(&str) -> Device>,
        host_packed: bool,
        skip: &dyn Fn(&str) -> bool,
    ) -> Result<Self> {
        // A Qwen4 lookup table is larger than the rest of the model together, and is read row by
        // row from its file instead.
        let skip = |name: &str| is_table_tensor(name) || skip(name);
        check_load_canceled()?;
        register_load_activity_files(files);
        let snapshot_dir = files.first().and_then(|f| f.parent()).map(Path::to_owned);
        match Self::checkpoint_source(files, device)? {
            Err(plain) => {
                let blocks = Self::block_rows(&plain, host_packed, &skip);
                let skip = |name: &str| blocks.contains_key(name) || skip(name);
                let tensors = Self::plain_tensors(&plain, device, place, host_packed, &skip)?;
                Ok(Self {
                    snapshot_dir,
                    mapped: (!blocks.is_empty()).then_some(plain),
                    blocks,
                    ..Self::from_map(tensors, device.clone())
                })
            }
            Ok(source) => {
                let plan = source.reader().plan();
                let claimed = plan
                    .all_physical_keys()
                    .collect::<std::collections::HashSet<_>>();
                let skip = |name: &str| claimed.contains(name) || skip(name);
                let blocks = Self::block_rows(source.mmap(), host_packed, &skip);
                let skip = |name: &str| blocks.contains_key(name) || skip(name);
                let tensors =
                    Self::plain_tensors(source.mmap(), device, place, host_packed, &skip)?;
                let encoded = Self::encoded_rows(&source, device, place);
                Ok(Self {
                    tensors,
                    device: device.clone(),
                    blocks,
                    mapped: None,
                    encoded,
                    source: Some(source),
                    native_weights: HashMap::new(),
                    native_census: Default::default(),
                    snapshot_dir,
                })
            }
        }
    }

    /// The stored GGML block tensors among `mapped`'s, unread.
    fn block_rows(
        mapped: &MmapedSafetensors,
        host_packed: bool,
        skip: &dyn Fn(&str) -> bool,
    ) -> HashMap<String, BlockRow> {
        if !host_packed {
            return HashMap::new();
        }
        mapped
            .tensors()
            .into_iter()
            .filter(|(name, view)| {
                let is_u8 = DType::try_from(view.dtype()).is_ok_and(|d| d == DType::U8);
                !skip(name)
                    && !modelopt_host_tensor(name, is_u8, view.shape())
                    && ggml_block_storage(is_u8, view.shape()).is_some()
            })
            .map(|(name, view)| {
                let row = BlockRow {
                    key: name.clone(),
                    shape: view.shape().to_vec(),
                    read: OnceLock::new(),
                };
                (name, row)
            })
            .collect()
    }

    fn read_block(&self, row: &BlockRow) -> Result<Tensor> {
        check_load_canceled()?;
        let mapped = match &self.source {
            Some(source) => source.mmap(),
            None => self.mapped.as_ref().expect("blocks are read from files"),
        };
        Ok(mapped.load(&row.key, &Device::Cpu)?)
    }

    /// The blocks stored as `key`.
    fn block(&self, key: &str) -> Result<Option<&Tensor>> {
        let Some(row) = self.blocks.get(key) else {
            return Ok(None);
        };
        if row.read.get().is_none() {
            let _ = row.read.set(self.read_block(row)?);
            #[cfg(test)]
            MOST_BLOCK_BYTES.with(|most| {
                let held = self.blocks.values().filter_map(|row| row.read.get());
                most.set(most.get().max(held.map(Tensor::elem_count).sum()));
            });
        }
        Ok(row.read.get())
    }

    fn encoded_rows(
        source: &ProjectionSource,
        device: &Device,
        place: Option<&dyn Fn(&str) -> Device>,
    ) -> HashMap<String, EncodedRow> {
        source
            .reader()
            .plan()
            .tensors
            .iter()
            .map(|row| {
                let key = &row.logical_key;
                (
                    key.clone(),
                    EncodedRow {
                        model_shape: None,
                        key: key.clone(),
                        device: place.map_or_else(|| device.clone(), |p| p(key)),
                        dense: OnceLock::new(),
                    },
                )
            })
            .collect()
    }

    fn plain_tensors(
        mapped: &MmapedSafetensors,
        device: &Device,
        place: Option<&dyn Fn(&str) -> Device>,
        host_packed: bool,
        skip: &dyn Fn(&str) -> bool,
    ) -> Result<HashMap<String, Tensor>> {
        let mut tensors = HashMap::new();
        // Every load then allocates in the same order, and reads the file from front to back.
        let stored = mapped.tensors_in_file_order();
        #[cfg(test)]
        let stored = load_order::apply(stored);
        for (name, view) in stored {
            check_load_canceled()?;
            if skip(&name) {
                continue;
            }
            let is_u8 = DType::try_from(view.dtype()).is_ok_and(|d| d == DType::U8);
            let tensor = if host_packed && modelopt_host_tensor(&name, is_u8, view.shape()) {
                let dtype = match DType::try_from(view.dtype())? {
                    DType::F8E4M3 => DType::U8,
                    other => other,
                };
                candle_core::safetensors::read_tensor_bytes(&view, |data| {
                    Tensor::from_raw_buffer(data, dtype, view.shape(), &Device::Cpu)
                })?
            } else if host_packed && ggml_block_storage(is_u8, view.shape()).is_some() {
                view.load(&Device::Cpu)?
            } else {
                let target = place.map_or_else(|| device.clone(), |p| p(&name));
                view.load(&target)?
            };
            #[cfg(test)]
            load_order::record(&name);
            tensors.insert(name, tensor);
        }
        Ok(tensors)
    }

    /// The directory the files were read from; `None` for weights that came from memory.
    pub(crate) fn snapshot_dir(&self) -> Option<&Path> {
        self.snapshot_dir.as_deref()
    }

    pub(crate) fn encoded_device(&self, key: &str) -> Option<&Device> {
        self.encoded.get(key).map(|r| &r.device)
    }

    pub(crate) fn native_embedding_weight(
        &self,
        key: &str,
        dtype: DType,
    ) -> Result<Option<std::sync::Arc<dyn candle_nn::linear::NativeLinearWeight>>> {
        if let Some(op) = self.native_weights.get(key) {
            return Ok(op.supports_embedding_lookup().then(|| op.clone()));
        }
        let Some(row) = self.encoded.get(key) else {
            return Ok(None);
        };
        let source = self.source.as_ref().expect("encoded row belongs to source");
        if !source.reader().supports_embedding_lookup(&row.key) {
            return Ok(None);
        }
        use candle_nn::var_builder::SimpleBackend;
        Ok(source.native_linear_weight(
            &row.key,
            row.model_shape.map(|[n, k]| (n, k)),
            dtype,
            &row.device,
        )?)
    }

    pub(crate) fn has_native_projection(&self, key: &str) -> bool {
        self.encoded.contains_key(key) || self.native_weights.contains_key(key)
    }

    pub(crate) fn tensor_device(&self, key: &str) -> Result<&Device> {
        if let Some(row) = self.encoded.get(key) {
            return Ok(&row.device);
        }
        if let Some(op) = self.native_weights.get(key) {
            return Ok(op.device());
        }
        if self.blocks.contains_key(key) {
            return Ok(&Device::Cpu);
        }
        Ok(self.require(key)?.device())
    }

    pub(crate) fn bind_matrix_shape(&mut self, key: &str, shape: [usize; 2]) -> Result<()> {
        if let Some(row) = self.encoded.get_mut(key) {
            self.source
                .as_ref()
                .expect("owned checkpoint")
                .reader()
                .validate_matrix_shape(&row.key, shape)?;
            row.model_shape = Some(shape);
        }
        Ok(())
    }

    pub(crate) fn shape(&self, key: &str) -> Option<&[usize]> {
        if let Some(row) = self.encoded.get(key) {
            if let Some(shape) = &row.model_shape {
                return Some(shape.as_slice());
            }
            return Some(&self.source.as_ref()?.reader().planned(&row.key)?.shape);
        }
        if let Some(row) = self.blocks.get(key) {
            return Some(&row.shape);
        }
        self.tensors.get(key).map(Tensor::dims)
    }

    pub(crate) fn add_key_prefix(&mut self, prefix: &str) {
        self.tensors = self
            .tensors
            .drain()
            .map(|(k, v)| (format!("{prefix}{k}"), v))
            .collect();
        self.blocks = self
            .blocks
            .drain()
            .map(|(k, v)| (format!("{prefix}{k}"), v))
            .collect();
        self.encoded = self
            .encoded
            .drain()
            .map(|(k, v)| (format!("{prefix}{k}"), v))
            .collect();
        self.native_weights = self
            .native_weights
            .drain()
            .map(|(k, v)| (format!("{prefix}{k}"), v))
            .collect();
    }

    /// A tied LM head may use the encoded matrix while lookup still needs real coefficients.
    /// Without a native operator the caller shares the embedding's existing dense storage.
    pub(crate) fn native_projection(
        &self,
        key: &str,
        dtype: DType,
        device: &Device,
        bias: Option<Tensor>,
    ) -> Result<Option<super::Projection>> {
        if let Some(op) = self.native_weights.get(key) {
            let proj = super::Projection::from_native(candle_nn::Linear::from_native(
                std::sync::Arc::clone(op),
                bias,
            ))?;
            return Ok(self.record_native(Some(proj)));
        }
        let Some(row) = self.encoded.get(key) else {
            return Ok(None);
        };
        use candle_nn::var_builder::SimpleBackend;
        let op = self
            .source
            .as_ref()
            .expect("encoded row belongs to source")
            .native_linear_weight(
                &row.key,
                row.model_shape.map(|[n, k]| (n, k)),
                dtype,
                device,
            )?
            .map(|op| super::Projection::from_native(candle_nn::Linear::from_native(op, bias)))
            .transpose()?;
        Ok(self.record_native(op))
    }

    pub(crate) fn native_projection_slice(
        &self,
        key: &str,
        dtype: DType,
        device: &Device,
        first_row: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Option<super::Projection>> {
        let Some(row) = self.encoded.get(key) else {
            return Ok(None);
        };
        let source = self.source.as_ref().expect("encoded row belongs to source");
        let op = source
            .native_linear_slice(&row.key, device, dtype, first_row, rows, cols)?
            .map(super::Projection::from_native)
            .transpose()?;
        Ok(self.record_native(op))
    }

    pub(crate) fn native_flattened_projection(
        &self,
        key: &str,
        source_shape: &[usize],
        dtype: DType,
        bias: Option<Tensor>,
    ) -> Result<Option<super::Projection>> {
        use candle_nn::var_builder::SimpleBackend;
        let Some(row) = self.encoded.get(key) else {
            return Ok(None);
        };
        let source = self.source.as_ref().expect("encoded row belongs to source");
        let op = source
            .native_linear_weight_flattened(&row.key, source_shape, dtype, &row.device)?
            .map(|op| super::Projection::from_native(candle_nn::Linear::from_native(op, bias)))
            .transpose()?;
        Ok(self.record_native(op))
    }

    fn record_native(&self, op: Option<super::Projection>) -> Option<super::Projection> {
        if let Some(op) = &op {
            self.native_census
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record(op);
        }
        op
    }

    pub(crate) fn native_census(&self) -> super::ProjectionCensus {
        *self.native_census.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Load the publisher's projection, or its codec-defined dense fallback for this device.
    /// Resolving this before any raw tensor lookup keeps codes and companions together.
    pub(crate) fn checkpoint_projection(
        &self,
        key: &str,
        dtype: DType,
        device: &Device,
        bias: Option<Tensor>,
    ) -> Result<Option<super::Projection>> {
        if let Some(op) = self.native_projection(key, dtype, device, bias.clone())? {
            return Ok(Some(op));
        }
        let Some(row) = self.encoded.get(key) else {
            return Ok(None);
        };
        let source = self
            .source
            .as_ref()
            .expect("encoded row belongs to the source");
        let dense = source.on_device(device)?.reader().read_dense_with_shape(
            &row.key,
            row.model_shape.map(|[n, k]| (n, k)),
            dtype,
            device,
        )?;
        Ok(Some(super::Projection::load_with_bias(dense, bias, None)?))
    }

    pub(crate) fn linear(
        &self,
        key: &str,
        dtype: DType,
        bias: Option<Tensor>,
    ) -> Result<super::Projection> {
        if let Some(p) =
            self.checkpoint_projection(key, dtype, self.tensor_device(key)?, bias.clone())?
        {
            return Ok(p);
        }
        super::Projection::load_with_bias(self.require(key)?.to_dtype(dtype)?, bias, None)
    }

    /// Preserve the published dtype for plain matrices in models that use it as compute dtype.
    pub(crate) fn linear_dtype(&self, key: &str) -> Result<DType> {
        Ok(match self.plain(key)? {
            Some(t) => t.dtype(),
            None => crate::compute_dtype(self.tensor_device(key)?),
        })
    }

    /// The tensor stored as `key`, where no codec describes it.
    pub(crate) fn plain(&self, key: &str) -> Result<Option<&Tensor>> {
        match self.tensors.get(key) {
            Some(tensor) => Ok(Some(tensor)),
            None => self.block(key),
        }
    }

    /// Honor the native projection's bias storage when a model binds its named parameter.
    pub(crate) fn parameter_dtype(&self, key: &str, dtype: DType) -> DType {
        key.strip_suffix(".bias")
            .and_then(|base| self.encoded.get(&format!("{base}.weight")))
            .and_then(|weight| {
                self.source
                    .as_ref()?
                    .reader()
                    .projection_bias_dtype(&weight.key)
            })
            .unwrap_or(dtype)
    }

    pub(crate) fn encoded_dense(
        &self,
        key: &str,
        dtype: DType,
        device: Option<&Device>,
    ) -> Result<Option<Tensor>> {
        let Some(row) = self.encoded.get(key) else {
            return Ok(None);
        };
        let device = device.unwrap_or(&row.device);
        Ok(Some(
            self.source
                .as_ref()
                .expect("encoded row belongs to source")
                .on_device(device)?
                .reader()
                .read_dense_with_shape(
                    &row.key,
                    row.model_shape.map(|[n, k]| (n, k)),
                    dtype,
                    device,
                )?,
        ))
    }

    /// Fetch actual coefficients. Native matrix consumers use the source directly.
    pub fn require(&self, key: &str) -> Result<&Tensor> {
        if let Some(row) = self.encoded.get(key) {
            if let Some(t) = row.dense.get() {
                return Ok(t);
            }
            let t = self
                .source
                .as_ref()
                .expect("encoded row belongs to source")
                .on_device(&row.device)?
                .reader()
                .read_dense_with_shape(
                    &row.key,
                    row.model_shape.map(|[n, k]| (n, k)),
                    DType::F32,
                    &row.device,
                )?;
            let _ = row.dense.set(t);
            return Ok(row.dense.get().expect("initialized"));
        }
        self.plain(key)?
            .ok_or_else(|| Error::MissingTensor(key.to_owned()))
    }

    /// Fetch a tensor by key if present.
    pub fn get(&self, key: &str) -> Option<&Tensor> {
        self.require(key).ok()
    }

    /// A missing optional coefficient and a malformed encoded coefficient are distinct.
    pub(crate) fn optional(&self, key: &str) -> Result<Option<&Tensor>> {
        self.contains(key).then(|| self.require(key)).transpose()
    }

    /// Whether a key is present.
    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
            || self.blocks.contains_key(key)
            || self.encoded.contains_key(key)
            || self.native_weights.contains_key(key)
    }

    /// Number of loaded tensors.
    pub fn len(&self) -> usize {
        self.tensors.len() + self.blocks.len() + self.encoded.len() + self.native_weights.len()
    }

    /// Whether no tensors are loaded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// All loaded tensor keys.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors
            .keys()
            .chain(self.blocks.keys())
            .chain(self.encoded.keys())
            .chain(self.native_weights.keys())
            .map(|s| s.as_str())
    }

    /// The device the tensors live on (the decoder reads this to pick its compute dtype).
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Consume into the underlying `name → Tensor` map (used by the snapshot writer, which mutates
    /// then re-serializes the tensors via `candle_core::safetensors::save`).
    /// Preserves the original infallible map conversion for plain/in-memory checkpoints.
    /// A source-native model may have no dense coefficients (ConvRot); for external
    /// checkpoints use [`Self::try_into_map`] to propagate that error.
    pub fn into_map(self) -> HashMap<String, Tensor> {
        self.try_into_map()
            .expect("checkpoint cannot be represented as a dense tensor map")
    }

    /// Explicit coefficient export. Releases the mapping after the logical weights are read.
    pub fn try_into_map(mut self) -> Result<HashMap<String, Tensor>> {
        for (name, row) in std::mem::take(&mut self.blocks) {
            let t = match row.read.get() {
                Some(t) => t.clone(),
                None => self.read_block(&row)?,
            };
            self.tensors.insert(name, t);
        }
        for (name, op) in self.native_weights {
            self.tensors.insert(name, op.dense_weight()?);
        }
        for (name, row) in self.encoded {
            let t = match row.dense.into_inner() {
                Some(t) => t,
                None => self
                    .source
                    .as_ref()
                    .expect("encoded row belongs to source")
                    .on_device(&row.device)?
                    .reader()
                    .read_dense_with_shape(
                        &row.key,
                        row.model_shape.map(|[n, k]| (n, k)),
                        DType::F32,
                        &row.device,
                    )?,
            };
            self.tensors.insert(name, t);
        }
        Ok(self.tensors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain tensors are loaded shard by shard in the order of the file, on every load. The order
    /// changes none of them.
    #[test]
    fn plain_tensors_load_in_file_order() {
        let dir = tempfile::tempdir().unwrap();
        // A file stores its tensors by falling size of their type and then by name.
        let shard = |file: &str, names: &[&str]| {
            let tensors: HashMap<_, _> = (0u8..)
                .zip(names)
                .map(|(i, name)| {
                    let dtype = if name.starts_with("wide") {
                        DType::F32
                    } else {
                        DType::BF16
                    };
                    let values: Vec<f32> = (0..6u8).map(|v| f32::from(v + 8 * i)).collect();
                    let t = Tensor::from_vec(values, (2, 3), &Device::Cpu).unwrap();
                    (name.to_string(), t.to_dtype(dtype).unwrap())
                })
                .collect();
            let path = dir.path().join(file);
            candle_core::safetensors::save(&tensors, &path).unwrap();
            path
        };
        let shards = vec![
            shard(
                "1.safetensors",
                &["z", "wide.y", "k", "b", "q", "a", "wide.c"],
            ),
            shard("2.safetensors", &["n", "wide.d", "c", "m"]),
        ];
        let load = |hashed| {
            load_order::set_hashed(hashed);
            load_order::take();
            let device = &Device::Cpu;
            let weights = Weights::from_shards_without(shards.clone(), device, &|k| k == "b");
            load_order::set_hashed(false);
            (weights.unwrap(), load_order::take())
        };
        let stored = [
            "wide.c", "wide.y", "a", "k", "q", "z", "wide.d", "c", "m", "n",
        ];
        let (ordered, order) = load(false);
        assert_eq!(order, stored);
        // Ten tensors have 3,628,800 orders, so 20 loads never all take that of the file.
        let hashed: Vec<_> = (0..20).map(|_| load(true)).collect();
        assert!(hashed.iter().any(|(_, order)| *order != stored));
        for (weights, mut order) in hashed {
            order.sort();
            let mut names = stored.map(str::to_owned);
            names.sort();
            assert_eq!(order, names);
            for name in &names {
                let [a, b] = [&ordered, &weights].map(|w| w.require(name).unwrap());
                assert_eq!((a.dtype(), a.dims()), (b.dtype(), b.dims()));
                let [a, b] = [a, b].map(|t| {
                    let mut bytes = Vec::new();
                    t.write_bytes(&mut bytes).unwrap();
                    bytes
                });
                assert_eq!(a, b, "{name}");
            }
        }
    }

    #[test]
    fn require_and_get_on_in_memory_map() {
        let mut m = HashMap::new();
        m.insert(
            "a.weight".to_string(),
            Tensor::from_vec(vec![1.0f32, 2.0], (2,), &Device::Cpu).unwrap(),
        );
        let w = Weights::from_map(m, Device::Cpu);
        assert_eq!(w.len(), 1);
        assert!(w.contains("a.weight"));
        assert!(w.require("a.weight").is_ok());
        assert!(w.get("missing").is_none());
        assert!(matches!(w.require("missing"), Err(Error::MissingTensor(_))));
    }

    /// SW-7389: a file that holds nothing but a Qwen4 lookup table is never mapped, by either
    /// directory load, so it is not in the shard list; the other files load as before. The table
    /// file here is not even safetensors, so mapping it would fail the load.
    #[test]
    fn a_file_that_holds_only_the_lookup_table_is_never_mapped() {
        let dir = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let table = "model.language_model.ple.ple_embedding.shard_0.weight";
        candle_core::safetensors::save(
            &HashMap::from([
                ("proj.weight", Tensor::new(&[1f32, 2.], &dev).unwrap()),
                (
                    "model.language_model.ple.ple_embedding.hash.weight",
                    Tensor::new(&[3i64], &dev).unwrap(),
                ),
            ]),
            dir.path().join("model-1.safetensors"),
        )
        .unwrap();
        std::fs::write(dir.path().join("table-1.safetensors"), b"not safetensors").unwrap();
        let index = serde_json::json!({ "weight_map": {
            "proj.weight": "model-1.safetensors",
            "model.language_model.ple.ple_embedding.hash.weight": "model-1.safetensors",
            (table): "table-1.safetensors",
        }});
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();

        assert_eq!(
            snapshot_shards(dir.path()).unwrap(),
            [dir.path().join("model-1.safetensors")]
        );
        let loaded = Weights::from_dir_without(dir.path(), &dev, |_| false).unwrap();
        assert_eq!(loaded.keys().collect::<Vec<_>>(), ["proj.weight"]);
        let sharded = Weights::from_dir_sharded(dir.path(), dev.clone(), |_| dev.clone()).unwrap();
        assert_eq!(sharded.keys().collect::<Vec<_>>(), ["proj.weight"]);

        // Without an index naming a table, every safetensors file is a shard, as before.
        std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
        assert_eq!(
            snapshot_shards(dir.path()).unwrap(),
            [
                dir.path().join("model-1.safetensors"),
                dir.path().join("table-1.safetensors")
            ]
        );
    }

    #[test]
    fn sharded_checkpoint_keeps_scale_and_codes_together_through_prefix_mapping() {
        let dir = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let codes = Tensor::from_raw_buffer(&[0x38; 16], DType::F8E4M3, &[4, 4], &dev).unwrap();
        candle_core::safetensors::save(
            &HashMap::from([("proj.weight", codes)]),
            dir.path().join("a.safetensors"),
        )
        .unwrap();
        let descriptor = br#"{"format":"float8_e4m3fn"}"#;
        candle_core::safetensors::save(
            &HashMap::from([
                ("proj.weight_scale", Tensor::new(2f32, &dev).unwrap()),
                (
                    "proj.comfy_quant",
                    Tensor::new(descriptor.as_slice(), &dev).unwrap(),
                ),
            ]),
            dir.path().join("b.safetensors"),
        )
        .unwrap();
        let mut w = Weights::from_dir_sharded(dir.path(), dev.clone(), |_| dev.clone()).unwrap();
        assert_eq!(w.keys().collect::<Vec<_>>(), ["proj.weight"]);
        assert!(w.plain("proj.weight").unwrap().is_none());
        w.add_key_prefix("mtp.");
        assert_eq!(w.shape("mtp.proj.weight"), Some([4, 4].as_slice()));
        let op = w.linear("mtp.proj.weight", DType::F32, None).unwrap();
        assert_eq!(op.resident_bytes(), Some(64));
        assert_eq!(
            w.require("mtp.proj.weight")
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![2.; 16]
        );
    }

    #[test]
    fn save_then_load_roundtrip() {
        // sc-17755: guard the fixture root so it leaves on `Drop`, panic or not.
        let guard = tempfile::Builder::new()
            .prefix("candle-llm-weights-test-")
            .tempdir()
            .expect("fixture temp dir");
        let dir = guard.path();
        let path = dir.join("model.safetensors");
        let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
        let mut map = HashMap::new();
        map.insert("w".to_string(), a);
        candle_core::safetensors::save(&map, &path).unwrap();

        let w = Weights::from_file(&path, &Device::Cpu).unwrap();
        assert_eq!(w.require("w").unwrap().dims(), &[2, 2]);

        let w2 = Weights::from_dir(dir, &Device::Cpu).unwrap();
        assert!(w2.contains("w"));
    }

    #[test]
    fn safetensors_load_emits_load_activity_and_honors_cancel_and_source_pins() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let tensor = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
        let mut map = HashMap::new();
        map.insert("w".to_string(), tensor);
        candle_core::safetensors::save(&map, &path).unwrap();
        let file_len = std::fs::metadata(&path).unwrap().len();

        // 1. LoadActivity emission includes registered component total bytes.
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = events.clone();
        let _observer = load_progress::LoadActivityObserver::new(move |ev| {
            sink.lock().unwrap().push(ev);
        });
        let w = Weights::from_dir(dir.path(), &Device::Cpu).unwrap();
        assert!(w.contains("w"));
        let recorded = events.lock().unwrap();
        assert!(
            recorded.iter().flatten().any(|a| {
                a.phase == load_progress::LoadActivityPhase::Loading
                    && a.bytes_read > 0
                    && a.component_total_bytes == Some(file_len)
            }),
            "expected Loading activity with component_total_bytes={file_len}, got {recorded:?}"
        );
        drop(recorded);

        // 2. Cooperative cancellation aborts weight loading before reading payloads.
        let cancel = core_llm::CancelFlag::new();
        cancel.cancel();
        assert!(matches!(
            Weights::from_file_with_cancel(&path, &Device::Cpu, Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            Weights::from_dir_with_cancel(dir.path(), &Device::Cpu, Some(&cancel)),
            Err(Error::Canceled)
        ));

        // 3. LlamaProvider::load refuses cancelled specs and tampered source pins before reading.
        let cancelled_spec =
            core_llm::LoadSpec::from_weights_source(core_llm::WeightsSource::File(path.clone()))
                .with_cancel(cancel);
        assert!(matches!(
            crate::LlamaProvider::load(&cancelled_spec),
            Err(core_llm::Error::Canceled)
        ));

        let seal = core_llm::SourceSeal::pin(&path).unwrap();
        std::fs::write(&path, b"tampered-safetensors").unwrap();
        let tampered_spec =
            core_llm::LoadSpec::from_weights_source(core_llm::WeightsSource::File(path))
                .with_source_seal(seal);
        assert!(matches!(
            crate::LlamaProvider::load(&tampered_spec),
            Err(core_llm::Error::Unsupported(_))
        ));
    }
}
