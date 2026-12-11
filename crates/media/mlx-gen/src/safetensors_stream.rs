//! Bounded-memory, deterministic streaming safetensors reader and writer for MLX weight converters.
//!
//! Converters that remap, transpose, cast, or selectively quantize multi-gigabyte checkpoints
//! (e.g. 19B LTX-2.3 or 9B/32B FLUX.2) previously loaded the entire checkpoint into an in-memory
//! `HashMap<String, Array>`, evaluated every derived tensor at once, and serialized the map —
//! peaking at 40–76 GB of host/unified RAM.
//!
//! This module streams **one tensor at a time**:
//! - [`SafetensorsStreamReader`] parses only the JSON header(s) through `gen_core`'s validated
//!   header reader ([`gen_core::weightsmeta::safetensors_reader_tensor_locations`]), then reads
//!   individual tensor payloads on demand via seek+read.
//! - [`SafetensorsStreamWriter`] precomputes a deterministic, sorted, 8-byte-padded safetensors
//!   header up front and streams each tensor's bytes sequentially to a sibling temp file,
//!   atomically renaming into place on [`SafetensorsStreamWriter::finish`] (and cleaning up on
//!   error/drop).
//! - Unchanged (passthrough) tensors — as well as contiguous axis-0 row splits and half-swaps —
//!   stream directly from source file to destination file through a bounded chunk buffer without
//!   allocating any MLX `Array`.
//! - Transformed tensors (cast, conv transpose, affine quantization) materialize one tensor (or
//!   one quantized triple) at a time and periodically drain MLX's allocator cache via
//!   `mlx_rs::memory::clear_cache()`.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub use gen_core::weightsmeta::Dtype as StoredDtype;
use mlx_rs::{Array, Dtype};
use serde_json::{json, Map, Value};

use crate::{Error, Result};

/// Bounded scratch buffer size for zero-MLX raw byte streaming (`4 MiB`).
pub const STREAM_COPY_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Transformed-byte threshold after which [`SafetensorsStreamWriter`] drains MLX's allocator
/// cache (`128 MiB`) so multi-gigabyte streaming conversions keep cached Metal/host buffers small.
pub const STREAM_CACHE_CLEAR_THRESHOLD_BYTES: u64 = 128 * 1024 * 1024;

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Convert a safetensors header dtype to the corresponding MLX `Dtype`.
///
/// Mirrors MLX's native safetensors reader (`Weights::from_file_with_fp8_filter_cancelable`),
/// which maps FP8 storage dtypes (`F8_E4M3` / `F8_E5M2` / `F8_E8M0`) to `Uint8`.
pub fn stored_to_mlx_dtype(dtype: StoredDtype) -> Dtype {
    match dtype {
        StoredDtype::BOOL => Dtype::Bool,
        StoredDtype::U8 | StoredDtype::F8_E4M3 | StoredDtype::F8_E5M2 | StoredDtype::F8_E8M0 => {
            Dtype::Uint8
        }
        StoredDtype::I8 => Dtype::Int8,
        StoredDtype::I16 => Dtype::Int16,
        StoredDtype::U16 => Dtype::Uint16,
        StoredDtype::F16 => Dtype::Float16,
        StoredDtype::BF16 => Dtype::Bfloat16,
        StoredDtype::I32 => Dtype::Int32,
        StoredDtype::U32 => Dtype::Uint32,
        StoredDtype::F32 => Dtype::Float32,
        StoredDtype::I64 => Dtype::Int64,
        StoredDtype::U64 => Dtype::Uint64,
        StoredDtype::F64 => Dtype::Float64,
    }
}

/// Convert an MLX `Dtype` to its safetensors header dtype.
pub fn mlx_to_stored_dtype(dtype: Dtype) -> Result<StoredDtype> {
    Ok(match dtype {
        Dtype::Bool => StoredDtype::BOOL,
        Dtype::Uint8 => StoredDtype::U8,
        Dtype::Uint16 => StoredDtype::U16,
        Dtype::Uint32 => StoredDtype::U32,
        Dtype::Uint64 => StoredDtype::U64,
        Dtype::Int8 => StoredDtype::I8,
        Dtype::Int16 => StoredDtype::I16,
        Dtype::Int32 => StoredDtype::I32,
        Dtype::Int64 => StoredDtype::I64,
        Dtype::Float16 => StoredDtype::F16,
        Dtype::Bfloat16 => StoredDtype::BF16,
        Dtype::Float32 => StoredDtype::F32,
        Dtype::Float64 => StoredDtype::F64,
        other => {
            return Err(Error::Msg(format!(
                "safetensors stream: unsupported MLX dtype {other:?}"
            )));
        }
    })
}

/// Compute the `(wq_shape, scales_biases_shape)` produced by MLX affine quantization
/// (`mlx_rs::ops::quantize(w, group_size, bits)`) over a weight of `shape`.
pub fn mlx_affine_quant_shapes(
    shape: &[usize],
    bits: i32,
    group_size: i32,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if shape.is_empty() {
        return Err(Error::Msg(
            "safetensors stream: cannot quantize a 0-D scalar tensor".into(),
        ));
    }
    if bits <= 0 || group_size <= 0 {
        return Err(Error::Msg(format!(
            "safetensors stream: invalid quantization parameters bits={bits}, group_size={group_size}"
        )));
    }
    let bits_u = bits as usize;
    let group_u = group_size as usize;
    let last = *shape.last().expect("checked non-empty");
    if last == 0 || !last.is_multiple_of(group_u) {
        return Err(Error::Msg(format!(
            "safetensors stream: last dimension {last} (shape {shape:?}) is not a non-zero multiple of group_size {group_size}"
        )));
    }
    let packed_bits = last.checked_mul(bits_u).ok_or_else(|| {
        Error::Msg(format!(
            "safetensors stream: quantized bit-width overflow for shape {shape:?}, bits={bits}"
        ))
    })?;
    if !packed_bits.is_multiple_of(32) {
        return Err(Error::Msg(format!(
            "safetensors stream: last dimension {last} * bits {bits} is not divisible by 32"
        )));
    }
    let mut wq_shape = shape.to_vec();
    *wq_shape.last_mut().expect("checked non-empty") = packed_bits / 32;
    let mut sb_shape = shape.to_vec();
    *sb_shape.last_mut().expect("checked non-empty") = last / group_u;
    Ok((wq_shape, sb_shape))
}

/// Metadata and byte location of one tensor in a [`SafetensorsStreamReader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTensorInfo {
    pub name: String,
    pub dtype: StoredDtype,
    pub shape: Vec<usize>,
    pub data_bytes: u64,
    file_index: usize,
    file_offset: u64,
}

/// Header-indexed streaming reader over one `.safetensors` file or a sharded directory.
///
/// Opening reads ONLY the JSON header(s) through `gen_core::weightsmeta`. Individual tensor
/// payloads are read on demand via seek+read and never cached inside the reader.
pub struct SafetensorsStreamReader {
    paths: Vec<PathBuf>,
    handles: Vec<File>,
    tensors: BTreeMap<String, StreamTensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl SafetensorsStreamReader {
    /// Open a single `.safetensors` file, validating its header without reading tensor payloads.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_files(&[path.as_ref().to_path_buf()])
    }

    /// Open every non-hidden `*.safetensors` shard in `dir` (sorted), validating headers only.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let names = gen_core::weightsmeta::visible_safetensors(dir).map_err(|e| {
            Error::Msg(format!(
                "safetensors stream: read directory {}: {e}",
                dir.display()
            ))
        })?;
        if names.is_empty() {
            return Err(Error::Msg(format!(
                "safetensors stream: no .safetensors files in {}",
                dir.display()
            )));
        }
        let paths: Vec<PathBuf> = names.into_iter().map(|name| dir.join(name)).collect();
        Self::open_files(&paths)
    }

    /// Open an explicit ordered list of `.safetensors` files, validating headers only.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::Msg(
                "safetensors stream: at least one safetensors file is required".into(),
            ));
        }
        let mut handles = Vec::with_capacity(paths.len());
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (file_index, path) in paths.iter().enumerate() {
            let mut file = File::open(path).map_err(|e| {
                Error::Msg(format!("safetensors stream: open {}: {e}", path.display()))
            })?;
            let len = file.metadata()?.len();
            let activity = gen_core::load_activity::reader::SourceProgress::new_with_phase(
                path,
                Some(len),
                gen_core::load_activity::LoadActivityPhase::Checking,
            );
            let mut header = activity.reader(&mut file)?;
            header.begin();
            let layout =
                gen_core::weightsmeta::safetensors_reader_tensor_locations(header, len, path)?;
            let shard_meta =
                gen_core::weightsmeta::safetensors_metadata_from_json(path, &layout.header_json)?;
            metadata.extend(shard_meta);
            handles.push(file);
            for loc in layout.tensors {
                let info = StreamTensorInfo {
                    name: loc.header.name.clone(),
                    dtype: loc.header.dtype,
                    shape: loc.header.shape,
                    data_bytes: loc.header.data_bytes,
                    file_index,
                    file_offset: loc.file_offset,
                };
                if tensors.insert(info.name.clone(), info).is_some() {
                    return Err(Error::Msg(format!(
                        "safetensors stream: duplicate tensor key {:?} in {}",
                        loc.header.name,
                        path.display()
                    )));
                }
            }
        }
        Ok(Self {
            paths: paths.to_vec(),
            handles,
            tensors,
            metadata,
        })
    }

    /// Every tensor name in deterministic sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Iterate over `(name, info)` pairs in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &StreamTensorInfo)> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Option<&StreamTensorInfo> {
        self.tensors.get(name)
    }

    pub fn require(&self, name: &str) -> Result<&StreamTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn metadata_map(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Read one tensor's complete little-endian byte payload into a fresh `Vec<u8>`.
    pub fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self.require(name)?;
        let file_index = info.file_index;
        let file_offset = info.file_offset;
        let byte_len = usize::try_from(info.data_bytes).map_err(|_| {
            Error::Msg(format!(
                "safetensors stream: tensor {name:?} byte length {} exceeds platform usize",
                info.data_bytes
            ))
        })?;
        let mut buf = vec![0u8; byte_len];
        if byte_len > 0 {
            let file = &mut self.handles[file_index];
            file.seek(SeekFrom::Start(file_offset))?;
            file.read_exact(&mut buf)?;
        }
        Ok(buf)
    }

    /// Read one tensor into an evaluated MLX `Array` without touching any other tensor in the file.
    pub fn read_array(&mut self, name: &str) -> Result<Array> {
        let info = self.require(name)?;
        let dtype = stored_to_mlx_dtype(info.dtype);
        let shape: Vec<i32> = info
            .shape
            .iter()
            .map(|&d| {
                i32::try_from(d).map_err(|_| {
                    Error::Msg(format!(
                        "safetensors stream: tensor {name:?} dimension {d} exceeds MLX i32 shape range"
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let bytes = self.read_bytes(name)?;
        // SAFETY: `bytes` has exact validated length `product(shape) * dtype.size()`, and
        // `Array::from_raw_data` copies the bytes into MLX-owned storage before returning.
        let array = unsafe { Array::from_raw_data(bytes.as_ptr().cast::<c_void>(), &shape, dtype) };
        drop(bytes);
        Ok(array)
    }

    /// Stream `[rel_offset .. rel_offset + byte_len]` of tensor `name` directly into `dst` using
    /// `scratch` as the bounded chunk buffer (zero per-tensor heap allocation, zero MLX arrays).
    pub fn copy_range_to(
        &mut self,
        name: &str,
        rel_offset: u64,
        byte_len: u64,
        dst: &mut impl Write,
        scratch: &mut [u8],
    ) -> Result<()> {
        if scratch.is_empty() {
            return Err(Error::Msg(
                "safetensors stream: copy scratch buffer must be non-empty".into(),
            ));
        }
        let (file_index, file_offset, data_bytes) = {
            let info = self.require(name)?;
            (info.file_index, info.file_offset, info.data_bytes)
        };
        let end = rel_offset.checked_add(byte_len).ok_or_else(|| {
            Error::Msg(format!(
                "safetensors stream: range overflow on tensor {name:?}"
            ))
        })?;
        if end > data_bytes {
            return Err(Error::Msg(format!(
                "safetensors stream: range [{rel_offset}, {end}) exceeds tensor {name:?} size {data_bytes}"
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        let abs_offset = file_offset.checked_add(rel_offset).ok_or_else(|| {
            Error::Msg(format!(
                "safetensors stream: file offset overflow on tensor {name:?}"
            ))
        })?;
        let file = &mut self.handles[file_index];
        file.seek(SeekFrom::Start(abs_offset))?;
        let mut remaining = byte_len;
        while remaining > 0 {
            let chunk = (remaining as usize).min(scratch.len());
            file.read_exact(&mut scratch[..chunk]).map_err(|e| {
                Error::Msg(format!(
                    "safetensors stream: read {} tensor {name:?}: {e}",
                    self.paths[file_index].display()
                ))
            })?;
            dst.write_all(&scratch[..chunk])?;
            remaining -= chunk as u64;
        }
        Ok(())
    }
}

/// One pre-declared output tensor in a [`SafetensorsStreamWriter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedTensor {
    pub name: String,
    pub dtype: StoredDtype,
    pub shape: Vec<usize>,
}

impl PlannedTensor {
    pub fn new(name: impl Into<String>, dtype: StoredDtype, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
        }
    }

    /// Exact little-endian payload byte count implied by `dtype` and `shape`.
    pub fn data_bytes(&self) -> Result<u64> {
        let elements = self.shape.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d as u64).ok_or_else(|| {
                Error::Msg(format!(
                    "safetensors stream: shape product overflow for {:?}",
                    self.name
                ))
            })
        })?;
        elements
            .checked_mul(self.dtype.size() as u64)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "safetensors stream: byte size overflow for {:?}",
                    self.name
                ))
            })
    }
}

/// Streaming conversion telemetry for verifying O(1 block/tensor) peak live residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamWriteStats {
    pub tensors_written: usize,
    pub bytes_written: u64,
    pub passthrough_tensors: usize,
    pub passthrough_bytes: u64,
    pub transformed_tensors: usize,
    pub peak_live_tensors: usize,
    pub peak_live_bytes: u64,
}

impl StreamWriteStats {
    /// Fold another sequential component's stats into `self` (summing totals, taking max of peaks).
    pub fn merge_sequential(&mut self, other: &Self) {
        self.tensors_written = self.tensors_written.saturating_add(other.tensors_written);
        self.bytes_written = self.bytes_written.saturating_add(other.bytes_written);
        self.passthrough_tensors = self
            .passthrough_tensors
            .saturating_add(other.passthrough_tensors);
        self.passthrough_bytes = self
            .passthrough_bytes
            .saturating_add(other.passthrough_bytes);
        self.transformed_tensors = self
            .transformed_tensors
            .saturating_add(other.transformed_tensors);
        self.peak_live_tensors = self.peak_live_tensors.max(other.peak_live_tensors);
        self.peak_live_bytes = self.peak_live_bytes.max(other.peak_live_bytes);
    }

    /// Record an observed instantaneous count of live in-memory tensors and their payload bytes.
    pub fn observe_live(&mut self, live_tensors: usize, live_bytes: u64) {
        self.peak_live_tensors = self.peak_live_tensors.max(live_tensors);
        self.peak_live_bytes = self.peak_live_bytes.max(live_bytes);
    }
}

/// Deterministic streaming safetensors writer whose header is fixed up front.
///
/// Tensors are written in sorted name order to a sibling temporary file, then atomically renamed
/// into `final_path` on [`Self::finish`]. Dropping an unfinished writer deletes the temporary file
/// so a failed conversion never leaves a half-written `.safetensors` behind.
pub struct SafetensorsStreamWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    file: Option<BufWriter<File>>,
    planned: Vec<(PlannedTensor, u64)>,
    next: usize,
    stats: StreamWriteStats,
    transformed_bytes_since_clear: u64,
    finished: bool,
}

impl SafetensorsStreamWriter {
    /// Create a streaming writer targeting `path` with the pre-declared `planned` tensors and
    /// optional `__metadata__` map. Sorts `planned` by tensor name for deterministic output.
    pub fn create(
        path: impl AsRef<Path>,
        mut planned: Vec<PlannedTensor>,
        metadata: Option<&BTreeMap<String, String>>,
    ) -> Result<Self> {
        let final_path = path.as_ref().to_path_buf();
        planned.sort_by(|a, b| a.name.cmp(&b.name));
        if planned
            .iter()
            .any(|t| t.name.is_empty() || t.name == "__metadata__")
        {
            return Err(Error::Msg(
                "safetensors stream: empty or reserved output tensor name".into(),
            ));
        }
        if let Some(dup) = planned.windows(2).find(|w| w[0].name == w[1].name) {
            return Err(Error::Msg(format!(
                "safetensors stream: duplicate output tensor name {:?}",
                dup[0].name
            )));
        }

        let mut header = Map::new();
        if let Some(meta) = metadata.filter(|m| !m.is_empty()) {
            header.insert(
                "__metadata__".into(),
                Value::Object(
                    meta.iter()
                        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                        .collect(),
                ),
            );
        }
        let mut offset = 0u64;
        let mut sized = Vec::with_capacity(planned.len());
        for tensor in planned {
            let bytes = tensor.data_bytes()?;
            let end = offset.checked_add(bytes).ok_or_else(|| {
                Error::Msg(format!(
                    "safetensors stream: output byte offset overflow at {:?}",
                    tensor.name
                ))
            })?;
            header.insert(
                tensor.name.clone(),
                json!({
                    "dtype": tensor.dtype.as_str(),
                    "shape": tensor.shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
            sized.push((tensor, bytes));
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header))
            .map_err(|e| Error::Msg(format!("safetensors stream: serialize header: {e}")))?;
        // Pad JSON header with ASCII spaces to an 8-byte boundary (matching the safetensors spec).
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }

        let parent = final_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let file_name = final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output.safetensors");
        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(
            ".{file_name}.{}.{seq}.stream.tmp",
            std::process::id()
        ));

        let raw_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| {
                Error::Msg(format!(
                    "safetensors stream: create {}: {e}",
                    tmp_path.display()
                ))
            })?;
        let mut writer = BufWriter::with_capacity(1 << 20, raw_file);
        if let Err(err) = writer
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .and_then(|()| writer.write_all(&header_bytes))
        {
            drop(writer);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err.into());
        }

        Ok(Self {
            final_path,
            tmp_path,
            file: Some(writer),
            planned: sized,
            next: 0,
            stats: StreamWriteStats::default(),
            transformed_bytes_since_clear: 0,
            finished: false,
        })
    }

    /// Name of the next tensor expected in sorted write order, or `None` when complete.
    pub fn next_name(&self) -> Option<&str> {
        self.planned.get(self.next).map(|(t, _)| t.name.as_str())
    }

    /// Next planned tensor descriptor in write order, or `None` when complete.
    pub fn next_planned(&self) -> Option<&PlannedTensor> {
        self.planned.get(self.next).map(|(t, _)| t)
    }

    /// Record instantaneous live tensor count and live payload bytes in this writer's stats.
    pub fn observe_live(&mut self, live_tensors: usize, live_bytes: u64) {
        self.stats.observe_live(live_tensors, live_bytes);
    }

    /// Write raw little-endian bytes for the next planned tensor.
    pub fn write_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        let want = self.expect_next(name)?;
        if bytes.len() as u64 != want {
            return Err(Error::Msg(format!(
                "safetensors stream: tensor {name:?} has {} bytes, expected {want}",
                bytes.len()
            )));
        }
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| Error::Msg("safetensors stream: writer already closed".into()))?;
        file.write_all(bytes)?;
        self.next += 1;
        self.stats.tensors_written += 1;
        self.stats.bytes_written = self.stats.bytes_written.saturating_add(want);
        Ok(())
    }

    /// Stream one or more contiguous byte slices from `reader` directly into the next planned
    /// tensor without allocating any MLX `Array` or full-tensor buffer.
    pub fn write_from_reader_ranges(
        &mut self,
        name: &str,
        reader: &mut SafetensorsStreamReader,
        ranges: &[(&str, u64, u64)],
        scratch: &mut [u8],
    ) -> Result<()> {
        let want = self.expect_next(name)?;
        let total = ranges.iter().try_fold(0u64, |acc, &(_, _, len)| {
            acc.checked_add(len).ok_or_else(|| {
                Error::Msg(format!(
                    "safetensors stream: range byte length overflow for {name:?}"
                ))
            })
        })?;
        if total != want {
            return Err(Error::Msg(format!(
                "safetensors stream: ranges for {name:?} sum to {total} bytes, expected {want}"
            )));
        }
        // Validate every source range before emitting bytes so a bad range cannot corrupt the
        // stream cursor.
        for &(src_name, rel_offset, len) in ranges {
            let info = reader.require(src_name)?;
            let end = rel_offset.checked_add(len).ok_or_else(|| {
                Error::Msg(format!(
                    "safetensors stream: range overflow on source {src_name:?}"
                ))
            })?;
            if end > info.data_bytes {
                return Err(Error::Msg(format!(
                    "safetensors stream: source range [{rel_offset}, {end}) exceeds {src_name:?} ({})",
                    info.data_bytes
                )));
            }
        }
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| Error::Msg("safetensors stream: writer already closed".into()))?;
        for &(src_name, rel_offset, len) in ranges {
            reader.copy_range_to(src_name, rel_offset, len, file, scratch)?;
        }
        self.next += 1;
        self.stats.tensors_written += 1;
        self.stats.bytes_written = self.stats.bytes_written.saturating_add(want);
        self.stats.passthrough_tensors += 1;
        self.stats.passthrough_bytes = self.stats.passthrough_bytes.saturating_add(want);
        Ok(())
    }

    /// Write an MLX `Array` as the next planned tensor, forcing row-major contiguity before
    /// reading raw bytes so strided/transposed views serialize identically to `Array::save_safetensors`.
    pub fn write_array(&mut self, name: &str, array: &Array) -> Result<()> {
        let (expected_dtype, expected_shape, want) = {
            let (planned, want) = self.planned.get(self.next).ok_or_else(|| {
                Error::Msg(format!(
                    "safetensors stream: tensor {name:?} written after planned layout ended"
                ))
            })?;
            if planned.name != name {
                return Err(Error::Msg(format!(
                    "safetensors stream: wrote {name:?} out of declared order (expected {:?})",
                    planned.name
                )));
            }
            (planned.dtype, planned.shape.clone(), *want)
        };

        let expected_mlx_dtype = stored_to_mlx_dtype(expected_dtype);
        if array.dtype() != expected_mlx_dtype {
            return Err(Error::Msg(format!(
                "safetensors stream: tensor {name:?} has MLX dtype {:?}, planned {:?} (expected MLX {:?})",
                array.dtype(),
                expected_dtype,
                expected_mlx_dtype
            )));
        }
        let got_shape: Vec<usize> = array.shape().iter().map(|&d| d as usize).collect();
        if got_shape != expected_shape {
            return Err(Error::Msg(format!(
                "safetensors stream: tensor {name:?} has shape {got_shape:?}, planned {expected_shape:?}"
            )));
        }

        let file = self
            .file
            .as_mut()
            .ok_or_else(|| Error::Msg("safetensors stream: writer already closed".into()))?;
        let written = write_array_raw_bytes(array, file)?;
        if written != want {
            return Err(Error::Msg(format!(
                "safetensors stream: tensor {name:?} serialized {written} bytes, expected {want}"
            )));
        }
        self.next += 1;
        self.stats.tensors_written += 1;
        self.stats.bytes_written = self.stats.bytes_written.saturating_add(want);
        self.stats.transformed_tensors += 1;
        self.transformed_bytes_since_clear =
            self.transformed_bytes_since_clear.saturating_add(want);
        if self.transformed_bytes_since_clear >= STREAM_CACHE_CLEAR_THRESHOLD_BYTES {
            mlx_rs::memory::clear_cache();
            self.transformed_bytes_since_clear = 0;
        }
        Ok(())
    }

    /// Flush, close, and atomically publish the completed `.safetensors` file.
    pub fn finish(mut self) -> Result<StreamWriteStats> {
        if self.next != self.planned.len() {
            return Err(Error::Msg(format!(
                "safetensors stream: incomplete output for {} ({} of {} tensors written)",
                self.final_path.display(),
                self.next,
                self.planned.len()
            )));
        }
        if let Some(mut writer) = self.file.take() {
            writer.flush()?;
            drop(writer);
        }
        std::fs::rename(&self.tmp_path, &self.final_path).map_err(|e| {
            Error::Msg(format!(
                "safetensors stream: publish {} -> {}: {e}",
                self.tmp_path.display(),
                self.final_path.display()
            ))
        })?;
        self.finished = true;
        if self.stats.transformed_tensors > 0 {
            mlx_rs::memory::clear_cache();
        }
        Ok(self.stats)
    }

    fn expect_next(&self, name: &str) -> Result<u64> {
        let (planned, want) = self.planned.get(self.next).ok_or_else(|| {
            Error::Msg(format!(
                "safetensors stream: tensor {name:?} written after planned layout ended"
            ))
        })?;
        if planned.name != name {
            return Err(Error::Msg(format!(
                "safetensors stream: wrote {name:?} out of declared order (expected {:?})",
                planned.name
            )));
        }
        Ok(*want)
    }
}

impl Drop for SafetensorsStreamWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.file.take();
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

/// Write `array`'s row-major little-endian bytes directly into `dst`, returning the byte count.
fn write_array_raw_bytes(array: &Array, dst: &mut impl Write) -> Result<u64> {
    if array.size() == 0 {
        return Ok(0);
    }
    // Materialize `array` on its producer stream first (e.g. GPU quantize/cast, CPU load), then
    // force row-major contiguity and reinterpret as `Uint8` on the CPU stream so every dtype
    // (including `Float64`, which Metal does not support) serializes cleanly.
    crate::exec_policy::materialize(array)?;
    let cpu = mlx_rs::StreamOrDevice::cpu();
    let contig = contiguous_on_cpu(array)?;
    let shaped = if contig.ndim() == 0 {
        contig.reshape_device(&[1], &cpu)?
    } else {
        contig
    };
    let raw_u8 = shaped.view_dtype_device(Dtype::Uint8, &cpu)?;
    crate::exec_policy::materialize(&raw_u8)?;
    let slice = raw_u8.try_as_slice::<u8>().map_err(|e| {
        Error::Msg(format!(
            "safetensors stream: read contiguous raw bytes: {e}"
        ))
    })?;
    dst.write_all(slice)?;
    Ok(slice.len() as u64)
}

/// Produce a row-major contiguous copy of `x` on the CPU stream (zero-copy when already
/// row-contiguous). Works for every MLX dtype, including `Float64`.
fn contiguous_on_cpu(x: &Array) -> Result<Array> {
    let mut result = unsafe { mlx_sys::mlx_array_new() };
    let stream = mlx_rs::StreamOrDevice::cpu();
    let status = unsafe {
        mlx_sys::mlx_contiguous(&mut result, x.as_ptr(), false, stream.as_ref().as_ptr())
    };
    if status != 0 {
        unsafe { mlx_sys::mlx_array_free(result) };
        return Err(Error::Msg(
            "safetensors stream: mlx_contiguous failed while making a row-major copy".into(),
        ));
    }
    Ok(unsafe { Array::from_ptr(result) })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::weights::Weights;

    fn write_reference_safetensors(
        path: &Path,
        entries: &[(&str, &Array)],
        meta: Option<&HashMap<String, String>>,
    ) {
        Array::save_safetensors(entries.iter().copied(), meta, path).unwrap();
    }

    #[test]
    fn round_trips_all_dtypes_scalars_empty_and_transposed_views() {
        let tmp = tempfile::tempdir().unwrap();
        let src_path = tmp.path().join("src.safetensors");
        let dst_path = tmp.path().join("dst.safetensors");

        let a_bool = Array::from_slice(&[true, false, true, true], &[2, 2]);
        let a_u8 = Array::from_slice(&[1u8, 2, 250, 255], &[4]);
        let a_i8 = Array::from_slice(&[-128i8, -1, 0, 127], &[4]);
        let a_i16 = Array::from_slice(&[-300i16, 0, 42, 32000], &[2, 2]);
        let a_u16 = Array::from_slice(&[0u16, 17, 65535], &[3]);
        let a_f16 = Array::from_slice(&[-1.5f32, 0.0, 0.25, 3.5], &[2, 2])
            .as_dtype(Dtype::Float16)
            .unwrap();
        let a_bf16 = Array::from_slice(&[-2.25f32, 0.5, 1.0, 12.5, -0.125, 7.0], &[2, 3])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_i32 = Array::from_slice(&[-100_000i32, 0, 999_999], &[3]);
        let a_u32 = Array::from_slice(&[0u32, 0xdead_beef, u32::MAX], &[3]);
        let a_f32 = Array::from_slice(&[0.0f32, -1.25, 3.125, 42.5], &[2, 2]);
        let a_i64 = Array::from_slice(&[i64::MIN, 0, i64::MAX], &[3]);
        let a_u64 = Array::from_slice(&[0u64, 1 << 40, u64::MAX], &[3]);
        let a_scalar = Array::from_f32(3.5);
        let a_conv5d = Array::from_slice(
            &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
            &[2, 3, 2, 1, 2],
        );

        let mut meta = HashMap::new();
        meta.insert("config".to_string(), r#"{"version":1}"#.to_string());
        write_reference_safetensors(
            &src_path,
            &[
                ("t_bool", &a_bool),
                ("t_u8", &a_u8),
                ("t_i8", &a_i8),
                ("t_i16", &a_i16),
                ("t_u16", &a_u16),
                ("t_f16", &a_f16),
                ("t_bf16", &a_bf16),
                ("t_i32", &a_i32),
                ("t_u32", &a_u32),
                ("t_f32", &a_f32),
                ("t_i64", &a_i64),
                ("t_u64", &a_u64),
                ("t_scalar", &a_scalar),
                ("t_conv5d", &a_conv5d),
            ],
            Some(&meta),
        );

        let mut reader = SafetensorsStreamReader::open(&src_path).unwrap();
        assert_eq!(reader.metadata("config"), Some(r#"{"version":1}"#));

        // Plan every tensor: transpose t_conv5d [O,I,D,H,W] -> [O,D,H,W,I], write the rest via
        // read_array -> write_array to exercise every dtype's MLX byte path.
        let mut planned: Vec<PlannedTensor> = reader
            .iter()
            .map(|(name, info)| {
                let shape = if name == "t_conv5d" {
                    vec![
                        info.shape[0],
                        info.shape[2],
                        info.shape[3],
                        info.shape[4],
                        info.shape[1],
                    ]
                } else {
                    info.shape.clone()
                };
                PlannedTensor::new(name, info.dtype, shape)
            })
            .collect();
        // Reverse order before create() to verify deterministic internal sorting.
        planned.reverse();

        let out_meta = BTreeMap::from([("config".to_string(), r#"{"version":1}"#.to_string())]);
        let mut writer =
            SafetensorsStreamWriter::create(&dst_path, planned, Some(&out_meta)).unwrap();
        while let Some(name) = writer.next_name().map(str::to_owned) {
            let mut arr = reader.read_array(&name).unwrap();
            if name == "t_conv5d" {
                arr = arr.transpose_axes(&[0, 2, 3, 4, 1]).unwrap();
            }
            writer.write_array(&name, &arr).unwrap();
        }
        let stats = writer.finish().unwrap();
        assert_eq!(stats.tensors_written, 14);
        assert_eq!(stats.transformed_tensors, 14);

        // Header alignment & gen_core validation.
        let raw_file = std::fs::read(&dst_path).unwrap();
        let header_len = u64::from_le_bytes(raw_file[..8].try_into().unwrap());
        assert_eq!(header_len % 8, 0, "header must be 8-byte aligned");
        let _layout = gen_core::weightsmeta::safetensors_file_tensor_locations(&dst_path).unwrap();

        // Reload via production Weights::from_file and check bit-exactness of every tensor.
        let loaded = Weights::from_file(&dst_path).unwrap();
        assert_eq!(loaded.metadata("config"), Some(r#"{"version":1}"#));
        let expected_conv = a_conv5d.transpose_axes(&[0, 2, 3, 4, 1]).unwrap();
        for (name, want) in [
            ("t_bool", &a_bool),
            ("t_u8", &a_u8),
            ("t_i8", &a_i8),
            ("t_i16", &a_i16),
            ("t_u16", &a_u16),
            ("t_f16", &a_f16),
            ("t_bf16", &a_bf16),
            ("t_i32", &a_i32),
            ("t_u32", &a_u32),
            ("t_f32", &a_f32),
            ("t_i64", &a_i64),
            ("t_u64", &a_u64),
            ("t_scalar", &a_scalar),
            ("t_conv5d", &expected_conv),
        ] {
            let got = loaded.require(name).unwrap();
            assert_eq!(got.dtype(), want.dtype(), "{name}: dtype mismatch");
            assert_eq!(got.shape(), want.shape(), "{name}: shape mismatch");
            let mut got_bytes = Vec::new();
            let mut want_bytes = Vec::new();
            write_array_raw_bytes(got, &mut got_bytes).unwrap();
            write_array_raw_bytes(want, &mut want_bytes).unwrap();
            assert_eq!(got_bytes, want_bytes, "{name}: raw tensor bytes differ");
        }

        // Also verify Float64 and 0-element arrays round-trip cleanly via CPU-stream raw bytes.
        let extra_path = tmp.path().join("extra.safetensors");
        let a_f64 = Array::from_slice(&[0.5f32, -0.25], &[2])
            .as_dtype_device(Dtype::Float64, mlx_rs::StreamOrDevice::cpu())
            .unwrap();
        let a_empty = Array::from_slice::<f32>(&[], &[0, 4]);
        let mut fw = SafetensorsStreamWriter::create(
            &extra_path,
            vec![
                PlannedTensor::new("t_empty", StoredDtype::F32, vec![0, 4]),
                PlannedTensor::new("t_f64", StoredDtype::F64, vec![2]),
            ],
            None,
        )
        .unwrap();
        fw.write_array("t_empty", &a_empty).unwrap();
        fw.write_array("t_f64", &a_f64).unwrap();
        fw.finish().unwrap();
        let mut fr = SafetensorsStreamReader::open(&extra_path).unwrap();
        let expected_f64_bytes: Vec<u8> = [0.5f64, -0.25f64]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        assert_eq!(fr.read_bytes("t_empty").unwrap(), Vec::<u8>::new());
        assert_eq!(fr.read_bytes("t_f64").unwrap(), expected_f64_bytes);
        let rt_empty = fr.read_array("t_empty").unwrap();
        assert_eq!(rt_empty.shape(), &[0, 4]);
    }

    #[test]
    fn zero_mlx_range_streaming_matches_slice_and_swap_with_zero_live_tensors() {
        let tmp = tempfile::tempdir().unwrap();
        let src_path = tmp.path().join("src.safetensors");
        let dst_path = tmp.path().join("dst.safetensors");

        let qkv = Array::from_slice(&(0..24).map(|i| i as f32).collect::<Vec<_>>(), &[6, 4])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let adaln = Array::from_slice(&(100..116).map(|i| i as f32).collect::<Vec<_>>(), &[4, 4])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        write_reference_safetensors(&src_path, &[("qkv", &qkv), ("adaln", &adaln)], None);

        let mut reader = SafetensorsStreamReader::open(&src_path).unwrap();
        let qkv_info = reader.require("qkv").unwrap().clone();
        let adaln_info = reader.require("adaln").unwrap().clone();
        let third = qkv_info.data_bytes / 3;
        let half = adaln_info.data_bytes / 2;

        let planned = vec![
            PlannedTensor::new("k", qkv_info.dtype, vec![2, 4]),
            PlannedTensor::new("q", qkv_info.dtype, vec![2, 4]),
            PlannedTensor::new("v", qkv_info.dtype, vec![2, 4]),
            PlannedTensor::new("swapped", adaln_info.dtype, vec![4, 4]),
        ];
        let mut writer = SafetensorsStreamWriter::create(&dst_path, planned, None).unwrap();
        let mut scratch = vec![0u8; 16]; // intentionally tiny chunk to exercise multi-chunk copy
        while let Some(name) = writer.next_name().map(str::to_owned) {
            match name.as_str() {
                "k" => writer
                    .write_from_reader_ranges(
                        "k",
                        &mut reader,
                        &[("qkv", third, third)],
                        &mut scratch,
                    )
                    .unwrap(),
                "q" => writer
                    .write_from_reader_ranges("q", &mut reader, &[("qkv", 0, third)], &mut scratch)
                    .unwrap(),
                "v" => writer
                    .write_from_reader_ranges(
                        "v",
                        &mut reader,
                        &[("qkv", 2 * third, third)],
                        &mut scratch,
                    )
                    .unwrap(),
                "swapped" => writer
                    .write_from_reader_ranges(
                        "swapped",
                        &mut reader,
                        &[("adaln", half, half), ("adaln", 0, half)],
                        &mut scratch,
                    )
                    .unwrap(),
                other => panic!("unexpected {other}"),
            }
        }
        let stats = writer.finish().unwrap();
        assert_eq!(stats.peak_live_tensors, 0);
        assert_eq!(stats.peak_live_bytes, 0);
        assert_eq!(stats.passthrough_tensors, 4);
        assert_eq!(stats.transformed_tensors, 0);

        let loaded = Weights::from_file(&dst_path).unwrap();
        let parts = mlx_rs::ops::split(&qkv, 3, 0).unwrap();
        let halves = mlx_rs::ops::split(&adaln, 2, 0).unwrap();
        let expected_swap = mlx_rs::ops::concatenate_axis(&[&halves[1], &halves[0]], 0).unwrap();
        for (name, want) in [
            ("q", &parts[0]),
            ("k", &parts[1]),
            ("v", &parts[2]),
            ("swapped", &expected_swap),
        ] {
            let got = loaded.require(name).unwrap();
            assert!(
                mlx_rs::ops::array_eq(got, want, false)
                    .unwrap()
                    .item::<bool>(),
                "{name} mismatch"
            );
        }
    }

    #[test]
    fn open_dir_reads_sharded_directory_and_skips_hidden_files() {
        let tmp = tempfile::tempdir().unwrap();
        let a = Array::from_slice(&[1.0f32, 2.0], &[2]);
        let b = Array::from_slice(&[3.0f32, 4.0], &[2]);
        write_reference_safetensors(
            &tmp.path().join("shard-00001.safetensors"),
            &[("a", &a)],
            None,
        );
        write_reference_safetensors(
            &tmp.path().join("shard-00002.safetensors"),
            &[("b", &b)],
            None,
        );
        // AppleDouble sidecar must be ignored.
        std::fs::write(
            tmp.path().join("._shard-00001.safetensors"),
            b"not safetensors",
        )
        .unwrap();

        let mut reader = SafetensorsStreamReader::open_dir(tmp.path()).unwrap();
        assert_eq!(reader.len(), 2);
        let ra = reader.read_array("a").unwrap();
        let rb = reader.read_array("b").unwrap();
        assert!(mlx_rs::ops::array_eq(&ra, &a, false)
            .unwrap()
            .item::<bool>());
        assert!(mlx_rs::ops::array_eq(&rb, &b, false)
            .unwrap()
            .item::<bool>());
    }

    #[test]
    fn unfinished_writer_cleans_up_temp_file_and_refuses_bad_writes() {
        let tmp = tempfile::tempdir().unwrap();
        let dst = tmp.path().join("out.safetensors");
        let planned = vec![
            PlannedTensor::new("a", StoredDtype::U8, vec![2]),
            PlannedTensor::new("b", StoredDtype::U8, vec![2]),
        ];
        {
            let mut w = SafetensorsStreamWriter::create(&dst, planned.clone(), None).unwrap();
            assert!(w.write_bytes("b", &[0, 1]).is_err(), "out of order");
            assert!(w.write_bytes("a", &[0]).is_err(), "wrong size");
            w.write_bytes("a", &[1, 2]).unwrap();
            assert!(w.finish().is_err(), "incomplete file must error");
        }
        assert!(!dst.exists(), "failed finish must not publish output");
        let leftover: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(leftover.is_empty(), "temp file must be removed on drop");

        // Re-converting over an existing file succeeds atomically.
        let mut w1 = SafetensorsStreamWriter::create(&dst, planned.clone(), None).unwrap();
        w1.write_bytes("a", &[1, 2]).unwrap();
        w1.write_bytes("b", &[3, 4]).unwrap();
        w1.finish().unwrap();

        let mut w2 = SafetensorsStreamWriter::create(&dst, planned, None).unwrap();
        w2.write_bytes("a", &[5, 6]).unwrap();
        w2.write_bytes("b", &[7, 8]).unwrap();
        w2.finish().unwrap();

        let mut r = SafetensorsStreamReader::open(&dst).unwrap();
        assert_eq!(r.read_bytes("a").unwrap(), vec![5, 6]);
        assert_eq!(r.read_bytes("b").unwrap(), vec![7, 8]);
    }

    #[test]
    fn fp8_passthrough_and_transposed_read_write_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let src_path = tmp.path().join("fp8_src.safetensors");
        let dst_path = tmp.path().join("fp8_dst.safetensors");

        let e4m3_pass_bytes: Vec<u8> = vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60];
        let e4m3_conv_bytes: Vec<u8> = (0u8..24).collect();
        let e5m2_conv_bytes: Vec<u8> = (40u8..52).collect();
        let e8m0_mat_bytes: Vec<u8> = (100u8..106).collect();

        // Build an FP8 source file carrying all three FP8 storage dtypes.
        let mut src_writer = SafetensorsStreamWriter::create(
            &src_path,
            vec![
                PlannedTensor::new("fp8_e4m3_conv", StoredDtype::F8_E4M3, vec![2, 3, 2, 2]),
                PlannedTensor::new("fp8_e4m3_pass", StoredDtype::F8_E4M3, vec![2, 3]),
                PlannedTensor::new("fp8_e5m2_conv", StoredDtype::F8_E5M2, vec![2, 2, 3]),
                PlannedTensor::new("fp8_e8m0_mat", StoredDtype::F8_E8M0, vec![3, 2]),
            ],
            None,
        )
        .unwrap();
        src_writer
            .write_bytes("fp8_e4m3_conv", &e4m3_conv_bytes)
            .unwrap();
        src_writer
            .write_bytes("fp8_e4m3_pass", &e4m3_pass_bytes)
            .unwrap();
        src_writer
            .write_bytes("fp8_e5m2_conv", &e5m2_conv_bytes)
            .unwrap();
        src_writer
            .write_bytes("fp8_e8m0_mat", &e8m0_mat_bytes)
            .unwrap();
        src_writer.finish().unwrap();

        // Stream passthrough + transposed read_array -> write_array while preserving FP8 dtypes.
        let mut reader = SafetensorsStreamReader::open(&src_path).unwrap();
        let mut writer = SafetensorsStreamWriter::create(
            &dst_path,
            vec![
                PlannedTensor::new("fp8_e4m3_conv", StoredDtype::F8_E4M3, vec![2, 2, 2, 3]),
                PlannedTensor::new("fp8_e4m3_pass", StoredDtype::F8_E4M3, vec![2, 3]),
                PlannedTensor::new("fp8_e5m2_conv", StoredDtype::F8_E5M2, vec![2, 3, 2]),
                PlannedTensor::new("fp8_e8m0_mat", StoredDtype::F8_E8M0, vec![2, 3]),
            ],
            None,
        )
        .unwrap();

        // Mismatched MLX dtype (e.g. Int8 instead of Uint8) must still be rejected for FP8.
        let wrong_dtype = Array::from_slice(&[0i8; 24], &[2, 2, 2, 3]);
        assert!(
            writer.write_array("fp8_e4m3_conv", &wrong_dtype).is_err(),
            "non-Uint8 array must be rejected for planned FP8 tensor"
        );

        let mut scratch = vec![0u8; 8];
        while let Some(name) = writer.next_name().map(str::to_owned) {
            match name.as_str() {
                "fp8_e4m3_pass" => {
                    let bytes = reader.require(&name).unwrap().data_bytes;
                    writer
                        .write_from_reader_ranges(
                            &name,
                            &mut reader,
                            &[(&name, 0, bytes)],
                            &mut scratch,
                        )
                        .unwrap();
                }
                "fp8_e4m3_conv" => {
                    let arr = reader
                        .read_array(&name)
                        .unwrap()
                        .transpose_axes(&[0, 2, 3, 1])
                        .unwrap();
                    assert_eq!(arr.dtype(), Dtype::Uint8);
                    writer.write_array(&name, &arr).unwrap();
                }
                "fp8_e5m2_conv" => {
                    let arr = reader
                        .read_array(&name)
                        .unwrap()
                        .transpose_axes(&[0, 2, 1])
                        .unwrap();
                    assert_eq!(arr.dtype(), Dtype::Uint8);
                    writer.write_array(&name, &arr).unwrap();
                }
                "fp8_e8m0_mat" => {
                    let arr = reader
                        .read_array(&name)
                        .unwrap()
                        .transpose_axes(&[1, 0])
                        .unwrap();
                    assert_eq!(arr.dtype(), Dtype::Uint8);
                    writer.write_array(&name, &arr).unwrap();
                }
                other => panic!("unexpected tensor {other}"),
            }
        }
        let stats = writer.finish().unwrap();
        assert_eq!(stats.tensors_written, 4);
        assert_eq!(stats.passthrough_tensors, 1);
        assert_eq!(stats.transformed_tensors, 3);

        let _layout = gen_core::weightsmeta::safetensors_file_tensor_locations(&dst_path).unwrap();
        let mut out_reader = SafetensorsStreamReader::open(&dst_path).unwrap();

        let expected_e4m3_conv = {
            let mut buf = Vec::new();
            let a = Array::from_slice(&e4m3_conv_bytes, &[2, 3, 2, 2])
                .transpose_axes(&[0, 2, 3, 1])
                .unwrap();
            write_array_raw_bytes(&a, &mut buf).unwrap();
            buf
        };
        let expected_e5m2_conv = {
            let mut buf = Vec::new();
            let a = Array::from_slice(&e5m2_conv_bytes, &[2, 2, 3])
                .transpose_axes(&[0, 2, 1])
                .unwrap();
            write_array_raw_bytes(&a, &mut buf).unwrap();
            buf
        };
        let expected_e8m0_mat = {
            let mut buf = Vec::new();
            let a = Array::from_slice(&e8m0_mat_bytes, &[3, 2])
                .transpose_axes(&[1, 0])
                .unwrap();
            write_array_raw_bytes(&a, &mut buf).unwrap();
            buf
        };

        for (name, dtype, shape, want_bytes) in [
            (
                "fp8_e4m3_pass",
                StoredDtype::F8_E4M3,
                vec![2, 3],
                e4m3_pass_bytes,
            ),
            (
                "fp8_e4m3_conv",
                StoredDtype::F8_E4M3,
                vec![2, 2, 2, 3],
                expected_e4m3_conv,
            ),
            (
                "fp8_e5m2_conv",
                StoredDtype::F8_E5M2,
                vec![2, 3, 2],
                expected_e5m2_conv,
            ),
            (
                "fp8_e8m0_mat",
                StoredDtype::F8_E8M0,
                vec![2, 3],
                expected_e8m0_mat,
            ),
        ] {
            let info = out_reader.require(name).unwrap();
            assert_eq!(
                info.dtype, dtype,
                "{name}: FP8 stored dtype must be preserved"
            );
            assert_eq!(info.shape, shape, "{name}: shape mismatch");
            assert_eq!(
                out_reader.read_bytes(name).unwrap(),
                want_bytes,
                "{name}: raw bytes mismatch"
            );
        }
    }
}
