//! Reads rows of a Qwen4 lookup table from the checkpoint's files.
//!
//! The table of `Qwen/Qwen4-35B-A3B` is 41 GB and a token needs 2 KB of it. [`NgramTable`] maps the
//! table's tensors and decodes only the rows asked for, so the rest of the table is never read. The
//! operating system keeps recently used pages in its file cache and drops them under pressure.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapOptions};
use serde_json::Value;

use super::{NgramHasher, Qwen4Moe};
use crate::error::{Error, Result};

/// One lookup table, open for reading. It is `Sync`: every sequence of a model shares one.
#[derive(Debug)]
pub struct NgramTable {
    shards: Vec<Shard>,
    row_width: usize,
    rows: u64,
}

/// Consecutive rows of the table, as one checkpoint tensor holds them.
#[derive(Debug)]
struct Shard {
    first_row: u64,
    rows: Rows,
}

/// How a shard stores its rows. Callers of [`NgramTable`] see `f32` values whichever it is, so a
/// quantized table needs a new variant here and nothing outside this file.
#[derive(Debug)]
enum Rows {
    Bf16(Mmap),
}

impl Rows {
    /// Where `row`, of `width` values, lies in the shard's mapping.
    fn stored(&self, row: usize, width: usize) -> (&Mmap, Range<usize>) {
        let (map, len) = match self {
            Rows::Bf16(map) => (map, width * 2),
        };
        (map, row * len..(row + 1) * len)
    }

    fn decode(&self, row: usize, out: &mut [f32]) {
        match self {
            Rows::Bf16(bytes) => {
                let start = row * out.len() * 2;
                for (value, bytes) in out.iter_mut().zip(bytes[start..].chunks_exact(2)) {
                    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                    *value = f32::from_bits(u32::from(bits) << 16);
                }
            }
        }
    }
}

/// Reads at least this many rows are split over threads.
const PARALLEL_ROWS: usize = 256;
/// Enough threads to keep an SSD busy. Almost all of a cold prompt's time here is waiting for the
/// disk, so this does not follow the core count.
const READ_THREADS: usize = 16;
/// Rows whose pages one thread asks for before it waits for the first of them.
const READ_AHEAD_ROWS: usize = 256;

/// Ask the operating system to read these parts of the mappings, all at once and without waiting.
/// Touching a page that is not in memory reads that page alone and waits for it, so the rows of a
/// token would take one disk access after the other. This only saves time: a refusal changes
/// nothing about what a later access reads.
#[cfg(unix)]
fn start_reading<'a>(parts: impl Iterator<Item = (&'a Mmap, Range<usize>)>) {
    for (map, bytes) in parts {
        let _ = map.advise_range(memmap2::Advice::WillNeed, bytes.start, bytes.len());
    }
}

#[cfg(windows)]
fn start_reading<'a>(parts: impl Iterator<Item = (&'a Mmap, Range<usize>)>) {
    use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let ranges: Vec<_> = parts
        .map(|(map, bytes)| WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: map[bytes.clone()].as_ptr() as *mut _,
            NumberOfBytes: bytes.len(),
        })
        .collect();
    // SAFETY: `ranges` holds as many entries as the call is told, each inside a live mapping, and
    // the call only reads them.
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
}

#[cfg(not(any(unix, windows)))]
fn start_reading<'a>(_: impl Iterator<Item = (&'a Mmap, Range<usize>)>) {}

impl NgramTable {
    /// Open the table of the `table`-th entry of [`NgramConfig::layers`](super::NgramConfig) in the
    /// snapshot `dir`. Refuses a table whose shape, or whose stored hash constants, disagree with
    /// the config.
    pub fn open(dir: &Path, config: &Qwen4Moe, table: usize) -> Result<Self> {
        let hasher = NgramHasher::new(config, table);
        let row_width = config.ngram.row_width();
        let mut tensors = Snapshot::open(dir)?;
        let layer = config.ngram.layers[table];
        let name = ["model.language_model", "model"]
            .map(|root| format!("{root}.layers.{layer}.ple.ple_embedding"))
            .into_iter()
            .find(|name| tensors.contains(&shard_name(name, 0)))
            .ok_or_else(|| {
                Error::Load(format!(
                    "{}: no n-gram lookup table for layer {layer}",
                    dir.display()
                ))
            })?;

        for (constant, derived) in hasher.constants() {
            let stored = tensors.read_i64(&format!("{name}.{constant}"))?;
            if stored != derived {
                return Err(Error::Load(format!(
                    "{name}.{constant} is {stored:?} in the checkpoint but the config gives \
                     {derived:?}"
                )));
            }
        }

        let mut shards = Vec::with_capacity(config.ngram.shards);
        let mut rows = 0;
        for index in 0..config.ngram.shards {
            let shard = shard_name(&name, index);
            let tensor = tensors.find(&shard)?;
            match tensor.shape[..] {
                [_, width] if width == row_width as u64 => {}
                _ => {
                    return Err(Error::Load(format!(
                        "{shard} has shape {:?}, not [rows, {row_width}]",
                        tensor.shape
                    )))
                }
            }
            let stored = match tensor.dtype.as_str() {
                "BF16" => Rows::Bf16(tensor.map(2)?),
                other => {
                    return Err(Error::Unsupported(format!(
                        "{shard} is stored as {other}; an n-gram lookup table must be BF16"
                    )))
                }
            };
            shards.push(Shard {
                first_row: rows,
                rows: stored,
            });
            rows += tensor.shape[0];
        }
        if rows != hasher.table_rows() {
            return Err(Error::Load(format!(
                "{name}: the checkpoint stores {rows} rows but the config gives {}",
                hasher.table_rows()
            )));
        }
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "core-llm::qwen4::NgramTable::open",
            crate::model_input_proof::InputRole::ModelWeights,
            &tensors.files(),
        );
        Ok(Self {
            shards,
            row_width,
            rows,
        })
    }

    /// Values in one row.
    pub fn row_width(&self) -> usize {
        self.row_width
    }

    /// Read `rows` in order, back to back: `rows.len() * row_width()` values. Pass what
    /// [`NgramHasher::rows`] returned; consecutive rows of one token then form its lookup.
    ///
    /// The disk reads them together, so pass the rows of everything the next forward runs in one
    /// call. Each lies in one page, or rarely two.
    pub fn read(&self, rows: &[u64]) -> Result<Vec<f32>> {
        if let Some(row) = rows.iter().find(|&&row| row >= self.rows) {
            return Err(Error::Msg(format!(
                "n-gram row {row} is outside the {}-row table",
                self.rows
            )));
        }
        let mut values = vec![0.0; rows.len() * self.row_width];
        if rows.len() < PARALLEL_ROWS {
            self.decode(rows, &mut values);
        } else {
            let share = rows.len().div_ceil(READ_THREADS);
            std::thread::scope(|scope| {
                for (rows, values) in rows
                    .chunks(share)
                    .zip(values.chunks_mut(share * self.row_width))
                {
                    scope.spawn(move || self.decode(rows, values));
                }
            });
        }
        Ok(values)
    }

    fn decode(&self, rows: &[u64], values: &mut [f32]) {
        let find = |row: u64| {
            let shard = self.shards.partition_point(|shard| shard.first_row <= row) - 1;
            let shard = &self.shards[shard];
            (&shard.rows, (row - shard.first_row) as usize)
        };
        for (rows, values) in rows
            .chunks(READ_AHEAD_ROWS)
            .zip(values.chunks_mut(READ_AHEAD_ROWS * self.row_width))
        {
            start_reading(rows.iter().map(|&row| {
                let (shard, row) = find(row);
                shard.stored(row, self.row_width)
            }));
            for (&row, out) in rows.iter().zip(values.chunks_exact_mut(self.row_width)) {
                let (shard, row) = find(row);
                shard.decode(row, out);
            }
        }
    }
}

/// Whether a checkpoint tensor belongs to a lookup table (its rows or the hash constants beside
/// them), which [`NgramTable`] reads, and not to the weights a model loads.
pub fn is_table_tensor(name: &str) -> bool {
    name.contains(".ple.ple_embedding.")
}

/// The safetensors files of the snapshot `dir` that hold anything besides a lookup table, sorted.
/// The table of `Qwen/Qwen4-35B-A3B` fills ten files of its own.
pub fn weight_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let Some(index) = Snapshot::open(dir)?.index else {
        return Ok(vec![dir.join(SINGLE_FILE)]);
    };
    let files: BTreeSet<&String> = index
        .iter()
        .filter(|(name, _)| !is_table_tensor(name))
        .map(|(_, file)| file)
        .collect();
    files
        .into_iter()
        .map(|file| beside_index(dir, file))
        .collect()
}

/// An index names files beside itself, never elsewhere.
fn beside_index(dir: &Path, file: &str) -> Result<PathBuf> {
    if Path::new(file).file_name() != Some(file.as_ref()) {
        return Err(Error::Load(format!(
            "the index names the file {file:?} outside the snapshot"
        )));
    }
    Ok(dir.join(file))
}

fn shard_name(table: &str, index: usize) -> String {
    format!("{table}.ngram_embedding.shard_{index}.weight")
}

/// Where each tensor of a safetensors snapshot lies.
struct Snapshot {
    dir: PathBuf,
    /// Tensor name to file name, from the index. `None` for a single-file checkpoint.
    index: Option<BTreeMap<String, String>>,
    headers: BTreeMap<String, Header>,
}

struct Header {
    tensors: serde_json::Map<String, Value>,
    data_start: u64,
}

/// One tensor's bytes in its file.
struct Tensor {
    name: String,
    path: PathBuf,
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    len: u64,
}

const SINGLE_FILE: &str = "model.safetensors";

impl Snapshot {
    fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("model.safetensors.index.json");
        let mut snapshot = Self {
            dir: dir.to_owned(),
            index: None,
            headers: BTreeMap::new(),
        };
        if path.is_file() {
            let index: Value = serde_json::from_slice(&std::fs::read(&path)?)
                .map_err(|e| Error::Load(format!("{}: {e}", path.display())))?;
            let map = serde_json::from_value(index["weight_map"].clone())
                .map_err(|e| Error::Load(format!("{}: weight_map: {e}", path.display())))?;
            snapshot.index = Some(map);
        } else {
            snapshot.header(SINGLE_FILE)?;
        }
        Ok(snapshot)
    }

    /// The files read so far.
    #[cfg(feature = "model-inference-proof")]
    fn files(&self) -> Vec<PathBuf> {
        self.headers.keys().map(|f| self.dir.join(f)).collect()
    }

    fn contains(&self, name: &str) -> bool {
        match &self.index {
            Some(index) => index.contains_key(name),
            None => self.headers[SINGLE_FILE].tensors.contains_key(name),
        }
    }

    fn header(&mut self, file: &str) -> Result<&Header> {
        if !self.headers.contains_key(file) {
            let path = self.dir.join(file);
            let header = read_header(&path)
                .map_err(|e| Error::Load(format!("safetensors header {}: {e}", path.display())))?;
            self.headers.insert(file.to_owned(), header);
        }
        Ok(&self.headers[file])
    }

    fn find(&mut self, name: &str) -> Result<Tensor> {
        let file = match &self.index {
            Some(index) => index
                .get(name)
                .ok_or_else(|| Error::Load(format!("the checkpoint has no tensor {name}")))?
                .clone(),
            None => SINGLE_FILE.to_owned(),
        };
        let path = beside_index(&self.dir, &file)?;
        let header = self.header(&file)?;
        let damaged = || Error::Load(format!("{}: damaged entry for {name}", path.display()));
        let entry = header
            .tensors
            .get(name)
            .ok_or_else(|| Error::Load(format!("{} has no tensor {name}", path.display())))?;
        let numbers = |value: &Value| -> Option<Vec<u64>> {
            value.as_array()?.iter().map(Value::as_u64).collect()
        };
        let shape = numbers(&entry["shape"]).ok_or_else(damaged)?;
        let dtype = entry["dtype"].as_str().ok_or_else(damaged)?.to_owned();
        let (start, len) = match numbers(&entry["data_offsets"]).as_deref() {
            Some(&[from, to]) if from <= to => (
                header.data_start.checked_add(from).ok_or_else(damaged)?,
                to - from,
            ),
            _ => return Err(damaged()),
        };
        Ok(Tensor {
            name: name.to_owned(),
            path,
            dtype,
            shape,
            start,
            len,
        })
    }

    fn read_i64(&mut self, name: &str) -> Result<Vec<i64>> {
        let tensor = self.find(name)?;
        if tensor.dtype != "I64" {
            return Err(Error::Load(format!("{name} is {}, not I64", tensor.dtype)));
        }
        let bytes = tensor.map(8)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().expect("eight-byte chunks")))
            .collect())
    }
}

impl Tensor {
    /// Map the tensor's own bytes, after checking that its file holds all of them.
    fn map(&self, element_bytes: u64) -> Result<Mmap> {
        let damaged =
            |what: String| Error::Load(format!("{}: {} {what}", self.path.display(), self.name));
        let expected = self
            .shape
            .iter()
            .try_fold(element_bytes, |bytes, dim| bytes.checked_mul(*dim));
        if expected != Some(self.len) {
            return Err(damaged(format!(
                "has {} bytes for shape {:?} of {}",
                self.len, self.shape, self.dtype
            )));
        }
        let file = File::open(&self.path)?;
        let end = self.start.checked_add(self.len);
        if end.is_none_or(|end| file.metadata().is_ok_and(|meta| meta.len() < end)) {
            return Err(damaged("runs past the end of the file".into()));
        }
        // SAFETY: the mapping is read-only, and snapshot files are written once and then left alone,
        // the same assumption every other mapped checkpoint reader makes.
        let map = unsafe {
            MmapOptions::new()
                .offset(self.start)
                .len(self.len as usize)
                .map(&file)
        }?;
        // Rows are scattered over the table, so reading past one only fills memory.
        #[cfg(unix)]
        map.advise(memmap2::Advice::Random)?;
        Ok(map)
    }
}

fn read_header(path: &Path) -> std::result::Result<Header, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut len = [0; 8];
    file.read_exact(&mut len).map_err(|e| e.to_string())?;
    let len = u64::from_le_bytes(len);
    if len > crate::adapter::MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(format!("{len} bytes is too long"));
    }
    let mut json = vec![0; len as usize];
    file.read_exact(&mut json).map_err(|e| e.to_string())?;
    Ok(Header {
        tensors: serde_json::from_slice(&json).map_err(|e| e.to_string())?,
        data_start: 8 + len,
    })
}
