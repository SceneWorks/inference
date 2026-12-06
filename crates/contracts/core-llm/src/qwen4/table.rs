//! Reads rows of a Qwen4 lookup table from the checkpoint's files.
//!
//! The table of `Qwen/Qwen4-35B-A3B` is 41 GB and a token needs 2 KB of it. [`NgramTable`] keeps the
//! table's files open and reads only the rows asked for, with positioned reads, so the rest of the
//! table is never read. The operating system keeps recently read pages in its file cache and drops
//! them under pressure.
//!
//! The table is never memory-mapped (SW-7389): a mapped page whose file was truncated, or whose drive
//! went away, kills the process when it is touched (`SIGBUS`, or an in-page exception on Windows),
//! and the runtime lives inside the applications that embed it. A read that fails is
//! [`Error::FileUnreadable`], naming the file, and ends only the request that needed the rows.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::f16;
use serde_json::Value;

use super::{NgramHasher, Qwen4Moe};
use crate::error::{Error, FileUnreadable, Result};
use crate::request::Quantize;

/// One lookup table, open for reading. It is `Sync`: every sequence of a model shares one.
#[derive(Debug)]
pub struct NgramTable {
    /// The files that hold the shards, open since the table was.
    files: Vec<TableFile>,
    shards: Vec<Shard>,
    row_width: usize,
    rows: u64,
    rounding: Option<RowBlocks>,
}

#[derive(Debug)]
struct TableFile {
    path: PathBuf,
    file: File,
}

impl TableFile {
    /// Fill `out` from the file's bytes at `offset`. A file that ends first is an error, never a
    /// row of zeros.
    fn read_at(&self, out: &mut [u8], offset: u64) -> Result<()> {
        read_exact_at(&self.file, out, offset)
            .map_err(|e| Error::FileUnreadable(FileUnreadable::new(&self.path, &e)))
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, out: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut out: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        match file.seek_read(out, offset) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                out = &mut out[read..];
                offset += read as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Consecutive rows of the table, as one checkpoint tensor holds them.
#[derive(Debug)]
struct Shard {
    first_row: u64,
    /// Index into [`NgramTable::files`].
    file: usize,
    /// Where the tensor's bytes start in that file.
    start: u64,
    rows: Rows,
}

/// How a shard stores its rows. Callers of [`NgramTable`] see `f32` values whichever it is.
#[derive(Clone, Copy, Debug)]
enum Rows {
    Bf16,
    Blocks(RowBlocks),
}

impl Rows {
    /// Stored bytes of a row of `width` values.
    fn row_bytes(self, width: usize) -> usize {
        match self {
            Rows::Bf16 => width * 2,
            Rows::Blocks(format) => format.row_bytes(width),
        }
    }

    fn decode(self, bytes: &[u8], out: &mut [f32]) {
        match self {
            Rows::Bf16 => decode_bf16(bytes, out),
            Rows::Blocks(format) => format.decode(bytes, out),
        }
    }
}

fn decode_bf16(bytes: &[u8], out: &mut [f32]) {
    for (value, bytes) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        *value = f32::from_bits(u32::from(bits) << 16);
    }
}

/// Values in one block of a quantized row.
const BLOCK_VALUES: usize = 32;

/// How a quantized lookup table stores a row: as whole GGML blocks (`Q4_0` or `Q8_0`) of
/// 32 values, each an `f16` scale and the 32 codes. A row whose width is no multiple of 32
/// fills its last block with zeros. A row needs nothing outside its own bytes, so reading one still
/// costs one page, and both backends read the same files.
///
/// The checkpoint tensor keeps its name and becomes `U8` `[rows, blocks per row, block bytes]`, from
/// whose last dimension [`NgramTable::open`] knows the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowBlocks {
    Q4,
    Q8,
}

impl RowBlocks {
    /// The table format of a Q4 or Q8 tier. NVFP4 is never a stored tier.
    pub fn of(tier: Quantize) -> Option<Self> {
        match tier {
            Quantize::Q4 => Some(Self::Q4),
            Quantize::Q8 => Some(Self::Q8),
            Quantize::Nvfp4 => None,
        }
    }

    const fn block_bytes(self) -> usize {
        match self {
            Self::Q4 => 2 + BLOCK_VALUES / 2,
            Self::Q8 => 2 + BLOCK_VALUES,
        }
    }

    /// Stored bytes of a row of `width` values.
    pub const fn row_bytes(self, width: usize) -> usize {
        width.div_ceil(BLOCK_VALUES) * self.block_bytes()
    }

    fn encode(self, row: &[f32], out: &mut [u8]) {
        for (values, block) in row
            .chunks(BLOCK_VALUES)
            .zip(out.chunks_exact_mut(self.block_bytes()))
        {
            let mut x = [0f32; BLOCK_VALUES];
            x[..values.len()].copy_from_slice(values);
            // The value of the largest magnitude, the first one on a tie.
            let peak = x
                .iter()
                .fold(0f32, |peak, &v| if v.abs() > peak.abs() { v } else { peak });
            let scale = match self {
                Self::Q4 => peak / -8.0,
                Self::Q8 => peak.abs() / 127.0,
            };
            let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            let (head, codes) = block.split_at_mut(2);
            head.copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            match self {
                Self::Q4 => {
                    let (low, high) = x.split_at(BLOCK_VALUES / 2);
                    let code = |v: f32| ((v * inverse + 8.5) as u8).min(15);
                    for ((out, &low), &high) in codes.iter_mut().zip(low).zip(high) {
                        *out = code(low) | code(high) << 4;
                    }
                }
                Self::Q8 => {
                    for (out, &v) in codes.iter_mut().zip(&x) {
                        *out = (v * inverse).round() as i8 as u8;
                    }
                }
            }
        }
    }

    fn decode(self, bytes: &[u8], out: &mut [f32]) {
        for (block, out) in bytes
            .chunks_exact(self.block_bytes())
            .zip(out.chunks_mut(BLOCK_VALUES))
        {
            let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
            let codes = &block[2..];
            for (at, out) in out.iter_mut().enumerate() {
                let code = match self {
                    Self::Q4 if at < BLOCK_VALUES / 2 => i32::from(codes[at] & 15) - 8,
                    Self::Q4 => i32::from(codes[at - BLOCK_VALUES / 2] >> 4) - 8,
                    Self::Q8 => i32::from(codes[at] as i8),
                };
                *out = code as f32 * scale;
            }
        }
    }
}

/// Reads of at least this many rows are split over threads.
const PARALLEL_ROWS: usize = 256;
/// Enough threads to keep an SSD busy. Almost all of a cold prompt's time here is waiting for the
/// disk, so this does not follow the core count.
const READ_THREADS: usize = 16;
/// Reads one thread asks the operating system for before it waits for the first of them.
const READ_AHEAD_RUNS: usize = 256;

/// Rows next to each other in one shard, read with one call.
#[derive(Clone, Copy, Debug)]
struct Run {
    shard: usize,
    /// The first row's index in the shard.
    first: u64,
    rows: u64,
    /// Where its bytes go in the read buffer.
    at: usize,
    len: usize,
}

/// Ask the operating system to read these parts of the files into its cache, all at once and
/// without waiting. A read of a part that is not cached waits for the disk, so the rows of a token
/// would take one disk access after the other. This only saves time: a refusal changes nothing
/// about what the reads that follow return, and those report any failure.
#[cfg(target_vendor = "apple")]
fn start_reading<'a>(parts: impl Iterator<Item = (&'a File, u64, usize)>) {
    use std::os::fd::AsRawFd;
    for (file, offset, len) in parts {
        let advice = libc::radvisory {
            ra_offset: offset as libc::off_t,
            ra_count: len.min(libc::c_int::MAX as usize) as libc::c_int,
        };
        // SAFETY: `advice` is a valid `radvisory` for the call's duration; the call reads it only.
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &advice) };
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn start_reading<'a>(parts: impl Iterator<Item = (&'a File, u64, usize)>) {
    use std::os::fd::AsRawFd;
    for (file, offset, len) in parts {
        // SAFETY: plain integer arguments; the call only advises the kernel's page cache.
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            )
        };
    }
}

/// Windows has no advice for a range of a file that is read, not mapped: a large read is spread
/// over threads instead, like on every other system.
#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
fn start_reading<'a>(_: impl Iterator<Item = (&'a File, u64, usize)>) {}

impl NgramTable {
    /// Open the table of the `table`-th entry of [`NgramConfig::layers`](super::NgramConfig) in the
    /// snapshot `dir`. Refuses a table whose shape, or whose stored hash constants, disagree with
    /// the config, or whose files end before its rows do.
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

        let mut files: Vec<TableFile> = Vec::new();
        let mut shards = Vec::with_capacity(config.ngram.shards);
        let mut rows = 0;
        for index in 0..config.ngram.shards {
            let shard = shard_name(&name, index);
            let tensor = tensors.find(&shard)?;
            let row_shape = tensor.shape.get(1..).unwrap_or_default();
            let blocks = |format: &RowBlocks| {
                row_shape
                    == [
                        row_width.div_ceil(BLOCK_VALUES) as u64,
                        format.block_bytes() as u64,
                    ]
            };
            let (stored, element_bytes) = match tensor.dtype.as_str() {
                "BF16" if row_shape == [row_width as u64] => (Rows::Bf16, 2),
                "U8" => match [RowBlocks::Q4, RowBlocks::Q8].into_iter().find(blocks) {
                    Some(format) => (Rows::Blocks(format), 1),
                    None => return Err(tensor.unexpected_rows(row_width)),
                },
                "BF16" => return Err(tensor.unexpected_rows(row_width)),
                other => {
                    return Err(Error::Unsupported(format!(
                        "{shard} is stored as {other}; an n-gram lookup table must be BF16 or \
                         prepared Q4 or Q8 blocks"
                    )))
                }
            };
            let file = match files.iter().position(|file| file.path == tensor.path) {
                Some(file) => file,
                None => {
                    files.push(TableFile {
                        file: File::open(&tensor.path)?,
                        path: tensor.path.clone(),
                    });
                    files.len() - 1
                }
            };
            tensor.check_in_file(&files[file].file, element_bytes)?;
            shards.push(Shard {
                first_row: rows,
                file,
                start: tensor.start,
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
            files,
            shards,
            row_width,
            rows,
            rounding: None,
        })
    }

    /// Give every row of a BF16 table the values a table prepared as `format` holds, for a model
    /// quantized while it loads: it then computes exactly what the prepared snapshot computes.
    pub fn rounded_to(mut self, format: Option<RowBlocks>) -> Self {
        self.rounding = format;
        self
    }

    /// Values in one row.
    pub fn row_width(&self) -> usize {
        self.row_width
    }

    /// The files the table reads, for a caller that reports or checks them.
    pub fn files(&self) -> impl Iterator<Item = &Path> {
        self.files.iter().map(|file| file.path.as_path())
    }

    /// Read `rows` in order, back to back: `rows.len() * row_width()` values. Pass what
    /// [`NgramHasher::rows`] returned; consecutive rows of one token then form its lookup.
    ///
    /// The disk reads them together, so pass the rows of everything the next forward runs in one
    /// call. A row asked for twice is read once, and neighbouring rows with one call. A file that
    /// cannot be read, or that ends before a row, is [`Error::FileUnreadable`] naming it.
    pub fn read(&self, rows: &[u64]) -> Result<Vec<f32>> {
        if let Some(row) = rows.iter().find(|&&row| row >= self.rows) {
            return Err(Error::Msg(format!(
                "n-gram row {row} is outside the {}-row table",
                self.rows
            )));
        }
        // Each distinct row once, in the order of the files, and where each asked one lies.
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_unstable_by_key(|&at| rows[at]);
        let mut runs: Vec<Run> = Vec::new();
        // Per distinct row: its shard and where its bytes lie in `bytes`.
        let mut places: Vec<(usize, usize)> = Vec::new();
        let mut place_of = vec![0; rows.len()];
        let mut previous = None;
        let mut len = 0;
        for at in order {
            let row = rows[at];
            if previous != Some(row) {
                previous = Some(row);
                let shard = self.shards.partition_point(|shard| shard.first_row <= row) - 1;
                let first = row - self.shards[shard].first_row;
                let bytes = self.shards[shard].rows.row_bytes(self.row_width);
                match runs.last_mut() {
                    Some(run) if run.shard == shard && run.first + run.rows == first => {
                        run.rows += 1;
                        run.len += bytes;
                    }
                    _ => runs.push(Run {
                        shard,
                        first,
                        rows: 1,
                        at: len,
                        len: bytes,
                    }),
                }
                places.push((shard, len));
                len += bytes;
            }
            place_of[at] = places.len() - 1;
        }

        let mut bytes = vec![0; len];
        if rows.len() < PARALLEL_ROWS {
            self.read_runs(&runs, &mut bytes)?;
        } else {
            let share = runs.len().div_ceil(READ_THREADS);
            std::thread::scope(|scope| {
                let mut rest = &mut bytes[..];
                let mut readers = Vec::new();
                for runs in runs.chunks(share) {
                    let end = runs.last().map_or(0, |run| run.at + run.len) - runs[0].at;
                    let (mine, after) = std::mem::take(&mut rest).split_at_mut(end);
                    rest = after;
                    readers.push(scope.spawn(move || self.read_runs(runs, mine)));
                }
                readers.into_iter().try_for_each(|reader| {
                    reader
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e))
                })
            })?;
        }

        let mut values = vec![0.0; rows.len() * self.row_width];
        let decode = |place_of: &[usize], values: &mut [f32]| {
            for (&place, out) in place_of.iter().zip(values.chunks_exact_mut(self.row_width)) {
                let (shard, at) = places[place];
                let stored = self.shards[shard].rows;
                stored.decode(&bytes[at..][..stored.row_bytes(self.row_width)], out);
                if let (Some(format), Rows::Bf16) = (self.rounding, stored) {
                    let mut blocks = vec![0; format.row_bytes(out.len())];
                    format.encode(out, &mut blocks);
                    format.decode(&blocks, out);
                }
            }
        };
        if rows.len() < PARALLEL_ROWS {
            decode(&place_of, &mut values);
        } else {
            let share = rows.len().div_ceil(READ_THREADS);
            std::thread::scope(|scope| {
                for (place_of, values) in place_of
                    .chunks(share)
                    .zip(values.chunks_mut(share * self.row_width))
                {
                    scope.spawn(move || decode(place_of, values));
                }
            });
        }
        Ok(values)
    }

    /// Read `runs` into `bytes`, which starts where the first run's bytes go.
    fn read_runs(&self, runs: &[Run], bytes: &mut [u8]) -> Result<()> {
        let Some(base) = runs.first().map(|run| run.at) else {
            return Ok(());
        };
        let place = |run: &Run| {
            let shard = &self.shards[run.shard];
            let offset = run.first * shard.rows.row_bytes(self.row_width) as u64;
            (&self.files[shard.file], shard.start + offset)
        };
        for runs in runs.chunks(READ_AHEAD_RUNS) {
            if runs.len() > 1 {
                start_reading(runs.iter().map(|run| {
                    let (file, offset) = place(run);
                    (&file.file, offset, run.len)
                }));
            }
            for run in runs {
                let (file, offset) = place(run);
                file.read_at(&mut bytes[run.at - base..][..run.len], offset)?;
            }
        }
        Ok(())
    }
}

/// Whether a checkpoint tensor belongs to a lookup table (its rows or the hash constants beside
/// them), which [`NgramTable`] reads, and not to the weights a model loads.
pub fn is_table_tensor(name: &str) -> bool {
    name.contains(".ple.ple_embedding.")
}

/// The safetensors files of the snapshot `dir` that hold anything besides a lookup table, sorted.
/// The table of `Qwen/Qwen4-35B-A3B` fills ten files of its own. Refuses a snapshot that misses one.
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
        .map(|file| {
            let path = beside_index(dir, file)?;
            match path.is_file() {
                true => Ok(path),
                false => Err(Error::Load(format!(
                    "the snapshot is incomplete: its index names {}, which is missing",
                    path.display()
                ))),
            }
        })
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

/// What [`write_table`] wrote.
#[derive(Debug, Default)]
pub struct WrittenTable {
    /// Every tensor written and its file, for the snapshot's index.
    pub weight_map: BTreeMap<String, String>,
    /// The tensors' bytes together.
    pub bytes: u64,
}

/// A table file is closed once it holds this much.
const TABLE_FILE_BYTES: u64 = 5_000_000_000;
/// Source bytes read, encoded and written at a time.
const WRITE_CHUNK_BYTES: usize = 64 << 20;

/// Write the lookup tables of the snapshot `source` to files of their own in `out_dir`, their rows
/// stored as `format`. A few chunks of `WRITE_CHUNK_BYTES` are in memory at once, whatever the
/// table's size. The source must hold the table as published, in BF16.
pub fn write_table(source: &Path, out_dir: &Path, format: RowBlocks) -> Result<WrittenTable> {
    let mut snapshot = Snapshot::open(source)?;
    let names = snapshot.names().filter(|name| is_table_tensor(name));
    let mut files = vec![Vec::new()];
    let mut room = TABLE_FILE_BYTES;
    for name in names.cloned().collect::<Vec<_>>() {
        let tensor = StoredTensor::new(snapshot.find(&name)?, format)?;
        if tensor.len > room && files.last().is_some_and(|file| !file.is_empty()) {
            files.push(Vec::new());
            room = TABLE_FILE_BYTES;
        }
        room = room.saturating_sub(tensor.len);
        files.last_mut().expect("never empty").push(tensor);
    }
    let mut written = WrittenTable::default();
    let count = files.len();
    for (at, tensors) in files.iter().enumerate() {
        let name = format!("ngram-table-{:05}-of-{count:05}.safetensors", at + 1);
        write_table_file(&out_dir.join(&name), tensors, format)?;
        for tensor in tensors {
            written
                .weight_map
                .insert(tensor.source.name.clone(), name.clone());
            written.bytes += tensor.len;
        }
    }
    Ok(written)
}

/// One tensor of a table file to write.
struct StoredTensor {
    source: Tensor,
    /// The width of the rows to encode. `None` copies the bytes (the hash constants).
    encode: Option<usize>,
    shape: Vec<u64>,
    len: u64,
}

impl StoredTensor {
    fn new(source: Tensor, format: RowBlocks) -> Result<Self> {
        let (shape, len, encode) = match (source.dtype.as_str(), &source.shape[..]) {
            ("BF16", &[rows, width]) if width > 0 => {
                source.check_len(2)?;
                let width = width as usize;
                // Never larger than the source, whose size was just checked.
                let len = rows * format.row_bytes(width) as u64;
                let shape = vec![
                    rows,
                    width.div_ceil(BLOCK_VALUES) as u64,
                    format.block_bytes() as u64,
                ];
                (shape, len, Some(width))
            }
            ("I64", _) => {
                source.check_len(8)?;
                (source.shape.clone(), source.len, None)
            }
            (dtype, shape) => {
                return Err(Error::Unsupported(format!(
                    "{} is {dtype} {shape:?}; a quantized n-gram lookup table is prepared from the \
                     published BF16 one",
                    source.name
                )))
            }
        };
        Ok(Self {
            source,
            encode,
            shape,
            len,
        })
    }

    fn write(&self, out: &mut File, format: RowBlocks) -> Result<()> {
        let mut file = File::open(&self.source.path)?;
        file.seek(SeekFrom::Start(self.source.start))?;
        let Some(width) = self.encode else {
            let copied = std::io::copy(&mut file.take(self.source.len), out)?;
            debug_assert_eq!(copied, self.len);
            return Ok(());
        };
        let (from, to) = (width * 2, format.row_bytes(width));
        let chunk = (WRITE_CHUNK_BYTES / from).max(1);
        let mut left = self.shape[0] as usize;
        let (mut raw, mut encoded) = (Vec::new(), Vec::new());
        while left > 0 {
            let rows = left.min(chunk);
            raw.resize(rows * from, 0);
            encoded.resize(rows * to, 0);
            file.read_exact(&mut raw)?;
            let share = rows.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get()));
            std::thread::scope(|scope| {
                for (raw, encoded) in raw.chunks(share * from).zip(encoded.chunks_mut(share * to)) {
                    scope.spawn(move || {
                        let mut row = vec![0.0; width];
                        for (raw, encoded) in
                            raw.chunks_exact(from).zip(encoded.chunks_exact_mut(to))
                        {
                            decode_bf16(raw, &mut row);
                            format.encode(&row, encoded);
                        }
                    });
                }
            });
            out.write_all(&encoded)?;
            left -= rows;
        }
        Ok(())
    }
}

fn write_table_file(path: &Path, tensors: &[StoredTensor], format: RowBlocks) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for tensor in tensors {
        let start = end;
        end += tensor.len;
        let dtype = match tensor.encode {
            Some(_) => "U8",
            None => "I64",
        };
        header.insert(
            tensor.source.name.clone(),
            serde_json::json!({
                "dtype": dtype, "shape": tensor.shape, "data_offsets": [start, end],
            }),
        );
    }
    let mut header = Value::Object(header).to_string().into_bytes();
    // The format wants the data aligned to eight bytes.
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = File::create_new(path)?;
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;
    for tensor in tensors {
        tensor.write(&mut out, format)?;
    }
    Ok(())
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

    fn names(&self) -> Box<dyn Iterator<Item = &String> + '_> {
        match &self.index {
            Some(index) => Box::new(index.keys()),
            None => Box::new(self.headers[SINGLE_FILE].tensors.keys()),
        }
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
        let mut file = File::open(&tensor.path)?;
        tensor.check_in_file(&file, 8)?;
        let mut bytes = vec![0; tensor.len as usize];
        file.seek(SeekFrom::Start(tensor.start))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().expect("eight-byte chunks")))
            .collect())
    }
}

impl Tensor {
    fn damaged(&self, what: String) -> Error {
        Error::Load(format!("{}: {} {what}", self.path.display(), self.name))
    }

    fn unexpected_rows(&self, width: usize) -> Error {
        Error::Load(format!(
            "{} has shape {:?}, not [rows, {width}]",
            self.name, self.shape
        ))
    }

    /// Check that the tensor's bytes are its shape's.
    fn check_len(&self, element_bytes: u64) -> Result<()> {
        let expected = self
            .shape
            .iter()
            .try_fold(element_bytes, |bytes, dim| bytes.checked_mul(*dim));
        if expected != Some(self.len) {
            return Err(self.damaged(format!(
                "has {} bytes for shape {:?} of {}",
                self.len, self.shape, self.dtype
            )));
        }
        Ok(())
    }

    /// Check that the tensor's bytes are its shape's and that `file`, its file, holds all of them.
    fn check_in_file(&self, file: &File, element_bytes: u64) -> Result<()> {
        self.check_len(element_bytes)?;
        let end = self.start.checked_add(self.len);
        if end.is_none_or(|end| file.metadata().is_ok_and(|meta| meta.len() < end)) {
            return Err(self.damaged("runs past the end of the file".into()));
        }
        Ok(())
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
