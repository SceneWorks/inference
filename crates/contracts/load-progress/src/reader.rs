//! Shared logical source-byte accounting for seekable readers and mapped-file slices.
//!
//! A source retains the originating request across lazy reads. Operations delimit actual I/O;
//! dropping an operation clears its phase even on an error. Seeks and overlapping/repeated reads
//! never inflate the unique source-byte count.
use crate::{LoadActivityContext, LoadActivityFile, LoadActivityPhase};
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Ranges {
    spans: BTreeMap<u64, u64>,
    bytes: u64,
    published: u64,
    started: bool,
    active: Option<(u64, LoadActivityFile)>,
    next: u64,
}

/// One opened source, including its captured request and cumulative consumed ranges.
#[derive(Clone)]
pub struct SourceProgress {
    context: LoadActivityContext,
    path: PathBuf,
    total: Option<u64>,
    phase: LoadActivityPhase,
    ranges: Arc<Mutex<Ranges>>,
    emission: Arc<Mutex<()>>,
}
impl std::fmt::Debug for SourceProgress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceProgress")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}
impl SourceProgress {
    pub fn new(path: impl AsRef<Path>, total: Option<u64>) -> Self {
        Self::with_context(LoadActivityContext::capture(), path, total)
    }
    pub fn with_context(
        context: LoadActivityContext,
        path: impl AsRef<Path>,
        total: Option<u64>,
    ) -> Self {
        Self::with_context_phase(context, path, total, LoadActivityPhase::Loading)
    }
    pub fn new_with_phase(
        path: impl AsRef<Path>,
        total: Option<u64>,
        phase: LoadActivityPhase,
    ) -> Self {
        Self::with_context_phase(LoadActivityContext::capture(), path, total, phase)
    }
    pub fn with_context_phase(
        context: LoadActivityContext,
        path: impl AsRef<Path>,
        total: Option<u64>,
        phase: LoadActivityPhase,
    ) -> Self {
        let path =
            std::path::absolute(path.as_ref()).unwrap_or_else(|_| path.as_ref().to_path_buf());
        Self {
            context,
            path,
            total,
            phase,
            ranges: Arc::default(),
            emission: Arc::default(),
        }
    }
    pub fn operation(&self) -> ReadOperation {
        let _emission = self.emission.lock().unwrap_or_else(|e| e.into_inner());
        self.start_phase();
        let bytes = self.ranges.lock().unwrap_or_else(|e| e.into_inner()).bytes;
        let activity = self
            .context
            .file_with_bytes(self.phase, &self.path, self.total, bytes);
        let id = {
            let mut r = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
            r.next += 1;
            let id = r.next;
            r.active = Some((id, activity.clone()));
            r.published = bytes;
            id
        };
        ReadOperation {
            source: self.clone(),
            activity,
            id,
        }
    }
    pub fn reader<R: Read + Seek>(&self, mut inner: R) -> io::Result<ProgressReader<R>> {
        let position = inner.stream_position()?;
        Ok(ProgressReader {
            inner,
            position,
            source: self.clone(),
            phases: HashMap::from([(self.phase, self.clone())]),
            operation: None,
        })
    }
}

impl SourceProgress {
    // Constructing a metadata probe must not reset unrelated payload progress. Start a phase
    // only when its first operation/read actually begins; resumed operations retain its ranges.
    fn start_phase(&self) {
        let first = {
            let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
            let first = !ranges.started;
            ranges.started = true;
            first
        };
        if first {
            self.context.reset_file_phase(&self.path, self.phase);
        }
    }
    fn record(&self, activity: &LoadActivityFile, start: u64, len: u64) {
        let _emission = self.emission.lock().unwrap_or_else(|e| e.into_inner());
        self.record_inner(activity, start, len);
    }
    fn record_read(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let _emission = self.emission.lock().unwrap_or_else(|e| e.into_inner());
        self.start_phase();
        let (active, bytes) = {
            let r = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
            (r.active.as_ref().map(|(_, h)| h.clone()), r.bytes)
        };
        let transient = active.is_none();
        let activity = active.unwrap_or_else(|| {
            self.context
                .file_with_bytes(self.phase, &self.path, self.total, bytes)
        });
        self.record_inner(&activity, start, len);
        if transient {
            let bytes = self.ranges.lock().unwrap_or_else(|e| e.into_inner()).bytes;
            activity.update(bytes);
            activity.finish();
        }
    }
    fn record_inner(&self, activity: &LoadActivityFile, start: u64, len: u64) {
        if len == 0 || !self.context.is_observed() {
            return;
        }
        let mut end = start.saturating_add(len);
        if let Some(total) = self.total {
            end = end.min(total);
        }
        if start >= end {
            return;
        }
        let bytes = {
            let mut r = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
            let mut start = start;
            if let Some((&s, &e)) = r.spans.range(..=start).next_back() {
                if e >= start {
                    start = s;
                    end = end.max(e);
                }
            }
            loop {
                let next = r.spans.range(start..).next().map(|(&s, &e)| (s, e));
                match next {
                    Some((s, e)) if s <= end => {
                        r.spans.remove(&s);
                        r.bytes -= e - s;
                        end = end.max(e);
                    }
                    _ => break,
                }
            }
            r.spans.insert(start, end);
            r.bytes += end - start;
            // Primitive header parsers can perform millions of tiny reads. Keep exact interval
            // accounting but bound observer traffic; operation completion flushes the remainder.
            if r.bytes.saturating_sub(r.published) < 64 * 1024 {
                return;
            }
            r.published = r.bytes;
            r.bytes
        };
        activity.update(bytes);
    }
}

/// An actual synchronous read interval. Last drop clears the loading phase.
pub struct ReadOperation {
    source: SourceProgress,
    activity: LoadActivityFile,
    id: u64,
}
impl ReadOperation {
    /// Record a successfully consumed slice of a mapped source (never the mmap size itself).
    pub fn record(&self, start: u64, len: u64) {
        self.source.record(&self.activity, start, len);
    }
}
impl Drop for ReadOperation {
    fn drop(&mut self) {
        let _emission = self
            .source
            .emission
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let flush = {
            let mut r = self.source.ranges.lock().unwrap_or_else(|e| e.into_inner());
            if r.active.as_ref().is_some_and(|(id, _)| *id == self.id) {
                r.active = None;
            }
            // A newer overlapping operation may already have finished and cleared `active`.
            // The remaining operation still owns its actual tail reads and must flush them.
            // Preserve a different live owner while publishing this source's cumulative extent.
            let changed = r.bytes != r.published;
            r.published = r.bytes;
            changed.then_some(r.bytes)
        };
        if let Some(bytes) = flush {
            self.activity.update(bytes);
        }
        self.activity.finish();
    }
}

/// An underlying reader which counts successful bytes, including partial reads before an error.
/// Call `begin`/`finish` around each logical archive operation when retaining it for lazy reads.
pub struct ProgressReader<R> {
    inner: R,
    position: u64,
    source: SourceProgress,
    phases: HashMap<LoadActivityPhase, SourceProgress>,
    operation: Option<ReadOperation>,
}
impl<R> ProgressReader<R> {
    pub fn get_ref(&self) -> &R {
        &self.inner
    }
    pub fn begin(&mut self) {
        self.operation = Some(self.source.operation());
    }
    /// Begin a different operation on the same handle without moving its cursor. The new phase
    /// has its own retained ranges, so parsed header bytes cannot masquerade as hashed payload;
    /// returning to a phase resumes its cumulative count without counting repeated ranges twice.
    pub fn set_phase(&mut self, phase: LoadActivityPhase) {
        if self.source.phase == phase {
            return;
        }
        self.finish();
        self.source = self
            .phases
            .entry(phase)
            .or_insert_with(|| {
                SourceProgress::with_context_phase(
                    self.source.context.clone(),
                    &self.source.path,
                    self.source.total,
                    phase,
                )
            })
            .clone();
        self.begin();
    }
    pub fn finish(&mut self) {
        self.operation = None;
    }
}
impl<R: Read> Read for ProgressReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let result = self.inner.read(buf);
        if let Ok(n) = result {
            self.source.record_read(self.position, n as u64);
            self.position = self.position.saturating_add(n as u64);
        }
        result
    }
}
impl<R: Seek> Seek for ProgressReader<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let position = self.inner.seek(pos)?;
        self.position = position;
        Ok(position)
    }
}

/// Open an observed file, retaining its activity until the reader is finished or dropped.
/// Metadata and bytes come from the same handle. Callers keep their own integrity/cancellation
/// guards around this generic reader; it neither reopens a path nor authenticates model content.
pub fn open(path: impl AsRef<Path>) -> io::Result<ProgressReader<std::fs::File>> {
    open_with_phase(path, LoadActivityPhase::Loading)
}

/// Open a file for a specific operation. Only callers actually hashing bytes use Verifying.
pub fn open_with_phase(
    path: impl AsRef<Path>,
    phase: LoadActivityPhase,
) -> io::Result<ProgressReader<std::fs::File>> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)?;
    let source = SourceProgress::new_with_phase(path, Some(file.metadata()?.len()), phase);
    let mut reader = source.reader(file)?;
    reader.begin();
    Ok(reader)
}

/// Read one file into an owned buffer, reporting successful reads in bounded chunks.
/// The returned bytes are the same buffer callers can authenticate and parse without reopening.
pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    read_with_phase(path, LoadActivityPhase::Loading)
}

/// Read an owned file buffer for a specific operation, retaining bounded I/O and error clearing.
pub fn read_with_phase(path: impl AsRef<Path>, phase: LoadActivityPhase) -> io::Result<Vec<u8>> {
    read_with_phase_cancelable(path, phase, || false)
}

/// Read an owned file buffer cooperatively, checking `is_cancelled` before opening and between
/// bounded chunks. Cancelling drops the active [`ProgressReader`] (clearing `LoadActivity`) and
/// releases the partial buffer before returning [`io::ErrorKind::Interrupted`].
pub fn read_with_phase_cancelable(
    path: impl AsRef<Path>,
    phase: LoadActivityPhase,
    is_cancelled: impl Fn() -> bool,
) -> io::Result<Vec<u8>> {
    read_with_phase_cancelable_chunked(path, phase, 32 * 1024 * 1024, is_cancelled)
}

fn read_with_phase_cancelable_chunked(
    path: impl AsRef<Path>,
    phase: LoadActivityPhase,
    chunk_bytes: usize,
    is_cancelled: impl Fn() -> bool,
) -> io::Result<Vec<u8>> {
    if is_cancelled() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "load cancelled"));
    }
    let mut reader = open_with_phase(path, phase)?;
    let len = usize::try_from(reader.get_ref().metadata()?.len())
        .map_err(|_| io::Error::new(io::ErrorKind::OutOfMemory, "file exceeds address space"))?;
    read_reader_cancelable_chunked(&mut reader, len, chunk_bytes, is_cancelled)
}

fn read_reader_cancelable_chunked<R: Read>(
    reader: &mut ProgressReader<R>,
    expected_len: usize,
    chunk_bytes: usize,
    is_cancelled: impl Fn() -> bool,
) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(expected_len)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
    let chunk_limit = chunk_bytes.max(1);
    let mut filled = 0usize;
    let mut tail_probe = [0u8; 8 * 1024];
    loop {
        if is_cancelled() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "load cancelled"));
        }
        if filled < expected_len {
            let next_len = filled.saturating_add(chunk_limit).min(expected_len);
            if next_len > bytes.len() {
                bytes.resize(next_len, 0);
            }
            match reader.read(&mut bytes[filled..next_len]) {
                Ok(0) => {
                    bytes.truncate(filled);
                    break;
                }
                Ok(read) => {
                    filled += read;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        } else {
            let probe_len = chunk_limit.min(tail_probe.len());
            match reader.read(&mut tail_probe[..probe_len]) {
                Ok(0) => break,
                Ok(read) => {
                    bytes
                        .try_reserve(read)
                        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
                    bytes.extend_from_slice(&tail_probe[..read]);
                    filled += read;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LoadActivityObserver;
    #[test]
    fn an_unread_source_cannot_erase_completed_payload_ranges() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let _observer = LoadActivityObserver::new(move |event| output.lock().unwrap().push(event));
        LoadActivityContext::capture().register_files([
            (PathBuf::from("transformer/a"), 16),
            (PathBuf::from("transformer/b"), 16),
        ]);
        let a = SourceProgress::new("transformer/a", Some(16));
        let read = a.operation();
        read.record(0, 8);
        drop(read);
        let _unread = SourceProgress::new("transformer/a", Some(16));
        let b = SourceProgress::new("transformer/b", Some(16));
        let _read = b.operation();
        assert_eq!(
            events
                .lock()
                .unwrap()
                .iter()
                .flatten()
                .next_back()
                .unwrap()
                .component_bytes_read,
            8
        );
    }

    #[test]
    fn phase_switches_preserve_independent_ranges_and_resume_loading() {
        use std::io::{Cursor, SeekFrom};
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let _observer = LoadActivityObserver::new(move |event| output.lock().unwrap().push(event));
        let source = SourceProgress::new("transformer/model.safetensors", Some(16));
        let mut reader = source.reader(Cursor::new([0u8; 16])).unwrap();
        let mut chunk = [0u8; 4];
        reader.begin();
        reader.read_exact(&mut chunk).unwrap();
        reader.set_phase(LoadActivityPhase::Checking);
        reader.read_exact(&mut chunk).unwrap();
        reader.set_phase(LoadActivityPhase::Verifying);
        reader.read_exact(&mut chunk).unwrap();
        reader.set_phase(LoadActivityPhase::Loading);
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut chunk).unwrap();
        reader.seek(SeekFrom::Start(12)).unwrap();
        reader.read_exact(&mut chunk).unwrap();
        reader.set_phase(LoadActivityPhase::Checking);
        reader.seek(SeekFrom::Start(4)).unwrap();
        reader.read_exact(&mut chunk).unwrap();
        drop(reader);
        let events = events.lock().unwrap();
        for (phase, expected) in [
            (LoadActivityPhase::Loading, 8),
            (LoadActivityPhase::Checking, 4),
            (LoadActivityPhase::Verifying, 4),
        ] {
            let counts: Vec<_> = events
                .iter()
                .flatten()
                .filter(|event| event.phase == phase)
                .map(|event| event.bytes_read)
                .collect();
            assert_eq!(counts.iter().max(), Some(&expected));
            assert!(
                counts.windows(2).all(|pair| pair[0] <= pair[1]),
                "resuming {phase:?} reset its count: {counts:?}"
            );
        }
        assert_eq!(events.last(), Some(&None));
    }

    #[test]
    fn overlapping_same_source_operations_flush_and_restore_cumulative_bytes() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let out = events.clone();
        let _observer = LoadActivityObserver::new(move |v| out.lock().unwrap().push(v));
        let source = SourceProgress::new("shared.weights", Some(128));
        let older = source.operation();
        older.record(0, 16);
        let newer = source.operation();
        newer.record(16, 32);
        drop(newer);
        assert_eq!(
            events
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .as_ref()
                .unwrap()
                .bytes_read,
            48,
            "restoring the older live operation must retain the newer consumed extent"
        );
        older.record(48, 16);
        drop(older);
        let events = events.lock().unwrap();
        let counts: Vec<_> = events.iter().flatten().map(|v| v.bytes_read).collect();
        assert!(
            counts.windows(2).all(|v| v[0] <= v[1]),
            "overlap regressed: {counts:?}"
        );
        assert_eq!(
            counts.last(),
            Some(&64),
            "last surviving operation must flush its actual tail bytes"
        );
        assert_eq!(events.last(), Some(&None));
    }

    #[test]
    fn reads_count_unique_ranges_not_seeks_and_clear_on_error() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let _observer = LoadActivityObserver::new(move |v| output.lock().unwrap().push(v));
        let source = SourceProgress::new("transformer/model.gguf", Some(16));
        let mut reader = source.reader(io::Cursor::new(vec![0; 16])).unwrap();
        reader.begin();
        let mut buf = [0; 4];
        reader.read_exact(&mut buf).unwrap();
        reader.seek(SeekFrom::Start(8)).unwrap();
        reader.read_exact(&mut buf).unwrap();
        reader.seek(SeekFrom::Start(2)).unwrap();
        reader.read_exact(&mut buf).unwrap();
        reader.finish();
        reader.begin();
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut buf).unwrap();
        reader.finish();
        let events = events.lock().unwrap();
        let counts: Vec<_> = events
            .iter()
            .filter_map(|v| v.as_ref().map(|v| v.bytes_read))
            .collect();
        assert_eq!(counts.last(), Some(&10));
        assert!(counts.windows(2).all(|v| v[0] <= v[1]));
        assert_eq!(events.last(), Some(&None));
    }
    #[test]
    fn lazy_source_keeps_request_and_error_clears_phase() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let source = {
            let _observer = LoadActivityObserver::new(move |v| output.lock().unwrap().push(v));
            SourceProgress::new("vae/model.pth", Some(2))
        };
        let _other = LoadActivityObserver::new(|_| panic!("wrong request"));
        std::thread::spawn(move || {
            let mut reader = source.reader(io::Cursor::new(vec![0; 2])).unwrap();
            // read_exact consumes two bytes before UnexpectedEof; both are accounted for.
            assert!(reader.read_exact(&mut [0; 4]).is_err());
        })
        .join()
        .unwrap();
        let events = events.lock().unwrap();
        assert!(events.iter().flatten().any(|v| v.bytes_read == 2));
        assert_eq!(events.last(), Some(&None));
    }
    #[test]
    fn primitive_reads_are_coalesced_and_completion_flushes_exact_bytes() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let _observer = LoadActivityObserver::new(move |v| output.lock().unwrap().push(v));
        let source = SourceProgress::new("header.gguf", Some(1000));
        {
            let operation = source.operation();
            for offset in 0..1000 {
                operation.record(offset, 1);
            }
            assert_eq!(events.lock().unwrap().len(), 1);
        }
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(events[1].as_ref().unwrap().bytes_read, 1000);
        assert_eq!(events.last(), Some(&None));
    }

    #[test]
    fn cancelable_chunked_read_clears_activity_and_subsequent_read_succeeds() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let _observer = LoadActivityObserver::new(move |v| output.lock().unwrap().push(v));

        let payload = vec![0xABu8; 256];
        let checks = AtomicUsize::new(0);
        let err = {
            let source = SourceProgress::new_with_phase(
                "transformer/model.safetensors",
                Some(payload.len() as u64),
                LoadActivityPhase::Loading,
            );
            let mut reader = source.reader(io::Cursor::new(payload.clone())).unwrap();
            reader.begin();
            read_reader_cancelable_chunked(&mut reader, payload.len(), 64, || {
                checks.fetch_add(1, Ordering::Relaxed) >= 2
            })
        }
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            events.lock().unwrap().last(),
            Some(&None),
            "cancelled read must clear LoadActivity scope"
        );

        let recovered = {
            let source = SourceProgress::new_with_phase(
                "transformer/model.safetensors",
                Some(payload.len() as u64),
                LoadActivityPhase::Loading,
            );
            let mut reader = source.reader(io::Cursor::new(payload.clone())).unwrap();
            reader.begin();
            read_reader_cancelable_chunked(&mut reader, payload.len(), 64, || false)
        }
        .unwrap();
        assert_eq!(recovered, payload);

        let events = events.lock().unwrap();
        assert_eq!(events.last(), Some(&None));
        assert!(events.iter().flatten().any(|v| v.bytes_read == 256));
    }

    #[test]
    fn cancelable_chunked_read_retries_eintr_rechecks_cancel_and_reads_directly() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct EintrReader {
            data: Vec<u8>,
            pos: usize,
            eintr_on_calls: Vec<usize>,
            calls: usize,
            on_eintr: Option<Box<dyn FnMut()>>,
        }

        impl Read for EintrReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let call = self.calls;
                self.calls += 1;
                if self.eintr_on_calls.contains(&call) {
                    if let Some(cb) = self.on_eintr.as_mut() {
                        cb();
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "simulated EINTR",
                    ));
                }
                let remaining = self.data.len().saturating_sub(self.pos);
                let n = remaining.min(buf.len()).min(17);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }

        impl Seek for EintrReader {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                let next = match pos {
                    SeekFrom::Start(offset) => offset as i64,
                    SeekFrom::End(offset) => self.data.len() as i64 + offset,
                    SeekFrom::Current(offset) => self.pos as i64 + offset,
                };
                if next < 0 {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "negative seek"));
                }
                self.pos = next as usize;
                Ok(self.pos as u64)
            }
        }

        // Case 1: transient EINTR while NOT cancelled retries and delivers exact bytes (including tail growth).
        let payload: Vec<u8> = (0u8..=199).collect();
        let source = SourceProgress::new_with_phase(
            "transformer/eintr.safetensors",
            Some(payload.len() as u64),
            LoadActivityPhase::Loading,
        );
        let mut reader = source
            .reader(EintrReader {
                data: payload.clone(),
                pos: 0,
                eintr_on_calls: vec![0, 2, 5],
                calls: 0,
                on_eintr: None,
            })
            .unwrap();
        reader.begin();
        // Use smaller expected_len (128 < 200) to also exercise tail_probe direct extension & EINTR retry.
        let got = read_reader_cancelable_chunked(&mut reader, 128, 32, || false).unwrap();
        assert_eq!(got, payload);

        // Case 2: EINTR followed by cancel stops immediately on re-check without reading further.
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_on_eintr = cancelled.clone();
        let read_calls = Arc::new(AtomicUsize::new(0));
        let source2 = SourceProgress::new_with_phase(
            "transformer/eintr-cancel.safetensors",
            Some(payload.len() as u64),
            LoadActivityPhase::Loading,
        );
        let mut reader2 = source2
            .reader(EintrReader {
                data: payload.clone(),
                pos: 0,
                eintr_on_calls: vec![1],
                calls: 0,
                on_eintr: Some(Box::new(move || {
                    cancel_on_eintr.store(true, Ordering::SeqCst);
                })),
            })
            .unwrap();
        reader2.begin();
        let err = read_reader_cancelable_chunked(&mut reader2, payload.len(), 32, || {
            read_calls.fetch_add(1, Ordering::SeqCst);
            cancelled.load(Ordering::SeqCst)
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        // Only call 0 (17 bytes) and call 1 (EINTR) ran; call 2 must never execute after cancel.
        assert_eq!(reader2.get_ref().calls, 2);
        assert_eq!(reader2.get_ref().pos, 17);

        // Case 3: file shorter than expected_len truncates cleanly to actual bytes read.
        let short = vec![7u8; 40];
        let source3 = SourceProgress::new_with_phase(
            "transformer/short.safetensors",
            Some(40),
            LoadActivityPhase::Loading,
        );
        let mut reader3 = source3.reader(io::Cursor::new(short.clone())).unwrap();
        reader3.begin();
        let got_short = read_reader_cancelable_chunked(&mut reader3, 128, 32, || false).unwrap();
        assert_eq!(got_short, short);
    }
}
