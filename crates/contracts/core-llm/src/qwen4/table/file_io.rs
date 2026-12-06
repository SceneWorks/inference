//! The files of a lookup table: opened once, read at offsets, and checked to still be the files that
//! were opened (SW-7389).
//!
//! Every read either fills its bytes or is [`Error::FileUnreadable`] naming its file. Reads that a
//! step needs together are in flight together: on Unix the system is asked to fetch them all before
//! the first is waited for, and on Windows they are issued as overlapped reads on a handle that
//! serves many at once.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::error::{Error, FileUnreadable, Result};

/// How long after `path` was last found to name the opened file a read takes that as still so.
/// A removal is then caught by the first read after the window ends: with a step every 10 ms or
/// so, a few tokens after the removal.
pub(super) const CHECK_EVERY: Duration = Duration::from_millis(100);

/// One file of a table, open since the table was.
#[derive(Debug)]
pub(super) struct TableFile {
    pub(super) path: PathBuf,
    file: File,
    /// What the file is, as opened, to tell whether `path` still names it.
    identity: Identity,
    /// When `path` was last found to name the file, if ever.
    checked: Mutex<Option<Instant>>,
    pub(super) check_every: Duration,
}

/// One read of `out.len()` bytes of `file` at `offset`.
pub(super) struct Read<'a> {
    pub(super) file: &'a TableFile,
    pub(super) offset: u64,
    pub(super) out: &'a mut [u8],
}

impl TableFile {
    /// Open `path` for reading rows: random access, so the system reads no further than a row.
    pub(super) fn open(path: &Path) -> Result<Self> {
        let named = |e: io::Error| Error::Load(format!("{}: {e}", path.display()));
        let file = open_for_rows(path).map_err(named)?;
        advise_random(&file);
        let identity = identity_of(&file).map_err(named)?;
        Ok(Self {
            path: path.to_owned(),
            file,
            identity,
            checked: Mutex::new(None),
            check_every: CHECK_EVERY,
        })
    }

    /// The file's length now.
    pub(super) fn len(&self) -> io::Result<u64> {
        self.file.metadata().map(|meta| meta.len())
    }

    /// Fail unless `path` still names the file that was opened. On Unix one `stat` of the path
    /// (about 1 µs on an M-series Mac, against about 0.3 µs for a cached row read). On Windows an
    /// open of the path for attributes, `GetFileInformationByHandle` and a close; when that open
    /// fails, a query of the open handle tells a pending delete (a deleted file keeps its name
    /// while open, unless the delete had POSIX semantics) from another failure.
    ///
    /// Done at most once per [`Self::check_every`]: a failed check is not remembered, so every read
    /// after it checks again and fails while the file stays away.
    pub(super) fn check_still_there(&self) -> Result<()> {
        let mut checked = self.checked.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if checked.is_some_and(|at| now.duration_since(at) < self.check_every) {
            return Ok(());
        }
        self.check_now()?;
        *checked = Some(now);
        Ok(())
    }

    fn check_now(&self) -> Result<()> {
        let removed = || Err(Error::FileUnreadable(FileUnreadable::removed(&self.path)));
        match identity_at(&self.path) {
            Ok(identity) if identity == self.identity => Ok(()),
            Ok(_) => removed(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => removed(),
            Err(e) => match delete_pending(&self.file) {
                Ok(true) => removed(),
                _ => Err(self.unreadable(&e)),
            },
        }
    }

    fn unreadable(&self, error: &io::Error) -> Error {
        Error::FileUnreadable(FileUnreadable::new(&self.path, error))
    }
}

#[cfg(unix)]
type Identity = (u64, u64);

#[cfg(unix)]
fn open_for_rows(path: &Path) -> io::Result<File> {
    File::open(path)
}

#[cfg(unix)]
fn identity_of(file: &File) -> io::Result<Identity> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata()?;
    Ok((meta.dev(), meta.ino()))
}

#[cfg(unix)]
fn identity_at(path: &Path) -> io::Result<Identity> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path)?;
    Ok((meta.dev(), meta.ino()))
}

/// A removed file leaves its path at once on Unix, which [`identity_at`] sees.
#[cfg(not(windows))]
fn delete_pending(_: &File) -> io::Result<bool> {
    Ok(false)
}

#[cfg(target_vendor = "apple")]
fn advise_random(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: plain integer arguments. Turning read-ahead off is advice; a refusal changes nothing
    // about what a read returns.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0) };
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn advise_random(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: plain integer arguments; the call only advises the page cache.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
}

#[cfg(all(
    unix,
    not(any(target_vendor = "apple", target_os = "linux", target_os = "android"))
))]
fn advise_random(_: &File) {}

/// Ask the system to fetch every read into its cache at once, without waiting, then read each. A
/// read of a part that is not cached waits for the disk, so the rows of a token would otherwise
/// take one disk access after the other.
#[cfg(unix)]
pub(super) fn read_all(reads: &mut [Read<'_>]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    if reads.len() > 1 {
        for read in reads.iter() {
            start_reading(&read.file.file, read.offset, read.out.len());
        }
    }
    for read in reads.iter_mut() {
        read.file
            .file
            .read_exact_at(read.out, read.offset)
            .map_err(|e| read.file.unreadable(&e))?;
    }
    Ok(())
}

#[cfg(target_vendor = "apple")]
fn start_reading(file: &File, offset: u64, len: usize) {
    use std::os::fd::AsRawFd;
    let advice = libc::radvisory {
        ra_offset: offset as libc::off_t,
        ra_count: len.min(libc::c_int::MAX as usize) as libc::c_int,
    };
    // SAFETY: `advice` is a valid `radvisory` for the call's duration; the call reads it only.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &advice) };
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn start_reading(file: &File, offset: u64, len: usize) {
    use std::os::fd::AsRawFd;
    // SAFETY: plain integer arguments; the call only advises the page cache.
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_WILLNEED,
        )
    };
}

#[cfg(all(
    unix,
    not(any(target_vendor = "apple", target_os = "linux", target_os = "android"))
))]
fn start_reading(_: &File, _: u64, _: usize) {}

#[cfg(windows)]
type Identity = (u32, u32, u32);

/// Overlapped, so that many reads are in flight on the one handle, and random access.
#[cfg(windows)]
fn open_for_rows(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS};
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

/// Set when the file is opened.
#[cfg(windows)]
fn advise_random(_: &File) {}

/// The volume and the file's index on it.
#[cfg(windows)]
fn identity_of(file: &File) -> io::Result<Identity> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
    };
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle is open for the call's duration, and `info` is written only.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((
        info.dwVolumeSerialNumber,
        info.nFileIndexHigh,
        info.nFileIndexLow,
    ))
}

#[cfg(windows)]
fn delete_pending(file: &File) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FileStandardInfo, GetFileInformationByHandleEx, FILE_STANDARD_INFO,
    };
    let mut info = FILE_STANDARD_INFO::default();
    // SAFETY: the handle is open for the call's duration, and `info` is a `FILE_STANDARD_INFO` of
    // the size passed, written only.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileStandardInfo,
            (&mut info as *mut FILE_STANDARD_INFO).cast(),
            std::mem::size_of::<FILE_STANDARD_INFO>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info.DeletePending)
}

#[cfg(windows)]
fn identity_at(path: &Path) -> io::Result<Identity> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_READ_ATTRIBUTES;
    let file = std::fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .open(path)?;
    identity_of(&file)
}

/// Issue every read at once as an overlapped read, then wait for each.
#[cfg(windows)]
pub(super) fn read_all(reads: &mut [Read<'_>]) -> Result<()> {
    use std::cell::RefCell;
    use std::os::windows::io::OwnedHandle;

    // The caller limits each batch to READ_AHEAD_RUNS. Keep those events on the
    // issuing thread so concurrent batches never share an event.
    thread_local! {
        static EVENTS: RefCell<Vec<OwnedHandle>> = const { RefCell::new(Vec::new()) };
    }
    EVENTS.with_borrow_mut(|events| read_with_events(reads, events))
}

#[cfg(windows)]
fn read_with_events(
    reads: &mut [Read<'_>],
    events: &mut Vec<std::os::windows::io::OwnedHandle>,
) -> Result<()> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::{
        GetLastError, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE,
    };
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::Threading::CreateEventW;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

    /// The reads issued so far. Dropping it waits for each one not yet waited for, so no buffer is
    /// given back while the system may still write it. Only then may a later batch reuse the events.
    struct InFlight {
        ops: Vec<OVERLAPPED>,
        handles: Vec<HANDLE>,
        waited: usize,
    }
    impl Drop for InFlight {
        fn drop(&mut self) {
            for at in self.waited..self.handles.len() {
                let mut done = 0;
                // SAFETY: read `at` was issued on `handles[at]` with `ops[at]`, which has not moved.
                unsafe { GetOverlappedResult(self.handles[at], &self.ops[at], &mut done, 1) };
            }
        }
    }
    let error = |code: u32| match code {
        ERROR_HANDLE_EOF => io::Error::from(io::ErrorKind::UnexpectedEof),
        code => io::Error::from_raw_os_error(code as i32),
    };

    // What each read is, taken before any is in flight: nothing reads a buffer after that.
    let targets: Vec<(&TableFile, usize)> = reads
        .iter()
        .map(|read| (read.file, read.out.len()))
        .collect();
    // Allocated once and never grown, so every `OVERLAPPED` stays where its read was issued.
    let mut flight = InFlight {
        ops: vec![OVERLAPPED::default(); reads.len()],
        handles: Vec::with_capacity(reads.len()),
        waited: 0,
    };
    for (at, read) in reads.iter_mut().enumerate() {
        let file = read.file;
        let len = u32::try_from(read.out.len())
            .map_err(|_| file.unreadable(&io::Error::other("a read of 4 GiB or more at once")))?;
        if at == events.len() {
            // SAFETY: no attributes and no name; a manual-reset event, not signalled.
            let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if event.is_null() {
                return Err(file.unreadable(&io::Error::last_os_error()));
            }
            // SAFETY: CreateEventW returned a new owned handle.
            events.push(unsafe { OwnedHandle::from_raw_handle(event) });
        }
        let op = &mut flight.ops[at];
        // ReadFile resets the event when it issues the next operation.
        op.hEvent = events[at].as_raw_handle();
        op.Anonymous.Anonymous.Offset = read.offset as u32;
        op.Anonymous.Anonymous.OffsetHigh = (read.offset >> 32) as u32;
        let handle = file.file.as_raw_handle();
        // SAFETY: `read.out` is borrowed for longer than `flight`, and `op` does not move until
        // `flight` has waited for this read.
        let ok = unsafe { ReadFile(handle, read.out.as_mut_ptr(), len, std::ptr::null_mut(), op) };
        if ok == 0 {
            // SAFETY: reads the calling thread's last error only.
            let code = unsafe { GetLastError() };
            if code != ERROR_IO_PENDING {
                return Err(file.unreadable(&error(code)));
            }
        }
        flight.handles.push(handle);
    }

    let mut first = None;
    for (at, (file, len)) in targets.into_iter().enumerate() {
        let mut done = 0;
        // SAFETY: read `at` was issued on `handles[at]` with `ops[at]`; wait for it to end.
        let ok = unsafe { GetOverlappedResult(flight.handles[at], &flight.ops[at], &mut done, 1) };
        flight.waited = at + 1;
        let failure = if ok == 0 {
            // SAFETY: reads the calling thread's last error only.
            Some(error(unsafe { GetLastError() }))
        } else if (done as usize) < len {
            Some(io::Error::from(io::ErrorKind::UnexpectedEof))
        } else {
            None
        };
        if let Some(failure) = failure {
            first.get_or_insert_with(|| file.unreadable(&failure));
        }
    }
    first.map_or(Ok(()), Err)
}

#[cfg(not(any(unix, windows)))]
type Identity = ();

#[cfg(not(any(unix, windows)))]
fn open_for_rows(path: &Path) -> io::Result<File> {
    File::open(path)
}

#[cfg(not(any(unix, windows)))]
fn advise_random(_: &File) {}

#[cfg(not(any(unix, windows)))]
fn identity_of(_: &File) -> io::Result<Identity> {
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn identity_at(path: &Path) -> io::Result<Identity> {
    std::fs::metadata(path).map(|_| ())
}

#[cfg(not(any(unix, windows)))]
pub(super) fn read_all(reads: &mut [Read<'_>]) -> Result<()> {
    match reads.first() {
        None => Ok(()),
        Some(read) => Err(read
            .file
            .unreadable(&io::Error::from(io::ErrorKind::Unsupported))),
    }
}
