//! Canonical local weight sources, residency policy, and mutation-sensitive file fingerprints.
//!
//! Shared across both LLM (`core-llm`, `candle-llm`, `mlx-llm`) and media/audio (`gen-core`)
//! runtime contracts so neither stack carries duplicate source or residency types (XL-2 / AP9).

use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Where a model's weights come from — **always a local, already-provisioned path**. There is
/// deliberately **no** hub-fetch variant: inference never self-fetches weights and has no knowledge
/// of any download cache (epic 13657). A consumer resolves and stages every path — the base
/// `weights`, each typed overlay (control / ip_adapter / …), and every component entry — before
/// calling `load`, and a missing component is a load-time contract error, never a mid-render fetch.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum WeightsSource {
    /// A directory of (possibly sharded) `.safetensors` or snapshot files.
    Dir(PathBuf),
    /// A single weight file (e.g. `.safetensors` or `.gguf`).
    File(PathBuf),
}

impl WeightsSource {
    /// Classify `path` as [`Self::Dir`] when it is a directory on disk, else [`Self::File`].
    pub fn from_path(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        if path.is_dir() {
            Self::Dir(path)
        } else {
            Self::File(path)
        }
    }

    /// Borrow the underlying local path regardless of whether this is a file or directory.
    pub fn as_path(&self) -> &Path {
        match self {
            Self::Dir(path) | Self::File(path) => path.as_path(),
        }
    }

    /// Whether this source points to a directory.
    pub fn is_dir(&self) -> bool {
        matches!(self, Self::Dir(_))
    }

    /// Whether this source points to a single file.
    pub fn is_file(&self) -> bool {
        matches!(self, Self::File(_))
    }
}

/// Component-residency strategy for a load (epic 10765 Phase 1, sc-10769/sc-10821; unified with
/// `mlx_llm::residency::EncoderResidency` in SW-7020).
///
/// The default keeps every model component resident for the whole generation (fast, cross-request
/// cached). [`Sequential`](Self::Sequential) asks a supporting provider or streamed decoder stack
/// to load→use→drop each heavy component or layer window in phase order so peak memory is bounded
/// to one working set instead of the sum. Advisory on providers that do not wire sequential
/// residency: they treat `Sequential` as `Resident`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OffloadPolicy {
    /// All components / layers co-resident for the whole generation (default).
    #[default]
    Resident,
    /// Load→use→drop each heavy component or layer window in phase order to bound peak memory.
    Sequential,
}

impl OffloadPolicy {
    /// Whether this policy requests sequential/streamed residency.
    pub const fn is_sequential(self) -> bool {
        matches!(self, Self::Sequential)
    }
}

/// Decoder-layer residency strategy (`SW-7428`, `OPT-1`), unified directly onto [`OffloadPolicy`].
pub type LayerResidency = OffloadPolicy;

/// What a sequential decoder-layer stream actually did — the shared loader-identity record
/// (`sc-18798`, `SW-7428`).
///
/// Counters are cumulative across forwards and shared with every clone of the `Arc`, so a caller
/// can snapshot before a pass and diff after. A resident model exposes `None` instead of a
/// zero-valued observation, distinguishing "no streaming loader exists" from "a streaming loader
/// ran over zero layers".
#[derive(Debug, Default)]
pub struct StreamObservation {
    layers_materialized: std::sync::atomic::AtomicUsize,
    view_drains: std::sync::atomic::AtomicUsize,
    passes: std::sync::atomic::AtomicUsize,
    layers_per_pass: std::sync::atomic::AtomicUsize,
}

impl StreamObservation {
    /// Layers materialized out of a streamed weight view and then dropped, over every forward so far.
    pub fn layers_materialized(&self) -> usize {
        self.layers_materialized
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Per-layer view/device drain calls — one per materialized layer when the stream is correct.
    /// A drain count below the materialization count means layers were built without releasing
    /// their backing tensors.
    pub fn view_drains(&self) -> usize {
        self.view_drains.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Completed stack passes.
    pub fn passes(&self) -> usize {
        self.passes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Layers the most recent completed pass covered.
    pub fn layers_in_last_pass(&self) -> usize {
        self.layers_per_pass
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record one materialized decoder layer.
    pub fn record_layer(&self) {
        self.layers_materialized
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record one per-layer weight-view drain / release.
    pub fn record_drain(&self) {
        self.view_drains
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record one completed stack pass covering `layers` layer visits.
    pub fn record_pass(&self, layers: usize) {
        self.passes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.layers_per_pass
            .store(layers, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mutation-sensitive identity for one filesystem entry or its resolved file target.
///
/// The source entry and target are intentionally separate. Hugging Face snapshots commonly expose
/// an extension-bearing symlink whose target is an extensionless blob; a streamed loader must keep
/// opening the source path (format dispatch depends on it) while detecting replacement of either the
/// link or the blob. `symlink_metadata` supplies the entry half and `metadata` the target half.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileStatFingerprint {
    pub size: u64,
    pub modified: Option<SystemTime>,
    pub is_symlink: bool,
    pub symlink_target: Option<PathBuf>,
    #[cfg(unix)]
    pub device: u64,
    #[cfg(unix)]
    pub inode: u64,
    #[cfg(unix)]
    pub changed_seconds: i64,
    #[cfg(unix)]
    pub changed_nanoseconds: i64,
    #[cfg(windows)]
    pub volume_serial_number: u64,
    #[cfg(windows)]
    pub file_id: [u8; 16],
    #[cfg(windows)]
    pub change_time: i64,
    #[cfg(not(any(unix, windows)))]
    pub created: Option<SystemTime>,
}

#[cfg(windows)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct WindowsFileStamp {
    volume_serial_number: u64,
    file_id: [u8; 16],
    change_time: i64,
}

#[cfg(windows)]
fn windows_path_stamp(path: &Path, follow: bool) -> std::io::Result<WindowsFileStamp> {
    use std::mem::{size_of, MaybeUninit};
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FileBasicInfo, FileIdInfo, GetFileInformationByHandleEx, FILE_BASIC_INFO,
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_ID_INFO, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    let mut flags = FILE_FLAG_BACKUP_SEMANTICS;
    if !follow {
        flags |= FILE_FLAG_OPEN_REPARSE_POINT;
    }
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        // Prepared pins validate replacement rather than locking it out.
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(flags)
        .open(path)?;
    let handle = file.as_raw_handle();
    let mut basic = MaybeUninit::<FILE_BASIC_INFO>::uninit();
    // SAFETY: `file` owns a valid handle and the output buffer has the exact Win32 structure size.
    let basic_ok = unsafe {
        GetFileInformationByHandleEx(
            handle,
            FileBasicInfo,
            basic.as_mut_ptr().cast(),
            size_of::<FILE_BASIC_INFO>() as u32,
        )
    };
    if basic_ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut id = MaybeUninit::<FILE_ID_INFO>::uninit();
    // SAFETY: same valid handle and exact output-buffer contract as above.
    let id_ok = unsafe {
        GetFileInformationByHandleEx(
            handle,
            FileIdInfo,
            id.as_mut_ptr().cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
    };
    if id_ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both successful calls initialized their complete output structures.
    let (basic, id) = unsafe { (basic.assume_init(), id.assume_init()) };
    Ok(WindowsFileStamp {
        volume_serial_number: id.VolumeSerialNumber,
        file_id: id.FileId.Identifier,
        change_time: basic.ChangeTime,
    })
}

/// The canonical object a path resolves to, plus that object's stat fingerprint.
///
/// A replacement-sensitive identity for a resolved file or directory when a full seal
/// is not wanted (a directory symlink, or a digest other than whole-file SHA-256). Two captures are
/// equal only when the path still resolves to the same, unmodified object.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedFileIdentity {
    pub canonical_path: PathBuf,
    pub fingerprint: FileStatFingerprint,
}

impl ResolvedFileIdentity {
    pub fn capture(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let canonical_path = std::fs::canonicalize(path)?;
        let fingerprint = stat_fingerprint(&canonical_path, true)?;
        Ok(Self {
            canonical_path,
            fingerprint,
        })
    }
}

/// Capture a mutation-sensitive stat fingerprint for `path` (`follow == false` inspects the symlink
/// entry itself; `follow == true` inspects the resolved target).
pub fn stat_fingerprint(path: &Path, follow: bool) -> std::io::Result<FileStatFingerprint> {
    let metadata = if follow {
        std::fs::metadata(path)?
    } else {
        std::fs::symlink_metadata(path)?
    };
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    #[cfg(windows)]
    let windows_stamp = windows_path_stamp(path, follow)?;
    let is_symlink = !follow && metadata.file_type().is_symlink();
    Ok(FileStatFingerprint {
        size: metadata.len(),
        modified: metadata.modified().ok(),
        is_symlink,
        symlink_target: is_symlink.then(|| std::fs::read_link(path)).transpose()?,
        #[cfg(unix)]
        device: metadata.dev(),
        #[cfg(unix)]
        inode: metadata.ino(),
        #[cfg(unix)]
        changed_seconds: metadata.ctime(),
        #[cfg(unix)]
        changed_nanoseconds: metadata.ctime_nsec(),
        #[cfg(windows)]
        volume_serial_number: windows_stamp.volume_serial_number,
        #[cfg(windows)]
        file_id: windows_stamp.file_id,
        #[cfg(windows)]
        change_time: windows_stamp.change_time,
        #[cfg(not(any(unix, windows)))]
        created: metadata.created().ok(),
    })
}

/// Replacement-sensitive identity for one lexical parent component.
///
/// Unlike [`FileStatFingerprint`], this intentionally omits directory size/timestamps: ordinary
/// sibling creation must not invalidate a model token. Device + inode detect persistent directory
/// or symlink replacement on Unix, while the explicit link target detects a persistent retarget.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PathComponentFingerprint {
    pub path: PathBuf,
    pub is_symlink: bool,
    pub symlink_target: Option<PathBuf>,
    #[cfg(unix)]
    pub device: u64,
    #[cfg(unix)]
    pub inode: u64,
    #[cfg(windows)]
    pub volume_serial_number: u64,
    #[cfg(windows)]
    pub file_id: [u8; 16],
    #[cfg(not(any(unix, windows)))]
    pub created: Option<SystemTime>,
}

/// Capture replacement-sensitive fingerprints for every lexical ancestor component of `path`.
pub fn path_component_fingerprints(path: &Path) -> std::io::Result<Vec<PathComponentFingerprint>> {
    let mut parents: Vec<PathBuf> = path
        .ancestors()
        .skip(1)
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .collect();
    parents.reverse();
    parents
        .into_iter()
        .map(|parent| {
            let metadata = std::fs::symlink_metadata(&parent)?;
            #[cfg(unix)]
            use std::os::unix::fs::MetadataExt;
            #[cfg(windows)]
            let windows_stamp = windows_path_stamp(&parent, false)?;
            let is_symlink = metadata.file_type().is_symlink();
            Ok(PathComponentFingerprint {
                path: parent.clone(),
                is_symlink,
                symlink_target: is_symlink
                    .then(|| std::fs::read_link(&parent))
                    .transpose()?,
                #[cfg(unix)]
                device: metadata.dev(),
                #[cfg(unix)]
                inode: metadata.ino(),
                #[cfg(windows)]
                volume_serial_number: windows_stamp.volume_serial_number,
                #[cfg(windows)]
                file_id: windows_stamp.file_id,
                #[cfg(not(any(unix, windows)))]
                created: metadata.created().ok(),
            })
        })
        .collect()
}
