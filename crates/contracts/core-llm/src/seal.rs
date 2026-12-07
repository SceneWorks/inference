//! Portable source pins (`SourceSeal` / `PreparedSourcePins`), proven-digest memoization,
//! single-flight acquisition, and sealed reads (XL-2 axis 5).
//!
//! This module is the single dependency-neutral owner of artifact seal acquisition, memoization,
//! concurrent deduplication, persisted digest storage, attestations, and stat/SHA-256
//! verification across both `core-llm` (`LoadSpec`) and `gen-core` (`ArtifactSeal` /
//! `PreparedFilePins`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use load_progress::{LoadActivityPhase, LoadActivityScope};
use sha2::{Digest, Sha256};

use crate::cancel::CancelFlag;
use crate::error::{Error, Result};
use crate::source::{
    path_component_fingerprints, stat_fingerprint, FileStatFingerprint, PathComponentFingerprint,
};

thread_local! {
    static THREAD_FULL_HASH_WORK: Cell<usize> = const { Cell::new(0) };
    static THREAD_HASH_BYTES_READ: Cell<usize> = const { Cell::new(0) };
}

/// Current-thread full-content hash count for regression tests proving a path avoids rehashing.
#[doc(hidden)]
pub fn test_full_hash_work_count() -> usize {
    THREAD_FULL_HASH_WORK.with(Cell::get)
}

#[doc(hidden)]
pub fn record_full_hash_work() {
    THREAD_FULL_HASH_WORK.with(|work| work.set(work.get() + 1));
}

#[doc(hidden)]
pub fn test_hash_bytes_read() -> usize {
    THREAD_HASH_BYTES_READ.with(Cell::get)
}

/// What work an artifact-seal observation actually represents. Metadata is not a content read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactSealAcquisition {
    Metadata,
    ColdContentRead,
    MemoryMemo,
    PersistedMemo,
    DriftAudit,
    /// A caller-supplied digest, or a producer's identity attestation, whose bound target identity
    /// matched at pin time (sc-26691).
    Attested,
    /// A seal carried across a hard link this seal itself created (sc-26691).
    Relinked,
}

/// Completing a read does not authorize a seal; only `Acquired` follows identity validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactSealProgressState {
    Reading,
    ReadComplete,
    Acquired,
    Canceled,
    Failed,
}

/// Observational source work, never an authorization token or an estimated fraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactSealProgress {
    pub loader_path: PathBuf,
    pub acquisition: ArtifactSealAcquisition,
    pub state: ArtifactSealProgressState,
    /// Actual bytes fed to SHA-256 in this read; memo acquisition always reports zero.
    pub hashed_bytes: u64,
    /// Declared file size at capture/open, not a cap on actual reads. Unknown before metadata.
    pub source_bytes: Option<u64>,
}

#[doc(hidden)]
pub fn seal_progress(
    path: &Path,
    acquisition: ArtifactSealAcquisition,
    state: ArtifactSealProgressState,
    hashed_bytes: u64,
    source_bytes: Option<u64>,
) -> ArtifactSealProgress {
    ArtifactSealProgress {
        loader_path: path.to_path_buf(),
        acquisition,
        state,
        hashed_bytes,
        source_bytes,
    }
}

#[derive(Debug)]
struct SourceSealInner {
    loader_path: PathBuf,
    canonical_target_path: PathBuf,
    path_component_fingerprints: Vec<PathComponentFingerprint>,
    entry_fingerprint: FileStatFingerprint,
    target_fingerprint: FileStatFingerprint,
    sha256: Option<[u8; 32]>,
    hash_work: AtomicUsize,
}

impl PartialEq for SourceSealInner {
    fn eq(&self, other: &Self) -> bool {
        // Work probes are test instrumentation, never artifact identity.
        self.loader_path == other.loader_path
            && self.canonical_target_path == other.canonical_target_path
            && self.path_component_fingerprints == other.path_component_fingerprints
            && self.entry_fingerprint == other.entry_fingerprint
            && self.target_fingerprint == other.target_fingerprint
            && self.sha256 == other.sha256
    }
}

impl Eq for SourceSealInner {}

impl std::hash::Hash for SourceSealInner {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.loader_path.hash(state);
        self.canonical_target_path.hash(state);
        self.path_component_fingerprints.hash(state);
        self.entry_fingerprint.hash(state);
        self.target_fingerprint.hash(state);
        self.sha256.hash(state);
    }
}

/// Exact `ArcInner<SourceSealInner>` allocation layout size for Apple bounded-memory accounting.
#[doc(hidden)]
pub fn source_seal_arc_layout_bytes() -> Option<u64> {
    std::alloc::Layout::new::<[AtomicUsize; 2]>()
        .extend(std::alloc::Layout::new::<SourceSealInner>())
        .ok()
        .map(|(layout, _)| layout.pad_to_align().size() as u64)
}

/// A portable single-file source pin carrying lexical path, parent-chain fingerprints, no-follow
/// entry fingerprint, canonical target + fingerprint, and optional full-content SHA-256 digest.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceSeal(Arc<SourceSealInner>);

/// Alias matching `gen_core::ArtifactSeal` terminology for consumers importing from `core_llm`.
pub type ArtifactSeal = SourceSeal;

/// Everything [`SourceSeal::ensure_unchanged`] compares, captured before the content read.
///
/// Deliberately the WHOLE of the seal's own "unchanged" predicate — lexical path, every parent
/// component's fingerprint, the no-follow entry, the resolution, and the resolved target — not a
/// subset. Two pins agreeing on all of it are, by the seal's own definition, pins of the same
/// unmutated object, which is what makes reusing a digest between them sound rather than merely
/// convenient.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SealIdentity {
    pub loader_path: PathBuf,
    pub canonical_target_path: PathBuf,
    pub path_component_fingerprints: Vec<PathComponentFingerprint>,
    pub entry_fingerprint: FileStatFingerprint,
    pub target_fingerprint: FileStatFingerprint,
}

/// Digests already proven for an exact [`SealIdentity`], reused for the life of the process.
static PROVEN_DIGESTS: OnceLock<Mutex<HashMap<SealIdentity, ProvenContent>>> = OnceLock::new();

/// What the memo proved for one exact [`SealIdentity`].
///
/// `ProducerIdentity` records an [`ArtifactIdentityAttestation`] redeemed for that identity: the
/// host vouched that it wrote these bytes and that the file has not changed since its writer
/// closed. It authorizes exactly what a digest entry does — this identity, nothing else — but
/// yields a seal that carries no content digest.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProvenContent {
    Sha256([u8; 32]),
    ProducerIdentity,
}

impl ProvenContent {
    pub fn digest(self) -> Option<[u8; 32]> {
        match self {
            Self::Sha256(digest) => Some(digest),
            Self::ProducerIdentity => None,
        }
    }

    fn of(digest: Option<[u8; 32]>) -> Self {
        digest.map_or(Self::ProducerIdentity, Self::Sha256)
    }
}

/// Persisted body of a [`ProvenContent::ProducerIdentity`] entry. Never 64 hex digits, so an
/// older reader treats it as a miss and re-hashes the file.
const PRODUCER_IDENTITY_ENTRY: &str = "producer-identity-v1";

/// Bound on retained digests. Keyed per file identity, so the live set is the number of distinct
/// weight files a process touches. Clearing wholesale at the bound costs a re-hash on the next
/// acquisition of an evicted file.
const PROVEN_DIGEST_CAPACITY: usize = 1024;

fn proven_digests() -> &'static Mutex<HashMap<SealIdentity, ProvenContent>> {
    PROVEN_DIGESTS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[doc(hidden)]
pub fn proven_digest(identity: &SealIdentity) -> Option<ProvenContent> {
    proven_digests()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(identity)
        .copied()
}

#[doc(hidden)]
pub fn remember_proven_digest(identity: SealIdentity, proven: ProvenContent) {
    let mut digests = proven_digests()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if digests.len() >= PROVEN_DIGEST_CAPACITY {
        digests.clear();
    }
    digests.insert(identity, proven);
}

/// Consumer-chosen directory that carries [`PROVEN_DIGESTS`] across process restarts.
static PROVEN_DIGEST_STORE: OnceLock<PathBuf> = OnceLock::new();

/// Version prefix for the persisted key. Bump it if [`SealIdentity`]'s fields change meaning;
/// older entries then simply miss.
const PROVEN_DIGEST_STORE_KEY_VERSION: &str = "artifact-seal-identity-v2";

#[doc(hidden)]
pub fn proven_digest_store_entry(store: &Path, identity: &SealIdentity, volume: &[u8]) -> PathBuf {
    // `Debug` renders every identity field, escaping paths, so equal renderings mean equal
    // identities. A future std rendering change can only turn hits into misses.
    let key = Sha256::digest(format!(
        "{PROVEN_DIGEST_STORE_KEY_VERSION}\n{}\n{identity:?}",
        hex_lower(volume)
    ));
    store.join(hex_lower(&key))
}

fn stored_proven_digest(entry: &Path) -> Option<ProvenContent> {
    let text = std::fs::read_to_string(entry).ok()?;
    let text = text.trim();
    if text == PRODUCER_IDENTITY_ENTRY {
        return Some(ProvenContent::ProducerIdentity);
    }
    parse_hex_digest(text).map(ProvenContent::Sha256)
}

fn store_proven_digest(entry: &Path, proven: ProvenContent) {
    if entry
        .parent()
        .is_none_or(|store| std::fs::create_dir_all(store).is_err())
    {
        return;
    }
    // Write-then-rename so a concurrent reader in another worker never sees a torn entry.
    let staging = entry.with_extension(format!("tmp-{}", std::process::id()));
    let body = match proven {
        ProvenContent::Sha256(digest) => hex_lower(&digest),
        ProvenContent::ProducerIdentity => PRODUCER_IDENTITY_ENTRY.to_owned(),
    };
    if std::fs::write(&staging, body).is_err() || std::fs::rename(&staging, entry).is_err() {
        let _ = std::fs::remove_file(&staging);
    }
}

/// Stable identity of the volume holding `path`, or `None` when the platform cannot supply one.
///
/// macOS: the volume UUID of the mount containing `path`. Other Unix: the filesystem id from
/// `statvfs`, which ext4/btrfs/xfs derive from the superblock UUID; a zero id (tmpfs and other
/// synthetic filesystems) counts as unavailable. Windows: the volume serial number is already part
/// of every [`FileStatFingerprint`], so the identity itself carries the volume.
#[cfg(target_os = "macos")]
#[doc(hidden)]
pub fn volume_identity(path: &Path) -> Option<Vec<u8>> {
    use std::ffi::{CStr, CString};
    use std::mem::{size_of, MaybeUninit};
    use std::os::unix::ffi::OsStrExt;

    let path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut fs = MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `fs` is an output buffer of the exact libc type.
    if unsafe { libc::statfs(path.as_ptr(), fs.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: a successful `statfs` initialized the whole structure.
    let fs = unsafe { fs.assume_init() };
    // SAFETY: `f_mntonname` is a NUL-terminated C string inside `fs`.
    let mount = unsafe { CStr::from_ptr(fs.f_mntonname.as_ptr()) };

    // Volume attributes are only reported for the mount point itself.
    let mut request = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: 0,
        volattr: libc::ATTR_VOL_INFO | libc::ATTR_VOL_UUID,
        dirattr: 0,
        fileattr: 0,
        forkattr: 0,
    };
    #[repr(C, packed(4))]
    struct VolumeUuidReply {
        length: u32,
        uuid: [u8; 16],
    }
    let mut reply = VolumeUuidReply {
        length: 0,
        uuid: [0; 16],
    };
    // SAFETY: valid C path, request, and a reply buffer whose size is passed alongside it.
    let status = unsafe {
        libc::getattrlist(
            mount.as_ptr(),
            (&mut request as *mut libc::attrlist).cast(),
            (&mut reply as *mut VolumeUuidReply).cast(),
            size_of::<VolumeUuidReply>(),
            0,
        )
    };
    let uuid = reply.uuid;
    (status == 0 && uuid != [0; 16]).then(|| uuid.to_vec())
}

#[cfg(all(unix, not(target_os = "macos")))]
#[doc(hidden)]
pub fn volume_identity(path: &Path) -> Option<Vec<u8>> {
    use std::ffi::CString;
    use std::mem::MaybeUninit;
    use std::os::unix::ffi::OsStrExt;

    let path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut fs = MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `fs` is an output buffer of the exact libc type.
    if unsafe { libc::statvfs(path.as_ptr(), fs.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: a successful `statvfs` initialized the whole structure.
    let fsid = unsafe { fs.assume_init() }.f_fsid;
    // `f_fsid` is `c_ulong`: `u64` on 64-bit targets, narrower elsewhere.
    #[allow(clippy::useless_conversion)]
    let fsid = u64::from(fsid);
    (fsid != 0).then(|| fsid.to_le_bytes().to_vec())
}

#[cfg(windows)]
#[doc(hidden)]
pub fn volume_identity(_path: &Path) -> Option<Vec<u8>> {
    Some(Vec::new())
}

#[cfg(not(any(unix, windows)))]
#[doc(hidden)]
pub fn volume_identity(_path: &Path) -> Option<Vec<u8>> {
    None
}

/// Drop this process's in-memory digests for `path`, as a worker restart would.
#[doc(hidden)]
pub fn forget_proven_digests_for(path: &Path) {
    proven_digests()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|identity, _| identity.loader_path != path);
}

/// Per-key mutual exclusion for expensive one-time work such as a full-content hash.
///
/// Callers that memoize a result per key claim the key, re-check their memo, and only then do the
/// work, so concurrent first uses of one key do the work once instead of once per caller. The
/// [`SingleFlightGuard`] releases the key on every exit path, including unwinding, so a caller
/// that fails or panics while holding it never strands the callers waiting on it.
pub struct SingleFlight<K> {
    busy: Mutex<HashSet<K>>,
    released: Condvar,
}

/// Holds one key of a [`SingleFlight`] until dropped.
pub struct SingleFlightGuard<'a, K: Eq + std::hash::Hash> {
    flight: &'a SingleFlight<K>,
    key: Option<K>,
}

/// Longest a waiter sleeps before re-running its cancellation check.
const SINGLE_FLIGHT_WAIT_SLICE: Duration = Duration::from_millis(50);

impl<K: Eq + std::hash::Hash + Clone> Default for SingleFlight<K> {
    fn default() -> Self {
        Self {
            busy: Mutex::new(HashSet::new()),
            released: Condvar::new(),
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone> SingleFlight<K> {
    /// Block until no other caller holds `key`, then hold it until the returned guard drops.
    ///
    /// `check` runs between bounded waits, so a cancelled caller stops waiting with its error.
    pub fn claim(
        &self,
        key: K,
        check: impl FnMut() -> Result<()>,
    ) -> Result<SingleFlightGuard<'_, K>> {
        self.claim_with(key, check)
    }

    /// Error-generic counterpart to [`Self::claim`] for sibling contract layers.
    #[doc(hidden)]
    pub fn claim_with<E>(
        &self,
        key: K,
        mut check: impl FnMut() -> std::result::Result<(), E>,
    ) -> std::result::Result<SingleFlightGuard<'_, K>, E> {
        loop {
            {
                let busy = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
                let mut busy = busy;
                if busy.insert(key.clone()) {
                    return Ok(SingleFlightGuard {
                        flight: self,
                        key: Some(key),
                    });
                }
                let _ = self
                    .released
                    .wait_timeout(busy, SINGLE_FLIGHT_WAIT_SLICE)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            check()?;
        }
    }
}

impl<K: Eq + std::hash::Hash> Drop for SingleFlightGuard<'_, K> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            self.flight
                .busy
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&key);
        }
        self.flight.released.notify_all();
    }
}

static CLAIM_ATTEMPT_TRACKERS: AtomicUsize = AtomicUsize::new(0);

fn claim_attempts_store() -> &'static Mutex<Vec<PathBuf>> {
    static ATTEMPTS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    ATTEMPTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn record_seal_claim_attempt(path: &Path) {
    if CLAIM_ATTEMPT_TRACKERS.load(Ordering::Acquire) > 0 {
        claim_attempts_store()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(path.to_path_buf());
    }
}

/// Scoped test probe recording loader paths that reached `seal_flights().claim(...)`.
#[doc(hidden)]
pub struct SealClaimProbeGuard {
    _private: (),
}

impl SealClaimProbeGuard {
    pub fn activate() -> Self {
        CLAIM_ATTEMPT_TRACKERS.fetch_add(1, Ordering::AcqRel);
        Self { _private: () }
    }

    pub fn count_for(&self, path: &Path) -> usize {
        claim_attempts_store()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|recorded| **recorded == path)
            .count()
    }
}

impl Drop for SealClaimProbeGuard {
    fn drop(&mut self) {
        if CLAIM_ATTEMPT_TRACKERS.fetch_sub(1, Ordering::AcqRel) == 1 {
            claim_attempts_store()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
        }
    }
}

/// Seal identities whose cold content read is in progress; see [`SingleFlight`].
#[doc(hidden)]
pub fn seal_flights() -> &'static SingleFlight<SealIdentity> {
    static FLIGHTS: OnceLock<SingleFlight<SealIdentity>> = OnceLock::new();
    FLIGHTS.get_or_init(SingleFlight::default)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn parse_hex_digest(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 || !text.is_ascii() {
        return None;
    }
    let mut digest = [0_u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

/// A SHA-256 the caller already proved for one file, bound to that file's resolved-target identity
/// at the moment of proof (sc-26691).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactDigestAttestation {
    target_fingerprint: FileStatFingerprint,
    sha256: [u8; 32],
}

impl ArtifactDigestAttestation {
    /// Bind `sha256` to `path`'s resolved-target identity as it is right now.
    pub fn capture(path: impl AsRef<Path>, sha256: [u8; 32]) -> Result<Self> {
        let target_fingerprint = stat_fingerprint(path.as_ref(), true)?;
        if target_fingerprint.is_symlink || !std::fs::metadata(path.as_ref())?.is_file() {
            return Err(Error::Msg(format!(
                "attested weights source is not a regular file: {}",
                path.as_ref().display()
            )));
        }
        Ok(Self {
            target_fingerprint,
            sha256,
        })
    }

    pub fn target_fingerprint(&self) -> &FileStatFingerprint {
        &self.target_fingerprint
    }

    pub fn content_sha256(&self) -> &[u8; 32] {
        &self.sha256
    }
}

/// A host's statement that IT wrote one file, bound to that file's resolved-target identity the
/// moment its writer closed: the no-hash counterpart of [`ArtifactDigestAttestation`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactIdentityAttestation {
    target_fingerprint: FileStatFingerprint,
}

impl ArtifactIdentityAttestation {
    /// Bind the producer's authorship to `path`'s resolved-target identity as it is right now.
    pub fn capture(path: impl AsRef<Path>) -> Result<Self> {
        let target_fingerprint = stat_fingerprint(path.as_ref(), true)?;
        if target_fingerprint.is_symlink || !std::fs::metadata(path.as_ref())?.is_file() {
            return Err(Error::Msg(format!(
                "attested weights source is not a regular file: {}",
                path.as_ref().display()
            )));
        }
        Ok(Self { target_fingerprint })
    }

    #[doc(hidden)]
    pub fn from_fingerprint(target_fingerprint: FileStatFingerprint) -> Self {
        Self { target_fingerprint }
    }

    pub fn target_fingerprint(&self) -> &FileStatFingerprint {
        &self.target_fingerprint
    }
}

/// `fingerprint` with the fields a new hard link legitimately moves (Windows ChangeTime, Unix ctime)
/// cleared. Every other field — size, mtime, file id/inode, volume/device — must still agree.
fn without_change_time(fingerprint: &FileStatFingerprint) -> FileStatFingerprint {
    #[allow(unused_mut)]
    let mut fingerprint = fingerprint.clone();
    #[cfg(unix)]
    {
        fingerprint.changed_seconds = 0;
        fingerprint.changed_nanoseconds = 0;
    }
    #[cfg(windows)]
    {
        fingerprint.change_time = 0;
    }
    fingerprint
}

#[cfg(unix)]
fn same_file_object(left: &FileStatFingerprint, right: &FileStatFingerprint) -> bool {
    left.device == right.device && left.inode == right.inode
}

#[cfg(windows)]
fn same_file_object(left: &FileStatFingerprint, right: &FileStatFingerprint) -> bool {
    left.volume_serial_number == right.volume_serial_number && left.file_id == right.file_id
}

#[cfg(not(any(unix, windows)))]
fn same_file_object(_left: &FileStatFingerprint, _right: &FileStatFingerprint) -> bool {
    false
}

impl SourceSeal {
    /// Construct a seal from pre-captured parts (e.g., lossless conversion without re-hashing).
    pub fn from_parts(
        loader_path: PathBuf,
        canonical_target_path: PathBuf,
        path_component_fingerprints: Vec<PathComponentFingerprint>,
        entry_fingerprint: FileStatFingerprint,
        target_fingerprint: FileStatFingerprint,
        sha256: Option<[u8; 32]>,
    ) -> Self {
        Self(Arc::new(SourceSealInner {
            loader_path,
            canonical_target_path,
            path_component_fingerprints,
            entry_fingerprint,
            target_fingerprint,
            sha256,
            hash_work: AtomicUsize::new(0),
        }))
    }

    fn with_sha256(&self, sha256: Option<[u8; 32]>) -> Self {
        Self(Arc::new(SourceSealInner {
            loader_path: self.0.loader_path.clone(),
            canonical_target_path: self.0.canonical_target_path.clone(),
            path_component_fingerprints: self.0.path_component_fingerprints.clone(),
            entry_fingerprint: self.0.entry_fingerprint.clone(),
            target_fingerprint: self.0.target_fingerprint.clone(),
            sha256,
            hash_work: AtomicUsize::new(self.0.hash_work.load(Ordering::Relaxed)),
        }))
    }

    /// Persist proven seal digests under `dir` for the rest of this process (first call wins).
    ///
    /// Store failures are never errors: an unreadable or unwritable store only costs the full read
    /// that pinning performs without one.
    pub fn persist_proven_digests_in(dir: impl Into<PathBuf>) {
        let _ = PROVEN_DIGEST_STORE.set(dir.into());
    }

    /// Pin a local file by capturing its full replacement-sensitive identity and full-content
    /// SHA-256 digest, reusing the process-wide memo and deduplicating concurrent first pins.
    pub fn pin(path: impl AsRef<Path>) -> Result<Self> {
        Self::pin_with_cancel(path, None)
    }

    /// Pin a local file with cooperative cancellation polled during metadata checks and SHA-256
    /// hashing, reusing the process-wide memo and single-flight deduplication.
    pub fn pin_with_cancel(path: impl AsRef<Path>, cancel: Option<&CancelFlag>) -> Result<Self> {
        Self::pin_with_check(path, || {
            if let Some(flag) = cancel {
                flag.check()?;
            }
            Ok(())
        })
    }

    /// Return a seal with a content digest, including when a producer previously
    /// attested only the file identity. A digest-required reader shares the normal
    /// single-flight, drift checks, cancellation and persisted digest cache.
    pub(crate) fn pin_content(path: &Path, cancel: Option<&CancelFlag>) -> Result<Self> {
        let seal = Self::pin_with_cancel(path, cancel)?;
        if seal.content_sha256().is_some() {
            return Ok(seal);
        }
        Self::pin_matching_content(
            path,
            PROVEN_DIGEST_STORE.get().map(PathBuf::as_path),
            true,
            &mut || cancel.map_or(Ok(()), CancelFlag::check),
            &mut |_| {},
            &is_core_canceled,
        )
    }

    /// Pin the same immutable source identity with cooperative cancellation/progress checks.
    pub fn pin_with_check(
        path: impl AsRef<Path>,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        Self::pin_with_progress(path, &mut check, |_| {})
    }

    /// Acquire the same seal with typed, truthful work observations.
    pub fn pin_with_progress(
        path: impl AsRef<Path>,
        mut check: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(&ArtifactSealProgress),
    ) -> Result<Self> {
        Self::pin_with_progress_err(path.as_ref(), &mut check, &mut observe, is_core_canceled)
    }

    #[doc(hidden)]
    pub fn pin_with_progress_err<E>(
        path: &Path,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: impl Fn(&E) -> bool,
    ) -> std::result::Result<Self, E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        let checking = LoadActivityScope::file(LoadActivityPhase::Checking, path, None);
        checking.checked(0, Some(1));
        let loader_path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let mut last = seal_progress(
            &loader_path,
            ArtifactSealAcquisition::Metadata,
            ArtifactSealProgressState::Reading,
            0,
            None,
        );
        let result = {
            let mut record = |progress: &ArtifactSealProgress| {
                last = progress.clone();
                observe(progress);
            };
            Self::pin_with_store_and_check_err(
                path,
                PROVEN_DIGEST_STORE.get().map(PathBuf::as_path),
                check,
                &mut record,
                &is_canceled,
            )
        };
        if let Err(error) = &result {
            let state = if is_canceled(error) {
                ArtifactSealProgressState::Canceled
            } else {
                ArtifactSealProgressState::Failed
            };
            if last.state != state {
                last.state = state;
                observe(&last);
            }
        }
        if result.is_ok() {
            checking.checked(1, Some(1));
        }
        result
    }

    #[doc(hidden)]
    pub fn pin_with_store(path: &Path, store: Option<&Path>) -> Result<Self> {
        Self::pin_with_store_and_check_err(
            path,
            store,
            &mut || Ok(()),
            &mut |_| {},
            &is_core_canceled,
        )
    }

    /// Capture and self-verify every identity field of `path` without reading its content. The
    /// returned seal carries no digest and must never escape before its content is proven.
    #[doc(hidden)]
    pub fn capture_identity(path: &Path) -> Result<Self> {
        let loader_path = std::path::absolute(path)?;
        let canonical_target_path = std::fs::canonicalize(&loader_path)?;
        let path_component_fingerprints = path_component_fingerprints(&loader_path)?;
        let entry_fingerprint = stat_fingerprint(&loader_path, false)?;
        let target_fingerprint = stat_fingerprint(&loader_path, true)?;
        if target_fingerprint.is_symlink || !std::fs::metadata(&loader_path)?.is_file() {
            return Err(Error::Msg(format!(
                "weights source is not a regular file: {}",
                loader_path.display()
            )));
        }
        let pinned = Self::from_parts(
            loader_path,
            canonical_target_path,
            path_component_fingerprints,
            entry_fingerprint,
            target_fingerprint,
            None,
        );
        // Prove the entry, parent chain, resolution, and target still agree after the multi-stat
        // capture. This closes persistent changes during pin construction itself.
        pinned.ensure_unchanged()?;
        Ok(pinned)
    }

    #[doc(hidden)]
    pub fn seal_identity(&self) -> SealIdentity {
        SealIdentity {
            loader_path: self.0.loader_path.clone(),
            canonical_target_path: self.0.canonical_target_path.clone(),
            path_component_fingerprints: self.0.path_component_fingerprints.clone(),
            entry_fingerprint: self.0.entry_fingerprint.clone(),
            target_fingerprint: self.0.target_fingerprint.clone(),
        }
    }

    /// Record a digest proven for this seal's exact identity in the process memo and, when one is
    /// configured, the persisted store — the same two places a cold read records it.
    fn remember_digest(&self, store: Option<&Path>, proven: ProvenContent) {
        let identity = self.seal_identity();
        if let Some(entry) = store.and_then(|store| {
            let volume = volume_identity(&self.0.canonical_target_path)?;
            Some(proven_digest_store_entry(store, &identity, &volume))
        }) {
            store_proven_digest(&entry, proven);
        }
        remember_proven_digest(identity, proven);
    }

    /// [`Self::pin`] for a file whose digest the caller already proved.
    pub fn pin_attested(
        path: impl AsRef<Path>,
        attestation: &ArtifactDigestAttestation,
    ) -> Result<Self> {
        Self::pin_attested_with_progress(path, attestation, || Ok(()), |_| {})
    }

    /// Checked, observed form of [`Self::pin_attested`]. A redeemed attestation reports
    /// [`ArtifactSealAcquisition::Attested`] with zero hashed bytes.
    pub fn pin_attested_with_progress(
        path: impl AsRef<Path>,
        attestation: &ArtifactDigestAttestation,
        mut check: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(&ArtifactSealProgress),
    ) -> Result<Self> {
        Self::pin_attested_with_progress_err(
            path.as_ref(),
            attestation,
            &mut check,
            &mut observe,
            is_core_canceled,
        )
    }

    #[doc(hidden)]
    pub fn pin_attested_with_progress_err<E>(
        path: &Path,
        attestation: &ArtifactDigestAttestation,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: impl Fn(&E) -> bool,
    ) -> std::result::Result<Self, E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        check()?;
        let pinned = Self::capture_identity(path).map_err(E::from)?;
        check()?;
        if pinned.0.target_fingerprint == attestation.target_fingerprint {
            pinned.remember_digest(
                PROVEN_DIGEST_STORE.get().map(PathBuf::as_path),
                ProvenContent::Sha256(attestation.sha256),
            );
            observe(&seal_progress(
                &pinned.0.loader_path,
                ArtifactSealAcquisition::Attested,
                ArtifactSealProgressState::Acquired,
                0,
                Some(pinned.0.target_fingerprint.size),
            ));
            return Ok(pinned.with_sha256(Some(attestation.sha256)));
        }
        Self::pin_with_progress_err(path, check, observe, is_canceled)
    }

    /// Seal a file its host produced, by identity alone (see [`ArtifactIdentityAttestation`]).
    pub fn pin_identity_attested(
        path: impl AsRef<Path>,
        attestation: &ArtifactIdentityAttestation,
    ) -> Result<Self> {
        Self::pin_identity_attested_with_progress(path, attestation, || Ok(()), |_| {})
    }

    /// Checked, observed form of [`Self::pin_identity_attested`]. A redeemed attestation reports
    /// [`ArtifactSealAcquisition::Attested`] with zero hashed bytes.
    pub fn pin_identity_attested_with_progress(
        path: impl AsRef<Path>,
        attestation: &ArtifactIdentityAttestation,
        mut check: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(&ArtifactSealProgress),
    ) -> Result<Self> {
        Self::pin_identity_attested_with_progress_err(
            path.as_ref(),
            attestation,
            &mut check,
            &mut observe,
            is_core_canceled,
        )
    }

    #[doc(hidden)]
    pub fn pin_identity_attested_with_progress_err<E>(
        path: &Path,
        attestation: &ArtifactIdentityAttestation,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: impl Fn(&E) -> bool,
    ) -> std::result::Result<Self, E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        check()?;
        let pinned = Self::capture_identity(path).map_err(E::from)?;
        check()?;
        if pinned.0.target_fingerprint == attestation.target_fingerprint {
            pinned.remember_digest(
                PROVEN_DIGEST_STORE.get().map(PathBuf::as_path),
                ProvenContent::ProducerIdentity,
            );
            observe(&seal_progress(
                &pinned.0.loader_path,
                ArtifactSealAcquisition::Attested,
                ArtifactSealProgressState::Acquired,
                0,
                Some(pinned.0.target_fingerprint.size),
            ));
            return Ok(pinned);
        }
        Self::pin_with_progress_err(path, check, observe, is_canceled)
    }

    /// Create a hard link to this seal's target at `link` and return the seal re-captured after it,
    /// carrying the SAME digest without re-reading content (sc-26691).
    pub fn hard_link_with_check(
        &self,
        link: impl AsRef<Path>,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        self.hard_link_with_check_err(link.as_ref(), &mut check)
    }

    #[doc(hidden)]
    pub fn hard_link_with_check_err<E>(
        &self,
        link: &Path,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
    ) -> std::result::Result<Self, E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        let changed = || {
            E::from(Error::Unsupported(format!(
                "pinned weights changed while being hard-linked: {}",
                self.0.loader_path.display()
            )))
        };
        check()?;
        self.ensure_unchanged().map_err(E::from)?;
        // Bracket open: the last full-identity proof before the link.
        if stat_fingerprint(&self.0.loader_path, true).map_err(E::from)?
            != self.0.target_fingerprint
            || stat_fingerprint(&self.0.loader_path, false).map_err(E::from)?
                != self.0.entry_fingerprint
        {
            return Err(changed());
        }
        std::fs::hard_link(&self.0.canonical_target_path, link).map_err(E::from)?;
        // Bracket close: the first stats after the link; only the change time may have moved.
        let target_after = stat_fingerprint(&self.0.loader_path, true).map_err(E::from)?;
        let entry_after = stat_fingerprint(&self.0.loader_path, false).map_err(E::from)?;
        if without_change_time(&target_after) != without_change_time(&self.0.target_fingerprint)
            || without_change_time(&entry_after) != without_change_time(&self.0.entry_fingerprint)
        {
            return Err(changed());
        }
        let relinked = Self::capture_identity(&self.0.loader_path).map_err(E::from)?;
        let linked = stat_fingerprint(link, false).map_err(E::from)?;
        // From here on the full identity, change time included, must equal the bracket-close one.
        let unchanged_but_for_the_link = relinked.0.loader_path == self.0.loader_path
            && relinked.0.canonical_target_path == self.0.canonical_target_path
            && relinked.0.path_component_fingerprints == self.0.path_component_fingerprints
            && relinked.0.entry_fingerprint == entry_after
            && relinked.0.target_fingerprint == target_after
            && !linked.is_symlink
            && same_file_object(&linked, &relinked.0.target_fingerprint)
            && linked == target_after;
        if !unchanged_but_for_the_link {
            return Err(changed());
        }
        check()?;
        relinked.remember_digest(
            PROVEN_DIGEST_STORE.get().map(PathBuf::as_path),
            ProvenContent::of(self.0.sha256),
        );
        Ok(relinked.with_sha256(self.0.sha256))
    }

    #[doc(hidden)]
    pub fn pin_with_store_and_check_err<E>(
        path: &Path,
        store: Option<&Path>,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: &impl Fn(&E) -> bool,
    ) -> std::result::Result<Self, E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        Self::pin_matching_content(path, store, false, check, observe, is_canceled)
    }

    fn pin_matching_content<E>(
        path: &Path,
        store: Option<&Path>,
        require_sha256: bool,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: &impl Fn(&E) -> bool,
    ) -> std::result::Result<Self, E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        let (pinned, identity, _flight) = loop {
            check()?;
            let pinned = Self::capture_identity(path).map_err(E::from)?;
            check()?;
            // Only AFTER `capture_identity`'s self-verification is the identity worth trusting as a
            // memo key: the lookup below is allowed to stand in for the content read precisely
            // because everything it compares has just been re-verified against the filesystem.
            let identity = pinned.seal_identity();
            record_seal_claim_attempt(&pinned.0.loader_path);
            // Concurrent first pins of one identity read it once: later callers wait here and then
            // hit the memo the first caller filled.
            let flight = seal_flights().claim_with(identity.clone(), &mut *check)?;
            // A waiter may have blocked for a whole content read, so the identity it captured
            // before waiting must be proven again before the memo may stand in for its content:
            // a file replaced or rewritten meanwhile is re-captured (and re-read) instead.
            if pinned.ensure_unchanged().is_ok() {
                break (pinned, identity, flight);
            }
        };
        let sufficient = |proven: &ProvenContent| !require_sha256 || proven.digest().is_some();
        if let Some(proven) = proven_digest(&identity).filter(sufficient) {
            check()?;
            observe(&seal_progress(
                &pinned.0.loader_path,
                ArtifactSealAcquisition::MemoryMemo,
                ArtifactSealProgressState::Acquired,
                0,
                Some(pinned.0.target_fingerprint.size),
            ));
            return Ok(pinned.with_sha256(proven.digest()));
        }
        let persisted = store.and_then(|store| {
            let volume = volume_identity(&pinned.0.canonical_target_path)?;
            Some(proven_digest_store_entry(store, &identity, &volume))
        });
        check()?;
        if let Some(proven) = persisted
            .as_deref()
            .and_then(stored_proven_digest)
            .filter(sufficient)
        {
            check()?;
            remember_proven_digest(identity, proven);
            observe(&seal_progress(
                &pinned.0.loader_path,
                ArtifactSealAcquisition::PersistedMemo,
                ArtifactSealProgressState::Acquired,
                0,
                Some(pinned.0.target_fingerprint.size),
            ));
            return Ok(pinned.with_sha256(proven.digest()));
        }
        pinned.record_hash_work_for_test();
        let (sha256, hashed_bytes) = pinned.read_unchanged_with_check_err(
            check,
            observe,
            is_canceled,
            |path, check, observe| {
                hash_file_sha256_with_progress_err(
                    path,
                    check,
                    ArtifactSealAcquisition::ColdContentRead,
                    observe,
                    is_canceled,
                )
            },
        )?;
        check()?;
        if let Some(entry) = &persisted {
            store_proven_digest(entry, ProvenContent::Sha256(sha256));
        }
        remember_proven_digest(identity, ProvenContent::Sha256(sha256));
        observe(&seal_progress(
            &pinned.0.loader_path,
            ArtifactSealAcquisition::ColdContentRead,
            ArtifactSealProgressState::Acquired,
            hashed_bytes,
            Some(pinned.0.target_fingerprint.size),
        ));
        Ok(pinned.with_sha256(Some(sha256)))
    }

    /// The absolute lexical path passed to loaders (preserving extension-bearing snapshot symlinks).
    pub fn loader_path(&self) -> &Path {
        &self.0.loader_path
    }

    /// The canonicalized target path resolved when the seal was captured.
    pub fn canonical_target_path(&self) -> &Path {
        &self.0.canonical_target_path
    }

    /// The captured lexical parent-chain fingerprints.
    pub fn path_component_fingerprints(&self) -> &[PathComponentFingerprint] {
        &self.0.path_component_fingerprints
    }

    /// The captured no-follow entry stat fingerprint.
    pub fn entry_fingerprint(&self) -> &FileStatFingerprint {
        &self.0.entry_fingerprint
    }

    /// The captured resolved target stat fingerprint.
    pub fn target_fingerprint(&self) -> &FileStatFingerprint {
        &self.0.target_fingerprint
    }

    /// Full-content SHA-256 digest, or `None` when sealed by producer identity attestation alone.
    pub fn content_sha256(&self) -> Option<&[u8; 32]> {
        self.0.sha256.as_ref()
    }

    /// Full-content SHA-256 digest as 64 lowercase hex characters, if present.
    pub fn content_sha256_hex(&self) -> Option<String> {
        self.0.sha256.as_ref().map(|digest| hex_lower(digest))
    }

    /// Whether this seal trusts its file by producer identity rather than a content digest.
    pub fn is_identity_attested(&self) -> bool {
        self.0.sha256.is_none()
    }

    /// Return the content SHA-256 digest or refuse with [`Error::Unsupported`] when absent.
    pub fn require_content_sha256(&self) -> Result<&[u8; 32]> {
        self.0.sha256.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "artifact seal carries no content digest (sealed by producer identity): {}",
                self.0.loader_path.display()
            ))
        })
    }

    /// A 32-byte identity for cache keys and receipts that must distinguish sources but do not
    /// verify bytes: the content digest when the seal has one, otherwise a digest of the
    /// producer-attested identity (canonical target and its full fingerprint), domain-separated so
    /// it can never collide with a content digest. Never use it to check content.
    pub fn content_or_identity_digest(&self) -> [u8; 32] {
        match &self.0.sha256 {
            Some(digest) => *digest,
            None => Sha256::digest(format!(
                "gen-core.artifact-seal.producer-identity.v1\n{:?}\n{:?}",
                self.0.canonical_target_path, self.0.target_fingerprint
            ))
            .into(),
        }
    }

    /// [`Self::require_content_sha256`] as 64 lowercase hex digits.
    pub fn require_content_sha256_hex(&self) -> Result<String> {
        self.require_content_sha256()
            .map(|digest| hex_lower(digest))
    }

    /// Number of full-content reads performed by this sealed artifact.
    #[doc(hidden)]
    pub fn full_hash_work_count(&self) -> usize {
        self.0.hash_work.load(Ordering::Relaxed)
    }

    #[doc(hidden)]
    pub fn record_hash_work_for_test(&self) {
        self.0.hash_work.fetch_add(1, Ordering::Relaxed);
        record_full_hash_work();
    }

    fn hash_content_with_check_err<E>(
        &self,
        path: &Path,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: &impl Fn(&E) -> bool,
    ) -> std::result::Result<[u8; 32], E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        self.record_hash_work_for_test();
        hash_file_sha256_with_progress_err(
            path,
            check,
            ArtifactSealAcquisition::DriftAudit,
            observe,
            is_canceled,
        )
        .map(|(digest, _)| digest)
    }

    /// Verify lexical parent chain, entry (`lstat`), canonical resolution, and target stat
    /// fingerprint remain unchanged. Returns typed [`Error::Unsupported`] on any mismatch.
    pub fn ensure_unchanged(&self) -> Result<()> {
        let path_components = path_component_fingerprints(&self.0.loader_path)?;
        if path_components != self.0.path_component_fingerprints {
            return Err(Error::Unsupported(format!(
                "pinned weights path component changed after load: {}",
                self.0.loader_path.display()
            )));
        }
        let entry = stat_fingerprint(&self.0.loader_path, false)?;
        if entry != self.0.entry_fingerprint {
            return Err(Error::Unsupported(format!(
                "pinned weights entry changed after load: {}",
                self.0.loader_path.display()
            )));
        }
        let canonical_target_path = std::fs::canonicalize(&self.0.loader_path)?;
        if canonical_target_path != self.0.canonical_target_path {
            return Err(Error::Unsupported(format!(
                "pinned weights resolution changed after load: {}",
                self.0.loader_path.display()
            )));
        }
        let target = stat_fingerprint(&self.0.loader_path, true)?;
        if target != self.0.target_fingerprint {
            return Err(Error::Unsupported(format!(
                "pinned weights target changed after load: {}",
                self.0.loader_path.display()
            )));
        }
        Ok(())
    }

    /// Verify stat identity, auditing content on mismatch so drift errors cannot leak stale bytes
    /// and persistent stat/path replacement always fails closed.
    pub fn verify_unchanged(&self) -> Result<()> {
        self.verify_unchanged_with_cancel(None)
    }

    /// Cooperative-cancel counterpart to [`Self::verify_unchanged`].
    pub fn verify_unchanged_with_cancel(&self, cancel: Option<&CancelFlag>) -> Result<()> {
        let mut check = || {
            if let Some(flag) = cancel {
                flag.check()?;
            }
            Ok(())
        };
        self.verify_unchanged_with_check_err(&mut check, &mut |_| {}, &is_core_canceled)
    }

    #[doc(hidden)]
    pub fn verify_unchanged_with_check_err<E>(
        &self,
        check: &mut impl FnMut() -> std::result::Result<(), E>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
        is_canceled: &impl Fn(&E) -> bool,
    ) -> std::result::Result<(), E>
    where
        E: From<Error> + From<std::io::Error>,
    {
        check()?;
        let unchanged = self.ensure_unchanged().is_ok();
        check()?;
        if unchanged {
            return Ok(());
        }

        // Identity drift can never re-authorize this seal, even if a full audit agrees.
        // Preserve the unchecked API's mismatch authority for I/O errors, but do not swallow
        // cooperative callback errors or silently turn its audit into an unchecked full read.
        let mut interrupted = false;
        let audit = self.hash_content_with_check_err(
            &self.0.loader_path,
            &mut || check().inspect_err(|_| interrupted = true),
            observe,
            is_canceled,
        );
        if interrupted {
            return audit.map(|_| ());
        }
        check()?;
        Err(E::from(Error::Unsupported(format!(
            "artifact seal mismatch after load: {}",
            self.0.loader_path.display()
        ))))
    }

    #[doc(hidden)]
    pub fn read_unchanged_with_check_err<T, E, C, O>(
        &self,
        check: &mut C,
        observe: &mut O,
        is_canceled: &impl Fn(&E) -> bool,
        read: impl FnOnce(&Path, &mut C, &mut O) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E>
    where
        E: From<Error> + From<std::io::Error>,
        C: FnMut() -> std::result::Result<(), E>,
        O: FnMut(&ArtifactSealProgress),
    {
        self.verify_unchanged_with_check_err(check, observe, is_canceled)?;
        let result = read(&self.0.loader_path, check, observe);
        // A canceled acquisition delivers no source bytes or seal. Do not start a post-read
        // drift audit (or invoke a one-shot callback again) after that terminal cancellation.
        // The public unchecked read_unchanged retains its stronger post-read mutation priority.
        if let Err(err) = &result {
            if is_canceled(err) {
                return result;
            }
        }
        self.verify_unchanged_with_check_err(check, observe, is_canceled)?;
        result
    }

    /// Re-hash the file and verify its bytes still match [`Self::content_sha256`].
    pub fn audit_content(&self, cancel: Option<&CancelFlag>) -> Result<()> {
        if let Some(flag) = cancel {
            flag.check()?;
        }
        self.ensure_unchanged()?;
        let expected = *self.require_content_sha256()?;
        let mut check = || {
            if let Some(flag) = cancel {
                flag.check()?;
            }
            Ok(())
        };
        let actual = self.hash_content_with_check_err(
            &self.0.loader_path,
            &mut check,
            &mut |_| {},
            &is_core_canceled,
        )?;
        if actual != expected {
            return Err(Error::Unsupported(format!(
                "artifact seal content mismatch after load: {}",
                self.0.loader_path.display()
            )));
        }
        Ok(())
    }

    /// Verify unchanged before and after running `read` on the pinned loader path.
    pub fn read_unchanged<T>(
        &self,
        cancel: Option<&CancelFlag>,
        read: impl FnOnce(&Path) -> Result<T>,
    ) -> Result<T> {
        self.verify_unchanged_with_cancel(cancel)?;
        let out = read(&self.0.loader_path);
        self.verify_unchanged_with_cancel(cancel)?;
        out
    }

    /// Error-generic counterpart to [`Self::read_unchanged`] (always verifies post-read even on
    /// reader error so mutation diagnosis takes priority).
    #[doc(hidden)]
    pub fn read_unchanged_err<T, E>(
        &self,
        read: impl FnOnce(&Path) -> std::result::Result<T, E>,
        map_err: impl Fn(Error) -> E,
    ) -> std::result::Result<T, E> {
        self.verify_unchanged().map_err(&map_err)?;
        let result = read(&self.0.loader_path);
        self.verify_unchanged().map_err(&map_err)?;
        result
    }
}

/// Read-only collection of caller-prepared file seals carried by a [`crate::LoadSpec`].
///
/// Mirrors `gen_core::PreparedFilePins`: the `prepared` bit distinguishes ordinary compatibility
/// mode from an intentionally prepared spec, and `finalized` ensures partial preparation fails
/// closed. Keys are sorted unique absolute lexical paths.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreparedSourcePins {
    prepared: bool,
    finalized: bool,
    pins: Vec<(PathBuf, SourceSeal)>,
}

/// Alias matching `gen_core::PreparedFilePins` terminology for consumers importing from `core_llm`.
pub type PreparedFilePins = PreparedSourcePins;

impl PreparedSourcePins {
    /// Start an empty prepared pin set (unfinalized until [`Self::finalize`] is called).
    pub fn prepared() -> Self {
        Self {
            prepared: true,
            finalized: false,
            pins: Vec::new(),
        }
    }

    /// Construct from pre-validated parts (e.g. lossless conversion from
    /// `gen_core::PreparedFilePins`).
    pub fn from_parts(
        prepared: bool,
        finalized: bool,
        mut pins: Vec<(PathBuf, SourceSeal)>,
    ) -> Self {
        pins.sort_by(|(a, _), (b, _)| a.cmp(b));
        pins.dedup_by(|(a, _), (b, _)| a == b);
        Self {
            prepared,
            finalized,
            pins,
        }
    }

    /// Whether prepared mode is active (including an explicitly prepared Dir-only spec).
    pub fn is_prepared(&self) -> bool {
        self.prepared
    }

    /// Whether the caller has installed the complete pin set and finalized it for consumption.
    pub fn is_finalized(&self) -> bool {
        self.finalized
    }

    pub fn is_empty(&self) -> bool {
        self.pins.is_empty()
    }

    pub fn len(&self) -> usize {
        self.pins.len()
    }

    pub fn get(&self, path: &Path) -> Option<&SourceSeal> {
        self.pins
            .binary_search_by(|(key, _)| key.as_path().cmp(path))
            .ok()
            .map(|index| &self.pins[index].1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&PathBuf, &SourceSeal)> {
        self.pins.iter().map(|(path, pin)| (path, pin))
    }

    pub fn keys(&self) -> impl Iterator<Item = &PathBuf> {
        self.pins.iter().map(|(path, _)| path)
    }

    /// Insert one verified seal into an unfinalized pin set.
    pub fn insert(&mut self, seal: SourceSeal) -> Result<()> {
        if self.finalized {
            return Err(Error::Unsupported(format!(
                "cannot add prepared file pin after preparation was finalized: {}",
                seal.loader_path().display()
            )));
        }
        seal.verify_unchanged()?;
        let key = seal.loader_path().to_path_buf();
        self.prepared = true;
        match self.pins.binary_search_by(|(p, _)| p.cmp(&key)) {
            Ok(idx) => {
                if self.pins[idx].1 != seal {
                    return Err(Error::Unsupported(format!(
                        "prepared file pin was replaced for {}",
                        key.display()
                    )));
                }
            }
            Err(idx) => self.pins.insert(idx, (key, seal)),
        }
        Ok(())
    }

    /// Mark the pin set finalized after all expected pins are installed.
    pub fn finalize(&mut self) {
        self.prepared = true;
        self.finalized = true;
    }

    /// Validate that prepared mode is finalized, every required single-file path is covered, and
    /// every pinned file remains unchanged on disk.
    pub fn validate_for_files(
        &self,
        required_files: &[PathBuf],
        cancel: Option<&CancelFlag>,
    ) -> Result<()> {
        if let Some(flag) = cancel {
            flag.check()?;
        }
        if !self.prepared {
            return Ok(());
        }
        if !self.finalized {
            return Err(Error::Unsupported(
                "LoadSpec file identity preparation has not been finalized".into(),
            ));
        }
        for file in required_files {
            let abs = std::path::absolute(file)?;
            let Some(pin) = self.get(&abs) else {
                return Err(Error::Unsupported(format!(
                    "prepared LoadSpec is missing a file pin for {}",
                    abs.display()
                )));
            };
            if pin.loader_path() != abs {
                return Err(Error::Unsupported(format!(
                    "prepared file pin path mismatch: expected {}, got {}",
                    abs.display(),
                    pin.loader_path().display()
                )));
            }
        }
        for (key, pin) in &self.pins {
            if let Some(flag) = cancel {
                flag.check()?;
            }
            if pin.loader_path() != key {
                return Err(Error::Unsupported(format!(
                    "prepared file pin key mismatch: key {}, pin {}",
                    key.display(),
                    pin.loader_path().display()
                )));
            }
            pin.verify_unchanged_with_cancel(cancel)?;
        }
        Ok(())
    }
}

/// Read size for full-content hashing. 64 KiB reads held a USB model drive to ~63 MB/s against
/// ~216 MB/s for 4 MiB reads of the same disk (sc-26610); the sequential hash is I/O-bound there.
#[doc(hidden)]
pub const HASH_READ_BYTES: usize = 8 * 1024 * 1024;

fn is_core_canceled(error: &Error) -> bool {
    matches!(error, Error::Canceled)
}

#[doc(hidden)]
pub fn hash_file_sha256(path: &Path) -> Result<[u8; 32]> {
    hash_file_sha256_with_check(path, &mut || Ok(()))
}

#[doc(hidden)]
pub fn hash_file_sha256_with_check(
    path: &Path,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<[u8; 32]> {
    hash_file_sha256_with_progress_err(
        path,
        check,
        ArtifactSealAcquisition::ColdContentRead,
        &mut |_| {},
        &is_core_canceled,
    )
    .map(|(digest, _)| digest)
}

#[doc(hidden)]
pub fn hash_file_sha256_with_progress_err<E>(
    path: &Path,
    check: &mut impl FnMut() -> std::result::Result<(), E>,
    acquisition: ArtifactSealAcquisition,
    observe: &mut impl FnMut(&ArtifactSealProgress),
    is_canceled: &impl Fn(&E) -> bool,
) -> std::result::Result<([u8; 32], u64), E>
where
    E: From<Error> + From<std::io::Error>,
{
    let mut checked = |hashed_bytes, source_bytes| {
        check().inspect_err(|error| {
            let state = if is_canceled(error) {
                ArtifactSealProgressState::Canceled
            } else {
                ArtifactSealProgressState::Failed
            };
            observe(&seal_progress(
                path,
                acquisition,
                state,
                hashed_bytes,
                source_bytes,
            ));
        })
    };
    checked(0, None)?;
    let mut reader = File::open(path)?;
    let source_bytes = Some(reader.metadata()?.len());
    checked(0, source_bytes)?;
    let activity = LoadActivityScope::file(LoadActivityPhase::Verifying, path, source_bytes);
    // Release the callback borrow so progress is reported BEFORE the post-read cancellation check.
    let mut hash = Sha256::new();
    let mut buffer = vec![0_u8; HASH_READ_BYTES];
    let mut hashed_bytes = 0u64;
    let mut reported = 0u64;
    loop {
        if let Err(error) = check() {
            let state = if is_canceled(&error) {
                ArtifactSealProgressState::Canceled
            } else {
                ArtifactSealProgressState::Failed
            };
            observe(&seal_progress(
                path,
                acquisition,
                state,
                hashed_bytes,
                source_bytes,
            ));
            return Err(error);
        }
        let read = match reader.read(&mut buffer) {
            Ok(read) => read,
            Err(error) => {
                observe(&seal_progress(
                    path,
                    acquisition,
                    ArtifactSealProgressState::Failed,
                    hashed_bytes,
                    source_bytes,
                ));
                return Err(error.into());
            }
        };
        hash.update(&buffer[..read]);
        hashed_bytes += read as u64;
        activity.update(hashed_bytes);
        THREAD_HASH_BYTES_READ.with(|bytes| bytes.set(bytes.get() + read));
        if read == 0 || reported == 0 || hashed_bytes - reported >= 256 * 1024 * 1024 {
            let state = if read == 0 {
                ArtifactSealProgressState::ReadComplete
            } else {
                ArtifactSealProgressState::Reading
            };
            observe(&seal_progress(
                path,
                acquisition,
                state,
                hashed_bytes,
                source_bytes,
            ));
            reported = hashed_bytes;
        }
        if let Err(error) = check() {
            let state = if is_canceled(&error) {
                ArtifactSealProgressState::Canceled
            } else {
                ArtifactSealProgressState::Failed
            };
            observe(&seal_progress(
                path,
                acquisition,
                state,
                hashed_bytes,
                source_bytes,
            ));
            return Err(error);
        }
        if read == 0 {
            break;
        }
    }
    Ok((hash.finalize().into(), hashed_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};

    #[test]
    fn source_seal_pins_emits_verifying_activity_and_refuses_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("weights.gguf");
        std::fs::write(&file, b"original-payload-bytes").unwrap();

        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let _obs = load_progress::LoadActivityObserver::new(move |ev| {
            sink.lock().unwrap().push(ev);
        });

        let seal = SourceSeal::pin(&file).unwrap();
        assert_eq!(seal.loader_path(), std::path::absolute(&file).unwrap());
        assert!(seal.content_sha256().is_some());
        assert_eq!(seal.content_sha256_hex().unwrap().len(), 64);
        assert!(seal.verify_unchanged().is_ok());
        assert!(seal.audit_content(None).is_ok());

        let recorded = events.lock().unwrap();
        assert!(recorded
            .iter()
            .flatten()
            .any(|a| a.phase == LoadActivityPhase::Verifying && a.bytes_read == 22));
        drop(recorded);

        // Tamper with the file in place -> refusal before use.
        std::fs::write(&file, b"tampered-payload-bytes-modified").unwrap();
        let err = seal.verify_unchanged().unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "got {err:?}");
        let audit_err = seal.audit_content(None).unwrap_err();
        assert!(
            matches!(audit_err, Error::Unsupported(_)),
            "got {audit_err:?}"
        );
    }

    #[test]
    fn source_seal_memoizes_unchanged_file_and_rehashes_on_modification() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("checkpoint.safetensors");
        std::fs::write(&file, b"unchanged-checkpoint-bytes").unwrap();

        let before_first = test_full_hash_work_count();
        let mut cold_events = Vec::new();
        let first =
            SourceSeal::pin_with_progress(&file, || Ok(()), |e| cold_events.push(e.clone()))
                .unwrap();
        let after_first = test_full_hash_work_count();
        assert_eq!(after_first - before_first, 1);
        assert_eq!(first.full_hash_work_count(), 1);
        assert_eq!(
            cold_events.last().map(|e| (e.acquisition, e.state)),
            Some((
                ArtifactSealAcquisition::ColdContentRead,
                ArtifactSealProgressState::Acquired
            ))
        );

        // Second pin on the same unchanged file must hit the identity-keyed memo without rehashing.
        let mut warm_events = Vec::new();
        let second =
            SourceSeal::pin_with_progress(&file, || Ok(()), |e| warm_events.push(e.clone()))
                .unwrap();
        assert_eq!(test_full_hash_work_count(), after_first);
        assert_eq!(second.full_hash_work_count(), 0);
        assert_eq!(second.content_sha256(), first.content_sha256());
        assert_eq!(
            warm_events,
            vec![seal_progress(
                &std::path::absolute(&file).unwrap(),
                ArtifactSealAcquisition::MemoryMemo,
                ArtifactSealProgressState::Acquired,
                0,
                Some(26),
            )]
        );

        // Modifying the file invalidates the identity key, detects tamper on the old seal, and
        // rehashes on a fresh pin.
        std::fs::write(&file, b"modified-checkpoint-bytes!").unwrap();
        assert!(matches!(
            first.verify_unchanged(),
            Err(Error::Unsupported(_))
        ));

        let before_repin = test_full_hash_work_count();
        let mut repin_events = Vec::new();
        let repinned =
            SourceSeal::pin_with_progress(&file, || Ok(()), |e| repin_events.push(e.clone()))
                .unwrap();
        assert!(test_full_hash_work_count() > before_repin);
        assert_eq!(repinned.full_hash_work_count(), 1);
        assert_ne!(repinned.content_sha256(), first.content_sha256());
        let expected: [u8; 32] = Sha256::digest(b"modified-checkpoint-bytes!").into();
        assert_eq!(repinned.content_sha256(), Some(&expected));
        assert_eq!(
            repin_events.last().map(|e| e.acquisition),
            Some(ArtifactSealAcquisition::ColdContentRead)
        );
    }

    #[test]
    fn source_seal_deduplicates_concurrent_first_pins() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("concurrent.safetensors");
        std::fs::write(&file, vec![0x55u8; 2 * 1024 * 1024]).unwrap();

        let barrier = Arc::new(Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let file = file.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let before = test_full_hash_work_count();
                    let seal = SourceSeal::pin(&file).expect("pin regular file");
                    (
                        test_full_hash_work_count() - before,
                        *seal.content_sha256().unwrap(),
                    )
                })
            })
            .collect();
        let results: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().expect("pin thread"))
            .collect();
        assert_eq!(results.iter().map(|(reads, _)| reads).sum::<usize>(), 1);
        assert!(results.iter().all(|(_, digest)| *digest == results[0].1));
    }

    #[test]
    fn source_seal_honors_cancel_before_hashing() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("weights.bin");
        std::fs::write(&file, vec![7u8; 1024]).unwrap();
        let cancel = CancelFlag::new();
        cancel.cancel();
        let err = SourceSeal::pin_with_cancel(&file, Some(&cancel)).unwrap_err();
        assert!(matches!(err, Error::Canceled), "got {err:?}");
    }

    #[test]
    fn prepared_source_pins_enforces_finalization_coverage_and_integrity() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        let proj = dir.path().join("mmproj.gguf");
        std::fs::write(&model, b"model").unwrap();
        std::fs::write(&proj, b"proj").unwrap();

        let mut pins = PreparedSourcePins::prepared();
        pins.insert(SourceSeal::pin(&model).unwrap()).unwrap();
        // Unfinalized prepared pin set fails closed.
        let unfinalized = pins
            .validate_for_files(std::slice::from_ref(&model), None)
            .unwrap_err();
        assert!(matches!(unfinalized, Error::Unsupported(_)));

        pins.finalize();
        assert!(pins
            .validate_for_files(std::slice::from_ref(&model), None)
            .is_ok());
        // Missing a configured single-file source fails closed.
        let missing = pins
            .validate_for_files(&[model.clone(), proj.clone()], None)
            .unwrap_err();
        assert!(matches!(missing, Error::Unsupported(_)));

        // Tampering with the pinned file fails closed.
        std::fs::write(&model, b"model-tampered").unwrap();
        let tampered = pins.validate_for_files(&[model], None).unwrap_err();
        assert!(matches!(tampered, Error::Unsupported(_)));
    }
}
