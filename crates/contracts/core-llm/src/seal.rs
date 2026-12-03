//! Portable source pins (`SourceSeal` / `PreparedSourcePins`) for LLM weight loads (XL-2 axis 5).
//!
//! Mirrors `gen_core::ArtifactSeal` and `gen_core::PreparedFilePins` semantics using the exact
//! same lexical-path, parent-chain, entry/target stat fingerprints, and SHA-256 content digests,
//! so a caller (such as SceneWorks `inference_runtime`) can enforce portable source pins uniformly
//! across media, audio, and LLM loads without re-hashing or duplicating verification logic.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use load_progress::{LoadActivityPhase, LoadActivityScope};
use sha2::{Digest, Sha256};

use crate::cancel::CancelFlag;
use crate::error::{Error, Result};
use crate::source::{
    path_component_fingerprints, stat_fingerprint, FileStatFingerprint, PathComponentFingerprint,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SourceSealInner {
    loader_path: PathBuf,
    canonical_target_path: PathBuf,
    path_component_fingerprints: Vec<PathComponentFingerprint>,
    entry_fingerprint: FileStatFingerprint,
    target_fingerprint: FileStatFingerprint,
    sha256: Option<[u8; 32]>,
}

/// A portable single-file source pin carrying lexical path, parent-chain fingerprints, no-follow
/// entry fingerprint, canonical target + fingerprint, and optional full-content SHA-256 digest.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceSeal(Arc<SourceSealInner>);

/// Alias matching `gen_core::ArtifactSeal` terminology for consumers importing from `core_llm`.
pub type ArtifactSeal = SourceSeal;

impl SourceSeal {
    /// Construct a seal from pre-captured parts (e.g., lossless conversion from
    /// `gen_core::ArtifactSeal` without re-hashing).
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
        }))
    }

    /// Pin a local file by capturing its full replacement-sensitive identity and full-content
    /// SHA-256 digest.
    pub fn pin(path: impl AsRef<Path>) -> Result<Self> {
        Self::pin_with_cancel(path, None)
    }

    /// Pin a local file with cooperative cancellation polled during SHA-256 hashing.
    pub fn pin_with_cancel(path: impl AsRef<Path>, cancel: Option<&CancelFlag>) -> Result<Self> {
        if let Some(flag) = cancel {
            flag.check()?;
        }
        let path = path.as_ref();
        let check_activity = LoadActivityScope::file(LoadActivityPhase::Checking, path, None);
        let loader_path = std::path::absolute(path)?;
        let path_components = path_component_fingerprints(&loader_path)?;
        let entry_fingerprint = stat_fingerprint(&loader_path, false)?;
        let canonical_target_path = std::fs::canonicalize(&loader_path)?;
        let target_meta = std::fs::metadata(&loader_path)?;
        if !target_meta.is_file() {
            return Err(Error::Unsupported(format!(
                "source seal requires a regular file: {}",
                loader_path.display()
            )));
        }
        let target_fingerprint = stat_fingerprint(&loader_path, true)?;
        check_activity.checked(1, Some(1));
        check_activity.finish();

        let digest = hash_file_sha256(&loader_path, cancel)?;
        let seal = Self::from_parts(
            loader_path,
            canonical_target_path,
            path_components,
            entry_fingerprint,
            target_fingerprint,
            Some(digest),
        );
        seal.ensure_unchanged()?;
        Ok(seal)
    }

    /// The absolute lexical path passed to loaders (preserving extension-bearing snapshot symlinks).
    pub fn loader_path(&self) -> &Path {
        &self.0.loader_path
    }

    /// The canonicalized target path resolved when the seal was captured.
    pub fn canonical_target_path(&self) -> &Path {
        &self.0.canonical_target_path
    }

    /// Full-content SHA-256 digest, or `None` when sealed by producer identity attestation alone.
    pub fn content_sha256(&self) -> Option<&[u8; 32]> {
        self.0.sha256.as_ref()
    }

    /// Full-content SHA-256 digest as 64 lowercase hex characters, if present.
    pub fn content_sha256_hex(&self) -> Option<String> {
        self.0.sha256.as_ref().map(hex_lower)
    }

    /// Whether this seal trusts its file by producer identity rather than a content digest.
    pub fn is_identity_attested(&self) -> bool {
        self.0.sha256.is_none()
    }

    /// Return the content SHA-256 digest or refuse with [`Error::Unsupported`] when absent.
    pub fn require_content_sha256(&self) -> Result<&[u8; 32]> {
        self.0.sha256.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "source seal carries no content digest (sealed by producer identity): {}",
                self.0.loader_path.display()
            ))
        })
    }

    /// Verify lexical parent chain, entry (`lstat`), canonical resolution, and target stat
    /// fingerprint remain unchanged. Returns typed [`Error::Unsupported`] on any mismatch.
    pub fn ensure_unchanged(&self) -> Result<()> {
        let path_components = path_component_fingerprints(&self.0.loader_path)?;
        if path_components != self.0.path_component_fingerprints {
            return Err(Error::Unsupported(format!(
                "pinned weights path component changed after seal: {}",
                self.0.loader_path.display()
            )));
        }
        let entry = stat_fingerprint(&self.0.loader_path, false)?;
        if entry != self.0.entry_fingerprint {
            return Err(Error::Unsupported(format!(
                "pinned weights entry changed after seal: {}",
                self.0.loader_path.display()
            )));
        }
        let canonical_target_path = std::fs::canonicalize(&self.0.loader_path)?;
        if canonical_target_path != self.0.canonical_target_path {
            return Err(Error::Unsupported(format!(
                "pinned weights resolution changed after seal: {}",
                self.0.loader_path.display()
            )));
        }
        let target = stat_fingerprint(&self.0.loader_path, true)?;
        if target != self.0.target_fingerprint {
            return Err(Error::Unsupported(format!(
                "pinned weights target changed after seal: {}",
                self.0.loader_path.display()
            )));
        }
        Ok(())
    }

    /// Re-hash the file and verify its bytes still match [`Self::content_sha256`].
    pub fn audit_content(&self, cancel: Option<&CancelFlag>) -> Result<()> {
        let expected = self.require_content_sha256()?;
        let actual = hash_file_sha256(&self.0.loader_path, cancel)?;
        if &actual != expected {
            return Err(Error::Unsupported(format!(
                "pinned weights content digest mismatch for {}",
                self.0.loader_path.display()
            )));
        }
        Ok(())
    }

    /// Verify stat identity, falling back to content audit only if needed; always refuses
    /// persistent stat/path replacement and honors cooperative cancellation.
    pub fn verify_unchanged(&self) -> Result<()> {
        self.verify_unchanged_with_cancel(None)
    }

    /// Cooperative-cancel counterpart to [`Self::verify_unchanged`].
    pub fn verify_unchanged_with_cancel(&self, cancel: Option<&CancelFlag>) -> Result<()> {
        if let Some(flag) = cancel {
            flag.check()?;
        }
        self.ensure_unchanged()
    }

    /// Verify unchanged before and after running `read` on the pinned loader path.
    pub fn read_unchanged<T>(
        &self,
        cancel: Option<&CancelFlag>,
        read: impl FnOnce(&Path) -> Result<T>,
    ) -> Result<T> {
        self.verify_unchanged_with_cancel(cancel)?;
        let out = read(&self.0.loader_path)?;
        self.verify_unchanged_with_cancel(cancel)?;
        Ok(out)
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

fn hash_file_sha256(path: &Path, cancel: Option<&CancelFlag>) -> Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let source_bytes = file.metadata().ok().map(|m| m.len());
    let activity = LoadActivityScope::file(LoadActivityPhase::Verifying, path, source_bytes);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 256 * 1024];
    let mut total: u64 = 0;
    loop {
        if let Some(flag) = cancel {
            flag.check()?;
        }
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
        total = total.saturating_add(read as u64);
        activity.update(total);
    }
    activity.finish();
    Ok(hasher.finalize().into())
}

fn hex_lower(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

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
