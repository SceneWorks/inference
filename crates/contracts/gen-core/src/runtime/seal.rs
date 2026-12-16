//! Artifact seals: delegates canonical content-digest identity, the proven-digest cache,
//! single-flight sealing, and sealed reads to [`core_llm::seal`] with zero duplicate hashing or
//! acquisition logic.

use super::*;

pub use core_llm::seal::{
    ArtifactDigestAttestation, ArtifactIdentityAttestation, ArtifactSealAcquisition,
    ArtifactSealProgress, ArtifactSealProgressState, SingleFlightGuard,
};

#[cfg(test)]
pub(super) use core_llm::seal::{
    forget_proven_digests_for, proven_digest, proven_digest_store_entry, remember_proven_digest,
    seal_flights, seal_progress, test_hash_bytes_read, volume_identity, ProvenContent,
    SealClaimProbeGuard, SealIdentity, HASH_READ_BYTES,
};

#[cfg(test)]
pub(super) fn hash_file_sha256(path: &Path) -> crate::Result<[u8; 32]> {
    core_llm::seal::hash_file_sha256(path).map_err(Into::into)
}

#[cfg(test)]
pub(super) fn hash_file_sha256_with_check(
    path: &Path,
    check: &mut impl FnMut() -> crate::Result<()>,
) -> crate::Result<[u8; 32]> {
    core_llm::seal::hash_file_sha256_with_progress_err(
        path,
        check,
        ArtifactSealAcquisition::ColdContentRead,
        &mut |_| {},
        &is_gen_canceled,
    )
    .map(|(digest, _)| digest)
}

/// Per-key mutual exclusion for expensive one-time work such as a full-content hash.
///
/// Delegates directly to [`core_llm::SingleFlight`].
pub struct SingleFlight<K>(core_llm::seal::SingleFlight<K>);

impl<K: Eq + std::hash::Hash + Clone> Default for SingleFlight<K> {
    fn default() -> Self {
        Self(core_llm::seal::SingleFlight::default())
    }
}

impl<K: Eq + std::hash::Hash + Clone> SingleFlight<K> {
    /// Block until no other caller holds `key`, then hold it until the returned guard drops.
    pub fn claim(
        &self,
        key: K,
        check: impl FnMut() -> crate::Result<()>,
    ) -> crate::Result<SingleFlightGuard<'_, K>> {
        self.0.claim_with(key, check)
    }
}

/// A re-openable single-file weights source pinned without canonicalizing its loader path.
///
/// Wraps [`core_llm::SourceSeal`] and delegates all acquisition, memoization, single-flight
/// deduplication, attestation, hard-link, and drift-audit logic to `core_llm::seal`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArtifactSeal(pub(super) core_llm::seal::SourceSeal);

/// Backwards-compatible name for the shared artifact seal.
pub type PinnedWeightsFile = ArtifactSeal;

/// Read-only collection of caller-prepared File identities carried by a [`LoadSpec`].
///
/// The private `prepared` bit distinguishes ordinary compatibility mode from an intentionally
/// prepared spec even when the spec has no File sources. Callers can inspect the map for cache-key
/// construction, but can only transition or add tokens through [`LoadSpec`] methods; in particular,
/// there is no mutable-map `clear` that could silently downgrade a prepared spec to compatibility
/// mode. Besides configured [`WeightsSource::File`] slots, a prepared spec may retain exact files
/// below a configured [`WeightsSource::Dir`] (for example a transformer directory's config and
/// weights). Those directory-member tokens participate in cache identity and guard the provider
/// callback without changing the provider's directory-shaped load contract.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreparedFilePins {
    pub(super) prepared: bool,
    pub(super) finalized: bool,
    // Sorted unique lexical keys. A Vec makes the requested payload layout public
    // and finite for guarded binding; no private std BTree node ABI is assumed.
    pub(super) pins: Vec<(PathBuf, PinnedWeightsFile)>,
}

impl PreparedFilePins {
    /// Whether this spec has explicitly entered prepared mode, including a prepared Dir-only spec.
    pub fn is_prepared(&self) -> bool {
        self.prepared
    }

    /// Whether the caller has installed the complete token set and finalized it for consumption.
    pub fn is_finalized(&self) -> bool {
        self.finalized
    }

    pub fn is_empty(&self) -> bool {
        self.pins.is_empty()
    }

    pub fn len(&self) -> usize {
        self.pins.len()
    }

    pub fn get(&self, path: &Path) -> Option<&PinnedWeightsFile> {
        self.pins
            .binary_search_by(|(key, _)| key.as_path().cmp(path))
            .ok()
            .map(|index| &self.pins[index].1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&PathBuf, &PinnedWeightsFile)> {
        self.pins.iter().map(|(path, pin)| (path, pin))
    }

    pub fn keys(&self) -> impl Iterator<Item = &PathBuf> {
        self.pins.iter().map(|(path, _)| path)
    }

    /// Convert this prepared pin set into a portable [`core_llm::PreparedSourcePins`] without
    /// re-hashing any pinned file (XL-2 axis 5).
    pub fn to_llm_pins(&self) -> core_llm::PreparedSourcePins {
        core_llm::PreparedSourcePins::from_parts(
            self.prepared,
            self.finalized,
            self.pins
                .iter()
                .map(|(path, seal)| (path.clone(), seal.to_llm_seal()))
                .collect(),
        )
    }
}

impl From<&PreparedFilePins> for core_llm::PreparedSourcePins {
    fn from(pins: &PreparedFilePins) -> Self {
        pins.to_llm_pins()
    }
}

impl ArtifactSeal {
    /// Convert this seal into a portable [`core_llm::SourceSeal`] without re-hashing (XL-2 axis 5).
    pub fn to_llm_seal(&self) -> core_llm::SourceSeal {
        self.0.clone()
    }
}

impl From<&ArtifactSeal> for core_llm::SourceSeal {
    fn from(seal: &ArtifactSeal) -> Self {
        seal.to_llm_seal()
    }
}

impl From<core_llm::SourceSeal> for ArtifactSeal {
    fn from(seal: core_llm::SourceSeal) -> Self {
        Self(seal)
    }
}

fn is_gen_canceled(error: &crate::Error) -> bool {
    matches!(error, crate::Error::Canceled)
}

#[cfg(target_vendor = "apple")]
fn verify_fields_unchanged_with_capacity(
    loader_path: &Path,
    path_component_fingerprints: &[PathComponentFingerprint],
    entry_fingerprint: &FileStatFingerprint,
    canonical_target_path: &Path,
    target_fingerprint: &FileStatFingerprint,
    next: &mut dyn FnMut(u64) -> crate::Result<()>,
) -> crate::Result<()> {
    use crate::source_inventory::bounded_fs as fs;
    if bounded_path_components(loader_path, next)? != path_component_fingerprints
        || bounded_stat_fingerprint(loader_path, false, next)? != *entry_fingerprint
        || fs::canonical(loader_path, next)? != canonical_target_path
        || bounded_stat_fingerprint(loader_path, true, next)? != *target_fingerprint
    {
        return crate::SourceInventory::metadata_gap(next, "artifact seal mismatch after load");
    }
    Ok(())
}

impl ArtifactSeal {
    /// Persist proven seal digests under `dir` for the rest of this process (first call wins).
    pub fn persist_proven_digests_in(dir: impl Into<PathBuf>) {
        core_llm::seal::SourceSeal::persist_proven_digests_in(dir);
    }

    pub fn pin(path: impl AsRef<Path>) -> crate::Result<Self> {
        Self::pin_with_check(path, || Ok(()))
    }

    /// Pin the same immutable source identity with cooperative cancellation/progress checks.
    pub fn pin_with_check(
        path: impl AsRef<Path>,
        mut check: impl FnMut() -> crate::Result<()>,
    ) -> crate::Result<Self> {
        Self::pin_with_progress(path, &mut check, |_| {})
    }

    /// Acquire the same seal with typed, truthful work observations.
    pub fn pin_with_progress(
        path: impl AsRef<Path>,
        mut check: impl FnMut() -> crate::Result<()>,
        mut observe: impl FnMut(&ArtifactSealProgress),
    ) -> crate::Result<Self> {
        core_llm::seal::SourceSeal::pin_with_progress_err(
            path.as_ref(),
            &mut check,
            &mut observe,
            is_gen_canceled,
        )
        .map(Self)
    }

    #[cfg(test)]
    pub(super) fn pin_with_store(path: &Path, store: Option<&Path>) -> crate::Result<Self> {
        Self::pin_with_store_and_check(path, store, &mut || Ok(()), &mut |_| {})
    }

    #[cfg(test)]
    pub(super) fn capture_identity(path: &Path) -> crate::Result<Self> {
        core_llm::seal::SourceSeal::capture_identity(path)
            .map(Self)
            .map_err(Into::into)
    }

    #[cfg(test)]
    pub(super) fn seal_identity(&self) -> SealIdentity {
        self.0.seal_identity()
    }

    /// [`Self::pin`] for a file whose digest the caller already proved (see
    /// [`ArtifactDigestAttestation`]).
    pub fn pin_attested(
        path: impl AsRef<Path>,
        attestation: &ArtifactDigestAttestation,
    ) -> crate::Result<Self> {
        Self::pin_attested_with_progress(path, attestation, || Ok(()), |_| {})
    }

    /// Checked, observed form of [`Self::pin_attested`].
    pub fn pin_attested_with_progress(
        path: impl AsRef<Path>,
        attestation: &ArtifactDigestAttestation,
        mut check: impl FnMut() -> crate::Result<()>,
        mut observe: impl FnMut(&ArtifactSealProgress),
    ) -> crate::Result<Self> {
        core_llm::seal::SourceSeal::pin_attested_with_progress_err(
            path.as_ref(),
            attestation,
            &mut check,
            &mut observe,
            is_gen_canceled,
        )
        .map(Self)
    }

    /// Seal a file its host produced, by identity alone (see [`ArtifactIdentityAttestation`]).
    pub fn pin_identity_attested(
        path: impl AsRef<Path>,
        attestation: &ArtifactIdentityAttestation,
    ) -> crate::Result<Self> {
        Self::pin_identity_attested_with_progress(path, attestation, || Ok(()), |_| {})
    }

    /// Checked, observed form of [`Self::pin_identity_attested`].
    pub fn pin_identity_attested_with_progress(
        path: impl AsRef<Path>,
        attestation: &ArtifactIdentityAttestation,
        mut check: impl FnMut() -> crate::Result<()>,
        mut observe: impl FnMut(&ArtifactSealProgress),
    ) -> crate::Result<Self> {
        core_llm::seal::SourceSeal::pin_identity_attested_with_progress_err(
            path.as_ref(),
            attestation,
            &mut check,
            &mut observe,
            is_gen_canceled,
        )
        .map(Self)
    }

    /// Create a hard link to this seal's target at `link` and return the seal re-captured after it,
    /// carrying the SAME digest without re-reading content (sc-26691).
    pub fn hard_link_with_check(
        &self,
        link: impl AsRef<Path>,
        mut check: impl FnMut() -> crate::Result<()>,
    ) -> crate::Result<Self> {
        self.0
            .hard_link_with_check_err(link.as_ref(), &mut check)
            .map(Self)
    }

    #[cfg(test)]
    pub(super) fn pin_with_store_and_check(
        path: &Path,
        store: Option<&Path>,
        check: &mut impl FnMut() -> crate::Result<()>,
        observe: &mut impl FnMut(&ArtifactSealProgress),
    ) -> crate::Result<Self> {
        core_llm::seal::SourceSeal::pin_with_store_and_check_err(
            path,
            store,
            check,
            observe,
            &is_gen_canceled,
        )
        .map(Self)
    }

    pub fn loader_path(&self) -> &Path {
        self.0.loader_path()
    }

    /// Whether this token pinned `path`. [`Self::loader_path`] records `std::path::absolute` of the
    /// pinned path, so `path` is compared in that same form: a relative spelling of the pinned file
    /// matches on every OS. On Windows `absolute` also resolves `..`, so a `..` spelling matches
    /// there too; on Unix `absolute` keeps `..` (collapsing it lexically would be unsound through a
    /// symlinked directory), so a `..` spelling matches only that same `..` spelling. Use this, not
    /// `loader_path() == path`, to match a requested path against its token.
    pub fn pins_path(&self, path: &Path) -> bool {
        std::path::absolute(path).is_ok_and(|absolute| self.loader_path() == absolute)
    }

    /// Canonical target resolved by the same pinning operation that captured this token.
    pub fn canonical_target_path(&self) -> &Path {
        self.0.canonical_target_path()
    }

    pub fn entry_fingerprint(&self) -> &FileStatFingerprint {
        self.0.entry_fingerprint()
    }

    pub fn target_fingerprint(&self) -> &FileStatFingerprint {
        self.0.target_fingerprint()
    }

    /// Full-content digest captured exactly once when this seal was acquired, or `None` for a file
    /// sealed by its producer's identity alone ([`Self::pin_identity_attested`]).
    pub fn content_sha256(&self) -> Option<&[u8; 32]> {
        self.0.content_sha256()
    }

    /// [`content_sha256`](Self::content_sha256) as 64 lowercase hex digits.
    pub fn content_sha256_hex(&self) -> Option<String> {
        self.0.content_sha256_hex()
    }

    /// Whether this seal trusts its file by producer identity rather than a content digest.
    pub fn is_identity_attested(&self) -> bool {
        self.0.is_identity_attested()
    }

    /// The content digest for a consumer whose correctness depends on the bytes' hash itself.
    pub fn require_content_sha256(&self) -> crate::Result<&[u8; 32]> {
        self.0.require_content_sha256().map_err(Into::into)
    }

    /// A 32-byte identity for cache keys and receipts that must distinguish sources but do not
    /// verify bytes.
    pub fn content_or_identity_digest(&self) -> [u8; 32] {
        self.0.content_or_identity_digest()
    }

    /// [`require_content_sha256`](Self::require_content_sha256) as 64 lowercase hex digits.
    pub fn require_content_sha256_hex(&self) -> crate::Result<String> {
        self.0.require_content_sha256_hex().map_err(Into::into)
    }

    /// Number of full-content reads performed by this sealed artifact in test builds.
    #[cfg(test)]
    pub fn full_hash_work_count(&self) -> usize {
        self.0.full_hash_work_count()
    }

    pub fn ensure_unchanged(&self) -> crate::Result<()> {
        self.0.ensure_unchanged().map_err(Into::into)
    }

    /// Verify the complete replacement-sensitive identity through caller-owned Darwin
    /// metadata buffers. This never hashes the payload on a deferred read, including a
    /// mismatch (which is unconditionally rejected). Native compatibility APIs retain
    /// their historical audit behavior. See `source_inventory::bounded_fs` for authority.
    pub fn verify_unchanged_with_capacity(
        &self,
        next: &mut dyn FnMut(u64) -> crate::Result<()>,
    ) -> crate::Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            verify_fields_unchanged_with_capacity(
                self.0.loader_path(),
                self.0.path_component_fingerprints(),
                self.0.entry_fingerprint(),
                self.0.canonical_target_path(),
                self.0.target_fingerprint(),
                next,
            )
        }
        #[cfg(not(target_vendor = "apple"))]
        crate::SourceInventory::metadata_gap(next, crate::SourceInventory::PIN_VERIFY_METADATA_GAP)
    }

    /// Fresh acquisition with the same lexical binding, component/entry/target identity
    /// and full-content SHA-256 as `pin()`. The bounded path intentionally does not insert
    /// into the process-global digest memo: that would allocate private HashMap buckets.
    /// Already prepared tokens are reused by `SourceInventory` instead of reacquired.
    pub fn pin_with_capacity(
        path: &Path,
        next: &mut dyn FnMut(u64) -> crate::Result<()>,
    ) -> crate::Result<Self> {
        #[cfg(target_vendor = "apple")]
        {
            use crate::source_inventory::bounded_fs as fs;
            let loader_path = fs::absolute(path, next)?;
            let canonical_target_path = fs::canonical(&loader_path, next)?;
            let path_component_fingerprints = bounded_path_components(&loader_path, next)?;
            let entry_fingerprint = bounded_stat_fingerprint(&loader_path, false, next)?;
            let target_fingerprint = bounded_stat_fingerprint(&loader_path, true, next)?;
            if !fs::is_file(&fs::stat(&loader_path, true, next)?) {
                return crate::SourceInventory::metadata_gap(
                    next,
                    "weights source is not a regular file",
                );
            }
            verify_fields_unchanged_with_capacity(
                &loader_path,
                &path_component_fingerprints,
                &entry_fingerprint,
                &canonical_target_path,
                &target_fingerprint,
                next,
            )?;
            let digest = fs::hash(&loader_path, next)?;
            verify_fields_unchanged_with_capacity(
                &loader_path,
                &path_component_fingerprints,
                &entry_fingerprint,
                &canonical_target_path,
                &target_fingerprint,
                next,
            )?;
            let layout = core_llm::seal::source_seal_arc_layout_bytes().ok_or_else(fs::overflow)?;
            next(layout)?;
            let seal = core_llm::seal::SourceSeal::from_parts(
                loader_path,
                canonical_target_path,
                path_component_fingerprints,
                entry_fingerprint,
                target_fingerprint,
                Some(digest),
            );
            #[cfg(test)]
            seal.record_hash_work_for_test();
            Ok(Self(seal))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = path;
            crate::SourceInventory::metadata_gap(
                next,
                crate::SourceInventory::PIN_CAPTURE_METADATA_GAP,
            )
        }
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn clone_with_capacity(
        &self,
        next: &mut dyn FnMut(u64) -> crate::Result<()>,
    ) -> crate::Result<Self> {
        use crate::source_inventory::bounded_fs as fs;
        let src_components = self.0.path_component_fingerprints();
        let mut components = fs::vec(src_components.len(), next)?;
        for component in src_components {
            components.push(PathComponentFingerprint {
                path: fs::copy_path(&component.path, next)?,
                is_symlink: component.is_symlink,
                symlink_target: component
                    .symlink_target
                    .as_deref()
                    .map(|p| fs::copy_path(p, next))
                    .transpose()?,
                device: component.device,
                inode: component.inode,
            });
        }
        let loader_path = fs::copy_path(self.loader_path(), next)?;
        let canonical_target_path = fs::copy_path(self.canonical_target_path(), next)?;
        let entry_fingerprint = bounded_clone_stat(self.entry_fingerprint(), next)?;
        let target_fingerprint = bounded_clone_stat(self.target_fingerprint(), next)?;
        let layout = core_llm::seal::source_seal_arc_layout_bytes().ok_or_else(fs::overflow)?;
        next(layout)?;
        Ok(Self(core_llm::seal::SourceSeal::from_parts(
            loader_path,
            canonical_target_path,
            components,
            entry_fingerprint,
            target_fingerprint,
            self.content_sha256().copied(),
        )))
    }

    /// Same explicit check before and after a pinned read, including failed reads. The existing
    /// native `read_unchanged`/`verify_unchanged` APIs remain unchanged for compatibility.
    pub fn read_unchanged_with_capacity<T, E: From<crate::Error>>(
        &self,
        next: &mut dyn FnMut(u64) -> crate::Result<()>,
        read: impl FnOnce(&Path, &mut dyn FnMut(u64) -> crate::Result<()>) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.verify_unchanged_with_capacity(next).map_err(E::from)?;
        let result = read(self.loader_path(), next);
        self.verify_unchanged_with_capacity(next).map_err(E::from)?;
        result
    }

    pub fn verify_unchanged(&self) -> crate::Result<()> {
        self.0.verify_unchanged().map_err(Into::into)
    }

    #[cfg(test)]
    pub(super) fn read_unchanged_with_check<T, C, O>(
        &self,
        check: &mut C,
        observe: &mut O,
        read: impl FnOnce(&Path, &mut C, &mut O) -> crate::Result<T>,
    ) -> crate::Result<T>
    where
        C: FnMut() -> crate::Result<()>,
        O: FnMut(&ArtifactSealProgress),
    {
        self.0
            .read_unchanged_with_check_err(check, observe, &is_gen_canceled, read)
    }

    /// Explicit, operator-requested full-content audit of an otherwise stable seal.
    pub fn audit_content(&self) -> crate::Result<()> {
        self.0.audit_content(None).map_err(Into::into)
    }

    /// Run one source read against the retained loader path, validating the pin both immediately
    /// before the path is opened and immediately after the read completes.
    pub fn read_unchanged<T, E>(
        &self,
        read: impl FnOnce(&Path) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E>
    where
        E: From<crate::Error>,
    {
        self.0
            .read_unchanged_err(read, |err| E::from(crate::Error::from(err)))
    }
}

#[cfg(feature = "model-inference-proof")]
pub(crate) fn record_sealed_input_read<'a>(
    reader: &str,
    pins: impl IntoIterator<Item = &'a ArtifactSeal>,
) {
    record_sealed_input_read_with_role(
        reader,
        crate::model_input_proof::InputRole::ArtifactInput,
        pins,
    );
}

#[cfg(feature = "model-inference-proof")]
pub(crate) fn record_sealed_input_read_with_role<'a>(
    reader: &str,
    role: crate::model_input_proof::InputRole,
    pins: impl IntoIterator<Item = &'a ArtifactSeal>,
) {
    if std::env::var_os("MODEL_INFERENCE_CASE_FQN").is_none() {
        return;
    }
    let identities: Vec<_> = pins
        .into_iter()
        .map(|pin| match pin.content_sha256() {
            Some(digest) => crate::model_input_proof::InputIdentity::validated(
                pin.loader_path(),
                *digest,
                "gen-core::ArtifactSeal",
                "existing retained seal, actual read and pre/post path checks; not an opened-handle or ABA guarantee",
            ),
            // Sealed by producer identity: the bytes were never hashed, so no content is attested.
            None => crate::model_input_proof::InputIdentity::reader_path(pin.loader_path()),
        })
        .collect();
    crate::model_input_proof::record_inputs(reader, role, &identities);
}

/// Test support shared by this module's tests and `registry`'s prepared-file callback tests: the
/// typed artifact-seal rejection every load / footprint / memory-contract callback boundary must
/// surface when the sealed source is rebound underneath it.
#[cfg(test)]
pub(crate) fn assert_artifact_seal_mismatch(error: crate::Error) {
    match error {
        crate::Error::Unsupported(reason)
            if reason.starts_with("artifact seal mismatch after load: ") => {}
        crate::Error::Unsupported(reason) => {
            panic!("expected the shared artifact-seal rejection, got: {reason}")
        }
        other => panic!("expected a typed artifact-seal rejection, got: {other:?}"),
    }
}

#[cfg(test)]
mod pins_path_tests {
    use super::*;

    #[test]
    fn pins_path_matches_every_spelling_of_the_pinned_file_only() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let file = dir.path().join("adapter.safetensors");
        let other = dir.path().join("other.safetensors");
        std::fs::write(&file, b"adapter").unwrap();
        std::fs::write(&other, b"other").unwrap();
        let dotted = dir
            .path()
            .join("sub")
            .join("..")
            .join("adapter.safetensors");
        for pinned in [&file, &dotted] {
            let pin = PinnedWeightsFile::pin(pinned).unwrap();
            // Every spelling matches itself and no other file matches, on every OS.
            assert!(pin.pins_path(pinned), "{}", pinned.display());
            assert!(!pin.pins_path(&other), "{}", pinned.display());
            // `std::path::absolute` resolves `..` on Windows only, so the plain and dotted
            // spellings are interchangeable there. On Unix it keeps `..` (`sub` could be a
            // symlink, so collapsing it lexically would be unsound) and the two spellings are
            // distinct: a token pinned through one does not claim the other.
            let counterpart = if pinned == &file { &dotted } else { &file };
            assert_eq!(
                pin.pins_path(counterpart),
                cfg!(windows),
                "pinned {}, asked {}",
                pinned.display(),
                counterpart.display()
            );
        }
        // A path relative to the working directory names the same file as its absolute form.
        let cwd = std::env::current_dir().unwrap();
        if let Ok(relative) = file.strip_prefix(&cwd) {
            assert!(PinnedWeightsFile::pin(&file).unwrap().pins_path(relative));
        }
        let relative = Path::new("Cargo.toml");
        assert!(PinnedWeightsFile::pin(relative)
            .unwrap()
            .pins_path(&cwd.join(relative)));
    }
}
