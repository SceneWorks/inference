//! Exact caller-provisioned assets, authenticated before graph construction.
use crate::transformer::{Geometry, Transformer};
use gen_core_moss_image::moss_image::*;
use mlx_gen::gen_core::weightsmeta::{
    safetensors_reader_tensor_locations, CheckpointMeta, SafetensorsTensorHeader,
};
use mlx_gen::gen_core::PinnedWeightsFile;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, LoadSpec, Result, WeightsSource};
use mlx_rs::{Array, Dtype};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

#[derive(Clone)]
pub(crate) struct Asset {
    pub role: MossImageAssetRole,
    pub repo: &'static str,
    pub revision: &'static str,
    pub relative: String,
    pub pin: PinnedWeightsFile,
    #[cfg(feature = "test-support")]
    pub fixture_digest: Option<[u8; 32]>,
}
impl Asset {
    #[cfg(test)]
    fn capture(
        spec: &LoadSpec,
        path: PathBuf,
        repo: &'static str,
        revision: &'static str,
        relative: &str,
        role: MossImageAssetRole,
    ) -> Result<Self> {
        Self::capture_with_check(spec, path, repo, revision, relative, role, &mut || Ok(()))
    }
    fn capture_with_check(
        spec: &LoadSpec,
        path: PathBuf,
        repo: &'static str,
        revision: &'static str,
        relative: &str,
        role: MossImageAssetRole,
        check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
    ) -> Result<Self> {
        check()?;
        let absolute = std::path::absolute(path)?;
        let pin = if spec.prepared_file_pins().is_prepared() {
            spec.prepared_file_pins()
                .get(&absolute)
                .cloned()
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "prepared MOSS identity missing {}",
                        absolute.display()
                    ))
                })?
        } else {
            PinnedWeightsFile::pin_with_check(&absolute, &mut *check)?
        };
        if pin.loader_path() != absolute {
            return Err(Error::Unsupported(
                "MOSS prepared token path mismatch".into(),
            ));
        }
        // Refuse identity drift without a callbackless full-file drift audit. The seal already
        // authenticates content; metadata admission checks its frozen digest and exact size.
        check_pin(&pin, check)?;
        if repo == IMPORTED_TRANSFORMER_REPOSITORY {
            return Ok(Self {
                #[cfg(feature = "test-support")]
                fixture_digest: None,
                role,
                repo,
                revision,
                relative: relative.into(),
                pin,
            });
        }
        let expected = moss_image_asset(repo, revision, relative)
            .ok_or_else(|| Error::Unsupported("unknown frozen MOSS asset".into()))?;
        let digest = pin
            .require_content_sha256()?
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        if pin.target_fingerprint().size != expected.bytes || digest != expected.sha256 {
            return Err(Error::Unsupported(format!(
                "MOSS asset content mismatch for {repo}@{revision}/{relative}; provision the exact frozen file"
            )));
        }
        check_pin(&pin, check)?;
        Ok(Self {
            #[cfg(feature = "test-support")]
            fixture_digest: None,
            role,
            repo,
            revision,
            relative: relative.into(),
            pin,
        })
    }
    pub(crate) fn bytes(&self) -> Result<Vec<u8>> {
        self.read_bytes(false)
    }
    fn weight_bytes(&self) -> Result<Vec<u8>> {
        self.read_bytes(true)
    }
    fn read_bytes(&self, weights: bool) -> Result<Vec<u8>> {
        self.pin.read_unchanged(|path| {
            let (bytes, actual): (Vec<u8>, [u8; 32]) = if weights {
                mlx_gen::gen_core::weightsmeta::read_hashed_file(path)?
            } else {
                let bytes = std::fs::read(path)?;
                let digest = Sha256::digest(&bytes).into();
                (bytes, digest)
            };
            #[cfg(feature = "test-support")]
            if let Some(expected) = self.fixture_digest {
                if actual[..] != expected[..]
                    || actual[..] != self.pin.require_content_sha256()?[..]
                {
                    return Err(Error::Unsupported(
                        "synthetic fixture consumed bytes changed".into(),
                    ));
                }
                return Ok(bytes);
            }
            if self.repo == IMPORTED_TRANSFORMER_REPOSITORY {
                if bytes.len() as u64 != self.pin.target_fingerprint().size
                    || actual[..] != self.pin.require_content_sha256()?[..]
                {
                    return Err(Error::Unsupported(
                        "imported transformer bytes changed".into(),
                    ));
                }
                return Ok(bytes);
            }
            // Authenticate the same owned buffer used by parsers/tensor copies, closing reopen
            // swap/restore ambiguity. No parser silently reopens the pathname after this check.
            let expected = moss_image_asset(self.repo, self.revision, &self.relative)
                .ok_or_else(|| Error::Unsupported("unknown MOSS byte identity".into()))?;
            if bytes.len() as u64 != expected.bytes
                || actual
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    != expected.sha256
            {
                return Err(Error::Unsupported(format!(
                    "consumed MOSS bytes mismatch: {}",
                    self.relative
                )));
            }
            Ok(bytes)
        })
    }
    /// Metadata admission reads only the bounded header of an unchanged authenticated seal.
    /// Materialization separately authenticates the complete consumed buffer in `bytes`.
    pub(crate) fn headers(&self) -> Result<Vec<SafetensorsTensorHeader>> {
        self.headers_with_check(&mut || Ok(()))
    }
    pub(crate) fn headers_with_check(
        &self,
        check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
    ) -> Result<Vec<SafetensorsTensorHeader>> {
        static CACHE: OnceLock<Mutex<HashMap<[u8; 32], Vec<SafetensorsTensorHeader>>>> =
            OnceLock::new();
        check_pin(&self.pin, check)?;
        let key = *self.pin.require_content_sha256()?;
        let cache = CACHE.get_or_init(Mutex::default);
        let cached = cache
            .lock()
            .map_err(|_| Error::Msg("MOSS header cache poisoned".into()))?
            .get(&key)
            .cloned();
        if let Some(headers) = cached {
            check_pin(&self.pin, check)?;
            return Ok(headers);
        }
        let headers = pinned_headers_with_check(&self.pin, check)?;
        cache
            .lock()
            .map_err(|_| Error::Msg("MOSS header cache poisoned".into()))?
            .insert(key, headers.clone());
        Ok(headers)
    }
    pub(crate) fn json(&self) -> Result<serde_json::Value> {
        serde_json::from_slice(&self.bytes()?)
            .map_err(|e| Error::Msg(format!("{}: {e}", self.relative)))
    }
    pub(crate) fn receipt(&self) -> Result<MossImageAssetReceipt> {
        self.pin.verify_unchanged()?;
        // File components may have caller-specific lexical names; the verified frozen relative
        // identity describes consumed bytes, while the retained token still binds the actual file.
        Ok(MossImageAssetReceipt {
            role: self.role,
            repository: self.repo.into(),
            revision: self.revision.into(),
            relative_path: self.relative.clone(),
            sha256: self
                .pin
                .require_content_sha256()?
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
        })
    }
}
// Keep callback errors typed: `read_exact` retries Interrupted and an IO wrapper would otherwise
// erase Canceled. Each actual read is capped, including the parser's large header buffer read.
const HEADER_READ_BYTES: usize = 64 * 1024;
fn checked_headers(
    reader: impl Read,
    file_len: u64,
    source: &Path,
    check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
) -> mlx_gen::gen_core::Result<Vec<SafetensorsTensorHeader>> {
    struct CheckedReader<'a, R> {
        reader: R,
        check: &'a mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
        failure: Option<mlx_gen::gen_core::Error>,
    }
    impl<R: Read> Read for CheckedReader<'_, R> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            if let Err(error) = (self.check)() {
                self.failure = Some(error);
                return Err(std::io::Error::other("MOSS header check failed"));
            }
            let len = out.len().min(HEADER_READ_BYTES);
            let result = self.reader.read(&mut out[..len]);
            if let Err(error) = (self.check)() {
                self.failure = Some(error);
                return Err(std::io::Error::other("MOSS header check failed"));
            }
            result
        }
    }
    check()?;
    let mut reader = CheckedReader {
        reader,
        check,
        failure: None,
    };
    let parsed = safetensors_reader_tensor_locations(&mut reader, file_len, source);
    if let Some(error) = reader.failure {
        return Err(error);
    }
    (reader.check)()?;
    Ok(parsed?
        .tensors
        .into_iter()
        .map(|tensor| tensor.header)
        .collect())
}
fn check_pin(
    pin: &PinnedWeightsFile,
    check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
) -> mlx_gen::gen_core::Result<()> {
    check()?;
    pin.ensure_unchanged()?;
    check()
}
fn pinned_headers_with_check(
    pin: &PinnedWeightsFile,
    check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
) -> mlx_gen::gen_core::Result<Vec<SafetensorsTensorHeader>> {
    check_pin(pin, check)?;
    let file = mlx_gen::gen_core::load_activity::reader::open_with_phase(
        pin.loader_path(),
        mlx_gen::gen_core::LoadActivityPhase::Checking,
    )?;
    let parsed = checked_headers(
        file,
        pin.target_fingerprint().size,
        pin.loader_path(),
        check,
    );
    check_pin(pin, check)?;
    parsed
}
#[derive(Clone)]
pub(crate) struct Sources {
    pub selection: Option<MossImageAcceleration>,
    pub ordinary: Vec<Asset>,
    pub optional: Vec<Asset>,
    pub config: MossImageConfig,
}
fn dir(source: &WeightsSource) -> Result<&Path> {
    match source {
        WeightsSource::Dir(p) => Ok(p),
        _ => Err(Error::Unsupported(
            "MOSS primary/shared components require an exact snapshot directory".into(),
        )),
    }
}
fn role(relative: &str) -> MossImageAssetRole {
    if relative.starts_with("transformer/") {
        MossImageAssetRole::Transformer
    } else if relative.starts_with("text_encoder/") {
        MossImageAssetRole::TextEncoder
    } else if relative.starts_with("tokenizer/") {
        MossImageAssetRole::Tokenizer
    } else if relative.starts_with("scheduler/") {
        MossImageAssetRole::Scheduler
    } else {
        MossImageAssetRole::Vae
    }
}
fn snapshot_files(selection: Option<MossImageAcceleration>) -> impl Iterator<Item = &'static str> {
    SNAPSHOT_FILES.iter().copied().filter(move |relative| {
        *relative != "LICENSE"
            && (!relative.starts_with("transformer/")
                || selection.is_some_and(|m| !m.uses_replacement_transformer()))
    })
}
fn transformer_config(
    selection: Option<MossImageAcceleration>,
    ordinary: &[Asset],
    optional: &[Asset],
) -> Result<MossImageConfig> {
    if selection.is_none() {
        return Ok(MossImageConfig::default());
    }
    let assets = if selection.is_some_and(MossImageAcceleration::uses_replacement_transformer) {
        optional
    } else {
        ordinary
    };
    MossImageConfig::from_json(
        &assets
            .iter()
            .find(|a| a.relative == "transformer/config.json")
            .ok_or_else(|| Error::Msg("missing selected MOSS transformer config".into()))?
            .json()?,
    )
    .map_err(Into::into)
}
impl Sources {
    pub(crate) fn clear_cache(&self) -> Result<()> {
        #[cfg(feature = "test-support")]
        if self.is_fixture() {
            crate::test_support::ensure_cpu()?;
            return Ok(());
        }
        mlx_rs::memory::clear_cache();
        Ok(())
    }
    pub(crate) fn drain_cache(&self) -> Result<()> {
        #[cfg(feature = "test-support")]
        if self.is_fixture() {
            crate::test_support::ensure_cpu()?;
            return Ok(());
        }
        mlx_gen::residency::drain_allocator_cache();
        Ok(())
    }
    pub(crate) fn request_workspace_bytes(
        &self,
        width: u32,
        height: u32,
        expanded: usize,
        context: u32,
        branches: u32,
    ) -> Result<u64> {
        #[cfg(feature = "test-support")]
        if self.is_fixture() {
            return Ok(
                crate::memory_strategy::request_workspace_bytes_with_staging(
                    width,
                    height,
                    expanded,
                    context,
                    branches,
                    self.load_staging_bytes()?,
                )?,
            );
        }
        if self
            .selection
            .is_some_and(|mode| mode == MossImageAcceleration::Turbo4Fp32 || mode.is_turbo8())
            || self
                .ordinary
                .iter()
                .any(|asset| asset.repo == IMPORTED_TRANSFORMER_REPOSITORY)
        {
            return Ok(
                crate::memory_strategy::request_workspace_bytes_with_staging(
                    width,
                    height,
                    expanded,
                    context,
                    branches,
                    self.load_staging_bytes()?,
                )?,
            );
        }
        Ok(crate::memory_strategy::request_workspace_bytes(
            width, height, expanded, context, branches,
        )?)
    }
    pub(crate) fn load_staging_bytes(&self) -> Result<u64> {
        #[cfg(feature = "test-support")]
        if self.is_fixture() {
            let facts = crate::training_memory::FootprintFacts::from_sources(self)
                .map_err(|e| Error::Unsupported(e.to_string()))?;
            let encoder = crate::training_memory::encoder_work(&facts.encoder_config, 4096)
                .map_err(|e| Error::Unsupported(e.to_string()))?;
            return encoder
                .checked_add(facts.largest_source_shard)
                .ok_or_else(|| Error::Unsupported("fixture load workspace overflow".into()));
        }
        // A caller-owned single file may exceed the published package's largest shard.
        Ok(self
            .ordinary
            .iter()
            .chain(&self.optional)
            .filter(|asset| asset.relative.ends_with(".safetensors"))
            .map(|asset| asset.pin.target_fingerprint().size)
            .max()
            .unwrap_or(0)
            .max(crate::memory_strategy::published_source_staging_bytes(
                self.selection.unwrap_or(MossImageAcceleration::Off),
            )?))
    }
    pub(crate) fn working_set_budget(&self) -> Result<Option<u64>> {
        #[cfg(feature = "test-support")]
        if self.is_fixture() {
            crate::test_support::ensure_cpu()?;
            return Ok(Some(crate::test_support::HOST_CAP_BYTES));
        }
        Ok(mlx_gen::memory::recommended_working_set_bytes())
    }
    pub(crate) fn is_fixture(&self) -> bool {
        #[cfg(feature = "test-support")]
        {
            !self.ordinary.is_empty()
                && self
                    .ordinary
                    .iter()
                    .all(|asset| asset.fixture_digest.is_some())
        }
        #[cfg(not(feature = "test-support"))]
        {
            false
        }
    }
    pub(crate) fn source_identity(&self, variant: MossImageVariant) -> String {
        if self.is_fixture() {
            let mut hash = Sha256::new();
            for asset in &self.ordinary {
                hash.update(asset.relative.as_bytes());
                hash.update(asset.pin.content_or_identity_digest());
            }
            format!(
                "synthetic-moss-full-pipeline-v1:{}:{:x}",
                variant.provider_id(),
                hash.finalize()
            )
        } else if let Some(asset) = self
            .ordinary
            .iter()
            .find(|asset| asset.repo == IMPORTED_TRANSFORMER_REPOSITORY)
        {
            let digest = asset
                .pin
                .content_or_identity_digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            format!(
                "moss-image-import@{digest};config@{};shared@{}",
                variant.revision(),
                SFT_REVISION
            )
        } else {
            format!(
                "{}@{};shared@{}",
                variant.repository(),
                variant.revision(),
                SFT_REVISION
            )
        }
    }
    pub(crate) fn prepare(variant: MossImageVariant, spec: &LoadSpec) -> Result<Self> {
        // Price the exact selected replacement in the ordinary footprint/contract seam,
        // while preserving shared-only construction for the frozen built-in snapshots.
        let selection = spec
            .checkpoint_component("transformer")
            .map(|_| MossImageAcceleration::Off);
        Self::prepare_inner(variant, spec, selection, &mut || Ok(()))
    }
    pub(crate) fn selected(
        variant: MossImageVariant,
        spec: &LoadSpec,
        mode: MossImageAcceleration,
    ) -> Result<Self> {
        Self::selected_with_check(variant, spec, mode, &mut || Ok(()))
    }
    pub(crate) fn selected_with_check(
        variant: MossImageVariant,
        spec: &LoadSpec,
        mode: MossImageAcceleration,
        check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
    ) -> Result<Self> {
        Self::prepare_inner(variant, spec, Some(mode), check)
    }
    fn prepare_inner(
        variant: MossImageVariant,
        spec: &LoadSpec,
        selection: Option<MossImageAcceleration>,
        check: &mut dyn FnMut() -> mlx_gen::gen_core::Result<()>,
    ) -> Result<Self> {
        check()?;
        let imported = spec.checkpoint_component("transformer");
        if imported.is_some() && selection.is_some_and(|mode| mode.is_full_fp32()) {
            return Err(Error::Unsupported(
                "an imported MOSS transformer cannot run an FP32 acceleration mode: it would \
                 replace or expand the imported weights; use turbo4_bf16, turbo8_bf16, dmd2_bf16 or \
                 unmerged_bf16"
                    .into(),
            ));
        }
        let mode = selection.unwrap_or(MossImageAcceleration::Off);
        let full = mode.uses_replacement_transformer();
        if variant == MossImageVariant::Base
            && matches!(
                mode,
                MossImageAcceleration::Turbo4Bf16 | MossImageAcceleration::Turbo4Fp32
            )
        {
            return Err(Error::Unsupported(
                "MOSS four-step turbo requires SFT".into(),
            ));
        }
        if moss_dmd_components(mode)
            .iter()
            .any(|id| !spec.components.contains_key(*id))
        {
            return Err(Error::Unsupported(
                "MOSS selected DMD closure missing; provision the exact selected frozen components"
                    .into(),
            ));
        }
        if spec.prepared_file_pins().is_prepared() && !spec.prepared_file_pins().is_finalized() {
            return Err(Error::Unsupported(
                "MOSS unfinalized prepared source".into(),
            ));
        }
        if spec.precision != mlx_gen::Precision::Bf16 {
            return Err(Error::Unsupported("MOSS supports the official BF16 load surface; full-FP32 DMD is selected explicitly through MOSS request controls".into()));
        }
        if spec.load_shape == mlx_gen::gen_core::LoadShape::DeferredMaterialization
            && !spec.adapters.is_empty()
        {
            return Err(Error::Unsupported(
                "MOSS DeferredMaterialization does not support runtime adapters".into(),
            ));
        }
        if spec.quantize.is_some()
            || spec.control.is_some()
            || !spec.extra_controls.is_empty()
            || spec.ip_adapter.is_some()
            || spec.pid.is_some()
            || spec.identity.is_some()
            || spec.text_encoder.is_some()
        {
            return Err(Error::Unsupported("MOSS supports its frozen components and explicit DMD policies; arbitrary quantization/control/adapter/encoder overrides are unavailable".into()));
        }
        for key in spec.components.keys() {
            if ![
                "checkpoint-transformer",
                MOSS_SHARED_SNAPSHOT_COMPONENT,
                mlx_gen::gen_core::moss_image_edit::EDIT_COMPONENT,
                DMD_LORA_COMPONENT,
                DMD_TIME_COMPONENT,
                DMD_DATASPACE_COMPONENT,
                DMD_TRANSFORMER_COMPONENT,
                TURBO4_TRANSFORMER_COMPONENT,
                TURBO4_LORA_COMPONENT,
                DMD2_LORA_COMPONENT,
            ]
            .contains(&key.as_str())
            {
                return Err(Error::Unsupported(format!("unknown MOSS component {key}")));
            }
        }
        let root = dir(&spec.weights)?;
        let shared = match spec.components.get(MOSS_SHARED_SNAPSHOT_COMPONENT) {
            Some(s) => dir(s)?,
            None if variant == MossImageVariant::Sft => root,
            None => {
                return Err(Error::Unsupported(
                    "Base requires exact SFT moss-shared-snapshot components".into(),
                ))
            }
        };
        let mut ordinary = Vec::new();
        for relative in snapshot_files(selection).filter(|relative| {
            imported.is_none()
                || !relative.starts_with("transformer/")
                || *relative == "transformer/config.json"
        }) {
            let transformer = relative.starts_with("transformer/");
            let (base, repo, rev) = if transformer {
                (root, variant.repository(), variant.revision())
            } else {
                (shared, SFT_REPO, SFT_REVISION)
            };
            ordinary.push(Asset::capture_with_check(
                spec,
                base.join(relative),
                repo,
                rev,
                relative,
                role(relative),
                check,
            )?);
        }
        if selection.is_some() {
            if let Some(source) = imported {
                let WeightsSource::File(path) = source else {
                    return Err(Error::Unsupported(
                        "MOSS transformer override requires one safetensors file".into(),
                    ));
                };
                ordinary.push(Asset::capture_with_check(
                    spec,
                    path.clone(),
                    IMPORTED_TRANSFORMER_REPOSITORY,
                    IMPORTED_TRANSFORMER_REVISION,
                    IMPORTED_TRANSFORMER_PATH,
                    MossImageAssetRole::Transformer,
                    check,
                )?);
            }
        }
        // Licence identity is independently verified without inventing a receipt tensor role.
        Asset::capture_with_check(
            spec,
            root.join("LICENSE"),
            variant.repository(),
            variant.revision(),
            "LICENSE",
            MossImageAssetRole::Transformer,
            check,
        )?;
        if variant == MossImageVariant::Base {
            Asset::capture_with_check(
                spec,
                shared.join("LICENSE"),
                SFT_REPO,
                SFT_REVISION,
                "LICENSE",
                MossImageAssetRole::Vae,
                check,
            )?;
        }
        let mut optional = Vec::new();
        let (dmd_repository, dmd_revision) = variant.dmd_source();
        let lora = mode.unmerged_lora(variant).map(|lora| {
            (
                lora.component,
                (lora.repository, lora.revision, lora.relative_path),
                MossImageAssetRole::DmdLora,
            )
        });
        for (id, (repository, revision, file), role) in lora.into_iter().chain([
            (
                DMD_TIME_COMPONENT,
                (dmd_repository, dmd_revision, "time_embedding.safetensors"),
                MossImageAssetRole::DmdTime,
            ),
            (
                DMD_DATASPACE_COMPONENT,
                (dmd_repository, dmd_revision, "dataspace.safetensors"),
                MossImageAssetRole::DmdDataspace,
            ),
        ]) {
            if let Some(source) = spec
                .components
                .get(id)
                .filter(|_| moss_dmd_components(mode).contains(&id))
            {
                let path = match source {
                    WeightsSource::File(p) => p.clone(),
                    WeightsSource::Dir(p) => p.join(file),
                };
                optional.push(Asset::capture_with_check(
                    spec, path, repository, revision, file, role, check,
                )?);
            }
        }
        if let Some(source) = spec
            .components
            .get(mode.transformer_component())
            .filter(|_| full)
        {
            let path = dir(source)?;
            let root = if path.file_name().is_some_and(|p| p == "transformer") {
                path.parent()
                    .ok_or_else(|| Error::Msg("invalid DMD transformer directory".into()))?
            } else {
                path
            };
            let (repository, revision) = mode.transformer_source(variant);
            for asset in MOSS_IMAGE_ASSETS.iter().filter(|a| {
                a.repository == repository && a.relative_path.starts_with("transformer/")
            }) {
                optional.push(Asset::capture_with_check(
                    spec,
                    root.join(asset.relative_path),
                    repository,
                    revision,
                    asset.relative_path,
                    MossImageAssetRole::Transformer,
                    check,
                )?);
            }
        }
        check()?;
        let sources = Self {
            selection,
            config: transformer_config(selection, &ordinary, &optional)?,
            ordinary,
            optional,
        };
        if selection.is_some() && !full && imported.is_none() {
            sources.verify_index(
                false,
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            )?;
        }
        sources.verify_index(false, "text_encoder/model.safetensors.index.json")?;
        if sources
            .optional
            .iter()
            .any(|a| a.relative == "transformer/config.json")
        {
            sources.verify_index(
                true,
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            )?;
        }
        MossImageSchedulerConfig::from_json(
            &sources.find("scheduler/scheduler_config.json")?.json()?,
        )?;
        let vae = sources.find("vae/config.json")?.json()?;
        if vae["decoder_block_out_channels"] != serde_json::json!([96, 192, 384, 384])
            || vae["block_out_channels"] != serde_json::json!([128, 256, 512, 512])
            || vae["latent_channels"] != 32
            || vae["batch_norm_eps"] != 0.0001
        {
            return Err(Error::Unsupported(
                "MOSS small VAE configuration mismatch".into(),
            ));
        }
        check()?;
        Ok(sources)
    }
    fn verify_index(&self, optional: bool, relative: &str) -> Result<()> {
        let assets = if optional {
            &self.optional
        } else {
            &self.ordinary
        };
        let index = assets
            .iter()
            .find(|a| a.relative == relative)
            .ok_or_else(|| Error::Msg("missing MOSS shard index".into()))?;
        let value = index.json()?;
        let map = value["weight_map"]
            .as_object()
            .ok_or_else(|| Error::Msg("MOSS empty/malformed weight map".into()))?;
        if map.is_empty() {
            return Err(Error::Msg("MOSS empty weight map".into()));
        }
        let parent = Path::new(relative)
            .parent()
            .ok_or_else(|| Error::Msg("invalid MOSS index".into()))?;
        for name in map.values() {
            let name = name
                .as_str()
                .ok_or_else(|| Error::Msg("invalid MOSS shard value".into()))?;
            let rel = parent.join(name);
            if Path::new(name)
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
                || !assets.iter().any(|a| Path::new(&a.relative) == rel)
            {
                return Err(Error::Unsupported(
                    "MOSS shard index selects a foreign/missing file".into(),
                ));
            }
        }
        // Also use the shared complete-set confinement validator before any tensor source opens.
        let directory = index
            .pin
            .loader_path()
            .parent()
            .ok_or_else(|| Error::Msg("missing index parent".into()))?;
        let roots = mlx_gen::gen_core::safetensors_shards::snapshot_shard_roots(directory)?;
        let _ = mlx_gen::gen_core::safetensors_shards::resolve_indexed_safetensors_shards(
            directory,
            index
                .pin
                .loader_path()
                .file_name()
                .and_then(|p| p.to_str())
                .ok_or_else(|| Error::Msg("invalid shard index filename".into()))?,
            &roots,
        )?;
        Ok(())
    }
    pub(crate) fn find(&self, relative: &str) -> Result<&Asset> {
        self.ordinary
            .iter()
            .find(|a| a.relative == relative)
            .ok_or_else(|| Error::Msg(format!("missing MOSS {relative}")))
    }
    pub(crate) fn mode_assets(&self, mode: MossImageAcceleration) -> Result<Vec<&Asset>> {
        if self.selection.is_some_and(|selected| selected != mode) {
            return Err(Error::Unsupported(
                "MOSS prepared source mode mismatch".into(),
            ));
        }
        let full = mode.uses_replacement_transformer();
        let mut assets: Vec<_> = self
            .ordinary
            .iter()
            .filter(|a| !full || a.role != MossImageAssetRole::Transformer)
            .collect();
        let needed = moss_dmd_components(mode);
        for id in needed {
            let found: Vec<_> = self
                .optional
                .iter()
                .filter(|a| match *id {
                    DMD_LORA_COMPONENT | TURBO4_LORA_COMPONENT | DMD2_LORA_COMPONENT => {
                        a.role == MossImageAssetRole::DmdLora
                    }
                    DMD_TIME_COMPONENT => a.role == MossImageAssetRole::DmdTime,
                    DMD_DATASPACE_COMPONENT => a.role == MossImageAssetRole::DmdDataspace,
                    DMD_TRANSFORMER_COMPONENT | TURBO4_TRANSFORMER_COMPONENT => {
                        a.role == MossImageAssetRole::Transformer
                    }
                    _ => false,
                })
                .collect();
            if found.is_empty() {
                return Err(Error::Unsupported(format!(
                    "MOSS requested mode needs {id}; provision its exact frozen assets"
                )));
            }
            assets.extend(found);
        }
        Ok(assets)
    }
    pub(crate) fn ensure_unchanged(&self) -> Result<()> {
        for a in self.ordinary.iter().chain(&self.optional) {
            a.pin.verify_unchanged()?;
        }
        Ok(())
    }
    pub(crate) fn transformer(
        &self,
        mode: MossImageAcceleration,
        cancel: &CancelFlag,
    ) -> Result<Transformer> {
        let assets = self.mode_assets(mode)?;
        let mut weights = read_weights(
            assets.iter().copied().filter(|a| {
                a.role == MossImageAssetRole::Transformer && a.relative.ends_with(".safetensors")
            }),
            |_| true,
            cancel,
        )?;
        for i in 0..self.config.num_layers {
            let key = format!("layers.{i}.proj.qkv.weight");
            if weights.peek(&key).is_none() {
                continue;
            }
            let targets = ["q", "k", "v"].map(|part| format!("layers.{i}.proj.{part}.weight"));
            if targets.iter().any(|target| weights.peek(target).is_some()) {
                return Err(Error::Unsupported(
                    "MOSS checkpoint mixes fused and split QKV".into(),
                ));
            }
            if let Some(projection) = weights.source_projection(&key)? {
                weights.insert_split_projection(&key, projection, &targets)?;
            } else {
                use mlx_rs::ops::indexing::IndexOp;
                let fused = weights.require(&key)?.clone();
                if fused.shape() != [3 * self.config.dim as i32, self.config.dim as i32] {
                    return Err(Error::Unsupported("MOSS fused QKV shape mismatch".into()));
                }
                let width = self.config.dim as i32;
                for (part, target) in targets.iter().enumerate() {
                    let start = part as i32 * width;
                    weights.insert(target, fused.index((start..start + width, ..)));
                }
            }
            let base = key.trim_end_matches(".weight");
            for suffix in [".weight", ".weight_scale", ".comfy_quant", ".input_scale"] {
                weights.remove(&format!("{base}{suffix}"));
            }
        }
        let native_keys = weights.native_tensor_keys();
        // These companions are consumed by shared native projections, not model modules.
        for key in native_keys.iter().filter(|key| !key.ends_with(".weight")) {
            let _ = weights.get(key);
        }
        let dtype = if mode.uses_replacement_transformer() {
            Dtype::Float32
        } else {
            Dtype::Bfloat16
        };
        let checks = weights.clone();
        if checks.keys().any(|k| {
            !native_keys.contains(k)
                && checks.get(k).is_some_and(|a| {
                    a.dtype()
                        != if k == "rope.bands" {
                            Dtype::Float32
                        } else {
                            dtype
                        }
                })
        }) {
            return Err(Error::Unsupported(
                "MOSS transformer source dtype mismatch".into(),
            ));
        }
        drop(checks);
        if mode == MossImageAcceleration::Turbo8Fp32 {
            weights.cast_all(Dtype::Float32)?;
        }
        let mut model = Transformer::load(&weights, Geometry::from(&self.config))?;
        if !weights.unused_keys().is_empty() {
            return Err(Error::Unsupported(format!(
                "unconsumed MOSS transformer tensors: {:?}",
                weights.unused_keys()
            )));
        }
        weights.materialize_accessed()?;
        weights.remove_accessed();
        let legacy_dmd = mode == MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16);
        if mode.applies_unmerged_lora() {
            let lora = read_weights(
                assets
                    .iter()
                    .copied()
                    .filter(|a| a.role == MossImageAssetRole::DmdLora),
                |_| true,
                cancel,
            )?;
            if lora.len() != unmerged_lora_shapes(mode).len() {
                return Err(Error::Unsupported(
                    "incomplete/extra MOSS distillation LoRA tensors".into(),
                ));
            }
            if legacy_dmd {
                let replacements = read_weights(
                    assets
                        .iter()
                        .copied()
                        .filter(|a| a.role == MossImageAssetRole::DmdTime),
                    |_| true,
                    cancel,
                )?;
                if replacements.len() != 6 {
                    return Err(Error::Unsupported(
                        "incomplete/extra MOSS time replacement tensors".into(),
                    ));
                }
                model.install_dmd(&lora, &replacements, 128)?;
                replacements.materialize_accessed()?;
                if !replacements.unused_keys().is_empty() {
                    return Err(Error::Unsupported(
                        "unconsumed MOSS time replacement tensors".into(),
                    ));
                }
            } else if mode == MossImageAcceleration::Dmd2Bf16 {
                model.install_peft_lora(&lora, &DMD2_TRUNK_MODULES)?;
            } else {
                model.install_distillation_lora(&lora, 128, mode.rounds_lora_residual())?;
            }
            lora.materialize_accessed()?;
            if !lora.unused_keys().is_empty() {
                return Err(Error::Unsupported(
                    "unconsumed MOSS distillation LoRA tensors".into(),
                ));
            }
        }
        model.materialize_owned(cancel)?;
        self.ensure_unchanged()?;
        Ok(model)
    }

    pub(crate) fn transformer_streamed(
        &self,
        mode: MossImageAcceleration,
        window_size: usize,
        cancel: &CancelFlag,
    ) -> Result<Transformer> {
        if mode.applies_unmerged_lora()
            || mode == MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16)
        {
            return Err(Error::Unsupported(
                "MOSS block-streamed execution does not support unmerged DMD overlays".into(),
            ));
        }
        let assets = self.mode_assets(mode)?;
        let mut paths = Vec::new();
        for a in assets.iter().copied().filter(|a| {
            a.role == MossImageAssetRole::Transformer && a.relative.ends_with(".safetensors")
        }) {
            a.pin.verify_unchanged()?;
            paths.push(a.pin.loader_path().to_path_buf());
        }
        let dtype =
            if mode.uses_replacement_transformer() || mode == MossImageAcceleration::Turbo8Fp32 {
                Dtype::Float32
            } else {
                Dtype::Bfloat16
            };
        let model = Transformer::load_streamed(
            paths,
            Geometry::from(&self.config),
            dtype,
            window_size,
            cancel,
        )?;
        self.ensure_unchanged()?;
        Ok(model)
    }

    pub(crate) fn load_vae(&self, cancel: &CancelFlag) -> Result<mlx_gen_flux2::vae::Flux2Vae> {
        let vae_weights = read_weights(
            self.ordinary
                .iter()
                .filter(|a| a.relative == "vae/diffusion_pytorch_model.safetensors"),
            |k| {
                k.starts_with("decoder.")
                    || k.starts_with("post_quant_conv.")
                    || k == "bn.running_mean"
                    || k == "bn.running_var"
            },
            cancel,
        )?;
        let vae = mlx_gen_flux2::vae::Flux2Vae::from_weights_decode_only(
            &vae_weights,
            &mlx_gen_flux2::vae::Flux2VaeDecoderConfig {
                block_out_channels: if self.is_fixture() {
                    [32; 4]
                } else {
                    [96, 192, 384, 384]
                },
            },
        )?;
        vae_weights.materialize_accessed()?;
        if !vae_weights.unused_keys().is_empty() {
            return Err(Error::Unsupported(format!(
                "unconsumed MOSS VAE tensors {:?}",
                vae_weights.unused_keys()
            )));
        }
        Ok(vae)
    }
}
pub(crate) fn read_weights<'a>(
    assets: impl Iterator<Item = &'a Asset>,
    include: impl Fn(&str) -> bool,
    cancel: &CancelFlag,
) -> Result<Weights> {
    let mut tensors = HashMap::new();
    let mut declarations = Vec::new();
    let mut read_paths = Vec::new();
    for asset in assets {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let bytes = asset.weight_bytes()?;
        read_paths.push(asset.pin.canonical_target_path().to_path_buf());
        let meta = CheckpointMeta::from_bytes(bytes)?;
        declarations.extend(meta.metadata("_quantization_metadata").map(str::to_owned));
        let expected = match asset.role {
            MossImageAssetRole::DmdLora if asset.repo == DMD2_REPO => Some(dmd2_lora_shapes()),
            MossImageAssetRole::DmdLora => Some(dmd_lora_shapes()),
            MossImageAssetRole::DmdTime => Some(dmd_replacement_shapes()),
            MossImageAssetRole::DmdDataspace => Some(
                [
                    ("latent_mix.Q".into(), vec![128, 128]),
                    ("step_codes".into(), vec![8]),
                ]
                .into_iter()
                .collect(),
            ),
            _ => None,
        };
        if let Some(expected) = expected {
            let views = meta
                .keys()
                .map(|key| {
                    Ok((
                        key.to_string(),
                        meta.tensor(key)
                            .ok_or_else(|| Error::MissingTensor(key.into()))?,
                    ))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            validate_dmd_tensors(&views, &expected)?;
        }
        for key in meta.keys().filter(|k| {
            include(k)
                || mlx_gen::gen_core::checkpoint_codec::projection_companion_base(k)
                    .is_some_and(|b| include(&format!("{b}.weight")))
        }) {
            let t = meta
                .tensor(key)
                .ok_or_else(|| Error::MissingTensor(key.into()))?;
            if mlx_gen::gen_core::checkpoint_codec::checkpoint_execution_metadata(
                key,
                &format!("{:?}", t.dtype),
                t.shape,
                t.data,
            )? {
                continue;
            }
            let dtype = match t.dtype {
                mlx_gen::gen_core::weightsmeta::Dtype::BF16 => Dtype::Bfloat16,
                mlx_gen::gen_core::weightsmeta::Dtype::F32 => Dtype::Float32,
                mlx_gen::gen_core::weightsmeta::Dtype::F16 => Dtype::Float16,
                mlx_gen::gen_core::weightsmeta::Dtype::I8 => Dtype::Int8,
                mlx_gen::gen_core::weightsmeta::Dtype::U8
                | mlx_gen::gen_core::weightsmeta::Dtype::F8_E4M3
                | mlx_gen::gen_core::weightsmeta::Dtype::F8_E5M2
                | mlx_gen::gen_core::weightsmeta::Dtype::F8_E8M0 => Dtype::Uint8,
                _ => {
                    return Err(Error::Unsupported(format!(
                        "unsupported MOSS tensor {key} storage {:?}",
                        t.dtype
                    )))
                }
            };
            let shape = t
                .shape
                .iter()
                .map(|d| {
                    i32::try_from(*d)
                        .map_err(|_| Error::Msg("MOSS shape exceeds backend range".into()))
                })
                .collect::<Result<Vec<_>>>()?;
            // SAFETY: CheckpointMeta validates shape, dtype, range and owned payload length; MLX
            // copies bytes into its own storage before the immutable owned source is released.
            let array = unsafe { Array::from_raw_data(t.data.as_ptr().cast(), &shape, dtype) };
            if tensors.insert(key.to_string(), array).is_some() {
                return Err(Error::Unsupported(format!("duplicate MOSS tensor {key}")));
            }
        }
    }
    #[cfg(feature = "model-inference-proof")]
    mlx_gen::gen_core::model_input_proof::record_reader_paths(
        "mlx-gen-moss-image::loader::read_weights",
        mlx_gen::gen_core::model_input_proof::InputRole::ModelWeights,
        &read_paths,
    );
    Weights::from_source_map(tensors, &read_paths, &declarations)
}
pub(crate) fn fp32_map(w: &Weights) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut result = BTreeMap::new();
    for key in w.keys() {
        let a = w.require(key)?;
        if a.dtype() != Dtype::Float32 {
            return Err(Error::Unsupported(format!("MOSS {key} must be FP32")));
        }
        mlx_gen::exec_policy::materialize(a)?;
        let v = a
            .try_as_slice::<f32>()
            .map_err(|e| Error::Msg(e.to_string()))?
            .to_vec();
        if v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Unsupported(format!(
                "MOSS {key} has nonfinite values"
            )));
        }
        result.insert(key.into(), v);
    }
    Ok(result)
}

#[cfg(test)]
mod cpu_tests {
    #[test]
    fn base_import_preparation_accepts_replacement_but_still_refuses_dmd_components() {
        let tmp = tempfile::tempdir().unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().join("base")))
            .with_checkpoint_component(
                "transformer",
                WeightsSource::File(tmp.path().join("imported.safetensors")),
            );
        spec.components.insert(
            MOSS_SHARED_SNAPSHOT_COMPONENT.into(),
            WeightsSource::Dir(tmp.path().join("shared")),
        );
        // Stop at the first source-preparation callback after component validation. This
        // exercises the Base guard without depending on native filesystem error wording.
        let mut checks = 0;
        let error = Sources::prepare_inner(
            MossImageVariant::Base,
            &spec,
            Some(MossImageAcceleration::Off),
            &mut || {
                checks += 1;
                if checks == 2 {
                    Err(mlx_gen::gen_core::Error::Unsupported(
                        "reached-source-preparation".into(),
                    ))
                } else {
                    Ok(())
                }
            },
        )
        .err()
        .unwrap()
        .to_string();
        assert_eq!(checks, 2);
        assert!(error.contains("reached-source-preparation"), "{error}");
        spec.components.insert(
            DMD_LORA_COMPONENT.into(),
            WeightsSource::File(tmp.path().join("dmd.safetensors")),
        );
        // An installed acceleration package passes the component check on Base too.
        let mut checks = 0;
        let error = Sources::prepare_inner(
            MossImageVariant::Base,
            &spec,
            Some(MossImageAcceleration::Off),
            &mut || {
                checks += 1;
                if checks == 2 {
                    Err(mlx_gen::gen_core::Error::Unsupported(
                        "reached-source-preparation".into(),
                    ))
                } else {
                    Ok(())
                }
            },
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("reached-source-preparation"), "{error}");
        // The four-step package was distilled on SFT.
        let error = Sources::prepare_inner(
            MossImageVariant::Base,
            &spec,
            Some(MossImageAcceleration::Turbo4Bf16),
            &mut || Ok(()),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("four-step turbo requires SFT"), "{error}");
    }

    fn header_fixture() -> Vec<u8> {
        let header = serde_json::json!({
            "__metadata__": { "padding": "x".repeat(HEADER_READ_BYTES * 2 + 17) },
            "weight": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] }
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0, 0, 128, 63, 0, 0, 0, 128]);
        bytes
    }

    /// File I/O and owned-buffer authentication only; never constructs a model or MLX array.
    #[cfg(feature = "test-support")]
    #[test]
    fn authenticated_owned_bytes_and_bounded_headers_report_shared_source_progress() {
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("renamed-weights");
        let bytes = header_fixture();
        std::fs::write(&path, &bytes).unwrap();
        let asset = Asset {
            role: MossImageAssetRole::Transformer,
            repo: SFT_REPO,
            revision: SFT_REVISION,
            relative: "fixture.safetensors".into(),
            pin: PinnedWeightsFile::pin(&path).unwrap(),
            fixture_digest: Some(Sha256::digest(&bytes).into()),
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let output = events.clone();
        let _observer = mlx_gen::gen_core::LoadActivityObserver::new(move |event| {
            output.lock().unwrap().push(event)
        });
        let context = mlx_gen::gen_core::LoadActivityContext::capture()
            .with_components([(path.clone(), "transformer".to_owned())]);
        let _scope = context.install();
        assert_eq!(asset.weight_bytes().unwrap(), bytes);
        {
            let events = events.lock().unwrap();
            let reports: Vec<_> = events
                .iter()
                .flatten()
                .filter(|event| event.phase == mlx_gen::gen_core::LoadActivityPhase::Loading)
                .collect();
            assert!(!reports.is_empty());
            assert!(reports.iter().all(|event| event.component == "transformer"
                && event.file == path
                && event.total_bytes == Some(bytes.len() as u64)));
            assert_eq!(
                reports.iter().map(|event| event.bytes_read).max(),
                Some(bytes.len() as u64)
            );
            assert_eq!(events.last(), Some(&None));
        }
        events.lock().unwrap().clear();
        let headers = pinned_headers_with_check(&asset.pin, &mut || Ok(())).unwrap();
        assert_eq!(headers.len(), 1);
        {
            let events = events.lock().unwrap();
            let reports: Vec<_> = events
                .iter()
                .flatten()
                .filter(|event| event.phase == mlx_gen::gen_core::LoadActivityPhase::Checking)
                .collect();
            assert_eq!(
                reports.iter().map(|event| event.bytes_read).max(),
                Some(bytes.len() as u64 - 8)
            );
            assert_eq!(events.last(), Some(&None));
        }
        std::fs::write(&path, b"changed").unwrap();
        assert!(
            asset.weight_bytes().is_err(),
            "the shared reader must retain pinned identity checks"
        );
    }

    #[test]
    fn metadata_reader_is_bounded_header_only_and_matches_owned_parser() {
        struct HeaderOnly<'a> {
            bytes: &'a [u8],
            position: usize,
            largest: usize,
        }
        impl Read for HeaderOnly<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                assert!(
                    self.position < self.bytes.len(),
                    "tensor payload was requested"
                );
                self.largest = self.largest.max(out.len());
                let n = out.len().min(self.bytes.len() - self.position);
                out[..n].copy_from_slice(&self.bytes[self.position..self.position + n]);
                self.position += n;
                Ok(n)
            }
        }
        let bytes = header_fixture();
        let mut reader = HeaderOnly {
            bytes: &bytes[..bytes.len() - 8],
            position: 0,
            largest: 0,
        };
        let headers = checked_headers(
            &mut reader,
            bytes.len() as u64,
            Path::new("literal"),
            &mut || Ok(()),
        )
        .unwrap();
        assert_eq!(reader.position, bytes.len() - 8);
        assert_eq!(reader.largest, HEADER_READ_BYTES);
        let owned = CheckpointMeta::from_bytes(bytes).unwrap();
        let tensor = owned.tensor("weight").unwrap();
        assert_eq!(
            headers,
            vec![SafetensorsTensorHeader {
                name: "weight".into(),
                dtype: tensor.dtype,
                shape: tensor.shape.to_vec(),
                data_bytes: tensor.data.len() as u64
            }]
        );
    }

    #[test]
    fn metadata_reader_cancellation_is_typed_before_and_between_reads() {
        use std::cell::Cell;
        struct Observed<'a> {
            bytes: std::io::Cursor<&'a [u8]>,
            reads: &'a Cell<usize>,
        }
        impl Read for Observed<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                self.reads.set(self.reads.get() + 1);
                self.bytes.read(out)
            }
        }
        let bytes = header_fixture();
        let reads = Cell::new(0);
        let mut reader = Observed {
            bytes: std::io::Cursor::new(&bytes),
            reads: &reads,
        };
        assert!(matches!(
            checked_headers(
                &mut reader,
                bytes.len() as u64,
                Path::new("literal"),
                &mut || Err(mlx_gen::gen_core::Error::Canceled)
            ),
            Err(mlx_gen::gen_core::Error::Canceled)
        ));
        assert_eq!(reads.get(), 0);
        assert!(matches!(
            checked_headers(
                &mut reader,
                bytes.len() as u64,
                Path::new("literal"),
                &mut || if reads.get() >= 2 {
                    Err(mlx_gen::gen_core::Error::Canceled)
                } else {
                    Ok(())
                }
            ),
            Err(mlx_gen::gen_core::Error::Canceled)
        ));
        assert_eq!(reads.get(), 2);
        assert_eq!(reader.bytes.position(), 8 + HEADER_READ_BYTES as u64);
        let spec = LoadSpec::new(WeightsSource::Dir("must-not-be-opened".into()));
        assert!(matches!(
            crate::memory_strategy::selected_asset_facts_with_check(
                MossImageVariant::Sft,
                &spec,
                MossImageAcceleration::Off,
                &mut || Err(mlx_gen::gen_core::Error::Canceled)
            ),
            Err(mlx_gen::gen_core::Error::Canceled)
        ));
    }

    #[test]
    fn metadata_reader_refuses_malformed_truncated_and_out_of_bounds_headers() {
        let valid = header_fixture();
        let mut invalid = vec![
            100_000_001_u64.to_le_bytes().to_vec(),
            vec![0; 7],
            valid[..12].to_vec(),
        ];
        for header in [
            "not json",
            r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,12]}}"#,
            r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        ] {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            invalid.push(bytes);
        }
        for bytes in invalid {
            assert!(checked_headers(
                bytes.as_slice(),
                bytes.len() as u64,
                Path::new("invalid"),
                &mut || Ok(())
            )
            .is_err());
        }
    }

    #[test]
    fn metadata_cache_checks_cancellation_and_pinned_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("literal.safetensors");
        let bytes = header_fixture();
        std::fs::write(&path, &bytes).unwrap();
        let asset = Asset {
            role: MossImageAssetRole::Transformer,
            repo: SFT_REPO,
            revision: SFT_REVISION,
            relative: "literal.safetensors".into(),
            pin: PinnedWeightsFile::pin(&path).unwrap(),
            #[cfg(feature = "test-support")]
            fixture_digest: None,
        };
        let first = asset.headers().unwrap();
        assert_eq!(asset.headers().unwrap(), first);
        assert!(matches!(
            asset.headers_with_check(&mut || Err(mlx_gen::gen_core::Error::Canceled)),
            Err(Error::Canceled)
        ));
        // A cache hit never permits a changed path token, even with the original digest key.
        std::fs::write(&path, b"changed").unwrap();
        assert!(asset.headers().is_err());
        // Mutation after opening/reading is also refused before returning parsed descriptors.
        std::fs::write(&path, &bytes).unwrap();
        let pin = PinnedWeightsFile::pin(&path).unwrap();
        let mut calls = 0;
        assert!(pinned_headers_with_check(&pin, &mut || {
            calls += 1;
            if calls == 5 {
                std::fs::write(&path, b"changed during header read")?;
            }
            Ok(())
        })
        .is_err());
    }

    #[test]
    fn full_prepared_closure_and_default_constructor_skip_ordinary_dit_sc26325() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("full/transformer/config.json");
        std::fs::create_dir_all(config.parent().unwrap()).unwrap();
        std::fs::write(
            &config,
            include_bytes!(
                "../../../../contracts/gen-core/tests/fixtures/moss_image/transformer_config.json"
            ),
        )
        .unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().join("ordinary-unpinned")));
        spec.components.insert(
            DMD_TRANSFORMER_COMPONENT.into(),
            WeightsSource::Dir(tmp.path().join("full")),
        );
        spec.components.insert(
            DMD_DATASPACE_COMPONENT.into(),
            WeightsSource::File(tmp.path().join("selected-data-not-yet-opened")),
        );
        let data = tmp.path().join("selected-data-not-yet-opened");
        std::fs::write(
            &data,
            b"unselected at construction; selected consumption must authenticate",
        )
        .unwrap();
        spec.prepare_with_file_pins([
            PinnedWeightsFile::pin(&config).unwrap(),
            PinnedWeightsFile::pin(data).unwrap(),
        ])
        .unwrap();
        let selected = Asset::capture(
            &spec,
            config.clone(),
            DMD_REPO,
            DMD_REVISION,
            "transformer/config.json",
            MossImageAssetRole::Transformer,
        )
        .unwrap();
        let bad = tmp.path().join("ordinary-config");
        std::fs::write(&bad, b"unselected ordinary config must not be consumed").unwrap();
        let ordinary = vec![Asset {
            #[cfg(feature = "test-support")]
            fixture_digest: None,
            pin: PinnedWeightsFile::pin(bad).unwrap(),
            role: MossImageAssetRole::Transformer,
            repo: SFT_REPO,
            revision: SFT_REVISION,
            relative: "transformer/config.json".into(),
        }];
        let full = Some(MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32));
        assert_eq!(
            transformer_config(full, &ordinary, std::slice::from_ref(&selected))
                .unwrap()
                .dim,
            3072
        );
        for mode in [
            MossImageAcceleration::Off,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            MossImageAcceleration::Turbo4Bf16,
            MossImageAcceleration::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32,
        ] {
            assert!(
                transformer_config(Some(mode), &ordinary, std::slice::from_ref(&selected)).is_err()
            );
            assert_eq!(
                snapshot_files(Some(mode))
                    .filter(|p| p.starts_with("transformer/"))
                    .count(),
                5
            );
        }
        assert_eq!(
            snapshot_files(None).collect::<Vec<_>>(),
            snapshot_files(full).collect::<Vec<_>>()
        );
        assert_eq!(snapshot_files(None).count(), 12);
        // Exact normal factory call: refusal occurs in shared-file preparation before any MLX
        // allocation/device lookup. No real-weight constructor success is claimed by this fixture.
        let error = crate::model::load_sft(&spec).err().unwrap().to_string();
        assert!(error.contains("text_encoder/config.json"), "{error}");
        assert!(!error.contains("ordinary-unpinned/transformer"), "{error}");
        std::fs::write(config, b"corrupt selected published config").unwrap();
        assert!(transformer_config(full, &ordinary, &[selected]).is_err());
    }

    use super::*;
    #[test]
    fn prepared_child_pin_authenticates_consumed_bytes_and_refuses_mutation_or_missing_pin() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("transformer");
        std::fs::create_dir(&folder).unwrap();
        let path = folder.join("config.json");
        std::fs::write(
            &path,
            include_bytes!(
                "../../../../contracts/gen-core/tests/fixtures/moss_image/transformer_config.json"
            ),
        )
        .unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
        let pin = PinnedWeightsFile::pin(&path).unwrap();
        spec.prepare_with_file_pins([pin]).unwrap();
        let asset = Asset::capture(
            &spec,
            path.clone(),
            SFT_REPO,
            SFT_REVISION,
            "transformer/config.json",
            MossImageAssetRole::Transformer,
        )
        .unwrap();
        assert_eq!(asset.bytes().unwrap().len(), 240);
        assert_eq!(
            asset.receipt().unwrap().sha256,
            moss_image_asset(SFT_REPO, SFT_REVISION, "transformer/config.json")
                .unwrap()
                .sha256
        );
        std::fs::write(&path, vec![b' '; 240]).unwrap();
        assert!(asset.bytes().is_err());
        let mut missing = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
        missing.prepare_with_file_pins([]).unwrap();
        assert!(Asset::capture(
            &missing,
            path,
            SFT_REPO,
            SFT_REVISION,
            "transformer/config.json",
            MossImageAssetRole::Transformer
        )
        .is_err());
    }
    #[test]
    fn missing_companions_and_unknown_components_fail_before_allocation() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
        assert!(Sources::prepare(MossImageVariant::Base, &spec)
            .err()
            .unwrap()
            .to_string()
            .contains("moss-shared-snapshot"));
        let mut foreign = spec.clone();
        foreign
            .components
            .insert("unrecognized".into(), WeightsSource::Dir(tmp.path().into()));
        assert!(Sources::prepare(MossImageVariant::Sft, &foreign)
            .err()
            .unwrap()
            .to_string()
            .contains("unknown MOSS component"));
        let s = Sources {
            selection: None,
            ordinary: vec![],
            optional: vec![],
            config: MossImageConfig::default(),
        };
        for mode in [
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
        ] {
            assert!(s.mode_assets(mode).is_err());
        }
    }
}
