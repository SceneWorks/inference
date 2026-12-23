//! Exact prepared asset identities, authenticated before any backend tensor allocation.
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::{
    self, weightsmeta, CancelFlag, LoadSpec, PinnedWeightsFile, WeightsSource,
};
use candle_gen::weights::Weights;
use candle_gen::{CandleError, Result};
use candle_gen_flux2::vae::{Flux2Vae, Flux2VaeDecoderConfig};
use candle_llm::models::qwen35::{Qwen35Config, Qwen35Model};
use gen_core_moss_image::moss_image::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Clone)]
pub(crate) struct Asset {
    pub pin: PinnedWeightsFile,
    pub role: MossImageAssetRole,
    pub repo: &'static str,
    pub revision: &'static str,
    pub relative: String,
    #[cfg(feature = "test-support")]
    pub fixture_digest: Option<[u8; 32]>,
}
impl Asset {
    #[cfg(test)]
    pub(crate) fn new(
        spec: &LoadSpec,
        path: PathBuf,
        role: MossImageAssetRole,
        repo: &'static str,
        revision: &'static str,
        relative: &str,
    ) -> gen_core::Result<Self> {
        Self::new_with_check(spec, path, role, repo, revision, relative, &mut || Ok(()))
    }
    fn new_with_check(
        spec: &LoadSpec,
        path: PathBuf,
        role: MossImageAssetRole,
        repo: &'static str,
        revision: &'static str,
        relative: &str,
        check: &mut dyn FnMut() -> gen_core::Result<()>,
    ) -> gen_core::Result<Self> {
        check()?;
        let path = std::path::absolute(path)?;
        let pin = if spec.prepared_file_pins().is_prepared() {
            if !spec.prepared_file_pins().is_finalized() {
                return Err(gen_core::Error::Unsupported(
                    "MOSS unfinalized prepared source".into(),
                ));
            }
            spec.prepared_file_pins()
                .get(&path)
                .cloned()
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(format!(
                        "MOSS prepared source missing {}",
                        path.display()
                    ))
                })?
        } else {
            PinnedWeightsFile::pin_with_check(&path, &mut *check)?
        };
        if pin.loader_path() != path {
            return Err(gen_core::Error::Unsupported(
                "MOSS prepared path mismatch".into(),
            ));
        }
        check()?;
        if repo != IMPORTED_TRANSFORMER_REPOSITORY {
            verify_moss_image_asset(&pin, repo, revision, relative)?;
        }
        check()?;
        Ok(Self {
            #[cfg(feature = "test-support")]
            fixture_digest: None,
            pin,
            role,
            repo,
            revision,
            relative: relative.into(),
        })
    }
    pub fn receipt(&self) -> gen_core::Result<MossImageAssetReceipt> {
        if self.repo == IMPORTED_TRANSFORMER_REPOSITORY {
            return MossImageAssetReceipt::from_imported_transformer(&self.pin);
        }
        #[cfg(feature = "test-support")]
        if self.fixture_digest.is_some() {
            self.pin.verify_unchanged()?;
            return Ok(MossImageAssetReceipt {
                role: self.role,
                repository: self.repo.into(),
                revision: self.revision.into(),
                relative_path: self.relative.clone(),
                sha256: format!("{:x}", Sha256::digest(self.authenticated_bytes()?)),
            });
        }
        MossImageAssetReceipt::from_pin(
            self.role,
            self.repo,
            self.revision,
            &self.relative,
            &self.pin,
        )
    }
    pub fn json(&self) -> gen_core::Result<serde_json::Value> {
        serde_json::from_slice(&self.authenticated_bytes()?)
            .map_err(|e| gen_core::Error::Msg(e.to_string()))
    }
    /// Authenticate the exact owned bytes subsequently parsed/materialized. A filesystem swap
    /// wholly within the pin callback cannot substitute different tensor/config/tokenizer bytes.
    pub fn authenticated_bytes(&self) -> gen_core::Result<Vec<u8>> {
        self.pin.read_unchanged(|p| {
            let (bytes, digest) = read_and_hash(p)?;
            self.verify_digest(bytes.len() as u64, &digest)?;
            Ok(bytes)
        })
    }
    #[cfg(test)]
    pub(crate) fn verify_owned_bytes(&self, bytes: &[u8]) -> gen_core::Result<()> {
        self.verify_digest(bytes.len() as u64, &Sha256::digest(bytes).into())
    }
    fn verify_digest(&self, bytes: u64, digest: &[u8; 32]) -> gen_core::Result<()> {
        if self.repo == IMPORTED_TRANSFORMER_REPOSITORY {
            if bytes != self.pin.target_fingerprint().size
                || digest != self.pin.require_content_sha256()?
            {
                return Err(gen_core::Error::Unsupported(
                    "imported transformer bytes changed".into(),
                ));
            }
            return Ok(());
        }
        #[cfg(feature = "test-support")]
        if let Some(expected) = self.fixture_digest {
            if *digest != expected || digest != self.pin.require_content_sha256()? {
                return Err(gen_core::Error::Unsupported(
                    "synthetic fixture consumed bytes changed".into(),
                ));
            }
            return Ok(());
        }
        let expected =
            moss_image_asset(self.repo, self.revision, &self.relative).ok_or_else(|| {
                gen_core::Error::Unsupported("MOSS file outside frozen manifest".into())
            })?;
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        if bytes != expected.bytes
            || hex != expected.sha256
            || digest != self.pin.require_content_sha256()?
        {
            return Err(gen_core::Error::Unsupported(format!(
                "MOSS actual consumed bytes differ from authenticated asset {}",
                self.relative
            )));
        }
        Ok(())
    }
}
/// Read a whole file while another thread hashes the chunks already in the buffer. A multi-gigabyte
/// shard costs the slower of the two instead of their sum, in the one buffer it always needed, and
/// the digest still covers exactly the returned bytes.
fn read_and_hash(path: &Path) -> std::io::Result<(Vec<u8>, [u8; 32])> {
    const CHUNK: usize = 8 * 1024 * 1024;
    let mut file = std::fs::File::open(path)?;
    let total = file.metadata()?.len();
    let context = gen_core::LoadActivityContext::capture();
    context.reset_file(path);
    let activity = context.file(gen_core::LoadActivityPhase::Loading, path, Some(total));
    let size = usize::try_from(total)
        .map_err(|_| std::io::Error::other("file size exceeds address space"))?;
    let mut data = vec![0u8; size];
    let digest = std::thread::scope(|scope| {
        let (filled, chunks) = std::sync::mpsc::channel::<&[u8]>();
        let hasher = scope.spawn(move || {
            let mut hash = Sha256::new();
            chunks.iter().for_each(|chunk| hash.update(chunk));
            hash.finalize().into()
        });
        let mut rest = data.as_mut_slice();
        let mut read = 0;
        while !rest.is_empty() {
            let (chunk, tail) = rest.split_at_mut(rest.len().min(CHUNK));
            file.read_exact(chunk)?;
            read += chunk.len() as u64;
            activity.update(read);
            filled
                .send(chunk)
                .map_err(|_| std::io::Error::other("hashing thread stopped"))?;
            rest = tail;
        }
        drop(filled);
        hasher
            .join()
            .map_err(|_| std::io::Error::other("hashing thread panicked"))
    })?;
    Ok((data, digest))
}
#[derive(Clone)]
pub(crate) struct Sources {
    pub variant: MossImageVariant,
    pub adapter_pins: Vec<PinnedWeightsFile>,
    pub selection: Option<MossImageAcceleration>,
    pub ordinary: Vec<Asset>,
    pub mixed: Option<Vec<Asset>>,
    pub full: Option<Vec<Asset>>,
    pub config: MossImageConfig,
    pub text_config: Qwen35Config,
    pub tokenizer: Asset,
    /// The optional prompt-enhancer head source, bound when its component is installed. Read
    /// only when a request generates a caption.
    pub enhancer_head: Option<Asset>,
    pub spec: LoadSpec,
    pub headers: BTreeMap<[u8; 32], Vec<weightsmeta::SafetensorsTensorHeader>>,
}
fn root(source: &WeightsSource) -> gen_core::Result<&Path> {
    match source {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(gen_core::Error::Unsupported(
            "MOSS requires a frozen snapshot directory".into(),
        )),
    }
}
fn component_file(
    spec: &LoadSpec,
    key: &str,
    (repo, revision, file): (&'static str, &'static str, &str),
    role: MossImageAssetRole,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<Asset> {
    let source = spec.components.get(key).ok_or_else(|| {
        gen_core::Error::Unsupported(format!("MOSS selected mode requires {key}"))
    })?;
    Asset::new_with_check(
        spec,
        match source {
            WeightsSource::File(p) => p.clone(),
            WeightsSource::Dir(p) => p.join(file),
        },
        role,
        repo,
        revision,
        file,
        check,
    )
}
#[cfg(test)]
fn transformer_config(
    variant: MossImageVariant,
    selection: Option<MossImageAcceleration>,
    spec: &LoadSpec,
    ordinary: &[Asset],
) -> gen_core::Result<MossImageConfig> {
    transformer_config_with_check(variant, selection, spec, ordinary, &mut || Ok(()))
}
fn transformer_config_with_check(
    variant: MossImageVariant,
    selection: Option<MossImageAcceleration>,
    spec: &LoadSpec,
    ordinary: &[Asset],
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<MossImageConfig> {
    check()?;
    let Some(mode) = selection else {
        // Construction authenticates shared inputs; each request selects its transformer.
        return Ok(MossImageConfig::default());
    };
    if mode.uses_replacement_transformer() {
        let component = mode.transformer_component();
        let source = spec.components.get(component).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("MOSS selected FP32 mode requires {component}"))
        })?;
        let dir = root(source)?;
        let path = if dir.file_name().is_some_and(|n| n == "transformer") {
            dir.join("config.json")
        } else {
            dir.join("transformer/config.json")
        };
        let (repository, revision) = mode.transformer_source(variant);
        MossImageConfig::from_json(
            &Asset::new_with_check(
                spec,
                path,
                MossImageAssetRole::Transformer,
                repository,
                revision,
                "transformer/config.json",
                check,
            )?
            .json()?,
        )
    } else {
        MossImageConfig::from_json(
            &ordinary
                .iter()
                .find(|a| a.relative == "transformer/config.json")
                .expect("static path")
                .json()?,
        )
    }
}

fn snapshot_files(selection: Option<MossImageAcceleration>) -> impl Iterator<Item = &'static str> {
    SNAPSHOT_FILES.iter().copied().filter(move |relative| {
        *relative != "LICENSE"
            && (!relative.starts_with("transformer/")
                || selection.is_some_and(|m| !m.uses_replacement_transformer()))
    })
}
impl Sources {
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
    pub fn new(variant: MossImageVariant, spec: &LoadSpec) -> gen_core::Result<Self> {
        // A replacement must contribute to the ordinary provider's footprint and memory
        // contract before load; selecting it authenticates headers, never model tensors.
        let selection = spec
            .checkpoint_component("transformer")
            .map(|_| MossImageAcceleration::Off);
        Self::prepare(variant, spec, selection, &mut || Ok(()))
    }
    pub fn selected(
        variant: MossImageVariant,
        spec: &LoadSpec,
        mode: MossImageAcceleration,
    ) -> gen_core::Result<Self> {
        Self::prepare(variant, spec, Some(mode), &mut || Ok(()))
    }
    pub fn selected_with_cancel(
        variant: MossImageVariant,
        spec: &LoadSpec,
        mode: MossImageAcceleration,
        cancel: &CancelFlag,
    ) -> gen_core::Result<Self> {
        Self::selected_with_check(variant, spec, mode, cancel, &mut || Ok(()))
    }
    pub(crate) fn selected_with_check(
        variant: MossImageVariant,
        spec: &LoadSpec,
        mode: MossImageAcceleration,
        cancel: &CancelFlag,
        check: &mut dyn FnMut() -> gen_core::Result<()>,
    ) -> gen_core::Result<Self> {
        Self::prepare(variant, spec, Some(mode), &mut || {
            preparation_check(Some(cancel))?;
            check()
        })
    }
    fn prepare(
        variant: MossImageVariant,
        spec: &LoadSpec,
        selection: Option<MossImageAcceleration>,
        check: &mut dyn FnMut() -> gen_core::Result<()>,
    ) -> gen_core::Result<Self> {
        check()?;
        let imported = spec.checkpoint_component("transformer");
        if imported.is_some() && selection.is_some_and(|mode| mode.is_full_fp32()) {
            return Err(gen_core::Error::Unsupported(
                "an imported MOSS transformer cannot run an FP32 acceleration mode: it would \
                 replace or expand the imported weights; use turbo4_bf16, turbo8_bf16, dmd2_bf16 or \
                 unmerged_bf16"
                    .into(),
            ));
        }
        let shared_only = selection.is_none();
        let mode = selection.unwrap_or(MossImageAcceleration::Off);
        let full_fp32 = mode.uses_replacement_transformer();
        if moss_dmd_components(mode)
            .iter()
            .any(|k| !spec.components.contains_key(*k))
        {
            return Err(gen_core::Error::Unsupported("MOSS selected DMD closure missing; provision frozen DMD assets for explicit request".into()));
        }
        if variant == MossImageVariant::Base
            && matches!(
                mode,
                MossImageAcceleration::Turbo4Bf16 | MossImageAcceleration::Turbo4Fp32
            )
        {
            return Err(gen_core::Error::Unsupported(
                "MOSS four-step turbo requires SFT".into(),
            ));
        }
        if spec.precision != gen_core::Precision::Bf16
            || spec.quantize.is_some()
            || spec.control.is_some()
            || !spec.extra_controls.is_empty()
            || spec.ip_adapter.is_some()
            || spec.pid.is_some()
            || spec.identity.is_some()
            || spec.text_encoder.is_some()
        {
            return Err(gen_core::Error::Unsupported(
                "MOSS supports frozen dense checkpoints and only explicit published DMD components"
                    .into(),
            ));
        }
        let allowed = [
            "checkpoint-transformer",
            gen_core::moss_image_edit::EDIT_COMPONENT,
            MOSS_SHARED_SNAPSHOT_COMPONENT,
            DMD_LORA_COMPONENT,
            DMD_TIME_COMPONENT,
            DMD_DATASPACE_COMPONENT,
            DMD_TRANSFORMER_COMPONENT,
            TURBO4_TRANSFORMER_COMPONENT,
            TURBO4_LORA_COMPONENT,
            DMD2_LORA_COMPONENT,
            PROMPT_ENHANCER_HEAD_COMPONENT,
        ];
        if spec
            .components
            .keys()
            .any(|k| !allowed.contains(&k.as_str()))
        {
            return Err(gen_core::Error::Unsupported(
                "unknown MOSS component".into(),
            ));
        }
        let base = root(&spec.weights)?;
        let shared = match spec.components.get(MOSS_SHARED_SNAPSHOT_COMPONENT) {
            Some(s) => root(s)?,
            None if variant == MossImageVariant::Sft => base,
            None => {
                return Err(gen_core::Error::Unsupported(
                    "MOSS Base requires moss-shared-snapshot pinned to frozen SFT".into(),
                ))
            }
        };
        let mut ordinary = Vec::new();
        for relative in snapshot_files(selection).filter(|relative| {
            imported.is_none()
                || !relative.starts_with("transformer/")
                || *relative == "transformer/config.json"
        }) {
            check()?;
            let tr = relative.starts_with("transformer/");
            let role = if tr {
                MossImageAssetRole::Transformer
            } else if relative.starts_with("text_encoder/") {
                MossImageAssetRole::TextEncoder
            } else if relative.starts_with("tokenizer/") {
                MossImageAssetRole::Tokenizer
            } else if relative.starts_with("scheduler/") {
                MossImageAssetRole::Scheduler
            } else {
                MossImageAssetRole::Vae
            };
            ordinary.push(Asset::new_with_check(
                spec,
                if tr {
                    base.join(relative)
                } else {
                    shared.join(relative)
                },
                role,
                if tr { variant.repository() } else { SFT_REPO },
                if tr { variant.revision() } else { SFT_REVISION },
                relative,
                check,
            )?);
        }
        if selection.is_some() {
            if let Some(source) = imported {
                let WeightsSource::File(path) = source else {
                    return Err(gen_core::Error::Unsupported(
                        "MOSS transformer override requires one safetensors file".into(),
                    ));
                };
                ordinary.push(Asset::new_with_check(
                    spec,
                    path.clone(),
                    MossImageAssetRole::Transformer,
                    IMPORTED_TRANSFORMER_REPOSITORY,
                    IMPORTED_TRANSFORMER_REVISION,
                    IMPORTED_TRANSFORMER_PATH,
                    check,
                )?);
            }
        }
        let config = transformer_config_with_check(variant, selection, spec, &ordinary, check)?;
        let text_config = Qwen35Config::from_json(
            &ordinary
                .iter()
                .find(|a| a.relative == "text_encoder/config.json")
                .expect("static path")
                .json()?,
        )
        .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
        if text_config.hidden_size != 4096 || text_config.moe.is_some() {
            return Err(gen_core::Error::Unsupported(
                "MOSS requires frozen dense Qwen3.5-9B text tower".into(),
            ));
        }
        MossImageSchedulerConfig::from_json(
            &ordinary
                .iter()
                .find(|a| a.role == MossImageAssetRole::Scheduler)
                .expect("static path")
                .json()?,
        )?;
        let vae = ordinary
            .iter()
            .find(|a| a.relative == "vae/config.json")
            .expect("static path")
            .json()?;
        if vae["decoder_block_out_channels"] != serde_json::json!([96, 192, 384, 384])
            || vae["latent_channels"] != 32
            || vae["batch_norm_eps"].as_f64() != Some(0.0001)
        {
            return Err(gen_core::Error::Unsupported(
                "MOSS VAE configuration mismatch".into(),
            ));
        }
        // Validate each index-selected shard set under the caller's supplied repository roots.
        for (dir, index, role) in [
            (
                base.join("transformer"),
                "diffusion_pytorch_model.safetensors.index.json",
                MossImageAssetRole::Transformer,
            ),
            (
                shared.join("text_encoder"),
                "model.safetensors.index.json",
                MossImageAssetRole::TextEncoder,
            ),
        ] {
            if !((shared_only || full_fp32 || imported.is_some())
                && role == MossImageAssetRole::Transformer)
            {
                validate_shards(&dir, index, &ordinary, role)?;
            }
        }
        let mut headers = validate_source_dtypes(&ordinary, check)?;
        let (dmd_repository, dmd_revision) = variant.dmd_source();
        let data = if matches!(mode, MossImageAcceleration::Dmd(_)) {
            let data = component_file(
                spec,
                DMD_DATASPACE_COMPONENT,
                (dmd_repository, dmd_revision, "dataspace.safetensors"),
                MossImageAssetRole::DmdDataspace,
                check,
            )?;
            validate_dataspace(&data, check)?;
            Some(data)
        } else {
            None
        };
        let mixed = if let Some(source) = mode.unmerged_lora(variant) {
            let lora = component_file(
                spec,
                source.component,
                (source.repository, source.revision, source.relative_path),
                MossImageAssetRole::DmdLora,
                check,
            )?;
            validate_frozen(&lora, &unmerged_lora_shapes(mode), check)?;
            let mut assets = vec![lora];
            // Only the data-space recurrence also replaces the time embedding.
            if let Some(data) = &data {
                let time = component_file(
                    spec,
                    DMD_TIME_COMPONENT,
                    (dmd_repository, dmd_revision, "time_embedding.safetensors"),
                    MossImageAssetRole::DmdTime,
                    check,
                )?;
                validate_frozen(&time, &dmd_replacement_shapes(), check)?;
                assets.extend([time, data.clone()]);
            }
            Some(assets)
        } else {
            None
        };
        let full = if let Some(source) = spec
            .components
            .get(mode.transformer_component())
            .filter(|_| full_fp32)
        {
            let p = root(source)?;
            let p = if p.file_name().is_some_and(|n| n == "transformer") {
                p.to_path_buf()
            } else {
                p.join("transformer")
            };
            let mut assets = Vec::new();
            let (repository, revision) = mode.transformer_source(variant);
            for asset in MOSS_IMAGE_ASSETS.iter().filter(|a| {
                a.repository == repository && a.relative_path.starts_with("transformer/")
            }) {
                let name = asset
                    .relative_path
                    .strip_prefix("transformer/")
                    .expect("prefix");
                assets.push(Asset::new_with_check(
                    spec,
                    p.join(name),
                    MossImageAssetRole::Transformer,
                    repository,
                    revision,
                    asset.relative_path,
                    check,
                )?);
            }
            MossImageConfig::from_json(&assets[0].json()?)?;
            validate_shards(
                &p,
                "diffusion_pytorch_model.safetensors.index.json",
                &assets,
                MossImageAssetRole::Transformer,
            )?;
            if mode != MossImageAcceleration::Turbo4Fp32 {
                assets.push(data.ok_or_else(|| {
                    gen_core::Error::Unsupported("MOSS full FP32 DMD requires dataspace".into())
                })?);
            }
            headers.extend(validate_source_dtypes(&assets, check)?);
            Some(assets)
        } else {
            None
        };
        if let Some(assets) = &mixed {
            headers.extend(validate_source_dtypes(assets, check)?);
        }
        let enhancer_head = if spec.components.contains_key(PROMPT_ENHANCER_HEAD_COMPONENT) {
            let head = component_file(
                spec,
                PROMPT_ENHANCER_HEAD_COMPONENT,
                (
                    PROMPT_ENHANCER_HEAD_REPO,
                    PROMPT_ENHANCER_HEAD_REVISION,
                    PROMPT_ENHANCER_HEAD_FILE,
                ),
                MossImageAssetRole::PromptEnhancerHead,
                check,
            )?;
            validate_enhancer_head(&head, &text_config)?;
            Some(head)
        } else {
            None
        };
        let tokenizer = ordinary
            .iter()
            .find(|a| a.relative == "tokenizer/tokenizer.json")
            .expect("static path")
            .clone();
        let adapter_pins = spec
            .adapters
            .iter()
            .map(|a| {
                check()?;
                let pin = match spec.prepared_file_pin_for(&a.path)? {
                    Some(pin) => pin.clone(),
                    None => PinnedWeightsFile::pin_with_check(&a.path, &mut *check)?,
                };
                pin.ensure_unchanged()?;
                check()?;
                Ok(pin)
            })
            .collect::<gen_core::Result<Vec<_>>>()?;
        check()?;
        Ok(Self {
            variant,
            adapter_pins,
            selection,
            ordinary,
            mixed,
            full,
            config,
            text_config,
            tokenizer,
            enhancer_head,
            spec: spec.clone(),
            headers,
        })
    }
    /// Whether both loads read byte-identical sealed files under `directory`.
    pub fn same_component(&self, other: &Self, directory: &str) -> bool {
        let files = |sources: &Self| {
            sources
                .ordinary
                .iter()
                .filter(|a| a.relative.starts_with(directory))
                .map(|a| {
                    let sha = a.pin.require_content_sha256().ok().copied();
                    sha.map(|sha| (a.relative.clone(), sha))
                })
                .collect::<Option<Vec<_>>>()
        };
        files(self).is_some_and(|mine| !mine.is_empty() && Some(mine) == files(other))
    }
    pub fn ensure_unchanged(&self) -> gen_core::Result<()> {
        // Optional DMD closures are authenticated only when selected by assets(mode).
        for a in &self.ordinary {
            a.pin.verify_unchanged()?;
        }
        for pin in &self.adapter_pins {
            pin.verify_unchanged()?;
        }
        if let Some(head) = &self.enhancer_head {
            head.pin.verify_unchanged()?;
        }
        Ok(())
    }
    /// The prompt enhancer's `lm_head.weight` `[vocab, hidden]` at the text encoder's dtype on
    /// `device`, read from the authenticated head source.
    pub fn enhancer_head_weight(&self, device: &Device, cancel: &CancelFlag) -> Result<Tensor> {
        let head = self.enhancer_head.as_ref().ok_or_else(|| {
            CandleError::Unsupported(format!(
                "MOSS prompt enhancement needs the optional {PROMPT_ENHANCER_HEAD_COMPONENT} \
                 ({PROMPT_ENHANCER_HEAD_REPO} @ {PROMPT_ENHANCER_HEAD_REVISION} \
                 {PROMPT_ENHANCER_HEAD_FILE}); install it or turn enhancement off"
            ))
        })?;
        crate::transformer::check_cancel(cancel)?;
        let bytes = head.authenticated_bytes()?;
        crate::transformer::check_cancel(cancel)?;
        let tensor = candle_gen::candle_core::safetensors::SliceSafetensors::new(&bytes)?
            .load(PROMPT_ENHANCER_HEAD_TENSOR, device)?;
        #[cfg(feature = "model-inference-proof")]
        candle_gen::gen_core::model_input_proof::record_reader_paths(
            "candle-gen-moss-image::loader::enhancer_head_weight",
            candle_gen::gen_core::model_input_proof::InputRole::ModelWeights,
            &[head.pin.canonical_target_path()],
        );
        let dtype = text_encoder_dtype(device.is_cpu());
        Ok(tensor.to_dtype(dtype)?)
    }
    pub fn training_vae_cancellable(
        &self,
        device: &Device,
        cancel: &CancelFlag,
    ) -> Result<Flux2Vae> {
        let weights = load_weights_cancellable(
            &self.ordinary,
            MossImageAssetRole::Vae,
            device,
            DType::F32,
            &[
                "encoder.",
                "decoder.",
                "quant_conv.",
                "post_quant_conv.",
                "bn.running_mean",
                "bn.running_var",
            ],
            cancel,
        )?;
        let vb = weights.into_var_builder(DType::F32, device);
        #[cfg(feature = "test-support")]
        if self.is_fixture() {
            return Ok(Flux2Vae::from_fixture_widths(
                vb,
                [32; 4],
                &Flux2VaeDecoderConfig {
                    block_out_channels: [32; 4],
                },
            )?);
        }
        Ok(Flux2Vae::new_with_encoder_and_decoder_config(
            vb,
            &Flux2VaeDecoderConfig {
                block_out_channels: if self.is_fixture() {
                    [32; 4]
                } else {
                    MOSS_VAE_DECODER_CHANNELS
                },
            },
        )?)
    }
    pub fn assets(&self, mode: MossImageAcceleration) -> gen_core::Result<Vec<Asset>> {
        self.ensure_unchanged()?;
        let mut a = self.ordinary.clone();
        match mode {
            MossImageAcceleration::Off=>(),
            MossImageAcceleration::Turbo4Bf16 | MossImageAcceleration::Turbo8Bf16 | MossImageAcceleration::Turbo8Fp32 | MossImageAcceleration::Dmd2Bf16 => a.extend(self.mixed.clone().ok_or_else(||gen_core::Error::Unsupported("MOSS unmerged flow sampling requires its frozen LoRA".into()))?),
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16)=>a.extend(self.mixed.clone().ok_or_else(||gen_core::Error::Unsupported("MOSS unmerged_bf16 needs prepared moss-dmd-lora/time/dataspace; provision frozen DMD assets".into()))?),
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32) | MossImageAcceleration::Turbo4Fp32 =>{a.retain(|a|a.role!=MossImageAssetRole::Transformer);a.extend(self.full.clone().ok_or_else(||gen_core::Error::Unsupported("MOSS full_fp32 needs prepared published moss-dmd-transformer/dataspace; provision frozen full FP32 DMD assets".into()))?);}
        }
        for asset in &a {
            asset.pin.verify_unchanged()?;
        }
        Ok(a)
    }
    pub fn text(&self, device: &Device) -> Result<Qwen35Model> {
        self.text_cancellable(device, &CancelFlag::new())
    }
    pub fn text_cancellable(&self, device: &Device, cancel: &CancelFlag) -> Result<Qwen35Model> {
        let dtype = text_encoder_dtype(device.is_cpu());
        let w = load_weights_cancellable(
            &self.ordinary,
            MossImageAssetRole::TextEncoder,
            device,
            dtype,
            &["language_model."],
            cancel,
        )?;
        let (plain, source) = w.into_checkpoint_parts();
        Qwen35Model::from_weights_headless(
            &candle_llm::primitives::Weights::from_checkpoint_parts(plain, source, device.clone()),
            MOSS_TEXT_ENCODER_PREFIX,
            self.text_config.clone(),
        )
        .map_err(|e| CandleError::Msg(e.to_string()))
    }
    pub fn vae(&self, device: &Device) -> Result<Flux2Vae> {
        let weights = load_weights(
            &self.ordinary,
            MossImageAssetRole::Vae,
            device,
            DType::F32,
            &[
                "decoder.",
                "post_quant_conv.",
                "bn.running_mean",
                "bn.running_var",
            ],
        )?;
        let vb = weights.into_var_builder(DType::F32, device);
        Ok(Flux2Vae::new_with_decoder_config(
            vb,
            &Flux2VaeDecoderConfig {
                block_out_channels: if self.is_fixture() {
                    [32; 4]
                } else {
                    MOSS_VAE_DECODER_CHANNELS
                },
            },
        )?)
    }
}
/// The head source must carry exactly the head the text tower needs: `lm_head.weight` as BF16
/// `[vocab, hidden]`. Read from the header only.
fn validate_enhancer_head(head: &Asset, text: &Qwen35Config) -> gen_core::Result<()> {
    let headers = weightsmeta::safetensors_path_tensor_headers(head.pin.canonical_target_path())?;
    let want = [text.vocab_size as u64, text.hidden_size as u64];
    let found = headers
        .iter()
        .find(|h| h.name == PROMPT_ENHANCER_HEAD_TENSOR)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "MOSS prompt-enhancer head source has no {PROMPT_ENHANCER_HEAD_TENSOR}"
            ))
        })?;
    if found.shape.iter().map(|d| *d as u64).ne(want) || found.dtype != weightsmeta::Dtype::BF16 {
        return Err(gen_core::Error::Unsupported(format!(
            "MOSS prompt-enhancer head is {:?} {:?}; the text tower needs BF16 {want:?}",
            found.dtype, found.shape
        )));
    }
    Ok(())
}
fn validate_shards(
    dir: &Path,
    index: &str,
    assets: &[Asset],
    role: MossImageAssetRole,
) -> gen_core::Result<()> {
    let paths = gen_core::safetensors_shards::resolve_indexed_safetensors_shards(
        dir,
        index,
        &gen_core::safetensors_shards::snapshot_shard_roots(dir)?,
    )?
    .ok_or_else(|| gen_core::Error::Unsupported("MOSS missing frozen shard index".into()))?;
    let expected: BTreeSet<_> = assets
        .iter()
        .filter(|a| a.role == role && a.relative.ends_with(".safetensors"))
        .map(|a| a.pin.canonical_target_path().to_path_buf())
        .collect();
    let actual: BTreeSet<_> = paths.into_iter().map(|p| p.canonical_path).collect();
    if expected != actual {
        return Err(gen_core::Error::Unsupported(
            "MOSS index-selected shard set differs from frozen package".into(),
        ));
    }
    Ok(())
}
type HeaderKey = (&'static str, &'static str, &'static str, u64, [u8; 32]);
type HeaderFacts = Vec<weightsmeta::SafetensorsTensorHeader>;
type HeaderCache = Mutex<BTreeMap<HeaderKey, HeaderFacts>>;
type Fp32Proofs = BTreeMap<HeaderKey, BTreeMap<String, Vec<usize>>>;
fn preparation_check(cancel: Option<&CancelFlag>) -> gen_core::Result<()> {
    if cancel.is_some_and(|c| c.is_cancelled()) {
        Err(gen_core::Error::Canceled)
    } else {
        Ok(())
    }
}
#[cfg(test)]
fn cached_headers(
    cache: &HeaderCache,
    key: HeaderKey,
    pin: &PinnedWeightsFile,
    cancel: Option<&CancelFlag>,
    read: impl FnOnce() -> gen_core::Result<HeaderFacts>,
) -> gen_core::Result<HeaderFacts> {
    cached_headers_with_check(cache, key, pin, &mut || preparation_check(cancel), |_| {
        read()
    })
}
#[cfg(test)]
fn stream_headers(
    reader: impl Read,
    bytes: u64,
    digest: &[u8; 32],
    cancel: Option<&CancelFlag>,
) -> gen_core::Result<HeaderFacts> {
    stream_headers_with_check(reader, bytes, digest, &mut || preparation_check(cancel))
}
fn cached_headers_with_check(
    cache: &HeaderCache,
    key: HeaderKey,
    pin: &PinnedWeightsFile,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
    read: impl FnOnce(&mut dyn FnMut() -> gen_core::Result<()>) -> gen_core::Result<HeaderFacts>,
) -> gen_core::Result<HeaderFacts> {
    check()?;
    pin.verify_unchanged()?;
    let cached = cache
        .lock()
        .map_err(|_| gen_core::Error::Msg("MOSS header cache poisoned".into()))?
        .get(&key)
        .cloned();
    if let Some(headers) = cached {
        pin.verify_unchanged()?;
        check()?;
        return Ok(headers);
    }
    let headers = read(check)?;
    pin.verify_unchanged()?;
    check()?;
    cache
        .lock()
        .map_err(|_| gen_core::Error::Msg("MOSS header cache poisoned".into()))?
        .insert(key, headers.clone());
    Ok(headers)
}
struct HashReader<'a, R> {
    inner: R,
    hash: Sha256,
    bytes: u64,
    check: &'a mut dyn FnMut() -> gen_core::Result<()>,
    failure: Option<gen_core::Error>,
}
impl<R: Read> Read for HashReader<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if let Err(error) = (self.check)() {
            self.failure = Some(error);
            return Err(std::io::Error::other("MOSS preparation check failed"));
        }
        let limit = buffer.len().min(64 * 1024);
        let n = self.inner.read(&mut buffer[..limit])?;
        if let Err(error) = (self.check)() {
            self.failure = Some(error);
            return Err(std::io::Error::other("MOSS preparation check failed"));
        }
        self.hash.update(&buffer[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
}
#[cfg(test)]
fn stream_headers_with_check(
    reader: impl Read,
    bytes: u64,
    digest: &[u8; 32],
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<HeaderFacts> {
    read_headers_with_check(reader, bytes, Some(digest), check)
}

// Only called inside an approved pin's read_unchanged bracket. The shared ArtifactSeal
// already proved the complete file digest, so metadata admission reads bounded headers only.
fn sealed_headers_with_check(
    reader: impl Read,
    bytes: u64,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<HeaderFacts> {
    read_headers_with_check(reader, bytes, None, check)
}

fn read_headers_with_check(
    reader: impl Read,
    bytes: u64,
    digest: Option<&[u8; 32]>,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<HeaderFacts> {
    let mut reader = HashReader {
        inner: reader,
        hash: Sha256::new(),
        bytes: 0,
        check,
        failure: None,
    };
    let result = (|| {
        let layout = weightsmeta::safetensors_reader_tensor_locations(
            &mut reader,
            bytes,
            "MOSS authenticated stream",
        )?;
        if let Some(digest) = digest {
            let mut chunk = [0u8; 64 * 1024];
            while reader.read(&mut chunk)? != 0 {
                if reader.bytes > bytes {
                    return Err(gen_core::Error::Unsupported(
                        "MOSS stream size mismatch".into(),
                    ));
                }
            }
            if reader.bytes != bytes || reader.hash.clone().finalize()[..] != digest[..] {
                return Err(gen_core::Error::Unsupported(
                    "MOSS streamed source SHA/size mismatch".into(),
                ));
            }
        }
        Ok(layout.tensors.into_iter().map(|t| t.header).collect())
    })();
    if let Some(error) = reader.failure {
        return Err(error);
    }
    (reader.check)()?;
    result
}
fn asset_headers(
    a: &Asset,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<HeaderFacts> {
    static CACHE: OnceLock<HeaderCache> = OnceLock::new();
    check()?;
    if a.repo == IMPORTED_TRANSFORMER_REPOSITORY {
        let bytes = a.pin.target_fingerprint().size;
        let key = (
            IMPORTED_TRANSFORMER_REPOSITORY,
            IMPORTED_TRANSFORMER_REVISION,
            IMPORTED_TRANSFORMER_PATH,
            bytes,
            *a.pin.require_content_sha256()?,
        );
        return cached_headers_with_check(
            CACHE.get_or_init(Mutex::default),
            key,
            &a.pin,
            check,
            |check| {
                a.pin.read_unchanged(|path| {
                    sealed_headers_with_check(std::fs::File::open(path)?, bytes, check)
                })
            },
        );
    }
    verify_moss_image_asset(&a.pin, a.repo, a.revision, &a.relative)?;
    check()?;
    let identity = moss_image_asset(a.repo, a.revision, &a.relative)
        .ok_or_else(|| gen_core::Error::Unsupported("unknown MOSS source identity".into()))?;
    let key = (
        identity.repository,
        identity.revision,
        identity.relative_path,
        identity.bytes,
        *a.pin.require_content_sha256()?,
    );
    cached_headers_with_check(
        CACHE.get_or_init(Mutex::default),
        key,
        &a.pin,
        check,
        |check| {
            let result = a.pin.read_unchanged(|path| {
                let file = std::fs::File::open(path)?;
                if file.metadata()?.len() != identity.bytes {
                    return Err(gen_core::Error::Unsupported(
                        "MOSS opened source size mismatch".into(),
                    ));
                }
                sealed_headers_with_check(file, identity.bytes, check)
            });
            check()?;
            result
        },
    )
}
fn validate_source_dtypes(
    assets: &[Asset],
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<BTreeMap<[u8; 32], HeaderFacts>> {
    let mut result = BTreeMap::new();
    for a in assets
        .iter()
        .filter(|a| a.relative.ends_with(".safetensors"))
    {
        check()?;
        let expected = if [DMD_REPO, BASE_DMD_REPO, TURBO4_REPO].contains(&a.repo)
            || a.role == MossImageAssetRole::Vae
        {
            weightsmeta::Dtype::F32
        } else {
            weightsmeta::Dtype::BF16
        };
        let headers = asset_headers(a, check)?;
        if a.repo != IMPORTED_TRANSFORMER_REPOSITORY
            && headers.iter().any(|h| {
                h.dtype != expected
                    && !h.name.ends_with("num_batches_tracked")
                    && h.name != "rope.bands"
            })
        {
            return Err(gen_core::Error::Unsupported(format!(
                "MOSS source dtype differs from frozen policy {}",
                a.relative
            )));
        }
        result.insert(*a.pin.require_content_sha256()?, headers);
    }
    Ok(result)
}
fn validate_frozen(
    a: &Asset,
    expected: &BTreeMap<String, Vec<usize>>,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<()> {
    static VALIDATED: OnceLock<Mutex<Fp32Proofs>> = OnceLock::new();
    check()?;
    verify_moss_image_asset(&a.pin, a.repo, a.revision, &a.relative)?;
    check()?;
    let identity = moss_image_asset(a.repo, a.revision, &a.relative)
        .ok_or_else(|| gen_core::Error::Unsupported("unknown MOSS asset".into()))?;
    let key = (
        identity.repository,
        identity.revision,
        identity.relative_path,
        identity.bytes,
        *a.pin.require_content_sha256()?,
    );
    let cache = VALIDATED.get_or_init(Mutex::default);
    if cache
        .lock()
        .map_err(|_| gen_core::Error::Msg("MOSS validation cache poisoned".into()))?
        .get(&key)
        == Some(expected)
    {
        a.pin.verify_unchanged()?;
        check()?;
        return Ok(());
    }
    let result = a.pin.read_unchanged(|path| {
        let file = std::fs::File::open(path)?;
        if file.metadata()?.len() != identity.bytes {
            return Err(gen_core::Error::Unsupported(
                "MOSS opened source size mismatch".into(),
            ));
        }
        let capacity = usize::try_from(identity.bytes)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| gen_core::Error::Unsupported("MOSS source too large".into()))?;
        let source =
            gen_core::load_activity::reader::SourceProgress::new(path, Some(identity.bytes));
        let mut file = source.reader(file)?;
        file.begin();
        let mut reader = HashReader {
            inner: file.take(identity.bytes + 1),
            hash: Sha256::new(),
            bytes: 0,
            check: &mut *check,
            failure: None,
        };
        let mut bytes = Vec::with_capacity(capacity);
        let read = reader.read_to_end(&mut bytes);
        if let Some(error) = reader.failure {
            return Err(error);
        }
        read?;
        if reader.bytes != identity.bytes
            || reader.hash.clone().finalize()[..] != a.pin.require_content_sha256()?[..]
        {
            return Err(gen_core::Error::Unsupported(
                "MOSS actual validation bytes differ from approved identity".into(),
            ));
        }
        validate_frozen_bytes_cancellable(&bytes, expected, reader.check)
    });
    check()?;
    result?;
    cache
        .lock()
        .map_err(|_| gen_core::Error::Msg("MOSS validation cache poisoned".into()))?
        .insert(key, expected.clone());
    Ok(())
}

#[cfg(test)]
pub(crate) fn validate_frozen_bytes(
    bytes: &[u8],
    expected: &BTreeMap<String, Vec<usize>>,
) -> gen_core::Result<()> {
    validate_frozen_bytes_cancellable(bytes, expected, &mut || Ok(()))
}
fn validate_frozen_bytes_cancellable(
    bytes: &[u8],
    expected: &BTreeMap<String, Vec<usize>>,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<()> {
    let file = candle_gen::candle_core::safetensors::SliceSafetensors::new(bytes)
        .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
    let tensors = file.tensors();
    if tensors.len() != expected.len() {
        return Err(gen_core::Error::Unsupported(
            "MOSS DMD exact tensor coverage mismatch".into(),
        ));
    }
    for (name, tensor) in tensors {
        // The PEFT DMD2 LoRA is published in BF16; every other distillation tensor is FP32.
        let (dtype, width) = if name.starts_with(PEFT_KEY_PREFIX) {
            ("BF16", 2)
        } else {
            ("F32", 4)
        };
        if format!("{:?}", tensor.dtype()) != dtype
            || expected.get(&name).map(Vec::as_slice) != Some(tensor.shape())
        {
            return Err(gen_core::Error::Unsupported(format!(
                "MOSS DMD dtype/shape/coverage mismatch {name}"
            )));
        }
        for (index, bytes) in tensor.data().chunks_exact(width).enumerate() {
            if index.is_multiple_of(16384) {
                check()?;
            }
            // BF16 is the upper half of an FP32.
            let mut wide = [0; 4];
            wide[4 - width..].copy_from_slice(bytes);
            let value = f32::from_le_bytes(wide);
            if !value.is_finite() || (name.ends_with(".alpha") && value != 128.0) {
                return Err(gen_core::Error::Unsupported(format!(
                    "MOSS nonfinite tensor or invalid rank-128 alpha {name}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_dataspace(
    a: &Asset,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<()> {
    validate_frozen(
        a,
        &[
            ("latent_mix.Q".into(), vec![128, 128]),
            ("step_codes".into(), vec![8]),
        ]
        .into_iter()
        .collect(),
        check,
    )
}
/// The dtype the text encoder and its enhancer head compute in, and so load at. The loads and
/// `memory_strategy`'s prices both read it here.
pub(crate) fn text_encoder_dtype(on_cpu: bool) -> DType {
    if on_cpu {
        DType::F32
    } else {
        DType::BF16
    }
}
/// Bytes `header` occupies once [`load_weights_cancellable`] has loaded it at `dtype`: dense floats
/// are cast to it, every other tensor (integer or encoded) keeps its stored bytes.
pub(crate) fn loaded_tensor_bytes(
    header: &weightsmeta::SafetensorsTensorHeader,
    dtype: DType,
) -> gen_core::Result<u64> {
    use weightsmeta::Dtype::{BF16, F16, F32, F64};
    if matches!(header.dtype, F16 | BF16 | F32 | F64) {
        Ok(header
            .element_count()?
            .saturating_mul(dtype.size_in_bytes() as u64))
    } else {
        Ok(header.data_bytes)
    }
}
pub(crate) fn load_weights(
    assets: &[Asset],
    role: MossImageAssetRole,
    device: &Device,
    dtype: DType,
    prefixes: &[&str],
) -> Result<Weights> {
    load_weights_cancellable(assets, role, device, dtype, prefixes, &CancelFlag::new())
}
pub(crate) fn load_weights_cancellable(
    assets: &[Asset],
    role: MossImageAssetRole,
    device: &Device,
    dtype: DType,
    prefixes: &[&str],
    cancel: &CancelFlag,
) -> Result<Weights> {
    let selected_assets: Vec<_> = assets
        .iter()
        .filter(|a| a.role == role && a.relative.ends_with(".safetensors"))
        .collect();
    // Dense published components keep their one-shard-at-a-time allocation. For encoded
    // components, hold the exact authenticated source bytes needed by the shared projection.
    let paths: Vec<_> = selected_assets
        .iter()
        .map(|a| a.pin.canonical_target_path().to_owned())
        .collect();
    let mut map = HashMap::new();
    for (index, a) in selected_assets.iter().enumerate() {
        crate::transformer::check_cancel(cancel)?;
        let bytes = a.authenticated_bytes()?;
        crate::transformer::check_cancel(cancel)?;
        let safetensors = candle_gen::candle_core::safetensors::SliceSafetensors::new(&bytes)?;
        let views = safetensors.tensors();
        if views.iter().any(|(name, view)| {
            prefixes.iter().any(|p| name.starts_with(p))
                && (matches!(
                    view.dtype(),
                    safetensors::Dtype::F8_E4M3 | safetensors::Dtype::F8_E5M2
                ) || name.ends_with(".comfy_quant")
                    || name.ends_with(".weight_scale")
                    || name.ends_with(".comfy_attention.config"))
        }) {
            drop(map);
            let mut current = Some(bytes);
            return Weights::from_authenticated_buffers(
                &paths,
                selected_assets.iter().enumerate().map(|(n, asset)| {
                    crate::transformer::check_cancel(cancel)
                        .map_err(candle_gen::candle_core::Error::wrap)?;
                    if n == index {
                        return current.take().ok_or_else(|| {
                            candle_gen::candle_core::Error::Msg(
                                "duplicate authenticated shard".into(),
                            )
                        });
                    }
                    asset
                        .authenticated_bytes()
                        .map_err(candle_gen::candle_core::Error::wrap)
                }),
                device,
                dtype,
                prefixes,
                || crate::transformer::check_cancel(cancel),
            );
        }
        for (k, _) in views {
            crate::transformer::check_cancel(cancel)?;
            if !prefixes.iter().any(|p| k.starts_with(p)) {
                continue;
            }
            let tensor = safetensors.load(&k, device)?;
            let tensor = if matches!(
                tensor.dtype(),
                DType::F16 | DType::BF16 | DType::F32 | DType::F64
            ) {
                tensor.to_dtype(dtype)?
            } else {
                tensor
            };
            if map.insert(k.clone(), tensor).is_some() {
                return Err(CandleError::Msg(format!("MOSS duplicate tensor {k}")));
            }
        }
    }
    crate::transformer::check_cancel(cancel)?;
    #[cfg(feature = "model-inference-proof")]
    candle_gen::gen_core::model_input_proof::record_reader_paths(
        "candle-gen-moss-image::loader::load_weights_cancellable",
        candle_gen::gen_core::model_input_proof::InputRole::ModelWeights,
        &assets
            .iter()
            .filter(|a| a.role == role && a.relative.ends_with(".safetensors"))
            .map(|a| a.pin.canonical_target_path())
            .collect::<Vec<_>>(),
    );
    Ok(Weights::from_map(map))
}
pub(crate) fn tensor_f32(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

#[cfg(test)]
mod header_cpu_tests {
    use super::*;
    use std::{cell::Cell, io::Cursor};
    struct Counted<'a> {
        bytes: Cursor<Vec<u8>>,
        read: &'a Cell<usize>,
        largest: &'a Cell<usize>,
        cancel: Option<&'a CancelFlag>,
    }
    impl Read for Counted<'_> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            self.largest.set(self.largest.get().max(out.len()));
            let n = self.bytes.read(out)?;
            self.read.set(self.read.get() + n);
            if self.read.get() > 64 * 1024 {
                if let Some(cancel) = self.cancel {
                    cancel.cancel();
                }
            }
            Ok(n)
        }
    }
    fn fixture() -> Vec<u8> {
        let mut h = serde_json::to_vec(
            &serde_json::json!({"t":{"dtype":"BF16","shape":[65536],"data_offsets":[0,131072]}}),
        )
        .unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.resize(out.len() + 131072, 0);
        out
    }
    #[test]
    fn overlapped_hashing_covers_exactly_the_returned_bytes() {
        let file = tempfile::NamedTempFile::new().unwrap();
        // Empty, below, at and across the chunk boundary.
        for size in [0, 5, 8 << 20, (16 << 20) + 3] {
            let expected: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
            std::fs::write(file.path(), &expected).unwrap();
            let (bytes, digest) = read_and_hash(file.path()).unwrap();
            assert!(bytes == expected);
            assert_eq!(digest[..], Sha256::digest(&expected)[..]);
        }
    }
    #[test]
    fn external_control_stops_cold_stream_and_refuses_warm_cache() {
        let data = fixture();
        let digest: [u8; 32] = Sha256::digest(&data).into();
        let read = Cell::new(0);
        let largest = Cell::new(0);
        let fired = Cell::new(false);
        let error = stream_headers_with_check(
            Counted {
                bytes: Cursor::new(data.clone()),
                read: &read,
                largest: &largest,
                cancel: None,
            },
            data.len() as u64,
            &digest,
            &mut || {
                if read.get() > 64 * 1024 && !fired.replace(true) {
                    Err(gen_core::Error::Canceled)
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert!(matches!(error, gen_core::Error::Canceled));
        assert!(read.get() < data.len());
        assert!(largest.get() <= 64 * 1024);
        // The callback's error is retained, even if the next poll would return success.
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &data).unwrap();
        let pin = PinnedWeightsFile::pin(tmp.path()).unwrap();
        let key = (
            "literal",
            "rev",
            "tensor.safetensors",
            data.len() as u64,
            digest,
        );
        let cache = HeaderCache::default();
        let headers = cached_headers_with_check(&cache, key, &pin, &mut || Ok(()), |check| {
            stream_headers_with_check(Cursor::new(&data), data.len() as u64, &digest, check)
        })
        .unwrap();
        assert_eq!(headers[0].data_bytes, 131072);
        assert!(matches!(
            cached_headers_with_check(
                &cache,
                key,
                &pin,
                &mut || Err(gen_core::Error::Canceled),
                |_| panic!("warm cache reopened")
            ),
            Err(gen_core::Error::Canceled)
        ));
        let mut bad = data.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(stream_headers_with_check(
            Cursor::new(&bad),
            bad.len() as u64,
            &digest,
            &mut || Ok(())
        )
        .is_err());
    }

    #[test]
    fn checked_preload_refuses_before_any_source_lookup() {
        let spec = LoadSpec::new(WeightsSource::Dir("must-not-be-opened".into()));
        let request = gen_core::GenerationRequest::default();
        for canceled in [false, true] {
            if canceled {
                request.cancel.cancel();
            }
            let called = Cell::new(false);
            let result = crate::memory_strategy::selected_preload_estimate_with_check(
                MossImageVariant::Sft,
                &spec,
                &request,
                MossImageAdvancedInputs::default(),
                &mut || {
                    called.set(true);
                    Err(gen_core::Error::Canceled)
                },
            );
            assert!(matches!(result, Err(gen_core::Error::Canceled)));
            assert_eq!(called.get(), !canceled);
        }
        assert!(
            matches!(Sources::selected_with_check(MossImageVariant::Sft, &spec, MossImageAcceleration::Off, &CancelFlag::default(), &mut || Err(gen_core::Error::Unsupported("owned deadline".into()))), Err(gen_core::Error::Unsupported(message)) if message == "owned deadline")
        );
    }

    #[test]
    fn sealed_metadata_reads_no_tensor_payload_and_warm_reentry_opens_nothing() {
        let data = fixture();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &data).unwrap();
        let pin = PinnedWeightsFile::pin(tmp.path()).unwrap();
        let key = (
            "sealed-header-test",
            "rev",
            "tensor.safetensors",
            data.len() as u64,
            *pin.require_content_sha256().unwrap(),
        );
        let cache = HeaderCache::default();
        let read = Cell::new(0);
        let largest = Cell::new(0);
        let headers = cached_headers(&cache, key, &pin, None, || {
            pin.read_unchanged(|_| {
                sealed_headers_with_check(
                    Counted {
                        bytes: Cursor::new(data.clone()),
                        read: &read,
                        largest: &largest,
                        cancel: None,
                    },
                    data.len() as u64,
                    &mut || Ok(()),
                )
            })
        })
        .unwrap();
        assert_eq!(headers.len(), 1);
        assert_eq!(read.get(), data.len() - 131072);
        let before = read.get();
        assert_eq!(
            cached_headers(&cache, key, &pin, None, || panic!(
                "warm metadata reopened a source"
            ))
            .unwrap(),
            headers
        );
        assert_eq!(read.get(), before);
        std::fs::write(tmp.path(), b"changed").unwrap();
        assert!(cached_headers(&cache, key, &pin, None, || panic!("stale source read")).is_err());
    }

    #[test]
    fn authenticated_header_cache_counts_cold_reads_and_zero_warm_payload_io_sc26325() {
        let data = fixture();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &data).unwrap();
        let pin = PinnedWeightsFile::pin(tmp.path()).unwrap();
        let digest = *pin.content_sha256().unwrap();
        let key = (
            "tiny-approved-test",
            "rev",
            "tensor.safetensors",
            data.len() as u64,
            digest,
        );
        let cache = HeaderCache::default();
        let read = Cell::new(0);
        let largest = Cell::new(0);
        let auth = Cell::new(0);
        let headers = cached_headers(&cache, key, &pin, None, || {
            auth.set(auth.get() + 1);
            pin.read_unchanged(|_| {
                stream_headers(
                    Counted {
                        bytes: Cursor::new(data.clone()),
                        read: &read,
                        largest: &largest,
                        cancel: None,
                    },
                    data.len() as u64,
                    &digest,
                    None,
                )
            })
        })
        .unwrap();
        assert_eq!(read.get(), data.len());
        assert_eq!(auth.get(), 1);
        assert!(largest.get() <= 64 * 1024);
        assert_eq!(headers[0].shape, vec![65536]);
        assert_eq!(headers[0].data_bytes, 131072);
        let before = read.get();
        let warm = cached_headers(&cache, key, &pin, None, || {
            panic!("warm header facts reopened payload")
        })
        .unwrap();
        assert_eq!(warm, headers);
        assert_eq!(read.get(), before);
        assert_eq!(auth.get(), 1);
        std::fs::write(tmp.path(), b"changed retained target").unwrap();
        assert!(cached_headers(&cache, key, &pin, None, || panic!("mutated pin read")).is_err());
    }
    #[test]
    fn corrupt_and_canceled_streams_never_cache_and_same_identity_can_retry_sc26325() {
        let data = fixture();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &data).unwrap();
        let pin = PinnedWeightsFile::pin(tmp.path()).unwrap();
        let digest = *pin.content_sha256().unwrap();
        let key = (
            "tiny-approved-test",
            "rev",
            "tensor.safetensors",
            data.len() as u64,
            digest,
        );
        for canceled in [false, true] {
            let cache = HeaderCache::default();
            let token = CancelFlag::default();
            let read = Cell::new(0);
            let largest = Cell::new(0);
            let mut bad = data.clone();
            if !canceled {
                *bad.last_mut().unwrap() = 1;
            }
            let result = cached_headers(&cache, key, &pin, Some(&token), || {
                pin.read_unchanged(|_| {
                    stream_headers(
                        Counted {
                            bytes: Cursor::new(bad),
                            read: &read,
                            largest: &largest,
                            cancel: canceled.then_some(&token),
                        },
                        data.len() as u64,
                        &digest,
                        Some(&token),
                    )
                })
            });
            assert!(result.is_err());
            if canceled {
                assert!(matches!(result, Err(gen_core::Error::Canceled)));
                assert!(read.get() < data.len());
            }
            assert!(candle_gen::lock_recover(&cache).is_empty());
            let fresh = CancelFlag::default();
            let facts = cached_headers(&cache, key, &pin, Some(&fresh), || {
                pin.read_unchanged(|_| {
                    stream_headers(
                        Cursor::new(data.clone()),
                        data.len() as u64,
                        &digest,
                        Some(&fresh),
                    )
                })
            })
            .unwrap();
            assert_eq!(facts[0].data_bytes, 131072);
            assert_eq!(candle_gen::lock_recover(&cache).len(), 1);
        }
    }
    #[test]
    fn truncated_and_oversized_prefixes_refuse_before_large_allocation_sc26325() {
        for bytes in [
            vec![0, 1, 2],
            u64::MAX.to_le_bytes().to_vec(),
            100_000_001u64.to_le_bytes().to_vec(),
            32u64.to_le_bytes().to_vec(),
        ] {
            let read = Cell::new(0);
            let largest = Cell::new(0);
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            assert!(stream_headers(
                Counted {
                    bytes: Cursor::new(bytes.clone()),
                    read: &read,
                    largest: &largest,
                    cancel: None
                },
                bytes.len() as u64,
                &digest,
                None
            )
            .is_err());
            assert!(read.get() <= 8);
            assert!(largest.get() <= 8);
        }
    }
}

#[cfg(test)]
mod constructor_tests {
    use super::*;
    #[test]
    fn full_prepared_closure_and_generic_constructor_skip_ordinary_dit_sc26325() {
        let tmp = tempfile::tempdir().unwrap();
        let full_root = tmp.path().join("full");
        std::fs::create_dir_all(full_root.join("transformer")).unwrap();
        let config = full_root.join("transformer/config.json");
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
            WeightsSource::Dir(full_root),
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
            transformer_config(MossImageVariant::Sft, full, &spec, &ordinary)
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
            MossImageAcceleration::Dmd2Bf16,
        ] {
            assert!(
                transformer_config(MossImageVariant::Sft, Some(mode), &spec, &ordinary).is_err()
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
        assert!(snapshot_files(None).all(|p| !p.starts_with("transformer/")));
        // The production constructor reaches required shared preparation without any ordinary
        // DiT pin. Full construction/execution needs real shared weights and remains terminal-only.
        let error =
            crate::MossImageGenerator::load_on_device(MossImageVariant::Sft, &spec, Device::Cpu)
                .err()
                .unwrap()
                .to_string();
        // Missing paths use native separators; assert the same boundary on every host.
        let normalized_error = error.replace('\\', "/");
        assert!(
            normalized_error.contains("text_encoder/config.json"),
            "{error}"
        );
        assert!(
            !normalized_error.contains("ordinary-unpinned/transformer"),
            "{error}"
        );
        std::fs::write(config, b"corrupt selected published config").unwrap();
        assert!(transformer_config(MossImageVariant::Sft, full, &spec, &ordinary).is_err());
    }
}
