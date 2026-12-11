//! Exact request-scoped Candle/CUDA memory contract for Ideogram 4 Base and Turbo (SC-20789).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::snapshot_inventory::{
    collect_regular_files, hex_lower, sha256_file, update_framed, InventoryPolicy,
};
use candle_gen::gen_core::snapshot_source::{path_components, SceneWorksSnapshot, TierSources};
use candle_gen::gen_core::{
    self, AdapterKind, GenerationMemory, GenerationRequest, LoadSpec, MemoryAssetFacts,
    MemoryComponentKind, MemoryComponentResidency, MemoryFormulaVariable, MemoryGeometry,
    MemoryMode, MemoryNumericTier, MemoryPrerequisiteScope, MemoryProviderContract,
    MemoryResidentComponent, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, MemoryStrategySupport, Precision, PreparedMemoryExecution, Quant,
    ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryDerivationMode, RouteMemoryFormulaSpec,
    RouteMemoryLoadRules, RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RoutePrerequisiteEdge, RoutePrerequisiteEmission, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};
use candle_gen::gen_core::{
    MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryBudget, MemoryCacheState,
    MemoryOptimizationAuthority,
};
use sha2::{Digest, Sha256};

use crate::config::{Ideogram4DitConfig, MODEL_ID, MODEL_ID_TURBO, TURBO_LORA_FILE};
use candle_gen::gen_core::Conditioning;
use gen_core_family::ideogram_4_6::{plan_request, validate_output_size, MODEL_ID as MODEL_ID_DEV};

pub const DEV_REPOSITORY: &str = "Ideogram-4.6-dev";
pub const DEV_REVISION: &str = "3293483fef40536b15b2edbb9696ecb870432493";
#[cfg(test)]
use crate::loader::dev_transformer_shards;
use crate::loader::{DEV_DIT_INDEX, DEV_TEXT, DEV_VAE};

pub(crate) mod dev_weights;
mod workload;
use dev_weights::{selected_tier, DevTier, DevWeights};
pub use workload::prompt_token_count;
pub(crate) use workload::reference_workspace_bytes;

pub const PACKED_REPOSITORY: &str = "ideogram-4-mlx";
pub const PACKED_REVISION: &str = "a3095855b8819dc0d6b067cb1354aaa7da189ff8";
pub const BF16_REPOSITORY: &str = "ideogram-4";
pub const BF16_REVISION: &str = "2e8fb610109bf0db195344cc424df98b301d3cad";
/// The published Candle-native GGML twin of the `ideogram-4-mlx` q4/q8 tiers (SW-7285), which
/// SceneWorks resolves on Windows/Linux instead of the MLX tree. `None` until it is published: name
/// the exact `SceneWorksSnapshot::new("ideogram-4-candle", "<rev>")` here.
pub const PACKED_CANDLE_TWIN: Option<SceneWorksSnapshot> = Some(SceneWorksSnapshot::new(
    "ideogram-4-candle",
    "67ac436b1e5d9f59ce75921e3d7f4dced8d02473",
));
pub const PID_FLUX2_REVISION: &str = "6d5c1f1049e863f1757f68fd81c6bc850a95609d";
pub const PID_GEMMA_REVISION: &str = "684c553b5b41a1c835989d89f62f585e6269a7de";
pub const PUBLIC_GEOMETRIES: &[(u32, u32)] = &[
    (1024, 1024),
    (768, 1024),
    (1024, 768),
    (1280, 720),
    (720, 1280),
];
const USER_ADAPTER_PREFIX: &str = "ideogram.adapters.ordered-additive.sha256:";
const TURBO_ADAPTER_PREFIX: &str = "ideogram.turbo-time.sha256:";
const PID_PREFIX: &str = "ideogram.pid.flux2.sha256:";
pub const PHYSICAL_RECEIPT_PREFIX: &str = "ideogram.physical.sha256:";
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_OVERLAP: u32 = 64;
pub const ATTENTION_CHUNK_SIZE: u32 = 64 * 1024 * 1024;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteIdentity {
    pub provider: &'static str,
    /// The exact identity the root is bound to. [`route_identity`] seeds it with the tier's primary
    /// source; [`validate_snapshot_binding`] replaces it with the one the path actually spells (the
    /// MLX tree or its Candle twin), so every receipt digest names the bound artifact.
    pub repository: &'static str,
    pub revision: &'static str,
    pub tier: Option<Quant>,
    /// Every exact identity this tier root may be bound to.
    pub sources: TierSources,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileReceipt {
    pub lexical_path: PathBuf,
    pub canonical_path: PathBuf,
    pub sha256: [u8; 32],
    pub tensor_count: usize,
    pub projected_resident_bytes: u64,
    groups: workload::WeightGroups,
    pin: gen_core::PinnedWeightsFile,
}

impl FileReceipt {
    fn capture(
        spec: &LoadSpec,
        path: &Path,
        projection: impl Fn(&gen_core::weightsmeta::SafetensorsTensorHeader) -> gen_core::Result<u64>,
    ) -> gen_core::Result<Self> {
        Self::capture_bound(spec, path, &[], false, projection)
    }

    fn capture_bound(
        spec: &LoadSpec,
        path: &Path,
        inventory: &[(PathBuf, gen_core::PinnedWeightsFile, [u8; 32])],
        allow_unused_shard: bool,
        projection: impl Fn(&gen_core::weightsmeta::SafetensorsTensorHeader) -> gen_core::Result<u64>,
    ) -> gen_core::Result<Self> {
        let receipt = if let Some((_, pin, digest)) =
            inventory.iter().find(|(selected, _, _)| selected == path)
        {
            Self::from_pin(pin.clone(), *digest, projection)?
        } else if inventory.is_empty() {
            let pin = prepared_or_current_pin(spec, path)?;
            let digest = sealed_digest(&pin)?;
            let receipt = Self::from_pin(pin, digest, projection)?;
            receipt.ensure_unchanged()?;
            receipt
        } else {
            return Err(gen_core::Error::Msg(format!(
                "unsealed Ideogram 4.6 shard {}",
                path.display()
            )));
        };
        if receipt.projected_resident_bytes == 0 && !allow_unused_shard {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: {} projects to zero resident bytes",
                path.display()
            )));
        }
        Ok(receipt)
    }

    fn from_pin(
        pin: gen_core::PinnedWeightsFile,
        sha256: [u8; 32],
        projection: impl Fn(&gen_core::weightsmeta::SafetensorsTensorHeader) -> gen_core::Result<u64>,
    ) -> gen_core::Result<Self> {
        let path = pin.loader_path();
        let headers = pin.read_unchanged(|stable| {
            gen_core::weightsmeta::safetensors_path_tensor_headers(stable)
        })?;
        if headers.is_empty() {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: {} contains no tensors",
                path.display()
            )));
        }
        let mut groups = workload::WeightGroups::default();
        let projected_resident_bytes = headers.iter().try_fold(0_u64, |total, header| {
            let bytes = projection(header)?;
            let next = total.checked_add(bytes).ok_or_else(|| {
                gen_core::Error::Unsupported("ideogram: tensor bytes overflow".into())
            })?;
            groups.record(&header.name, bytes);
            Ok::<_, gen_core::Error>(next)
        })?;
        Ok(Self {
            lexical_path: pin.loader_path().to_path_buf(),
            canonical_path: pin.canonical_target_path().to_path_buf(),
            sha256,
            tensor_count: headers.len(),
            projected_resident_bytes,
            groups,
            pin,
        })
    }

    fn ensure_unchanged(&self) -> gen_core::Result<()> {
        self.pin.ensure_unchanged()?;
        if self.pin.read_unchanged(sha256_file)? != self.sha256 {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: artifact digest changed after sealing {}",
                self.lexical_path.display()
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AdapterReceipt {
    pub order: usize,
    pub file: FileReceipt,
    pub kind: AdapterKind,
    pub scale_bits: u32,
    pub target_count: u8,
    pub materialized_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PidReceipt {
    pub student: FileReceipt,
    pub gemma: Vec<FileReceipt>,
    pub tokenizer: gen_core::PinnedWeightsFile,
    pub materialized_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ComponentBytes {
    pub text_encoder: u64,
    pub conditional_transformer: u64,
    pub unconditional_transformer: u64,
    pub vae: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IdeogramLoadReceipt {
    pub route: RouteIdentity,
    pub dev: Option<DevWeights>,
    pub lexical_root: PathBuf,
    pub canonical_root: PathBuf,
    inventory: Vec<(PathBuf, gen_core::PinnedWeightsFile, [u8; 32])>,
    pub transformer: Vec<FileReceipt>,
    pub unconditional_transformer: Vec<FileReceipt>,
    pub text_encoder: Vec<FileReceipt>,
    pub vae: Vec<FileReceipt>,
    pub turbo_adapter: Option<FileReceipt>,
    pub adapters: Vec<AdapterReceipt>,
    pub pid: Option<PidReceipt>,
    pub components: ComponentBytes,
}

impl IdeogramLoadReceipt {
    pub(crate) fn capture(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<Self> {
        validate_load_shape(provider_id, spec)?;
        let WeightsSource::Dir(root) = &spec.weights else {
            unreachable!("validated directory above")
        };
        let mut route = validate_snapshot_binding(root, route_identity(provider_id, root)?)?;
        let lexical_root = std::path::absolute(root)?;
        let canonical_root = std::fs::canonicalize(&lexical_root)?;
        let mut dev = if provider_id == MODEL_ID_DEV {
            let tier = selected_tier(spec)?;
            route.tier = tier.affine_quant();
            Some(DevWeights::resolve(spec, &lexical_root, tier)?)
        } else {
            None
        };
        let inventory_paths = if let Some(selection) = &dev {
            let mut files = selection.files();
            files.sort();
            files
        } else {
            recursive_loader_inventory(&lexical_root, provider_id)?
        };
        let mut inventory = Vec::with_capacity(inventory_paths.len());
        for path in inventory_paths {
            let expected = dev.as_ref().and_then(|dev| dev.expected.get(&path));
            let pin = match (
                dev.as_ref().and_then(|dev| dev.pack_pins.get(&path)),
                expected,
            ) {
                (Some(pin), _) => pin.clone(),
                (None, Some(expected)) => gen_core_family::ideogram_4_6::artifacts::bind_file(
                    spec,
                    &expected.root,
                    &path,
                )?,
                (None, None) => prepared_or_current_pin(spec, &path)?,
            };
            if let Some(expected) = expected {
                gen_core_family::ideogram_4_6::artifacts::verify_file_identity(
                    &pin,
                    expected.bytes,
                    &expected.sha256,
                )?;
            }
            let digest = sealed_digest(&pin)?;
            inventory.push((path, pin, digest));
        }

        if let Some(selection) = &mut dev {
            selection.attach_inventory(&inventory)?;
        }

        let (transformer_paths, text_paths, vae_paths) = match &dev {
            Some(selection) => (
                selection.transformer.lexical_paths(),
                selection.text_encoder.lexical_paths(),
                selection.vae.lexical_paths(),
            ),
            None => (
                direct_safetensors_inventory(&root.join("transformer"))?,
                direct_safetensors_inventory(&root.join("text_encoder"))?,
                direct_safetensors_inventory(&root.join("vae"))?,
            ),
        };
        // Every pinned tier ships `turbo_lora.safetensors` and `unconditional_transformer/` side by
        // side under one root, and both registry ids resolve to that root. The turbo loader never
        // opens the unconditional DiT, so turbo prices nothing for it and its files stay out of the
        // load-exact inventory (`recursive_loader_inventory`) — they are not a refusal (sc-22738).
        let uncond_paths = if provider_id == MODEL_ID {
            direct_safetensors_inventory(&root.join("unconditional_transformer"))?
        } else {
            Vec::new()
        };
        for (paths, component) in [
            (&transformer_paths, "conditional transformer"),
            (&text_paths, "text encoder"),
            (&vae_paths, "VAE"),
            (&uncond_paths, "unconditional transformer"),
        ] {
            if !paths.is_empty() {
                ensure_unique_tensor_names(paths, component)?;
            }
        }

        let dev_format = dev.as_ref().map(|dev| dev.tier);
        if matches!(dev_format, None | Some(DevTier::Bf16)) {
            let transformer_tier = inspect_component_tier(&transformer_paths, "transformer")?;
            let text_tier = inspect_component_tier(&text_paths, "text_encoder")?;
            let uncond_tier = if uncond_paths.is_empty() {
                None
            } else {
                Some(inspect_component_tier(
                    &uncond_paths,
                    "unconditional_transformer",
                )?)
            };
            if transformer_tier != route.tier
                || text_tier != route.tier
                || uncond_tier.is_some_and(|tier| tier != route.tier)
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: physical component tiers cross the sealed {:?} route",
                    route.tier
                )));
            }
        }
        let capture = |paths: &[PathBuf], text_route: Option<&str>| {
            capture_bound_component(spec, paths, route.tier, text_route, dev_format, &inventory)
        };
        let transformer = capture(&transformer_paths, None)?;
        let unconditional_transformer = capture(&uncond_paths, None)?;
        let text_encoder = capture(&text_paths, Some(provider_id))?;
        let vae = vae_paths
            .iter()
            .map(|path| {
                if provider_id == MODEL_ID_DEV {
                    FileReceipt::capture_bound(spec, path, &inventory, false, |header| {
                        if header.name.starts_with("bn.") {
                            return Ok(0);
                        }
                        header.materialized_bytes(2)
                    })
                } else {
                    FileReceipt::capture(spec, path, f32_projection)
                }
            })
            .collect::<gen_core::Result<Vec<_>>>()?;

        let turbo_adapter = if provider_id == MODEL_ID_TURBO {
            Some(FileReceipt::capture(
                spec,
                &root.join(TURBO_LORA_FILE),
                f32_projection,
            )?)
        } else {
            None
        };
        let adapters = capture_adapters(spec, provider_id == MODEL_ID)?;
        let pid = capture_pid(spec)?;
        let sum = |files: &[FileReceipt]| {
            files.iter().fold(0_u64, |total, file| {
                total.saturating_add(file.projected_resident_bytes)
            })
        };
        let components = ComponentBytes {
            text_encoder: sum(&text_encoder),
            conditional_transformer: sum(&transformer),
            unconditional_transformer: sum(&unconditional_transformer),
            vae: sum(&vae),
        };
        if components.text_encoder == 0
            || components.conditional_transformer == 0
            || components.vae == 0
            || (provider_id == MODEL_ID && components.unconditional_transformer == 0)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: exact nonzero component inventory is incomplete"
            )));
        }
        let receipt = Self {
            route,
            dev,
            lexical_root,
            canonical_root,
            inventory,
            transformer,
            unconditional_transformer,
            text_encoder,
            vae,
            turbo_adapter,
            adapters,
            pid,
            components,
        };
        receipt.ensure_unchanged()?;
        Ok(receipt)
    }

    pub(crate) fn read_dev_tokenizer(
        &self,
        read: impl FnOnce(&Path) -> gen_core::Result<gen_core_tokenizer::TextTokenizer>,
    ) -> gen_core::Result<gen_core_tokenizer::TextTokenizer> {
        let path = self.lexical_root.join("tokenizer/tokenizer.json");
        let (_, pin, _) = self
            .inventory
            .iter()
            .find(|(selected, _, _)| *selected == path)
            .ok_or_else(|| {
                gen_core::Error::Msg(
                    "Ideogram 4.6 tokenizer is missing from the sealed inventory".into(),
                )
            })?;
        pin.read_unchanged(read)
    }

    pub(crate) fn ensure_unchanged(&self) -> gen_core::Result<()> {
        if self.dev.is_none() {
            let mut current =
                recursive_loader_inventory(&self.canonical_root, self.route.provider)?
                    .into_iter()
                    .map(std::fs::canonicalize)
                    .collect::<std::io::Result<Vec<_>>>()?;
            let mut expected = self
                .inventory
                .iter()
                .map(|(path, _, _)| std::fs::canonicalize(path))
                .collect::<std::io::Result<Vec<_>>>()?;
            current.sort();
            expected.sort();
            if current != expected {
                return Err(gen_core::Error::Unsupported(format!(
                    "ideogram: load-exact artifact inventory changed after sealing: expected {expected:?}, current {current:?}"
                )));
            }
        } else if std::fs::canonicalize(&self.lexical_root)? != self.canonical_root {
            return Err(gen_core::Error::Unsupported(
                "Ideogram 4.6 companion snapshot moved after sealing".into(),
            ));
        }
        if let Some(dev) = &self.dev {
            for shard in dev
                .transformer
                .paths
                .iter()
                .chain(&dev.text_encoder.paths)
                .chain(&dev.vae.paths)
            {
                if std::fs::canonicalize(&shard.loader_path)? != shard.canonical_path {
                    return Err(gen_core::Error::Unsupported(format!(
                        "Ideogram 4.6 selected shard moved after binding: {}",
                        shard.loader_path.display()
                    )));
                }
            }
        }
        for (_, pin, digest) in &self.inventory {
            pin.ensure_unchanged()?;
            if self.route.provider != MODEL_ID_DEV && pin.read_unchanged(sha256_file)? != *digest {
                return Err(gen_core::Error::Unsupported(
                    "ideogram: artifact contents changed after sealing".into(),
                ));
            }
        }
        for file in self
            .transformer
            .iter()
            .chain(&self.unconditional_transformer)
            .chain(&self.text_encoder)
            .chain(&self.vae)
            .chain(self.turbo_adapter.iter())
        {
            if self.route.provider == MODEL_ID_DEV {
                file.pin.ensure_unchanged()?;
            } else {
                file.ensure_unchanged()?;
            }
        }
        for adapter in &self.adapters {
            adapter.file.ensure_unchanged()?;
        }
        if let Some(pid) = &self.pid {
            pid.student.ensure_unchanged()?;
            for file in &pid.gemma {
                file.ensure_unchanged()?;
            }
            pid.tokenizer.ensure_unchanged()?;
        }
        Ok(())
    }

    fn user_adapter_identity(&self) -> Option<String> {
        (!self.adapters.is_empty()).then(|| {
            digest_identity(USER_ADAPTER_PREFIX, |digest| {
                update_framed(digest, self.route.provider.as_bytes());
                for adapter in &self.adapters {
                    update_framed(digest, &(adapter.order as u64).to_le_bytes());
                    update_framed(
                        digest,
                        match adapter.kind {
                            AdapterKind::Lora => b"lora",
                            AdapterKind::Lokr => b"lokr",
                        },
                    );
                    update_framed(digest, &adapter.scale_bits.to_le_bytes());
                    update_framed(digest, &[adapter.target_count]);
                    update_framed(digest, &adapter.materialized_bytes.to_le_bytes());
                    update_framed(digest, &adapter.file.sha256);
                    update_framed(
                        digest,
                        adapter.file.canonical_path.as_os_str().as_encoded_bytes(),
                    );
                }
            })
        })
    }

    fn turbo_adapter_identity(&self) -> Option<String> {
        self.turbo_adapter.as_ref().map(|file| {
            digest_identity(TURBO_ADAPTER_PREFIX, |digest| {
                update_framed(digest, self.route.repository.as_bytes());
                update_framed(digest, self.route.revision.as_bytes());
                update_framed(digest, &file.sha256);
                update_framed(digest, &file.projected_resident_bytes.to_le_bytes());
            })
        })
    }

    fn pid_identity(&self) -> Option<String> {
        self.pid.as_ref().map(|pid| {
            digest_identity(PID_PREFIX, |digest| {
                update_framed(digest, b"SceneWorks/pid-flux2");
                update_framed(digest, PID_FLUX2_REVISION.as_bytes());
                update_framed(digest, &pid.student.sha256);
                update_framed(digest, b"SceneWorks/gemma-2-2b-it");
                update_framed(digest, PID_GEMMA_REVISION.as_bytes());
                for file in &pid.gemma {
                    update_framed(digest, &file.sha256);
                }
                update_framed(digest, &pid.materialized_bytes.to_le_bytes());
            })
        })
    }

    pub(crate) fn physical_identity(&self) -> String {
        digest_identity(PHYSICAL_RECEIPT_PREFIX, |digest| {
            update_framed(digest, self.route.provider.as_bytes());
            update_framed(digest, self.route.repository.as_bytes());
            update_framed(digest, self.route.revision.as_bytes());
            update_framed(
                digest,
                self.dev
                    .as_ref()
                    .map(|dev| dev.tier.label())
                    .unwrap_or_else(|| self.route.tier.map_or("bf16", |tier| tier.key()))
                    .as_bytes(),
            );
            if let Some(dev) = &self.dev {
                workload::hash_dev_inventory(digest, &self.lexical_root, dev, &self.inventory);
            } else {
                for (path, _, sha256) in &self.inventory {
                    let relative = path.strip_prefix(&self.lexical_root).unwrap_or(path);
                    update_framed(digest, relative.as_os_str().as_encoded_bytes());
                    update_framed(digest, sha256);
                }
            }
            for bytes in [
                self.components.text_encoder,
                self.components.conditional_transformer,
                self.components.unconditional_transformer,
                self.components.vae,
            ] {
                update_framed(digest, &bytes.to_le_bytes());
            }
        })
    }
}

fn digest_identity(prefix: &str, write_parts: impl FnOnce(&mut Sha256)) -> String {
    let mut digest = Sha256::new();
    write_parts(&mut digest);
    format!("{prefix}{}", hex_lower(&digest.finalize()))
}

fn prepared_or_current_pin(
    spec: &LoadSpec,
    path: &Path,
) -> gen_core::Result<gen_core::PinnedWeightsFile> {
    if let Some(inventory) = spec.source_inventory() {
        if let Some(pin) = inventory.member_pin(path)? {
            return Ok(pin.clone());
        }
    }
    if spec.prepared_file_pins().is_prepared() {
        let absolute = std::path::absolute(path)?;
        spec.prepared_file_pins()
            .get(&absolute)
            .cloned()
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "ideogram: sealed load receipt is missing {}",
                    absolute.display()
                ))
            })
    } else {
        gen_core::PinnedWeightsFile::pin(path)
    }
}

fn sealed_digest(pin: &gen_core::PinnedWeightsFile) -> gen_core::Result<[u8; 32]> {
    match pin.content_sha256() {
        Some(digest) => Ok(*digest),
        None => pin.read_unchanged(sha256_file),
    }
}

fn recursive_loader_inventory(root: &Path, provider_id: &str) -> gen_core::Result<Vec<PathBuf>> {
    let turbo = provider_id == MODEL_ID_TURBO;
    let dev = provider_id == MODEL_ID_DEV;
    // The whole tree is walked under the shared policy (sc-27253) — markers anywhere are refused,
    // including inside the turbo-unused `unconditional_transformer/` — then narrowed to the files
    // the selected loader actually opens.
    let root = std::path::absolute(root)?;
    let mut files = collect_regular_files("ideogram", &root, InventoryPolicy::REJECT_MARKERS)?;
    files.retain(|path| {
        let relative = path.strip_prefix(&root).unwrap_or(path);
        // The turbo loader (`pipeline::load_components_turbo`) never opens the co-located
        // `unconditional_transformer/`; only the quality route reads it.
        if provider_id != MODEL_ID && relative.starts_with("unconditional_transformer") {
            return false;
        }
        let direct_component = relative.components().count() == 2
            && matches!(
                relative
                    .components()
                    .next()
                    .and_then(|part| part.as_os_str().to_str()),
                Some("transformer" | "unconditional_transformer" | "text_encoder" | "vae")
            );
        let exact_root = turbo && relative == Path::new(TURBO_LORA_FILE);
        let exact_tokenizer = relative == Path::new("tokenizer/tokenizer.json");
        let exact_config = relative == Path::new("transformer/config.json")
            || relative == Path::new("unconditional_transformer/config.json")
            || (dev
                && (relative == Path::new("transformer").join(DEV_DIT_INDEX)
                    || [DEV_TEXT, DEV_VAE].into_iter().any(|component| {
                        let dir = Path::new(component.directory);
                        relative == dir.join(format!("{}.safetensors.index.json", component.stem))
                            || relative == dir.join("config.json")
                            || relative == dir.join("quantize_config.json")
                    })));
        (direct_component && path.extension().and_then(|ext| ext.to_str()) == Some("safetensors"))
            || exact_root
            || exact_tokenizer
            || exact_config
    });
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "ideogram: empty loader inventory".into(),
        ));
    }
    Ok(files)
}

#[cfg(test)]
fn validate_dev_inventory(root: &Path, inventory: &[PathBuf]) -> gen_core::Result<()> {
    use gen_core::safetensors_shards::snapshot_shard_roots;

    // Keep the receipt's direct-child inventory and the weights actually opened in agreement.
    // The shared resolver also restricts repository symlinks to authorized roots.
    let transformer = root.join("transformer");
    let shards = dev_transformer_shards(&transformer)?;
    let indexed: BTreeSet<_> = shards.into_iter().map(|entry| entry.loader_path).collect();
    let enumerated: BTreeSet<_> = direct_safetensors_inventory(&transformer)?
        .into_iter()
        .collect();
    if indexed != enumerated {
        return Err(gen_core::Error::Unsupported(
            "Ideogram 4.6 Dev: transformer shards differ from the published index".into(),
        ));
    }
    for component in [DEV_TEXT, DEV_VAE] {
        let mut selected = component.files(root)?;
        selected.sort();
        let mut enumerated = direct_safetensors_inventory(&root.join(component.directory))?
            .into_iter()
            .map(std::fs::canonicalize)
            .collect::<std::io::Result<Vec<_>>>()?;
        enumerated.sort();
        if selected != enumerated {
            return Err(gen_core::Error::Unsupported(format!(
                "Ideogram 4.6 Dev: {} contains weights outside the published {} checkpoint",
                component.directory, component.stem,
            )));
        }
    }
    let allowed = snapshot_shard_roots(root)?;
    for file in inventory {
        let target = std::fs::canonicalize(file)?;
        if !allowed.iter().any(|root| target.starts_with(root)) {
            return Err(gen_core::Error::Unsupported(format!(
                "Ideogram 4.6 Dev: {} resolves outside its snapshot and blob store",
                file.display(),
            )));
        }
    }
    if !inventory.contains(&root.join("tokenizer/tokenizer.json")) {
        return Err(gen_core::Error::Msg(
            "Ideogram 4.6 Dev needs tokenizer/tokenizer.json".into(),
        ));
    }
    Ok(())
}

fn direct_safetensors_inventory(dir: &Path) -> gen_core::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "ideogram: cannot inventory {}: {error}",
            dir.display()
        ))
    })? {
        let path = entry?.path();
        if !path.is_dir()
            && path.extension().and_then(|ext| ext.to_str()) == Some("safetensors")
            && !gen_core::weightsmeta::is_hidden_file(&path)
        {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "ideogram: {} contains no direct safetensors",
            dir.display()
        )));
    }
    Ok(files)
}

fn ensure_unique_tensor_names(paths: &[PathBuf], component: &str) -> gen_core::Result<()> {
    let mut names = BTreeSet::new();
    for path in paths {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(path)? {
            if !names.insert(header.name.clone()) {
                return Err(gen_core::Error::Unsupported(format!(
                    "ideogram: duplicate {component} tensor {}",
                    header.name
                )));
            }
        }
    }
    Ok(())
}

fn route_identity(provider_id: &str, root: &Path) -> gen_core::Result<RouteIdentity> {
    if provider_id == MODEL_ID_DEV {
        let source = SceneWorksSnapshot::new(DEV_REPOSITORY, DEV_REVISION);
        return Ok(RouteIdentity {
            provider: MODEL_ID_DEV,
            repository: DEV_REPOSITORY,
            revision: DEV_REVISION,
            tier: None,
            sources: TierSources::primary_only(source),
        });
    }
    if !matches!(provider_id, MODEL_ID | MODEL_ID_TURBO) {
        return Err(gen_core::Error::Unsupported(format!(
            "unknown Ideogram provider {provider_id}"
        )));
    }
    let tier = root
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            gen_core::Error::Unsupported("ideogram: missing tier path component".into())
        })?;
    let packed = TierSources {
        primary: SceneWorksSnapshot::new(PACKED_REPOSITORY, PACKED_REVISION),
        candle_twin: PACKED_CANDLE_TWIN,
    };
    let dense = TierSources::primary_only(SceneWorksSnapshot::new(BF16_REPOSITORY, BF16_REVISION));
    let (sources, tier) = match tier {
        "q4" => (packed, Some(Quant::Q4)),
        "q8" => (packed, Some(Quant::Q8)),
        "bf16" => (dense, None),
        value => {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: unsupported physical tier {value:?}"
            )))
        }
    };
    Ok(RouteIdentity {
        provider: if provider_id == MODEL_ID {
            MODEL_ID
        } else {
            MODEL_ID_TURBO
        },
        repository: sources.primary.repository,
        revision: sources.primary.revision,
        tier,
        sources,
    })
}

/// Bind both the lexical and the canonical root to the same exact identity of `route` (the MLX
/// tree, or at q4/q8 its published Candle twin) and return the route re-keyed to it.
fn validate_snapshot_binding(root: &Path, route: RouteIdentity) -> gen_core::Result<RouteIdentity> {
    let lexical = validate_snapshot_path(root, route)?;
    let canonical = std::fs::canonicalize(root).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "{}: cannot resolve canonical snapshot root {}: {error}",
            route.provider,
            root.display()
        ))
    })?;
    let canonical_source = validate_snapshot_path(&canonical, route)?;
    if canonical_source != lexical {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: lexical root {} and canonical root {} bind different identities ({lexical} vs {canonical_source})",
            route.provider,
            root.display(),
            canonical.display()
        )));
    }
    Ok(RouteIdentity {
        repository: lexical.repository,
        revision: lexical.revision,
        ..route
    })
}

/// The exact identity `root` spells (see [`validate_snapshot_binding`]), with every component of
/// that identity suffix required to be a real directory rather than a symlink.
fn validate_snapshot_path(
    root: &Path,
    route: RouteIdentity,
) -> gen_core::Result<SceneWorksSnapshot> {
    let components = path_components(root);
    let (source, identity_depth) = if route.provider == MODEL_ID_DEV {
        (
            route.sources.primary,
            vendor_snapshot_suffix(root, "ideogram-ai", route.repository, route.revision)?,
        )
    } else {
        let tier = root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        route.sources.bind(&components, tier).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{}: weights path {} crosses {}",
                route.provider,
                root.display(),
                route.sources.describe(tier)
            ))
        })?
    };
    validate_identity_components(root, identity_depth, route.provider)?;
    Ok(source)
}

fn vendor_snapshot_suffix(
    root: &Path,
    owner: &str,
    repository: &str,
    revision: &str,
) -> gen_core::Result<usize> {
    let components = path_components(root);
    let hf = format!("models--{owner}--{repository}");
    let app = format!("{owner}__{repository}");
    let suffix = [
        [hf.as_str(), "snapshots", revision].as_slice(),
        [app.as_str(), revision].as_slice(),
        [repository, revision].as_slice(),
    ]
    .into_iter()
    .find(|suffix| {
        components.len() >= suffix.len()
            && components[components.len() - suffix.len()..] == **suffix
    })
    .map(|suffix| suffix.len());
    suffix.ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "Ideogram 4.6 weights path {} must point to {owner}/{repository}@{revision}",
            root.display()
        ))
    })
}

fn bind_snapshot_path(
    root: &Path,
    owner: &str,
    repository: &str,
    revision: &str,
) -> gen_core::Result<()> {
    let depth = vendor_snapshot_suffix(root, owner, repository, revision)?;
    validate_identity_components(root, depth, MODEL_ID_DEV)?;
    let canonical = std::fs::canonicalize(root)?;
    let depth = vendor_snapshot_suffix(&canonical, owner, repository, revision)?;
    validate_identity_components(&canonical, depth, MODEL_ID_DEV)
}

fn validate_identity_components(
    root: &Path,
    identity_depth: usize,
    provider: &str,
) -> gen_core::Result<()> {
    let mut identity_component = root;
    for _ in 0..identity_depth {
        if std::fs::symlink_metadata(identity_component)
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: snapshot identity component {} is a symlink; exact repository/revision/tier provenance must be canonical",
                provider,
                identity_component.display()
            )));
        }
        identity_component = identity_component.parent().unwrap_or(identity_component);
    }
    Ok(())
}

fn validate_load_shape(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<()> {
    if !matches!(provider_id, MODEL_ID | MODEL_ID_TURBO | MODEL_ID_DEV)
        || spec.resolved_route.as_deref() != Some(provider_id)
        || spec.precision != Precision::Bf16
        || provider_id != MODEL_ID_DEV && spec.quantize.is_some()
        || !matches!(spec.weights, WeightsSource::Dir(_))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: requires the resolved Ideogram directory route and BF16 compute"
        )));
    }
    if provider_id == MODEL_ID_DEV && spec.pid.is_some()
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || provider_id != MODEL_ID_DEV && !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: unsupported control, identity, or external-component composition"
        )));
    }
    Ok(())
}

/// The stored-GGML width declaration (`quantization.bits` plus any `overrides`, SW-7285) of the
/// component directory holding `paths`, when its `config.json` declares one.
fn component_stored_widths(
    paths: &[PathBuf],
    component: &str,
) -> gen_core::Result<Option<candle_gen::quant::stored_ggml::StoredGgmlWidths>> {
    let Some(dir) = paths.first().and_then(|path| path.parent()) else {
        return Ok(None);
    };
    candle_gen::quant::stored_ggml::StoredGgmlWidths::from_component_dir(dir)
        .map_err(|error| gen_core::Error::Unsupported(format!("ideogram: {component}: {error}")))
}

fn inspect_component_tier(paths: &[PathBuf], component: &str) -> gen_core::Result<Option<Quant>> {
    use gen_core::weightsmeta::Dtype;
    let mut headers = BTreeMap::new();
    for path in paths {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(path)? {
            headers.insert(header.name.clone(), header);
        }
    }
    let packed = headers
        .keys()
        .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    // A Candle-native GGML tier (SW-7285): stored block weights with no affine sidecars, none also
    // carrying a triple. A component whose `config.json` declares its stored widths is judged by
    // that declaration (the shared rule: `bits` plus any `overrides`) and is its declared tier;
    // without one every stored block must agree.
    let declared = component_stored_widths(paths, component)?;
    let mut stored_bits = None;
    for header in headers.values().filter(|h| h.name.ends_with(".weight")) {
        let Some(bits) = header.stored_ggml_block_bits() else {
            continue;
        };
        let base = header.name.strip_suffix(".weight").expect("suffix checked");
        let tier = declared.as_ref().map_or(bits, |widths| widths.bits());
        if packed.contains(base)
            || headers.contains_key(&format!("{base}.biases"))
            || stored_bits.replace(tier).is_some_and(|prior| prior != tier)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: mixed or both-forms stored {component} {base}"
            )));
        }
    }
    if let (Some(widths), Some(_)) = (&declared, stored_bits) {
        widths.admit_headers(headers.values()).map_err(|error| {
            gen_core::Error::Unsupported(format!("ideogram: {component}: {error}"))
        })?;
    }
    if packed.is_empty() {
        if let Some(bits) = stored_bits {
            if headers.values().any(|header| {
                !header.is_stored_ggml_block() && !matches!(header.dtype, Dtype::BF16 | Dtype::F32)
            }) {
                return Err(gen_core::Error::Unsupported(format!(
                    "ideogram: stored {component} contains a non-BF16/F32 dense tensor"
                )));
            }
            return Ok(Some(if bits == 4 { Quant::Q4 } else { Quant::Q8 }));
        }
        if headers
            .values()
            .any(|header| !matches!(header.dtype, Dtype::BF16 | Dtype::F32))
        {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: dense {component} contains a non-BF16/F32 tensor"
            )));
        }
        return Ok(None);
    }
    let mut resolved_bits = None;
    for base in &packed {
        let weight = headers.get(&format!("{base}.weight")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "ideogram: packed {component} {base} lacks weight"
            ))
        })?;
        let scales = headers
            .get(&format!("{base}.scales"))
            .expect("packed base from scales");
        let biases = headers.get(&format!("{base}.biases")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "ideogram: packed {component} {base} lacks biases"
            ))
        })?;
        if weight.dtype != Dtype::U32
            || scales.dtype != Dtype::BF16
            || biases.dtype != Dtype::BF16
            || scales.shape != biases.shape
        {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: malformed packed {component} {base}"
            )));
        }
        let [rows, words] = weight.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: packed {component} weight must be rank two"
            )));
        };
        let [scale_rows, groups] = scales.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: packed {component} scales must be rank two"
            )));
        };
        let input = groups
            .checked_mul(candle_gen::quant::MLX_GROUP_SIZE)
            .ok_or_else(|| {
                gen_core::Error::Unsupported("ideogram: packed width overflow".into())
            })?;
        let bits = words
            .checked_mul(32)
            .and_then(|encoded| encoded.checked_div(input))
            .filter(|_| input > 0 && words * 32 % input == 0)
            .ok_or_else(|| {
                gen_core::Error::Unsupported("ideogram: cannot infer packed bits".into())
            })?;
        if rows != scale_rows
            || !matches!(bits, 4 | 8)
            || stored_bits.is_some_and(|stored| stored != bits)
            || resolved_bits
                .replace(bits)
                .is_some_and(|prior| prior != bits)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "ideogram: mixed or invalid packed {component} geometry"
            )));
        }
    }
    Ok(Some(if resolved_bits == Some(4) {
        Quant::Q4
    } else {
        Quant::Q8
    }))
}

fn capture_bound_component(
    spec: &LoadSpec,
    paths: &[PathBuf],
    tier: Option<Quant>,
    text_encoder_route: Option<&str>,
    dev_format: Option<DevTier>,
    inventory: &[(PathBuf, gen_core::PinnedWeightsFile, [u8; 32])],
) -> gen_core::Result<Vec<FileReceipt>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let mut all = BTreeMap::new();
    for path in paths {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(path)? {
            all.insert(header.name.clone(), header);
        }
    }
    let packed = all
        .keys()
        .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    // An affine Dev text shard may contain only vision tensors. Seal the entire
    // file while charging only the language tensors used by the encoder.
    let dev_text = text_encoder_route == Some(MODEL_ID_DEV);
    paths
        .iter()
        .map(|path| {
            FileReceipt::capture_bound(
                spec,
                path,
                if dev_format.is_some() { inventory } else { &[] },
                dev_text,
                |header| {
                    if dev_text && !dev_text_parameter(&header.name, dev_format) {
                        return Ok(0);
                    }
                    if matches!(
                        dev_format,
                        Some(DevTier::Fp8 | DevTier::Nf4 | DevTier::ConvRot)
                    ) {
                        return dev_official_resident_bytes(header, dev_format);
                    }
                    if header
                        .name
                        .strip_suffix(".scales")
                        .or_else(|| header.name.strip_suffix(".biases"))
                        .is_some_and(|base| packed.contains(base))
                    {
                        return Ok(0);
                    }
                    if let Some(base) = header
                        .name
                        .strip_suffix(".weight")
                        .filter(|base| packed.contains(*base))
                    {
                        let scales = all.get(&format!("{base}.scales")).ok_or_else(|| {
                            gen_core::Error::Unsupported("ideogram: missing packed scales".into())
                        })?;
                        let biases = all.get(&format!("{base}.biases")).ok_or_else(|| {
                            gen_core::Error::Unsupported("ideogram: missing packed biases".into())
                        })?;
                        return candle_gen::quant::mlx_packed_qtensor_resident_bytes(
                            header,
                            scales,
                            biases,
                            candle_gen::quant::MLX_GROUP_SIZE,
                        );
                    }
                    // A stored GGML block (SW-7285) is built as published: its stored bytes are
                    // resident (never a float width).
                    if tier.is_some() && header.is_stored_ggml_block() {
                        return Ok(header.data_bytes);
                    }
                    if tier.is_some() && header.dtype == gen_core::weightsmeta::Dtype::U32 {
                        return Err(gen_core::Error::Unsupported(
                            "ideogram: unrecognized packed U32 tensor".into(),
                        ));
                    }
                    let f32_normalization = text_encoder_route.is_some_and(|id| id != MODEL_ID_DEV)
                        && [
                            "input_layernorm.weight",
                            "post_attention_layernorm.weight",
                            "q_norm.weight",
                            "k_norm.weight",
                        ]
                        .iter()
                        .any(|suffix| header.name.ends_with(suffix));
                    header.materialized_bytes(if f32_normalization { 4 } else { 2 })
                },
            )
        })
        .collect()
}

fn dev_text_parameter(name: &str, format: Option<DevTier>) -> bool {
    if format == Some(DevTier::ConvRot) {
        name.starts_with("model.layers.") || name.starts_with("model.embed_tokens.")
    } else {
        name.starts_with("language_model.") && !name.starts_with("language_model.norm.")
    }
}

fn dev_official_resident_bytes(
    header: &gen_core::weightsmeta::SafetensorsTensorHeader,
    format: Option<DevTier>,
) -> gen_core::Result<u64> {
    use gen_core::weightsmeta::Dtype;
    let name = &header.name;
    if name.contains(".quant_state.")
        || name.ends_with(".comfy_quant")
        || name.ends_with(".comfy_attention.config")
    {
        return Ok(0);
    }
    if header.dtype == Dtype::F32
        && (name.ends_with(".weight_scale")
            || name.ends_with(".scale_weight")
            || name.ends_with(".absmax")
            || name.ends_with(".quant_map")
            || format == Some(DevTier::ConvRot) && name.ends_with(".bias"))
        || matches!(header.dtype, Dtype::F8_E4M3 | Dtype::U8 | Dtype::I8)
    {
        return Ok(header.data_bytes);
    }
    header.materialized_bytes(2)
}

fn f32_projection(
    header: &gen_core::weightsmeta::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    use gen_core::weightsmeta::Dtype;
    // The shipped VAE containers carry BatchNorm's rank-0 `bn.num_batches_tracked` counter as an
    // I64 (bf16 rehost) or I32 (packed rehosts) scalar. The shared `Flux2Vae` never loads it, so it
    // occupies nothing at run time and is priced at zero rather than refused (sc-22738).
    if matches!(header.dtype, Dtype::I32 | Dtype::I64) && header.shape.is_empty() {
        return Ok(0);
    }
    if !matches!(header.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
        return Err(gen_core::Error::Unsupported(format!(
            "ideogram: expected floating tensor {}, got {:?}",
            header.name, header.dtype
        )));
    }
    header.materialized_bytes(4)
}

fn capture_adapters(spec: &LoadSpec, base: bool) -> gen_core::Result<Vec<AdapterReceipt>> {
    let mut lexical = BTreeSet::new();
    let mut canonical = BTreeSet::new();
    spec.adapters
        .iter()
        .enumerate()
        .map(|(order, adapter)| {
            if !adapter.scale.is_finite()
                || adapter.pass_scales.is_some()
                || adapter.moe_expert.is_some()
            {
                return Err(gen_core::Error::Unsupported(format!(
                "ideogram: adapter {order} requires finite uniform scale and no pass/MoE target"
            )));
            }
            let file = FileReceipt::capture(spec, &adapter.path, f32_projection)?;
            if !lexical.insert(file.lexical_path.clone())
                || !canonical.insert(file.canonical_path.clone())
            {
                return Err(gen_core::Error::Unsupported(
                    "ideogram: duplicate adapter source".into(),
                ));
            }
            let target_count = if base { 2 } else { 1 };
            let materialized_bytes = file
                .projected_resident_bytes
                .checked_mul(target_count)
                .ok_or_else(|| {
                    gen_core::Error::Unsupported("ideogram: adapter bytes overflow".into())
                })?;
            Ok(AdapterReceipt {
                order,
                kind: adapter.kind,
                scale_bits: adapter.scale.to_bits(),
                target_count: target_count as u8,
                materialized_bytes,
                file,
            })
        })
        .collect()
}

fn path_has_identity(path: &Path, repo: &str, revision: &str, trailing: &[&str]) -> bool {
    let hf = format!("models--SceneWorks--{repo}");
    let app = format!("SceneWorks__{repo}");
    let parts = path
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let mut suffixes = [
        vec![hf, "snapshots".into(), revision.into()],
        vec![app, revision.into()],
        vec![repo.into(), revision.into()],
    ];
    suffixes
        .iter_mut()
        .for_each(|suffix| suffix.extend(trailing.iter().map(|value| (*value).to_owned())));
    suffixes.iter().any(|suffix| parts.ends_with(suffix))
}

fn canonical_parent_has_identity(path: &Path, repo: &str, revision: &str) -> bool {
    path.parent()
        .and_then(|parent| std::fs::canonicalize(parent).ok())
        .is_some_and(|parent| path_has_identity(&parent, repo, revision, &[]))
}

fn canonical_dir_has_identity(path: &Path, repo: &str, revision: &str) -> bool {
    std::fs::canonicalize(path)
        .ok()
        .is_some_and(|canonical| path_has_identity(&canonical, repo, revision, &[]))
}

fn capture_pid(spec: &LoadSpec) -> gen_core::Result<Option<PidReceipt>> {
    let Some(pid) = &spec.pid else {
        return Ok(None);
    };
    let WeightsSource::File(student_path) = &pid.checkpoint else {
        return Err(gen_core::Error::Unsupported(
            "ideogram: PiD student must be one file".into(),
        ));
    };
    let WeightsSource::Dir(gemma_dir) = &pid.gemma else {
        return Err(gen_core::Error::Unsupported(
            "ideogram: PiD Gemma must be one directory".into(),
        ));
    };
    let name = student_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if !matches!(
        name,
        "pid_flux2_2k.safetensors"
            | "pid_flux2_2kto4k.safetensors"
            | "pid_flux2_2kto4k_v1pt5.safetensors"
    ) || !path_has_identity(student_path, "pid-flux2", PID_FLUX2_REVISION, &[name])
        || !canonical_parent_has_identity(student_path, "pid-flux2", PID_FLUX2_REVISION)
        || !path_has_identity(gemma_dir, "gemma-2-2b-it", PID_GEMMA_REVISION, &[])
        || !canonical_dir_has_identity(gemma_dir, "gemma-2-2b-it", PID_GEMMA_REVISION)
    {
        return Err(gen_core::Error::Unsupported(
            "ideogram: crossed PiD Flux2/Gemma identity".into(),
        ));
    }
    let student = FileReceipt::capture(spec, student_path, f32_projection)?;
    let merged = gemma_dir.join("gemma-2-2b-it.safetensors");
    let gemma_paths = if merged.is_file() {
        vec![merged]
    } else {
        direct_safetensors_inventory(gemma_dir)?
    };
    ensure_unique_tensor_names(&gemma_paths, "PiD Gemma")?;
    let gemma = gemma_paths
        .iter()
        .map(|path| FileReceipt::capture(spec, path, f32_projection))
        .collect::<gen_core::Result<Vec<_>>>()?;
    let tokenizer = prepared_or_current_pin(spec, &gemma_dir.join("tokenizer.json"))?;
    tokenizer.ensure_unchanged()?;
    let materialized_bytes = student.projected_resident_bytes.saturating_add(
        gemma
            .iter()
            .map(|file| file.projected_resident_bytes)
            .sum::<u64>(),
    );
    Ok(Some(PidReceipt {
        student,
        gemma,
        tokenizer,
        materialized_bytes,
    }))
}

pub(crate) fn provider_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let receipt = IdeogramLoadReceipt::capture(provider_id, spec)?;
    Ok(contract_from_receipt(provider_id, spec, &receipt))
}

/// Render the fingerprint for the physical route and storage tier selected by the sealed loader.
/// The load shape travels separately in the calibration identity. Dev official formats share
/// BF16 compute precision, so only the selected Dev artifact identifies their storage tier.
fn production_calibration_fingerprint(
    provider_id: &str,
    tier: Option<Quant>,
    dev_tier: Option<DevTier>,
) -> Option<String> {
    let label = match (provider_id, dev_tier) {
        (MODEL_ID_DEV, Some(selected)) => selected.label(),
        (MODEL_ID_DEV, None) | (_, Some(_)) => return None,
        (_, None) => Quant::affine_tier_label(tier)?,
    };
    MEMORY_PROFILE.fingerprint?.fingerprint(provider_id, label)
}

const FINGERPRINTS: gen_core::MemoryFingerprintTable = gen_core::MemoryFingerprintTable {
    template: "ideogram4-candle-request-scoped-staged-residency-v1-{route}-{tier}",
    routes: &[
        (MODEL_ID, "base"),
        (MODEL_ID_TURBO, "turbo"),
        (MODEL_ID_DEV, "4.6-dev"),
    ],
    pins: &[],
};

/// Bind a clean model's calibration identity to the receipt used for loading. User adapters and
/// PiD overlays change the resident set. TurboTime belongs to the Turbo route itself.
fn production_calibration_identity(
    spec: &LoadSpec,
    receipt: &IdeogramLoadReceipt,
) -> Option<gen_core::MemoryCalibrationIdentity> {
    if !receipt.adapters.is_empty() || receipt.pid.is_some() {
        return None;
    }
    production_calibration_fingerprint(
        receipt.route.provider,
        receipt.route.tier,
        receipt.dev.as_ref().map(|weights| weights.tier),
    )
    .map(|fingerprint| gen_core::MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

const IDEOGRAM_DECODE_EDGES: &[u32] = &[DECODE_TILE_EDGE];
const IDEOGRAM_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const IDEOGRAM_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const IDEOGRAM_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const IDEOGRAM_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const IDEOGRAM_PREREQUISITES: &[RoutePrerequisiteEdge] = &[
    RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedDecode,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    },
    RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedAttention,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    },
    RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    },
];
const IDEOGRAM_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];

/// Declarative [`RouteMemoryContractSpec`] for Candle Ideogram 4 routes (`SW-7013`).
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: IDEOGRAM_DECODE_EDGES,
            overlaps: IDEOGRAM_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: IDEOGRAM_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: IDEOGRAM_WINDOW_SIZES,
            components: IDEOGRAM_WINDOW_COMPONENTS,
            requires_deferred_materialization: false,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: IDEOGRAM_PREREQUISITES,
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AlwaysComponentPhaseEnvelope,
            base_variables: IDEOGRAM_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::None,
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

fn route_for_id(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        MODEL_ID => Ok(crate::route_quality()),
        MODEL_ID_TURBO => Ok(crate::route_turbo()),
        MODEL_ID_DEV => Ok(crate::route_dev()),
        _ => Err(gen_core::Error::Unsupported(format!(
            "unknown Ideogram provider {provider_id}"
        ))),
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

pub(crate) fn receipt_runtime_facts(
    spec: &LoadSpec,
    receipt: &IdeogramLoadReceipt,
) -> RouteMemoryRuntimeFacts {
    let mut resident_components = vec![MemoryResidentComponent {
        id: receipt.physical_identity(),
        kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
        resident_bytes: receipt
            .components
            .conditional_transformer
            .saturating_add(receipt.components.unconditional_transformer),
        bounded_by: Some(MemoryStrategy::BoundedTransformerResidency),
        residency: MemoryComponentResidency::WholeRender,
    }];
    if let Some(file) = &receipt.turbo_adapter {
        resident_components.push(MemoryResidentComponent {
            id: receipt
                .turbo_adapter_identity()
                .expect("Turbo receipt carries mandatory adapter"),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: file.projected_resident_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let user_bytes = receipt.adapters.iter().fold(0_u64, |total, adapter| {
        total.saturating_add(adapter.materialized_bytes)
    });
    if user_bytes > 0 {
        resident_components.push(MemoryResidentComponent {
            id: receipt
                .user_adapter_identity()
                .expect("non-empty user adapter receipt has identity"),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: user_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    if let Some(pid) = &receipt.pid {
        resident_components.push(MemoryResidentComponent {
            id: receipt.pid_identity().expect("PiD receipt has identity"),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: pid.materialized_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let transformer_bytes = receipt
        .components
        .conditional_transformer
        .saturating_add(receipt.components.unconditional_transformer);
    let overlay_bytes = resident_components
        .iter()
        .filter(|component| component.kind.is_auxiliary())
        .fold(0_u64, |total, component| {
            total.saturating_add(component.resident_bytes)
        });
    RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: receipt
                .components
                .text_encoder
                .saturating_add(transformer_bytes)
                .saturating_add(receipt.components.vae),
            conditioning_bytes: receipt.components.text_encoder,
            transformer_bytes,
            decoder_bytes: receipt.components.vae,
            overlay_bytes,
        },
        resident_components,
        replace_resident_components: true,
        phase_facts_override: receipt.dev.as_ref().map(|_| workload::phase_facts(receipt)),
        calibration_override: Some(production_calibration_identity(spec, receipt)),
        ..Default::default()
    }
}

pub(crate) fn contract_from_receipt(
    provider_id: &str,
    spec: &LoadSpec,
    receipt: &IdeogramLoadReceipt,
) -> MemoryProviderContract {
    route_for_id(provider_id)
        .expect("Ideogram receipt captures known provider id")
        .derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            receipt_runtime_facts(spec, receipt),
        )
        .expect("Ideogram receipt contract derivation should succeed")
}

#[cfg(test)]
pub(crate) fn uncalibrated_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    route_for_id(provider_id)?.derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        RouteMemoryRuntimeFacts {
            calibration_override: Some(None),
            ..Default::default()
        },
    )
}

#[cfg(test)]
pub(crate) fn weights_free_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let mut normalized = spec.clone();
    normalized.resolved_route = Some(provider_id.to_owned());
    normalized.quantize = None;
    normalized.load_shape = gen_core::LoadShape::DeferredMaterialization;
    if spec.quantize == Some(Quant::Nvfp4) {
        return Err(gen_core::Error::Unsupported(
            "Ideogram has no NVFP4 tier".into(),
        ));
    }
    route_for_id(provider_id)?.weights_free_memory_contract(&normalized)
}

#[cfg(test)]
pub(crate) fn weights_free_surface_contract(
    provider_id: &str,
    surface: &gen_core::MemoryContractSurfaceSpec,
) -> gen_core::Result<MemoryProviderContract> {
    if surface.resolved_artifact_tier() == gen_core::MemoryContractSurfaceTier::Nvfp4 {
        return Err(gen_core::Error::Unsupported(
            "Ideogram has no NVFP4 tier".into(),
        ));
    }
    let mut spec = surface.spec.clone();
    spec.resolved_route = Some(provider_id.to_owned());
    spec.quantize = None;
    route_for_id(provider_id)?.weights_free_memory_contract(&spec)
}

/// Activation dtype the loaded Ideogram 4 denoise trunk computes in. `pipeline.rs` pins
/// `DIT_DTYPE = DType::BF16` for the conditional DiT — the bottleneck this contract's phase
/// envelope prices — so this is the provider's real activation width, not a memory-model literal.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::BF16;

/// Architecture axes for the Ideogram 4 routes (epic SC-22657, E2).
///
/// The loader never parses `transformer/config.json`: `Ideogram4Transformer` is constructed from
/// the hardcoded [`Ideogram4DitConfig::v4`], and the latent / patch / decoder axes are the
/// `crate::config` constants the packing and decode paths execute against. Reading those same
/// declarations is what keeps the published geometry identical to the model actually built — a
/// snapshot `config.json` the loader ignores would describe a model this crate never constructs.
///
/// `vae_temporal_scale` stays `None`: Ideogram 4 decodes through the FLUX.2 `AutoencoderKLFlux2`
/// **image** autoencoder, which has no temporal axis at all. A structurally absent axis is declared
/// absent, never zero (E2).
///
/// Weights-free contract surfaces name a sentinel path that is deliberately not on disk: no
/// pipeline has been resolved there, so no axis is knowable and every one stays `None` (the
/// profile's snapshot guard).
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let dit = Ideogram4DitConfig::v4();
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_heads),
        head_dim: af::declared(dit.head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        // `config::PATCH` — the DiT's 2x2 packing (`in_channels = LATENT_CHANNELS * PATCH²`).
        patch_size: af::declared(crate::config::PATCH),
        latent_channels: af::declared(crate::config::LATENT_CHANNELS),
        // `config::AE_SCALE` — the x8 spatial downscale of the FLUX.2 image autoencoder.
        vae_spatial_scale: af::declared(crate::config::AE_SCALE),
        // Structurally absent: an image autoencoder has no frames-per-latent axis to declare.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
        attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
    }
}

fn contract_overlay_identities(contract: &MemoryProviderContract) -> gen_core::Result<Vec<&str>> {
    let mut identities = contract
        .resident_components()
        .iter()
        .filter(|component| {
            component.id.starts_with(USER_ADAPTER_PREFIX)
                || component.id.starts_with(TURBO_ADAPTER_PREFIX)
                || component.id.starts_with(PID_PREFIX)
        })
        .map(|component| component.id.as_str())
        .collect::<Vec<_>>();
    identities.sort_unstable();
    let unique = identities.iter().copied().collect::<BTreeSet<_>>();
    if unique.len() != identities.len() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: duplicate physical overlay identities",
            contract.provider_id
        )));
    }
    Ok(identities)
}

fn expected_public_overlay(contract: &MemoryProviderContract) -> gen_core::Result<Option<String>> {
    let identities = contract_overlay_identities(contract)?;
    let user = identities
        .iter()
        .copied()
        .filter(|identity| identity.starts_with(USER_ADAPTER_PREFIX))
        .collect::<Vec<_>>();
    if user.len() > 1 {
        return Err(gen_core::Error::Unsupported(
            "ideogram: multiple user adapter identities".into(),
        ));
    }
    Ok(user.first().map(|value| (*value).to_owned()))
}

fn validate_route(
    provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    let refs = context.geometry.reference_count;
    let valid_mode = match context.mode {
        MemoryMode::TextToImage => refs <= 1,
        MemoryMode::Edit => matches!(refs, 1 | 2),
        // SceneWorks reserves ImageToImage for the internally derived Hires refinement pass. Its
        // exact geometry is request-bound but may exceed the five public first-pass buckets.
        MemoryMode::ImageToImage => refs == 1,
        _ => false,
    };
    let (width, height) = (context.geometry.width, context.geometry.height);
    let public_geometry = PUBLIC_GEOMETRIES.contains(&(width, height));
    let hires_geometry = context.mode == MemoryMode::ImageToImage
        && width >= 256
        && height >= 256
        && width <= 8192
        && height <= 8192
        && width % 16 == 0
        && height % 16 == 0
        && width.max(height) <= width.min(height).saturating_mul(6);
    let dev = provider_id == MODEL_ID_DEV;
    let valid_dev_mode = matches!((&context.mode, refs), (MemoryMode::TextToImage, 0))
        || matches!(context.mode, MemoryMode::Edit | MemoryMode::ImageToImage) && refs > 0;
    let valid_dev_geometry = !dev || validate_output_size(width, height).is_ok();
    if dev
        && (!valid_dev_mode
            || context.has_reference != (refs > 0)
            || context.geometry.frames != 1
            || !(1..=8).contains(&context.geometry.batch)
            || !valid_dev_geometry)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: memory execution requires the snapped output geometry and ordered reference count"
        )));
    }
    if !dev
        && (!valid_mode
            || context.has_reference != (refs > 0)
            || context.geometry.frames != 1
            || !matches!(context.geometry.batch, 1 | 2 | 4)
            || !(public_geometry || hires_geometry))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: exact Ideogram route requires public T2I refs=0/1 or Edit refs=1/2, or one internally admitted Hires ImageToImage reference, count 1/2/4, and one image frame"
        )));
    }
    if context.overlay != expected_public_overlay(contract)? {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: public adapter overlay crosses the sealed ordered load receipt"
        )));
    }
    let identities = contract_overlay_identities(contract)?;
    let has_pid_receipt = identities
        .iter()
        .any(|identity| identity.starts_with(PID_PREFIX));
    let native_hires_over_pid_load =
        context.mode == MemoryMode::ImageToImage && !context.use_pid && has_pid_receipt;
    if context.use_pid != has_pid_receipt && !native_hires_over_pid_load {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: native/PiD request crosses its sealed decoder receipt"
        )));
    }
    let has_turbo = identities
        .iter()
        .any(|identity| identity.starts_with(TURBO_ADAPTER_PREFIX));
    let weights_free_witness = contract.asset_facts == MemoryAssetFacts::default();
    if (provider_id == MODEL_ID_TURBO) != has_turbo
        && !(weights_free_witness && provider_id == MODEL_ID_TURBO && !has_turbo)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: Turbo mandatory adapter identity is absent or crossed"
        )));
    }
    Ok(())
}

/// The Candle Ideogram memory profile (sc-27307): the structural-estimate handshake refuses before
/// the shared pipeline, the route identity and the PiD decode refusal after it, as the hand-rolled
/// gate ordered them. The registry tier, begin-request and fixtures stay provider-owned: they
/// re-seal the artifact receipt against the caller's contract and synthesize an exact load spec.
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::Resolved(registered_tier),
    rejection: gen_core::MemoryRejectionRendering::ValidationError,
    gates: gen_core::MemoryProfileGates {
        before: Some(estimate_handshake_gate),
        within: None,
        after: Some(route_gate),
    },
    fingerprint: Some(FINGERPRINTS),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

/// The shared pipeline checks the handshake only against a calibration identity; a structural
/// estimate (no identity) must carry an empty one, which this gate pins.
fn estimate_handshake_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    if contract.calibration.is_none()
        && (context.calibration_abi != 0
            || !context.calibration_fingerprint.is_empty()
            || context.load_shape != contract.load_shape)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: structural-estimate handshake crossed ABI, fingerprint, or load shape",
            contract.provider_id
        )));
    }
    Ok(())
}

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    let provider_id = contract.provider_id.as_str();
    validate_route(provider_id, contract, context)?;
    if context.use_pid
        && contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: PiD has no admitted bounded native-VAE decode plan"
        )));
    }
    Ok(())
}

fn loaded_tier(tier: Option<Quant>) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: tier,
        component_precision_floors: &[],
    }
}

pub(crate) fn validate_context(
    _provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    tier: Option<Quant>,
) -> gen_core::Result<()> {
    gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, loaded_tier(tier))
}

pub(crate) fn safety_check(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    tier: Option<Quant>,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, loaded_tier(tier))
}

pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// The registry tier: the bf16 compute tier at the quantization the contract-bound load receipt
/// (or the registry witness) proves.
fn registered_tier(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    registered_tier_and_contract(spec, contract).map(loaded_tier)
}

/// The calibration ABI a context must claim to satisfy `contract` — `0` when the contract publishes
/// no identity, which is the structural-estimate handshake [`validate_context`] requires.
fn calibration_abi(contract: &MemoryProviderContract) -> u32 {
    contract
        .calibration
        .as_ref()
        .map_or(0, |identity| identity.abi)
}

/// The calibration fingerprint a context must claim to satisfy `contract` — empty when it publishes
/// no identity.
fn calibration_fingerprint(contract: &MemoryProviderContract) -> String {
    contract
        .calibration
        .as_ref()
        .map_or_else(String::new, |identity| identity.fingerprint.clone())
}

/// The load shape a context must claim. A published identity carries its own materialization axis,
/// and `standard_memory_strategy_safety_check` compares the context against THAT, not against
/// `contract.load_shape`; the two agree on every route this crate builds, and reading the identity
/// keeps them from silently diverging if one ever moves.
fn declared_load_shape(contract: &MemoryProviderContract) -> gen_core::LoadShape {
    contract
        .calibration
        .as_ref()
        .map_or(contract.load_shape, |identity| identity.load_shape)
}

fn physical_tier_hint(spec: &LoadSpec) -> Option<Quant> {
    if spec.resolved_route.as_deref() == Some(MODEL_ID_DEV) {
        return spec.quantize.and_then(|quant| {
            gen_core_family::ideogram_4_6::artifacts::AffineTier::from_quant(quant).map(|_| quant)
        });
    }
    match &spec.weights {
        WeightsSource::Dir(root) => match root.file_name().and_then(|name| name.to_str()) {
            Some("q4") => Some(Quant::Q4),
            Some("q8") => Some(Quant::Q8),
            _ => None,
        },
        WeightsSource::File(_) => None,
    }
}

fn registered_tier_and_contract(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<Option<Quant>> {
    let provider_id = contract.provider_id.as_str();
    validate_load_shape(provider_id, spec)?;
    let WeightsSource::Dir(root) = &spec.weights else {
        unreachable!("validated")
    };
    let route = route_identity(provider_id, root)?;
    if contract.asset_facts == MemoryAssetFacts::default() {
        // The registry witness has no installed files to canonicalize, but it still carries and
        // validates the exact provider/repository/revision/tier suffix. Physical contracts take
        // the stronger canonical-path branch below.
        validate_snapshot_path(root, route)?;
        let mut expected_spec = spec.clone();
        expected_spec.resolved_route = Some(provider_id.to_owned());
        expected_spec.quantize = None;
        let expected = route_for_id(provider_id)?.weights_free_memory_contract(&expected_spec)?;
        if expected != *contract {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: caller contract differs from registry witness"
            )));
        }
        Ok(physical_tier_hint(spec))
    } else {
        validate_snapshot_binding(root, route)?;
        let receipt = IdeogramLoadReceipt::capture(provider_id, spec)?;
        let expected = contract_from_receipt(provider_id, spec, &receipt);
        if expected != *contract {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: caller contract differs from sealed physical receipt"
            )));
        }
        receipt.ensure_unchanged()?;
        Ok(receipt.route.tier)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestBinding {
    address: usize,
    request_size: (u32, u32),
    output_size: (u32, u32),
    geometry: MemoryGeometry,
    memory: Option<GenerationMemory>,
    use_pid: bool,
    has_phases: bool,
    prompt: String,
    seed: Option<u64>,
    steps: Option<u32>,
    guidance_bits: Option<u32>,
    sampler: Option<String>,
    scheduler: Option<String>,
    shift_bits: Option<u32>,
    preview_active: bool,
    carrier: IdeogramCarrier,
    reference_resources: Option<gen_core::MemoryReferenceResourceFacts>,
    dev_controls: [Option<u32>; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdeogramCarrier {
    PromptOnly,
    Reference,
    ReferenceAndMask,
    OrderedReferences(u32),
}

fn request_carrier(request: &GenerationRequest) -> gen_core::Result<IdeogramCarrier> {
    let mut references = 0_u32;
    let mut masks = 0_u32;
    for conditioning in &request.conditioning {
        match conditioning {
            Conditioning::Reference { .. } => references += 1,
            Conditioning::Mask { .. } => masks += 1,
            _ => {
                return Err(gen_core::Error::Unsupported(
                    "ideogram: admitted request contains a non-Reference/Mask carrier".into(),
                ))
            }
        }
    }
    match (references, masks) {
        (0, 0) => Ok(IdeogramCarrier::PromptOnly),
        (1, 0) => Ok(IdeogramCarrier::Reference),
        (1, 1) => Ok(IdeogramCarrier::ReferenceAndMask),
        _ => Err(gen_core::Error::Unsupported(format!(
            "ideogram: exact carrier requires none, one Reference, or Reference+Mask; got {references} Reference and {masks} Mask"
        ))),
    }
}

fn carrier_matches_context(carrier: IdeogramCarrier, context: &MemoryRunContext) -> bool {
    if let IdeogramCarrier::OrderedReferences(count) = carrier {
        return matches!(context.mode, MemoryMode::Edit | MemoryMode::ImageToImage)
            && context.geometry.reference_count == count;
    }
    matches!(
        (&context.mode, context.geometry.reference_count, carrier),
        (MemoryMode::TextToImage, 0, IdeogramCarrier::PromptOnly)
            | (MemoryMode::TextToImage, 1, IdeogramCarrier::Reference)
            | (MemoryMode::Edit, 1, IdeogramCarrier::Reference)
            | (MemoryMode::Edit, 2, IdeogramCarrier::ReferenceAndMask)
            | (MemoryMode::ImageToImage, 1, IdeogramCarrier::Reference)
    )
}

impl RequestBinding {
    fn from_request(request: &GenerationRequest, provider_id: &str) -> gen_core::Result<Self> {
        let (width, height, output_size, carrier, reference_resources) =
            if provider_id == MODEL_ID_DEV {
                let plan = plan_request(request)?;
                let (width, height) = plan.generation_size;
                let carrier = if plan.references.is_empty() {
                    IdeogramCarrier::PromptOnly
                } else {
                    IdeogramCarrier::OrderedReferences(plan.references.len() as u32)
                };
                (
                    width,
                    height,
                    plan.output_size,
                    carrier,
                    plan.reference_resources(),
                )
            } else {
                (
                    request.width,
                    request.height,
                    (request.width, request.height),
                    request_carrier(request)?,
                    None,
                )
            };
        Ok(Self {
            address: std::ptr::from_ref(request).addr(),
            request_size: (request.width, request.height),
            output_size,
            geometry: MemoryGeometry {
                width,
                height,
                batch: request.count,
                frames: request.frames.unwrap_or(1),
                reference_count: request.image_reference_count(),
            },
            memory: request.memory,
            use_pid: request.use_pid(),
            has_phases: request
                .features
                .phases
                .as_ref()
                .is_some_and(|phases| !phases.is_empty()),
            prompt: request.prompt.clone(),
            seed: request.seed,
            steps: request.steps,
            guidance_bits: request.guidance.map(f32::to_bits),
            sampler: request.sampler.as_deref().map(str::to_owned),
            scheduler: request.scheduler.as_deref().map(str::to_owned),
            shift_bits: request.scheduler_shift.map(f32::to_bits),
            preview_active: request.preview.is_active(),
            carrier,
            reference_resources,
            dev_controls: request
                .extensions
                .ideogram_4_6
                .as_ref()
                .map_or([None; 4], |options| {
                    [
                        options.snapback.map(u32::from),
                        options.mu.map(f32::to_bits),
                        options.std.map(f32::to_bits),
                        options.alpha.map(f32::to_bits),
                    ]
                }),
        })
    }
}

struct ActiveAdmission {
    token: u64,
    context: MemoryRunContext,
    expected_memory: Option<GenerationMemory>,
    binding: Option<RequestBinding>,
    consumed: bool,
}

#[derive(Default)]
struct AdmissionState {
    next_token: u64,
    approved_context: Option<MemoryRunContext>,
    active: Option<ActiveAdmission>,
}

#[derive(Clone)]
pub(crate) struct AdmissionRegistry {
    provider_id: &'static str,
    inner: Arc<Mutex<AdmissionState>>,
}

impl AdmissionRegistry {
    pub(crate) fn new(provider_id: &'static str) -> Self {
        Self {
            provider_id,
            inner: Arc::new(Mutex::new(AdmissionState::default())),
        }
    }

    pub(crate) fn approve(&self, context: &MemoryRunContext) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: another memory request is active",
                self.provider_id
            )));
        }
        state.approved_context = Some(context.clone());
        Ok(())
    }

    pub(crate) fn clear_approval(&self) {
        candle_gen::lock_recover(&self.inner).approved_context = None;
    }

    fn begin_inner(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
        require_pre_approved: bool,
    ) -> gen_core::Result<u64> {
        let mut state = candle_gen::lock_recover(&self.inner);
        if contract.provider_id != self.provider_id || state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: crossed provider or active memory scope",
                self.provider_id
            )));
        }
        match state.approved_context.take() {
            Some(approved) if approved != *context => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: context changed after safety approval",
                    self.provider_id
                )));
            }
            None if require_pre_approved => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: request skipped the safety handshake",
                    self.provider_id
                )));
            }
            _ => {}
        }
        state.next_token = state.next_token.wrapping_add(1).max(1);
        let token = state.next_token;
        state.active = Some(ActiveAdmission {
            token,
            context: context.clone(),
            expected_memory: contract.generation_memory(&context.selection),
            binding: None,
            consumed: false,
        });
        Ok(token)
    }

    fn begin_execution(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> gen_core::Result<u64> {
        self.begin_inner(contract, context, false)
    }

    fn configure_execution(
        &self,
        token: u64,
        execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        let active = state.active.as_mut().ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{}: memory execution guard is no longer active",
                self.provider_id
            ))
        })?;
        let effective_memory = execution.effective_memory_for(request);
        let mut binding = RequestBinding::from_request(request, self.provider_id)?;
        binding.memory = effective_memory;
        if active.token != token
            || active.consumed
            || binding.geometry != active.context.geometry
            || execution
                .request_output_size
                .is_some_and(|size| binding.output_size != size)
            || !GenerationMemory::ladder_eq(
                effective_memory.as_ref(),
                active.expected_memory.as_ref(),
            )
            || binding.use_pid != active.context.use_pid
            || binding.has_phases != active.context.has_phases
            || !carrier_matches_context(binding.carrier, &active.context)
            || (self.provider_id == MODEL_ID_DEV
                && active.context.reference_resources.is_some()
                && binding.reference_resources != active.context.reference_resources)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: stale or changed admitted request",
                self.provider_id
            )));
        }
        active.binding = Some(binding);
        Ok(())
    }

    pub(crate) fn consume_for_generate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        let constrained = !GenerationMemory::ladder_eq(request.memory.as_ref(), None);
        let Some(active) = state.active.as_mut() else {
            return if constrained {
                Err(gen_core::Error::Unsupported(format!(
                    "{}: constrained request has no active admission",
                    self.provider_id
                )))
            } else {
                Ok(())
            };
        };
        if active.binding.as_ref()
            != Some(&RequestBinding::from_request(request, self.provider_id)?)
            || active.consumed
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request changed or admission was consumed",
                self.provider_id
            )));
        }
        active.consumed = true;
        Ok(())
    }

    fn abandon(&self, token: u64) {
        let mut state = candle_gen::lock_recover(&self.inner);
        if state
            .active
            .as_ref()
            .is_some_and(|active| active.token == token)
        {
            state.active = None;
        }
    }
}

pub(crate) fn prepare_bound_execution(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    admission: AdmissionRegistry,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        provider_id,
        device.clone(),
        contract,
        context,
    )?;
    let mut residency = route_for_id(provider_id)?.structure.residency;
    if provider_id == MODEL_ID_DEV && plan.execution.stage_residency() {
        // This execution has admitted per-request staging, independent of the route's load policy.
        residency.unconditionally_engages_staged_residency = true;
    }
    let lifetimes = gen_core::ComponentLifetimes::from_residency_surface(&residency);
    let plan = plan
        .with_component_lifetimes(Some(lifetimes))
        .with_transformer_blocks(Ideogram4DitConfig::v4().num_layers)?;
    let token = admission.begin_execution(contract, context)?;
    let admission_for_apply = admission.clone();
    let admission_for_cleanup = admission;
    let sync_device = device;
    Ok(Some(
        plan.with_on_apply(move |execution, request| {
            admission_for_apply.configure_execution(token, execution, request)
        })
        .into_handle_with_action(move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
            )
            .map_err(candle_gen::gen_core::Error::from);
            admission_for_cleanup.abandon(token);
            sync
        }),
    ))
}

pub(crate) fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let safety = registered_safety_check(spec, contract, context);
    if let MemorySafetyDecision::Reject { reason } = safety {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let admission = AdmissionRegistry::new(provider_id);
    admission.approve(context)?;
    prepare_bound_execution(provider_id, Device::Cpu, contract, context, admission)
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized()
        || !matches!(
            contract
                .capability(strategy)
                .map(|capability| &capability.support),
            Some(MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let exact_spec = weights_free_behavior_spec(&contract.provider_id, spec, contract.load_shape)?;
    let tier = physical_tier_hint(&exact_spec);
    for route in [
        MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Edit,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Edit,
            reference_count: 2,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    ] {
        let context = estimated_behavior_context(
            contract,
            strategy,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: tier,
                component_precision_floors: &[],
            },
            route,
        )?;
        if validate_route(&contract.provider_id, contract, &context).is_ok() {
            let mut fixture = MemoryBehaviorFixture::new(context).with_load_spec(exact_spec);
            if contract.provider_id == MODEL_ID_DEV {
                fixture.request.prompt = "A red square on textured paper".into();
            }
            return Ok(vec![fixture]);
        }
    }
    Ok(Vec::new())
}

fn weights_free_behavior_spec(
    provider_id: &str,
    spec: &LoadSpec,
    load_shape: gen_core::LoadShape,
) -> gen_core::Result<LoadSpec> {
    if !matches!(provider_id, MODEL_ID | MODEL_ID_TURBO | MODEL_ID_DEV) {
        return Err(gen_core::Error::Unsupported(format!(
            "unknown Ideogram provider {provider_id}"
        )));
    }
    // The catalog-wide probe starts from a generic directory. Bind its positive control to the
    // exact dense route; packed q4/q8 routes are exercised by the surface registry.
    let mut exact = spec.clone();
    exact.weights = WeightsSource::Dir(if provider_id == MODEL_ID_DEV {
        PathBuf::from(DEV_REPOSITORY).join(DEV_REVISION)
    } else {
        PathBuf::from(format!("models--SceneWorks--{BF16_REPOSITORY}"))
            .join("snapshots")
            .join(BF16_REVISION)
            .join("bf16")
    });
    exact.resolved_route = Some(provider_id.to_owned());
    exact.precision = Precision::Bf16;
    exact.quantize = None;
    exact.load_shape = load_shape;
    Ok(exact)
}

fn estimated_behavior_context(
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    numeric: MemoryNumericTier,
    route: MemoryBehaviorRoute,
) -> gen_core::Result<MemoryRunContext> {
    Ok(MemoryRunContext {
        reference_resources: None,
        low_res_start: None,
        selection: contract.representative_selection(strategy, numeric, route.use_pid)?,
        optimization_authority: MemoryOptimizationAuthority::Estimated,
        // The handshake is READ OFF the contract rather than stamped empty (sc-22732). A
        // receipt-backed contract now publishes a production calibration identity, and
        // `validate_context` holds a context to whichever handshake its contract declares: empty
        // for the weights-free surfaces, the published identity for a loaded route.
        calibration_abi: calibration_abi(contract),
        calibration_fingerprint: calibration_fingerprint(contract),
        load_shape: declared_load_shape(contract),
        mode: route.mode,
        has_reference: route.reference_count > 0,
        use_pid: route.use_pid,
        has_phases: route.has_phases,
        geometry: MemoryGeometry {
            width: 1024,
            height: 1024,
            batch: 1,
            frames: 1,
            reference_count: route.reference_count,
        },
        overlay: route.overlay,
        budget: MemoryBudget {
            total_bytes: 96 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 64 * 1024 * 1024 * 1024,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: "ideogram-candle-structural-estimate".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        AdapterSpec, LoadShape, MemoryBudget, MemoryCacheState, MemorySelection,
        MemoryStrategyParameters, OffloadPolicy,
    };

    /// SW-7285: a component of stored GGML blocks resolves to the tier its block type encodes;
    /// mixed widths and a both-forms projection are refused. Header-only.
    #[test]
    fn stored_ggml_component_resolves_its_block_tier() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        let tmp = tempfile::tempdir().unwrap();
        let write = |name: &str, tensors: Vec<(&str, Tensor)>| {
            let path = tmp.path().join(name);
            let map = tensors
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect::<std::collections::HashMap<_, _>>();
            candle_gen::candle_core::safetensors::save(&map, &path).unwrap();
            vec![path]
        };
        let u8s = |block: usize| Tensor::zeros((4, 2, block), DType::U8, &Device::Cpu).unwrap();
        let norm = || Tensor::zeros(4, DType::BF16, &Device::Cpu).unwrap();
        let q4 = write(
            "q4.safetensors",
            vec![("a.weight", u8s(20)), ("n.weight", norm())],
        );
        assert_eq!(
            inspect_component_tier(&q4, "transformer").unwrap(),
            Some(Quant::Q4)
        );
        let q8 = write("q8.safetensors", vec![("a.weight", u8s(34))]);
        assert_eq!(
            inspect_component_tier(&q8, "transformer").unwrap(),
            Some(Quant::Q8)
        );
        let mixed = write(
            "mixed.safetensors",
            vec![("a.weight", u8s(20)), ("b.weight", u8s(34))],
        );
        assert!(inspect_component_tier(&mixed, "transformer").is_err());
        let both = write(
            "both.safetensors",
            vec![
                ("a.weight", u8s(20)),
                (
                    "a.scales",
                    Tensor::zeros((4, 1), DType::BF16, &Device::Cpu).unwrap(),
                ),
            ],
        );
        assert!(inspect_component_tier(&both, "transformer").is_err());

        // SW-7285 review: the mixed component under a q4 marker that declares `b` as a Q8_0
        // `--keep-q8` override is the q4 tier; an undeclared or miscounted marker is refused.
        let config = tmp.path().join("config.json");
        let marker = |overrides: serde_json::Value| {
            std::fs::write(
                &config,
                serde_json::json!({"quantization": {
                    "bits": 4, "storage": "ggml", "overrides": overrides
                }})
                .to_string(),
            )
            .unwrap();
        };
        marker(serde_json::json!([{"pattern": "^b$", "bits": 8, "count": 1}]));
        assert_eq!(
            inspect_component_tier(&mixed, "transformer").unwrap(),
            Some(Quant::Q4)
        );
        for overrides in [
            serde_json::json!([]),
            serde_json::json!([{"pattern": "^b$", "bits": 8, "count": 2}]),
        ] {
            marker(overrides);
            assert!(inspect_component_tier(&mixed, "transformer").is_err());
        }
        std::fs::remove_file(&config).unwrap();
    }

    /// AC (epic SC-22657, E2): both Ideogram providers publish the geometry the loader actually
    /// builds — the `Ideogram4DitConfig::v4` trunk plus the `crate::config` latent/patch/decoder
    /// constants — the contract passes the shared facts conformance check, and the weights-free
    /// surface (whose sentinel root is not on disk) publishes nothing at all.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let tmp = tempfile::tempdir().unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
        spec.load_shape = LoadShape::DeferredMaterialization;
        for id in [MODEL_ID, MODEL_ID_TURBO] {
            let contract = uncalibrated_contract(id, &spec).unwrap();
            assert_eq!(
                contract.architecture_facts,
                gen_core::MemoryArchitectureFacts {
                    // `Ideogram4DitConfig::v4`: num_heads / head_dim / num_layers.
                    attention_heads: Some(18),
                    head_dim: Some(256),
                    transformer_blocks: Some(34),
                    // `config::PATCH`.
                    patch_size: Some(2),
                    // `config::LATENT_CHANNELS` (32-ch `AutoencoderKLFlux2`).
                    latent_channels: Some(32),
                    // `config::AE_SCALE`.
                    vae_spatial_scale: Some(8),
                    // Structurally absent: the FLUX.2 image autoencoder has no temporal axis.
                    vae_temporal_scale: None,
                    // `pipeline.rs: DIT_DTYPE = DType::BF16`.
                    activation_dtype_width: Some(2),
                    attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
                },
                "{id} architecture facts"
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);

            // The registry's weights-free surface resolves nothing on disk, so no axis is knowable.
            let weights_free = LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            ));
            let contract = weights_free_contract(id, &weights_free).unwrap();
            assert!(
                contract.architecture_facts.is_empty(),
                "{id} weights-free facts must be empty"
            );
            // A weights-free contract legitimately declares nothing, so the E2 config-derived gate
            // does not apply to it; the byte-decomposition half of the conformance walk still does.
            gen_core_testkit::assert_memory_contract_asset_facts_conform(&contract);
        }
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], usize)]) {
        let mut offset = 0_usize;
        let mut header = serde_json::Map::new();
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + offset, 0);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn component(path: &Path, tier: &str, prefix: &str) {
        let norm = if prefix == "text" {
            "language_model.layers.0.input_layernorm.weight".to_owned()
        } else {
            format!("{prefix}.norm.weight")
        };
        match tier {
            "q4" | "q8" => {
                let bits = if tier == "q4" { 4 } else { 8 };
                let columns = if bits == 4 { 8 } else { 16 };
                write_safetensors(
                    path,
                    &[
                        (
                            Box::leak(format!("{prefix}.proj.weight").into_boxed_str()),
                            "U32",
                            &[2, columns],
                            8 * columns,
                        ),
                        (
                            Box::leak(format!("{prefix}.proj.scales").into_boxed_str()),
                            "BF16",
                            &[2, 1],
                            4,
                        ),
                        (
                            Box::leak(format!("{prefix}.proj.biases").into_boxed_str()),
                            "BF16",
                            &[2, 1],
                            4,
                        ),
                        (Box::leak(norm.clone().into_boxed_str()), "BF16", &[2], 4),
                    ],
                );
            }
            "bf16" => write_safetensors(
                path,
                &[
                    (
                        Box::leak(format!("{prefix}.proj.weight").into_boxed_str()),
                        "BF16",
                        &[2, 64],
                        256,
                    ),
                    (Box::leak(norm.into_boxed_str()), "BF16", &[2], 4),
                ],
            ),
            _ => unreachable!(),
        }
    }

    fn fixture_root(tmp: &Path, _provider: &str, tier: &str) -> PathBuf {
        let (repo, revision) = if tier == "bf16" {
            (BF16_REPOSITORY, BF16_REVISION)
        } else {
            (PACKED_REPOSITORY, PACKED_REVISION)
        };
        let root = tmp
            .join(format!("models--SceneWorks--{repo}"))
            .join("snapshots")
            .join(revision)
            .join(tier);
        // Every pinned tier ships the TurboTime LoRA and the unconditional DiT side by side under one
        // root; both registry ids resolve to that same root, so the id shapes nothing (sc-22738).
        component(&root.join("transformer/model.safetensors"), tier, "cond");
        component(&root.join("text_encoder/model.safetensors"), tier, "text");
        component(
            &root.join("unconditional_transformer/model.safetensors"),
            tier,
            "uncond",
        );
        write_safetensors(
            &root.join(TURBO_LORA_FILE),
            &[
                ("layers.0.lora_down.weight", "F32", &[2, 2], 16),
                ("layers.0.lora_up.weight", "F32", &[2, 2], 16),
            ],
        );
        // The shipped VAE carries BatchNorm's rank-0 integer counter next to the learned tensors.
        let counter_dtype = if tier == "bf16" { "I64" } else { "I32" };
        let counter_bytes = if tier == "bf16" { 8 } else { 4 };
        write_safetensors(
            &root.join("vae/model.safetensors"),
            &[
                ("decoder.weight", "F32", &[2, 2], 16),
                (VAE_COUNTER, counter_dtype, &[], counter_bytes),
            ],
        );
        std::fs::create_dir_all(root.join("tokenizer")).unwrap();
        std::fs::write(root.join("tokenizer/tokenizer.json"), b"{}").unwrap();
        std::fs::write(root.join("transformer/config.json"), b"{}").unwrap();
        std::fs::write(root.join("unconditional_transformer/config.json"), b"{}").unwrap();
        root
    }

    /// `candle_gen_flux2`'s `VAE_UNUSED_COUNTER`: the one VAE tensor `Flux2Vae` never loads.
    const VAE_COUNTER: &str = "bn.num_batches_tracked";

    #[test]
    fn dev_reference_workspace_tracks_serial_encoder_and_accumulated_rows() {
        let route = crate::route_dev();
        let price = route.bindings.reference_workspace.unwrap();
        let spec = spec("unused".into(), MODEL_ID_DEV);
        let facts = |canvases: &[(u32, u32)]| {
            gen_core_family::ideogram_4_6::plan_geometry((512, 512), canvases)
                .unwrap()
                .reference_resources()
                .unwrap()
        };
        let single = price(&spec, &facts(&[(512, 512)])).unwrap();
        let two = price(&spec, &facts(&[(512, 512), (512, 512)])).unwrap();
        assert!(single < two && two < 2 * single);
        assert!(price(&spec, &facts(&[(1024, 1024)])).unwrap() > two);
        let mut invalid = facts(&[(512, 512)]);
        invalid.conditioning_tokens += 1;
        assert!(price(&spec, &invalid).is_err());
        assert!(crate::route_quality()
            .bindings
            .reference_workspace
            .is_none());
        assert!(crate::route_turbo().bindings.reference_workspace.is_none());
    }

    #[test]
    fn dev_seals_unused_vision_shards_without_charging_them() {
        use gen_core_family::ideogram_4_6::artifacts::AffineTier;

        let fixture = tempfile::tempdir().unwrap();
        let language = fixture.path().join("language.safetensors");
        let vision = fixture.path().join("vision.safetensors");
        write_safetensors(
            &language,
            &[("language_model.layers.0.norm.weight", "BF16", &[2], 4)],
        );
        write_safetensors(
            &vision,
            &[("visual.patch_embed.proj.weight", "BF16", &[2, 2], 8)],
        );
        let spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()));
        let receipts = capture_bound_component(
            &spec,
            &[language, vision],
            Some(Quant::Q4),
            Some(MODEL_ID_DEV),
            Some(DevTier::Affine(AffineTier::Q4)),
            &[],
        )
        .unwrap();
        assert_eq!(receipts.len(), 2);
        assert!(receipts[0].projected_resident_bytes > 0);
        assert_eq!(receipts[1].projected_resident_bytes, 0);
    }

    #[test]
    fn dev_validates_official_cache_identity_and_indexed_shards() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture
            .path()
            .join(format!("models--ideogram-ai--{DEV_REPOSITORY}"))
            .join("snapshots")
            .join(DEV_REVISION);
        for subdir in ["transformer", "text_encoder", "tokenizer", "vae"] {
            std::fs::create_dir_all(root.join(subdir)).unwrap();
        }
        let index = root.join("transformer").join(DEV_DIT_INDEX);
        std::fs::write(
            index,
            br#"{"weight_map":{
              "ref_latent_proj.weight":"part-00001.safetensors",
              "ref_latent_proj.bias":"part-00002.safetensors",
              "reference_latent_indicator.weight":"part-00002.safetensors"
            }}"#,
        )
        .unwrap();
        write_safetensors(
            &root.join("transformer/part-00001.safetensors"),
            &[(
                "ref_latent_proj.weight",
                "BF16",
                &[4608, 512],
                4608 * 512 * 2,
            )],
        );
        write_safetensors(
            &root.join("transformer/part-00002.safetensors"),
            &[
                ("ref_latent_proj.bias", "BF16", &[4608], 4608 * 2),
                (
                    "reference_latent_indicator.weight",
                    "BF16",
                    &[2, 4608],
                    2 * 4608 * 2,
                ),
            ],
        );
        write_safetensors(
            &root.join("text_encoder/model.safetensors"),
            &[("language_model.embed_tokens.weight", "BF16", &[2, 2], 8)],
        );
        write_safetensors(
            &root.join("vae/diffusion_pytorch_model.safetensors"),
            &[("decoder.conv_in.weight", "BF16", &[2, 2, 1, 1], 8)],
        );
        std::fs::write(root.join("tokenizer/tokenizer.json"), b"{}").unwrap();

        let route = route_identity(MODEL_ID_DEV, &root).unwrap();
        assert!(validate_snapshot_binding(&root, route).is_ok());
        assert!(validate_snapshot_path(&root.with_file_name(BF16_REVISION), route).is_err());
        assert!(validate_snapshot_path(&root.join("q4"), route).is_err());
        let inventory = recursive_loader_inventory(&root, MODEL_ID_DEV).unwrap();
        validate_dev_inventory(&root, &inventory).unwrap();
        assert!(
            IdeogramLoadReceipt::capture(MODEL_ID_DEV, &spec(root.clone(), MODEL_ID_DEV)).is_err(),
            "a synthetic checkpoint below a correct revision directory must refuse at runtime"
        );

        for component in ["transformer", DEV_TEXT.directory, DEV_VAE.directory] {
            let extra = root.join(component).join("extra.safetensors");
            std::fs::write(&extra, b"stale checkpoint").unwrap();
            let inventory = recursive_loader_inventory(&root, MODEL_ID_DEV).unwrap();
            assert!(
                validate_dev_inventory(&root, &inventory).is_err(),
                "{component}"
            );
            std::fs::remove_file(extra).unwrap();
        }
    }

    /// The shipped co-located layout resolves for both registry ids: quality prices the
    /// unconditional DiT and no adapter, turbo prices the adapter and nothing for the unconditional
    /// DiT, and neither charges the VAE's rank-0 counter (sc-22738).
    #[test]
    fn co_located_turbo_root_and_vae_counter_resolve_for_both_ids() {
        for tier in ["q4", "q8", "bf16"] {
            let tmp = tempfile::tempdir().unwrap();
            let root = fixture_root(tmp.path(), MODEL_ID, tier);
            assert!(root.join(TURBO_LORA_FILE).is_file());
            assert!(root
                .join("unconditional_transformer/model.safetensors")
                .is_file());

            let base =
                IdeogramLoadReceipt::capture(MODEL_ID, &spec(root.clone(), MODEL_ID)).unwrap();
            assert!(base.components.unconditional_transformer > 0);
            assert!(base.turbo_adapter.is_none());
            assert!(base
                .inventory
                .iter()
                .any(|(path, _, _)| path.starts_with(root.join("unconditional_transformer"))));

            let turbo =
                IdeogramLoadReceipt::capture(MODEL_ID_TURBO, &spec(root.clone(), MODEL_ID_TURBO))
                    .unwrap();
            assert_eq!(turbo.components.unconditional_transformer, 0);
            assert!(turbo.unconditional_transformer.is_empty());
            assert!(turbo.turbo_adapter.is_some());
            assert!(!turbo
                .inventory
                .iter()
                .any(|(path, _, _)| path.starts_with(root.join("unconditional_transformer"))));
            assert!(turbo
                .inventory
                .iter()
                .any(|(path, _, _)| path == &root.join(TURBO_LORA_FILE)));

            // The VAE is exactly its learned 2x2 F32 tensor; the counter contributes zero bytes.
            assert_eq!(base.components.vae, 16, "{tier}");
            assert_eq!(turbo.components.vae, 16, "{tier}");
        }

        // A rank-1 integer tensor is still not a counter and stays refused.
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "bf16");
        write_safetensors(
            &root.join("vae/model.safetensors"),
            &[
                ("decoder.weight", "F32", &[2, 2], 16),
                ("ranked.counter", "I64", &[2], 16),
            ],
        );
        assert!(IdeogramLoadReceipt::capture(MODEL_ID, &spec(root, MODEL_ID)).is_err());
    }

    fn spec(root: PathBuf, provider: &'static str) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root)).with_resolved_route(provider);
        spec.load_shape = LoadShape::DeferredMaterialization;
        spec.offload_policy = OffloadPolicy::Sequential;
        spec
    }

    #[test]
    fn registry_behavior_fixtures_cover_every_rung_on_exact_dense_routes() {
        let generic = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for provider in [MODEL_ID, MODEL_ID_TURBO, MODEL_ID_DEV] {
            let contract = weights_free_contract(provider, &generic).unwrap();
            for strategy in MemoryStrategy::ALL
                .into_iter()
                .filter(|strategy| strategy.is_optimized())
            {
                let fixture = registered_valid_fixture(&generic, &contract, strategy)
                    .unwrap()
                    .pop()
                    .unwrap_or_else(|| panic!("{provider} lacks {strategy:?} fixture"));
                let exact = fixture
                    .load_spec
                    .as_ref()
                    .expect("provider-owned load spec");
                assert_eq!(exact.resolved_route.as_deref(), Some(provider));
                assert_eq!(physical_tier_hint(exact), None);
                let decision = registered_safety_check(exact, &contract, &fixture.context);
                assert!(
                    matches!(decision, MemorySafetyDecision::Accept),
                    "{provider}:{strategy:?}: {decision:?}"
                );
                let mut crossed = fixture.context.clone();
                crossed.calibration_abi = gen_core::MEMORY_CALIBRATION_ABI;
                assert!(matches!(
                    registered_safety_check(exact, &contract, &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
                let mut request = fixture.request;
                let mut handle =
                    registered_prepare_execution(provider, exact, &contract, &fixture.context)
                        .unwrap()
                        .unwrap();
                handle.apply_to_request(&mut request).unwrap();
            }
        }
    }

    fn context(
        contract: &MemoryProviderContract,
        mode: MemoryMode,
        refs: u32,
        overlay: Option<String>,
        use_pid: bool,
    ) -> MemoryRunContext {
        MemoryRunContext {
            low_res_start: None,

            reference_resources: None,
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: MemoryStrategyParameters::default(),
                tier: MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(Quant::Q4),
                    component_precision_floors: &[],
                },
            },
            optimization_authority: gen_core::MemoryOptimizationAuthority::Estimated,
            // Same three readers as `estimated_behavior_context` (sc-22732): a test context echoes
            // whatever handshake its contract declares instead of hard-stamping the empty one, so a
            // receipt-backed contract's context is accepted and a crossed one is still rejected.
            calibration_abi: calibration_abi(contract),
            calibration_fingerprint: calibration_fingerprint(contract),
            load_shape: declared_load_shape(contract),
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: refs,
            },
            mode,
            budget: MemoryBudget {
                total_bytes: u64::MAX,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "fixture".into(),
            has_reference: refs > 0,
            use_pid,
            has_phases: false,
            overlay,
        }
    }

    #[test]
    fn base_and_turbo_q4_q8_bf16_receipts_are_nonzero_and_differentiated() {
        for provider in [MODEL_ID, MODEL_ID_TURBO] {
            let mut prior = 0;
            for (tier, quant) in [
                ("q4", Some(Quant::Q4)),
                ("q8", Some(Quant::Q8)),
                ("bf16", None),
            ] {
                let tmp = tempfile::tempdir().unwrap();
                let root = fixture_root(tmp.path(), provider, tier);
                let receipt =
                    IdeogramLoadReceipt::capture(provider, &spec(root, provider)).unwrap();
                assert_eq!(receipt.route.tier, quant);
                assert!(receipt.components.text_encoder > 0);
                assert!(receipt.components.conditional_transformer > 0);
                assert!(receipt.components.vae > 0);
                if provider == MODEL_ID {
                    assert!(receipt.components.unconditional_transformer > 0);
                    assert!(receipt.turbo_adapter.is_none());
                } else {
                    assert_eq!(receipt.components.unconditional_transformer, 0);
                    assert!(receipt.turbo_adapter.is_some());
                }
                let total = receipt.components.text_encoder
                    + receipt.components.conditional_transformer
                    + receipt.components.unconditional_transformer;
                assert!(
                    total > prior,
                    "{provider} {tier} must exceed its lower tier"
                );
                prior = total;
            }
        }
    }

    #[test]
    fn route_repository_revision_tier_and_mandatory_adapter_crossing_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID_TURBO, "q4");
        std::fs::remove_file(root.join(TURBO_LORA_FILE)).unwrap();
        assert!(IdeogramLoadReceipt::capture(MODEL_ID_TURBO, &spec(root, MODEL_ID_TURBO)).is_err());

        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "q8");
        let crossed = tmp
            .path()
            .join(format!("models--SceneWorks--{PACKED_REPOSITORY}"))
            .join("snapshots/not-the-revision/q8");
        std::fs::create_dir_all(crossed.parent().unwrap()).unwrap();
        std::fs::rename(&root, &crossed).unwrap();
        assert!(IdeogramLoadReceipt::capture(MODEL_ID, &spec(crossed, MODEL_ID)).is_err());

        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "bf16");
        let mut crossed = spec(root, MODEL_ID);
        crossed.quantize = Some(Quant::Q4);
        assert!(IdeogramLoadReceipt::capture(MODEL_ID, &crossed).is_err());
    }

    /// SW-7285: a q4/q8 root binds to the exact `ideogram-4-mlx` tree or its exact published
    /// Candle twin; bf16 binds only to the dense re-host. A twin not yet published, a crossed
    /// repository/revision pair, and any other repository or revision stay refused. Path parsing
    /// only.
    #[test]
    fn snapshot_path_admits_the_mlx_tree_and_only_a_published_candle_twin() {
        let hf = |repository: &str, revision: &str, tier: &str| {
            PathBuf::from("hub")
                .join(format!("models--SceneWorks--{repository}"))
                .join("snapshots")
                .join(revision)
                .join(tier)
        };
        let bind = |root: PathBuf, provider: &str| {
            route_identity(provider, &root).and_then(|route| validate_snapshot_path(&root, route))
        };
        let foreign_revision = "0".repeat(40);
        for provider in [MODEL_ID, MODEL_ID_TURBO] {
            for tier in ["q4", "q8"] {
                assert_eq!(
                    bind(hf(PACKED_REPOSITORY, PACKED_REVISION, tier), provider).unwrap(),
                    SceneWorksSnapshot::new(PACKED_REPOSITORY, PACKED_REVISION)
                );
                assert!(bind(hf(PACKED_REPOSITORY, &foreign_revision, tier), provider).is_err());
                assert!(bind(hf(BF16_REPOSITORY, BF16_REVISION, tier), provider).is_err());
            }
            assert_eq!(
                bind(hf(BF16_REPOSITORY, BF16_REVISION, "bf16"), provider).unwrap(),
                SceneWorksSnapshot::new(BF16_REPOSITORY, BF16_REVISION)
            );
            assert!(bind(hf(PACKED_REPOSITORY, PACKED_REVISION, "bf16"), provider).is_err());
            match PACKED_CANDLE_TWIN {
                Some(twin) => {
                    assert_eq!(twin.repository, "ideogram-4-candle");
                    for tier in ["q4", "q8"] {
                        assert_eq!(
                            bind(hf(twin.repository, twin.revision, tier), provider).unwrap(),
                            twin
                        );
                    }
                    for crossed in [
                        hf(twin.repository, twin.revision, "bf16"),
                        hf(twin.repository, PACKED_REVISION, "q4"),
                        hf(PACKED_REPOSITORY, twin.revision, "q4"),
                        hf(twin.repository, &foreign_revision, "q4"),
                    ] {
                        assert!(bind(crossed, provider).is_err());
                    }
                }
                None => {
                    for revision in [PACKED_REVISION, foreign_revision.as_str()] {
                        assert!(bind(hf("ideogram-4-candle", revision, "q4"), provider).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn same_length_mutation_and_direct_inventory_drift_are_detected_but_nested_ignored_files_are_not(
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "bf16");
        write_safetensors(
            &root.join("transformer/nested/ignored.safetensors"),
            &[("ignored", "BF16", &[2], 4)],
        );
        let receipt =
            IdeogramLoadReceipt::capture(MODEL_ID, &spec(root.clone(), MODEL_ID)).unwrap();
        let original_identity = receipt.physical_identity();
        std::fs::write(root.join("transformer/nested/note.txt"), b"ignored too").unwrap();
        receipt.ensure_unchanged().unwrap();

        let path = root.join("transformer/model.safetensors");
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 0x5a;
        std::fs::write(&path, bytes).unwrap();
        assert!(receipt.ensure_unchanged().is_err());
        let replacement =
            IdeogramLoadReceipt::capture(MODEL_ID, &spec(root.clone(), MODEL_ID)).unwrap();
        assert_ne!(replacement.physical_identity(), original_identity);

        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "bf16");
        let receipt =
            IdeogramLoadReceipt::capture(MODEL_ID, &spec(root.clone(), MODEL_ID)).unwrap();
        write_safetensors(
            &root.join("transformer/extra.safetensors"),
            &[("extra", "BF16", &[2], 4)],
        );
        assert!(receipt.ensure_unchanged().is_err());
    }

    #[test]
    fn ordered_user_adapters_charge_both_base_stacks_but_one_turbo_stack() {
        let tmp = tempfile::tempdir().unwrap();
        let adapter = tmp.path().join("adapter.safetensors");
        write_safetensors(&adapter, &[("layer.lora_A.weight", "F16", &[2, 2], 8)]);
        for (provider, targets) in [(MODEL_ID, 2_u8), (MODEL_ID_TURBO, 1_u8)] {
            let root = fixture_root(&tmp.path().join(provider), provider, "q4");
            let mut load = spec(root, provider);
            load.adapters = vec![AdapterSpec::new(adapter.clone(), 0.75, AdapterKind::Lora)];
            let receipt = IdeogramLoadReceipt::capture(provider, &load).unwrap();
            assert_eq!(receipt.adapters[0].target_count, targets);
            assert_eq!(
                receipt.adapters[0].materialized_bytes,
                receipt.adapters[0].file.projected_resident_bytes * u64::from(targets)
            );
            assert!(receipt.user_adapter_identity().is_some());
        }
    }

    #[test]
    fn exact_public_modes_geometries_overlays_and_all_rungs_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID_TURBO, "q4");
        let load = spec(root, MODEL_ID_TURBO);
        let receipt = IdeogramLoadReceipt::capture(MODEL_ID_TURBO, &load).unwrap();
        let contract = contract_from_receipt(MODEL_ID_TURBO, &load, &receipt);
        for (mode, refs) in [
            (MemoryMode::TextToImage, 0),
            (MemoryMode::TextToImage, 1),
            (MemoryMode::Edit, 1),
            (MemoryMode::Edit, 2),
            (MemoryMode::ImageToImage, 1),
        ] {
            let exact = context(&contract, mode, refs, None, false);
            assert!(validate_context(MODEL_ID_TURBO, &contract, &exact, Some(Quant::Q4)).is_ok());
        }
        for (mode, refs) in [
            (MemoryMode::TextToImage, 2),
            (MemoryMode::Edit, 0),
            (MemoryMode::Edit, 3),
            (MemoryMode::Other("image_to_video".into()), 1),
        ] {
            assert!(validate_context(
                MODEL_ID_TURBO,
                &contract,
                &context(&contract, mode, refs, None, false),
                Some(Quant::Q4),
            )
            .is_err());
        }
        let mut bad_geometry = context(&contract, MemoryMode::TextToImage, 0, None, false);
        bad_geometry.geometry.width = 1008;
        assert!(
            validate_context(MODEL_ID_TURBO, &contract, &bad_geometry, Some(Quant::Q4)).is_err()
        );
        let mut hires = context(&contract, MemoryMode::ImageToImage, 1, None, false);
        hires.geometry.width = 2048;
        hires.geometry.height = 2048;
        assert!(validate_context(MODEL_ID_TURBO, &contract, &hires, Some(Quant::Q4)).is_ok());
        hires.geometry.width = 2050;
        assert!(validate_context(MODEL_ID_TURBO, &contract, &hires, Some(Quant::Q4)).is_err());
        let crossed_overlay = context(
            &contract,
            MemoryMode::TextToImage,
            0,
            Some("lora".into()),
            false,
        );
        assert!(
            validate_context(MODEL_ID_TURBO, &contract, &crossed_overlay, Some(Quant::Q4)).is_err()
        );
        for implemented in [
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            assert_eq!(
                contract.capability(implemented).unwrap().support,
                MemoryStrategySupport::Implemented
            );
        }
        assert!(contract.lifecycle.decode_tiling);
        assert!(contract.lifecycle.attention_chunking);
        assert!(contract.lifecycle.transformer_window_materialization);
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_tile_edges,
            vec![DECODE_TILE_EDGE]
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .parameters
                .attention_chunk_sizes,
            vec![ATTENTION_CHUNK_SIZE]
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .parameters
                .transformer_window_sizes,
            vec![TRANSFORMER_WINDOW_SIZE]
        );
        let selection = MemorySelection {
            strategy: MemoryStrategy::BoundedTransformerResidency,
            parameters: MemoryStrategyParameters {
                stage_residency: None,
                decode_tile_edge: Some(DECODE_TILE_EDGE),
                decode_overlap: Some(DECODE_OVERLAP),
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                transformer_window_size: Some(TRANSFORMER_WINDOW_SIZE),
                transformer_window_component: Some(TransformerComponent::Dit),
            },
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: Some(Quant::Q4),
                component_precision_floors: &[],
            },
        };
        let memory = contract
            .generation_memory(&selection)
            .expect("bounded transformer execution controls");
        assert!(memory.stage_residency && memory.tile_vae_decode);
        assert!(memory.chunk_attention && memory.stream_transformer_blocks);
        assert_eq!(memory.decode_tile_edge, Some(DECODE_TILE_EDGE));
        assert_eq!(memory.decode_overlap, Some(DECODE_OVERLAP));
        assert_eq!(memory.attention_chunk_size, Some(ATTENTION_CHUNK_SIZE));
        assert_eq!(
            memory.transformer_window_size,
            Some(TRANSFORMER_WINDOW_SIZE)
        );
        assert_eq!(
            memory.transformer_window_component,
            Some(TransformerComponent::Dit)
        );
    }

    #[test]
    fn f32_text_normalization_is_accounted_at_execution_width() {
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID_TURBO, "bf16");
        let receipt =
            IdeogramLoadReceipt::capture(MODEL_ID_TURBO, &spec(root, MODEL_ID_TURBO)).unwrap();
        // Dense projection: 2x64 bf16 = 256 B. The RMSNorm is loaded by `rms_norm_f32`, so its
        // two elements occupy 8 B rather than the four container bytes.
        assert_eq!(receipt.components.text_encoder, 264);
    }

    #[cfg(unix)]
    #[test]
    fn canonical_snapshot_and_pid_provenance_reject_exact_looking_symlink_roots() {
        use std::os::unix::fs::symlink;

        for provider in [MODEL_ID, MODEL_ID_TURBO] {
            let tmp = tempfile::tempdir().unwrap();
            let foreign = fixture_root(&tmp.path().join("foreign"), provider, "q4");
            let lexical = tmp
                .path()
                .join(format!("models--SceneWorks--{PACKED_REPOSITORY}"))
                .join("snapshots")
                .join(PACKED_REVISION)
                .join("q4");
            std::fs::create_dir_all(lexical.parent().unwrap()).unwrap();
            symlink(&foreign, &lexical).unwrap();
            assert!(IdeogramLoadReceipt::capture(provider, &spec(lexical, provider)).is_err());
        }

        let tmp = tempfile::tempdir().unwrap();
        let foreign_student_dir = tmp.path().join("foreign-pid");
        let foreign_student = foreign_student_dir.join("pid_flux2_2k.safetensors");
        write_safetensors(&foreign_student, &[("student.weight", "F32", &[2], 8)]);
        let lexical_student_dir = tmp
            .path()
            .join("models--SceneWorks--pid-flux2/snapshots")
            .join(PID_FLUX2_REVISION);
        std::fs::create_dir_all(lexical_student_dir.parent().unwrap()).unwrap();
        symlink(&foreign_student_dir, &lexical_student_dir).unwrap();
        let gemma = tmp
            .path()
            .join("models--SceneWorks--gemma-2-2b-it/snapshots")
            .join(PID_GEMMA_REVISION);
        write_safetensors(
            &gemma.join("gemma-2-2b-it.safetensors"),
            &[("gemma.weight", "F32", &[2], 8)],
        );
        std::fs::write(gemma.join("tokenizer.json"), b"{}").unwrap();
        let mut load = spec(fixture_root(tmp.path(), MODEL_ID, "bf16"), MODEL_ID);
        load.pid = Some(gen_core::PidWeights {
            checkpoint: WeightsSource::File(lexical_student_dir.join("pid_flux2_2k.safetensors")),
            gemma: WeightsSource::Dir(gemma),
        });
        assert!(capture_pid(&load).is_err());
    }

    #[test]
    fn admission_binds_typed_reference_mask_carrier_pid_and_pass_axes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "q4");
        let load = spec(root, MODEL_ID);
        let receipt = IdeogramLoadReceipt::capture(MODEL_ID, &load).unwrap();
        let contract = contract_from_receipt(MODEL_ID, &load, &receipt);
        let context = context(&contract, MemoryMode::Edit, 2, None, false);
        let admission = AdmissionRegistry::new(MODEL_ID);
        admission.approve(&context).unwrap();
        let mut handle =
            prepare_bound_execution(MODEL_ID, Device::Cpu, &contract, &context, admission)
                .unwrap()
                .unwrap();
        let image = gen_core::Image {
            width: 1,
            height: 1,
            pixels: vec![0, 0, 0],
        };
        let mut crossed = GenerationRequest {
            prompt: "caption".into(),
            width: 1024,
            height: 1024,
            count: 1,
            conditioning: vec![
                Conditioning::Reference {
                    image: image.clone(),
                    strength: None,
                },
                Conditioning::Reference {
                    image,
                    strength: None,
                },
            ],
            ..Default::default()
        };
        crossed.memory = contract.generation_memory(&context.selection);
        assert!(handle.apply_to_request(&mut crossed).is_err());
    }

    #[test]
    fn dev_staged_execution_includes_the_reference_encoder() {
        use gen_core::{ComponentResidencyPolicy, ResidencyPhaseKind};

        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let contract = weights_free_contract(MODEL_ID_DEV, &spec).unwrap();
        let mut context = context(&contract, MemoryMode::Edit, 2, None, false);
        context.selection.tier.quant = None;
        let admission = AdmissionRegistry::new(MODEL_ID_DEV);
        admission.approve(&context).unwrap();
        let handle =
            prepare_bound_execution(MODEL_ID_DEV, Device::Cpu, &contract, &context, admission)
                .unwrap()
                .unwrap();
        let lifetimes = handle.execution().effective_component_lifetimes().unwrap();
        let phases = lifetimes
            .edges
            .iter()
            .map(|edge| edge.phase)
            .collect::<Vec<_>>();
        assert_eq!(
            phases,
            [
                ResidencyPhaseKind::PromptEncode,
                ResidencyPhaseKind::ConditioningEncode,
                ResidencyPhaseKind::Denoise,
                ResidencyPhaseKind::Decode,
            ]
        );
        let reference = &lifetimes.edges[1];
        assert_eq!(reference.component_id, "ideogram_4_6_reference_encoder");
        assert_eq!(
            reference.policy,
            ComponentResidencyPolicy::DropAfterPhase(ResidencyPhaseKind::ConditioningEncode),
        );
    }

    #[test]
    fn staged_handshake_binds_request_and_cleans_up_on_finish_or_drop() {
        let provider = MODEL_ID;
        let mut surface = gen_core::candle_memory_contract_surface_specs()
            .into_iter()
            .find(|surface| {
                surface.selector.tier == gen_core::MemoryContractSurfaceTier::Q4
                    && surface.selector.load_shape == LoadShape::DeferredMaterialization
            })
            .unwrap();
        surface.spec.resolved_route = Some(provider.into());
        let contract = weights_free_surface_contract(provider, &surface).unwrap();
        let context = context(&contract, MemoryMode::TextToImage, 0, None, false);
        let admission = AdmissionRegistry::new(provider);
        let mut request = GenerationRequest {
            prompt: "structured caption".into(),
            width: 1024,
            height: 1024,
            count: 1,
            ..Default::default()
        };
        request.memory = contract.generation_memory(&context.selection);
        assert!(admission.consume_for_generate(&request).is_err());

        admission.approve(&context).unwrap();
        {
            let mut handle = prepare_bound_execution(
                provider,
                Device::Cpu,
                &contract,
                &context,
                admission.clone(),
            )
            .unwrap()
            .unwrap();
            handle.apply_to_request(&mut request).unwrap();
            admission.consume_for_generate(&request).unwrap();
            handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        }
        admission.approve(&context).unwrap();
        drop(
            prepare_bound_execution(
                provider,
                Device::Cpu,
                &contract,
                &context,
                admission.clone(),
            )
            .unwrap()
            .unwrap(),
        );
        admission.approve(&context).unwrap();
    }

    /// sc-22732 (epic sc-22723, E1 measurable / E4 production loader): every (route, tier) cell the
    /// worker can load publishes its own production calibration identity through the seam the
    /// loader itself calls — `IdeogramLoadReceipt::capture` -> [`contract_from_receipt`] — under
    /// both materialization shapes, so a memory anchor has something to bind. All six cells
    /// published `calibration: None` before this story, because `build_contract` hard-assigned it.
    ///
    /// *Mutations this kills:* restoring `calibration: None` in [`build_contract`] (every cell goes
    /// back to unmeasurable); dropping the `{tier}` token from
    /// [`production_calibration_fingerprint`] (the six strings collapse to two and `published`
    /// rejects the repeat); dropping the `{route}` token (they collapse to three); keying the string
    /// on the offload policy or the load shape (the two specs per cell would disagree).
    ///
    /// The MLX crate's "wrong quant" loop has no analogue here and needs none:
    /// [`validate_load_shape`] refuses `LoadSpec::quantize` outright on these routes, so no request
    /// knob can reach a receipt at all. What is asserted instead is the artifact crossing that
    /// remains reachable — a tier's own bytes placed under a sibling tier's path, and one route's
    /// snapshot presented as the other's — both of which must fail `capture` rather than publish.
    #[test]
    fn every_route_and_tier_publishes_its_own_production_identity() {
        // The six strings verbatim. The SceneWorks manifest's `candle.memoryStrategyContract` rows
        // must name exactly these, so a rename here is a breaking change on both sides.
        const CELLS: [(&str, &str, &str); 6] = [
            (
                MODEL_ID,
                "bf16",
                "ideogram4-candle-request-scoped-staged-residency-v1-base-bf16",
            ),
            (
                MODEL_ID,
                "q4",
                "ideogram4-candle-request-scoped-staged-residency-v1-base-q4",
            ),
            (
                MODEL_ID,
                "q8",
                "ideogram4-candle-request-scoped-staged-residency-v1-base-q8",
            ),
            (
                MODEL_ID_TURBO,
                "bf16",
                "ideogram4-candle-request-scoped-staged-residency-v1-turbo-bf16",
            ),
            (
                MODEL_ID_TURBO,
                "q4",
                "ideogram4-candle-request-scoped-staged-residency-v1-turbo-q4",
            ),
            (
                MODEL_ID_TURBO,
                "q8",
                "ideogram4-candle-request-scoped-staged-residency-v1-turbo-q8",
            ),
        ];

        let mut published = BTreeSet::new();
        for provider in [MODEL_ID, MODEL_ID_TURBO] {
            for (tier, quant) in [
                ("bf16", None),
                ("q4", Some(Quant::Q4)),
                ("q8", Some(Quant::Q8)),
            ] {
                let expected = production_calibration_fingerprint(provider, quant, None).unwrap();
                assert!(expected.contains(tier), "{provider} {tier}: {expected}");
                assert_eq!(
                    expected,
                    CELLS
                        .iter()
                        .find(|(id, label, _)| *id == provider && *label == tier)
                        .unwrap()
                        .2,
                    "{provider} {tier} renamed its published cell key"
                );
                let tmp = tempfile::tempdir().unwrap();
                let root = fixture_root(tmp.path(), provider, tier);
                for (offload, load_shape) in [
                    (OffloadPolicy::Resident, LoadShape::EagerMaterialization),
                    (
                        OffloadPolicy::Sequential,
                        LoadShape::DeferredMaterialization,
                    ),
                ] {
                    let mut load = spec(root.clone(), provider);
                    load.offload_policy = offload;
                    load.load_shape = load_shape;
                    let receipt = IdeogramLoadReceipt::capture(provider, &load).unwrap();
                    assert_eq!(receipt.route.tier, quant);
                    let contract = contract_from_receipt(provider, &load, &receipt);
                    let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                        panic!("{provider} {tier} {load_shape:?} publishes no identity")
                    });
                    assert_eq!(identity.fingerprint, expected, "{provider} {tier}");
                    assert_eq!(identity.load_shape, load_shape);
                    assert!(
                        contract.conformance_errors().is_empty(),
                        "{provider} {tier}: {:?}",
                        contract.conformance_errors()
                    );
                    // The weights-free witness of the same route publishes NOTHING, which is the
                    // structural-estimate handshake `validate_context` holds it to.
                    assert!(weights_free_contract(provider, &load)
                        .unwrap()
                        .calibration
                        .is_none());
                }

                // Both routes resolve the same shipped root (the pinned tiers co-locate the
                // unconditional DiT and the TurboTime LoRA), yet each publishes its own cell: the
                // other route's identity from this very root is a different string.
                let other = if provider == MODEL_ID {
                    MODEL_ID_TURBO
                } else {
                    MODEL_ID
                };
                let other_load = spec(root.clone(), other);
                let other_receipt = IdeogramLoadReceipt::capture(other, &other_load)
                    .unwrap_or_else(|error| {
                        panic!("{other} must resolve {provider}'s {tier} root: {error}")
                    });
                let other_identity = contract_from_receipt(other, &other_load, &other_receipt)
                    .calibration
                    .expect("other route publishes an identity");
                assert_ne!(
                    other_identity.fingerprint, expected,
                    "{other} vs {provider} {tier}"
                );
                assert!(published.insert(expected.clone()), "{provider} {tier}");
            }
        }
        // Six distinct strings: two routes x three tiers. A route-only or tier-only key collapses
        // this.
        assert_eq!(published.len(), 6);

        // A tier's own bytes under a sibling tier's path: `inspect_component_tier` reads the
        // packing off the headers and `capture` cross-checks it against the sealed path tier.
        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), MODEL_ID, "q4");
        let crossed = root.parent().unwrap().join("q8");
        std::fs::rename(&root, &crossed).unwrap();
        assert!(IdeogramLoadReceipt::capture(MODEL_ID, &spec(crossed, MODEL_ID)).is_err());
    }

    /// A loaded overlay is a different resident set than the clean base cell an anchor prices, so it
    /// publishes no identity — while the turbo route's MANDATORY bundled TurboTime LoRA, which
    /// `validate_route` already requires, leaves the turbo cells intact.
    ///
    /// *Mutation this kills:* dropping `!receipt.adapters.is_empty()` (or `receipt.pid.is_some()`)
    /// from [`production_calibration_identity`]; and, in the other direction, adding
    /// `receipt.turbo_adapter.is_some()` to it, which would silently retire both turbo cells.
    #[test]
    fn a_user_adapter_withholds_the_identity_but_the_bundled_turbo_lora_does_not() {
        for provider in [MODEL_ID, MODEL_ID_TURBO] {
            let tmp = tempfile::tempdir().unwrap();
            let root = fixture_root(tmp.path(), provider, "q4");
            let clean = spec(root.clone(), provider);
            let receipt = IdeogramLoadReceipt::capture(provider, &clean).unwrap();
            assert_eq!(provider == MODEL_ID_TURBO, receipt.turbo_adapter.is_some());
            assert_eq!(
                contract_from_receipt(provider, &clean, &receipt)
                    .calibration
                    .unwrap()
                    .fingerprint,
                production_calibration_fingerprint(provider, Some(Quant::Q4), None).unwrap()
            );

            let adapter = tmp.path().join("user_lora.safetensors");
            write_safetensors(
                &adapter,
                &[("layers.0.lora_down.weight", "F32", &[2, 2], 16)],
            );
            let mut adapted = clean;
            adapted.adapters.push(AdapterSpec {
                path: adapter,
                scale: 1.0,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            });
            let adapted_receipt = IdeogramLoadReceipt::capture(provider, &adapted).unwrap();
            assert_eq!(adapted_receipt.adapters.len(), 1);
            assert!(
                contract_from_receipt(provider, &adapted, &adapted_receipt)
                    .calibration
                    .is_none(),
                "{provider}: a user adapter stack must publish no identity"
            );
        }
    }

    /// The three context readers (sc-22732): a context built for a receipt-backed contract ECHOES
    /// the handshake that contract publishes and is ACCEPTED, and every crossing of it is still
    /// rejected. The weights-free contract keeps the empty handshake and its deliberate
    /// `calibration_abi = MEMORY_CALIBRATION_ABI` negative control.
    ///
    /// *Mutation this kills:* reverting `estimated_behavior_context` to the hard-stamped
    /// `calibration_abi: 0` / `calibration_fingerprint: String::new()` / `load_shape:
    /// contract.load_shape` — the receipt-backed context is then refused by `validate_context`'s
    /// calibration-handshake gate, so no anchor could ever build a run context for a measured route.
    #[test]
    fn a_receipt_backed_context_echoes_its_contracts_handshake_and_a_crossed_one_is_refused() {
        for provider in [MODEL_ID, MODEL_ID_TURBO] {
            let tmp = tempfile::tempdir().unwrap();
            let root = fixture_root(tmp.path(), provider, "q8");
            let load = spec(root, provider);
            let receipt = IdeogramLoadReceipt::capture(provider, &load).unwrap();
            let contract = contract_from_receipt(provider, &load, &receipt);
            let identity = contract.calibration.clone().unwrap();
            let tier = receipt.route.tier;
            let numeric = MemoryNumericTier {
                precision: Precision::Bf16,
                quant: tier,
                component_precision_floors: &[],
            };
            let context = estimated_behavior_context(
                &contract,
                MemoryStrategy::StagedResidency,
                numeric,
                MemoryBehaviorRoute {
                    mode: MemoryMode::TextToImage,
                    reference_count: 0,
                    use_pid: false,
                    has_phases: false,
                    overlay: None,
                },
            )
            .unwrap();
            assert_eq!(context.calibration_fingerprint, identity.fingerprint);
            assert_eq!(context.calibration_abi, identity.abi);
            assert_eq!(context.load_shape, identity.load_shape);
            validate_context(provider, &contract, &context, tier)
                .expect("the receipt-backed context must be admitted");

            for crossed in [
                {
                    let mut stale = context.clone();
                    stale.calibration_fingerprint.push_str("-stale");
                    stale
                },
                {
                    let mut empty = context.clone();
                    empty.calibration_fingerprint = String::new();
                    empty.calibration_abi = 0;
                    empty
                },
                {
                    let mut shape = context.clone();
                    shape.load_shape = LoadShape::EagerMaterialization;
                    shape
                },
            ] {
                assert!(
                    validate_context(provider, &contract, &crossed, tier).is_err(),
                    "{provider}: a crossed calibration handshake must be refused"
                );
            }

            // The weights-free witness publishes none, so its own context stays empty — and the
            // `registry_behavior_fixtures_cover_every_rung_on_exact_dense_routes` negative control
            // (a context claiming an ABI) still has something to reject.
            let witness = weights_free_contract(provider, &load).unwrap();
            let witness_context = estimated_behavior_context(
                &witness,
                MemoryStrategy::StagedResidency,
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
                MemoryBehaviorRoute {
                    mode: MemoryMode::TextToImage,
                    reference_count: 0,
                    use_pid: false,
                    has_phases: false,
                    overlay: None,
                },
            )
            .unwrap();
            assert_eq!(witness_context.calibration_abi, 0);
            assert!(witness_context.calibration_fingerprint.is_empty());
            let mut crossed = witness_context;
            crossed.calibration_abi = gen_core::MEMORY_CALIBRATION_ABI;
            assert!(validate_context(provider, &witness, &crossed, None).is_err());
        }
    }
}

#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    /// sc-27307: every production calibration fingerprint this lane publishes, pinned byte for byte
    /// before the spelling moved into a `MemoryFingerprintTable`.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        for (provider_id, route) in [(MODEL_ID, "base"), (MODEL_ID_TURBO, "turbo")] {
            for (quant, tier) in [
                (None, "bf16"),
                (Some(Quant::Q4), "q4"),
                (Some(Quant::Q8), "q8"),
            ] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, quant, None).as_deref(),
                    Some(
                        format!(
                            "ideogram4-candle-request-scoped-staged-residency-v1-{route}-{tier}"
                        )
                        .as_str()
                    )
                );
            }
            for quant in [Quant::Nvfp4, Quant::Fp8Rowwise] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, Some(quant), None),
                    None
                );
            }
        }
        use gen_core_family::ideogram_4_6::artifacts::AffineTier;
        for (selected, label) in [
            (DevTier::Bf16, "bf16"),
            (DevTier::Affine(AffineTier::Q4), "q4"),
            (DevTier::Affine(AffineTier::Q8), "q8"),
            (DevTier::Fp8, "fp8"),
            (DevTier::Nf4, "nf4"),
            (DevTier::ConvRot, "int8-convrot"),
        ] {
            assert_eq!(
                production_calibration_fingerprint(
                    MODEL_ID_DEV,
                    selected.affine_quant(),
                    Some(selected)
                ),
                Some(format!(
                    "ideogram4-candle-request-scoped-staged-residency-v1-4.6-dev-{label}"
                ))
            );
        }
        assert!(production_calibration_fingerprint(MODEL_ID_DEV, None, None).is_none());
        assert_eq!(
            production_calibration_fingerprint("ideogram_unknown", None, None),
            None
        );
    }
}
