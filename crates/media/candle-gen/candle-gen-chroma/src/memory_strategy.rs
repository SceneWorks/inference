//! Exact request-scoped Candle/CUDA memory contract for Chroma1 HD/Base/Flash (SC-20788).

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
    MemoryCalibrationIdentity, MemoryComponentKind, MemoryComponentResidency,
    MemoryFormulaVariable, MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryProviderContract,
    MemoryResidentComponent, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, Precision, PreparedMemoryExecution, Quant, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSpec,
    RouteCodecMemorySpec, RouteControlOverlayRule, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryDerivationMode, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RouteStagedResidencyMode, RouteSynchronizedPhaseRelease, WeightsSource,
};
use candle_gen::gen_core::{
    MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryBudget, MemoryCacheState,
    MemoryOptimizationAuthority,
};
#[cfg(test)]
use candle_gen::gen_core::{MemoryRunOutcome, MemoryStrategySupport};
use sha2::{Digest, Sha256};

pub const PID_FLUX_REVISION: &str = "6d5c1f1049e863f1757f68fd81c6bc850a95609d";
pub const PID_GEMMA_REVISION: &str = "684c553b5b41a1c835989d89f62f585e6269a7de";
pub const PUBLIC_GEOMETRIES: &[(u32, u32)] = &[(720, 1280), (768, 768), (1024, 1024), (1280, 720)];
const ADAPTER_OVERLAY_PREFIX: &str = "chroma.adapters.ordered-additive.sha256:";
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_OVERLAP: u32 = 128;
pub const DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const ATTENTION_CHUNK_SIZES: &[u32] = &[ATTENTION_CHUNK_SIZE];
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const TRANSFORMER_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];
const CHROMA_ADDITIONAL_PREREQUISITES: &[gen_core::RoutePrerequisiteEdge] =
    &[gen_core::RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::WhenStrategyImplemented,
    }];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteIdentity {
    pub provider: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    /// The published Candle-native GGML twin of this route's q4/q8 tiers (SW-7285), which
    /// SceneWorks resolves on Windows/Linux instead of the MLX tree. `None` until it is published:
    /// add the exact `SceneWorksSnapshot::new("chroma1-…-candle", "<rev>")` row in [`ROUTES`].
    pub candle_twin: Option<SceneWorksSnapshot>,
}

impl RouteIdentity {
    /// Every exact identity a tier root of this route may be bound to.
    pub(crate) const fn sources(self) -> TierSources {
        TierSources {
            primary: SceneWorksSnapshot::new(self.repository, self.revision),
            candle_twin: self.candle_twin,
        }
    }
}

pub(crate) const ROUTES: &[RouteIdentity] = &[
    RouteIdentity {
        provider: crate::CHROMA1_HD_ID,
        repository: "chroma1-hd-mlx",
        revision: "9d99afe1ebca67032476756bc70d4a7152bc1bd5",
        candle_twin: Some(SceneWorksSnapshot::new(
            "chroma1-hd-candle",
            "3155327b2dacb32a3c7c99120e4357e0c228b3e6",
        )),
    },
    RouteIdentity {
        provider: crate::CHROMA1_BASE_ID,
        repository: "chroma1-base-mlx",
        revision: "e7330dda29d00ffdeeb719b28e92ee74cff0884c",
        candle_twin: Some(SceneWorksSnapshot::new(
            "chroma1-base-candle",
            "97eb0a64249717d4f738079acf95fb177c419131",
        )),
    },
    RouteIdentity {
        provider: crate::CHROMA1_FLASH_ID,
        repository: "chroma1-flash-mlx",
        revision: "6a9cb6178709559461506bf247f708d0d1008d00",
        candle_twin: Some(SceneWorksSnapshot::new(
            "chroma1-flash-candle",
            "43deb464e00e36e364e8b8304add8a7e72f809e5",
        )),
    },
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileReceipt {
    pub lexical_path: PathBuf,
    pub canonical_path: PathBuf,
    pub sha256: [u8; 32],
    pub tensor_count: usize,
    pub projected_resident_bytes: u64,
    pin: gen_core::PinnedWeightsFile,
}

impl FileReceipt {
    fn capture(
        spec: &LoadSpec,
        path: &Path,
        projection_bytes: impl Fn(
            &gen_core::weightsmeta::SafetensorsTensorHeader,
        ) -> gen_core::Result<u64>,
    ) -> gen_core::Result<Self> {
        let pin = prepared_or_current_pin(spec, path)?;
        let headers = pin.read_unchanged(|stable| {
            gen_core::weightsmeta::safetensors_path_tensor_headers(stable)
        })?;
        if headers.is_empty() {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: {} contains no safetensors tensors",
                path.display()
            )));
        }
        let projected_resident_bytes = headers.iter().try_fold(0_u64, |total, header| {
            total.checked_add(projection_bytes(header)?).ok_or_else(|| {
                gen_core::Error::Unsupported("chroma: projected tensor bytes overflow".into())
            })
        })?;
        if projected_resident_bytes == 0 {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: {} projects to zero resident bytes",
                path.display()
            )));
        }
        let sha256 = pin.read_unchanged(sha256_file)?;
        let receipt = Self {
            lexical_path: pin.loader_path().to_path_buf(),
            canonical_path: pin.canonical_target_path().to_path_buf(),
            sha256,
            tensor_count: headers.len(),
            projected_resident_bytes,
            pin,
        };
        receipt.ensure_unchanged()?;
        Ok(receipt)
    }

    fn ensure_unchanged(&self) -> gen_core::Result<()> {
        self.pin.ensure_unchanged()?;
        let digest = self.pin.read_unchanged(sha256_file)?;
        if digest != self.sha256 {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: safetensors digest changed after receipt for {}",
                self.lexical_path.display()
            )));
        }
        Ok(())
    }
}

fn prepared_or_current_pin(
    spec: &LoadSpec,
    path: &Path,
) -> gen_core::Result<gen_core::PinnedWeightsFile> {
    if spec.prepared_file_pins().is_prepared() {
        let absolute = std::path::absolute(path)?;
        spec.prepared_file_pins()
            .get(&absolute)
            .cloned()
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "chroma: prepared load receipt is missing {}",
                    absolute.display()
                ))
            })
    } else {
        gen_core::PinnedWeightsFile::pin(path)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AdapterReceipt {
    pub order: usize,
    pub file: FileReceipt,
    pub kind: AdapterKind,
    pub scale_bits: u32,
    pub pass_scale_bits: Option<Vec<u32>>,
    pub target: &'static str,
    pub additive_resident_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PidStudentTier {
    Res2k,
    Res4k,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PidReceipt {
    pub tier: PidStudentTier,
    pub student: FileReceipt,
    pub gemma: Vec<FileReceipt>,
    pub gemma_tokenizer: gen_core::PinnedWeightsFile,
    pub projected_resident_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChromaLoadReceipt {
    pub route: RouteIdentity,
    /// The exact identity [`validate_snapshot_binding`] bound the root to: the route's MLX tree or
    /// its Candle twin. The adapter overlay digest names this one, never the route's default.
    pub source: SceneWorksSnapshot,
    pub canonical_root: PathBuf,
    inventory: Vec<(PathBuf, gen_core::PinnedWeightsFile, [u8; 32])>,
    pub tier: Option<Quant>,
    pub group_size: Option<usize>,
    pub transformer_config: gen_core::PinnedWeightsFile,
    pub transformer_config_sha256: [u8; 32],
    pub transformer: Vec<FileReceipt>,
    pub text_encoder: Vec<FileReceipt>,
    pub vae: Vec<FileReceipt>,
    pub adapters: Vec<AdapterReceipt>,
    pub pid: Option<PidReceipt>,
    pub components: gen_core::PerComponentBytes,
}

impl ChromaLoadReceipt {
    pub(crate) fn capture(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<Self> {
        validate_load_shape(provider_id, spec)?;
        let route = route_identity(provider_id)?;
        let WeightsSource::Dir(root) = &spec.weights else {
            unreachable!("validated above")
        };
        let source = validate_snapshot_binding(root, route)?;
        let lexical_root = std::path::absolute(root)?;
        let canonical_root = std::fs::canonicalize(&lexical_root)?;
        let inventory_paths = recursive_artifact_files(&lexical_root)?;
        let mut inventory = Vec::with_capacity(inventory_paths.len());
        for path in inventory_paths {
            let pin = if spec.prepared_file_pins().is_prepared() {
                spec.prepared_file_pins()
                    .get(&path)
                    .cloned()
                    .ok_or_else(|| {
                        gen_core::Error::Unsupported(format!(
                            "{provider_id}: sealed artifact receipt is missing {}",
                            path.display()
                        ))
                    })?
            } else {
                gen_core::PinnedWeightsFile::pin(&path)?
            };
            let digest = pin.read_unchanged(sha256_file)?;
            inventory.push((path, pin, digest));
        }
        let tier_name = root
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "chroma: weights path has no UTF-8 tier component".into(),
                )
            })?;
        if !matches!(tier_name, "q4" | "q8" | "bf16") {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: exact turnkey path must end in q4, q8, or bf16, got {}",
                root.display()
            )));
        }
        let transformer_paths = direct_safetensors_inventory(&root.join("transformer"))?;
        let text_paths = direct_safetensors_inventory(&root.join("text_encoder"))?;
        let vae_paths = direct_safetensors_inventory(&root.join("vae"))?;
        ensure_unique_tensor_names(&transformer_paths, "transformer")?;
        ensure_unique_tensor_names(&text_paths, "text_encoder")?;
        ensure_unique_tensor_names(&vae_paths, "vae")?;
        let config_path = root.join("transformer/config.json");
        let config_pin = prepared_or_current_pin(spec, &config_path)?;
        let config_sha256 = config_pin.read_unchanged(sha256_file)?;
        config_pin.ensure_unchanged()?;
        let packed = inspect_transformer_tier(&transformer_paths, &config_pin)?;
        let expected = match tier_name {
            "q4" => Some(Quant::Q4),
            "q8" => Some(Quant::Q8),
            "bf16" => None,
            _ => unreachable!(),
        };
        if packed.0 != expected {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: path tier {tier_name} crosses physical transformer tier {:?}",
                packed.0
            )));
        }
        let transformer_headers = transformer_paths
            .iter()
            .map(|path| {
                Ok((
                    path.clone(),
                    gen_core::weightsmeta::safetensors_path_tensor_headers(path)?,
                ))
            })
            .collect::<gen_core::Result<Vec<_>>>()?;
        let transformer_by_name = transformer_headers
            .iter()
            .flat_map(|(_, headers)| headers.iter())
            .map(|header| (header.name.clone(), header.clone()))
            .collect::<BTreeMap<_, _>>();
        let packed_bases = transformer_by_name
            .keys()
            .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
            .collect::<BTreeSet<_>>();
        let transformer = transformer_paths
            .iter()
            .map(|path| {
                FileReceipt::capture(spec, path, |header| {
                    projected_transformer_header(
                        header,
                        &transformer_by_name,
                        &packed_bases,
                        packed.1,
                    )
                })
            })
            .collect::<gen_core::Result<Vec<_>>>()?;
        let text_encoder = text_paths
            .iter()
            .map(|path| FileReceipt::capture(spec, path, bf16_projection))
            .collect::<gen_core::Result<Vec<_>>>()?;
        let vae = vae_paths
            .iter()
            .map(|path| FileReceipt::capture(spec, path, bf16_projection))
            .collect::<gen_core::Result<Vec<_>>>()?;
        let adapters = capture_adapters(spec)?;
        let pid = capture_pid(spec)?;
        let sum = |files: &[FileReceipt]| {
            files.iter().fold(0_u64, |total, file| {
                total.saturating_add(file.projected_resident_bytes)
            })
        };
        let components = gen_core::PerComponentBytes {
            text_encoder: sum(&text_encoder),
            dit: sum(&transformer),
            vae: sum(&vae),
        };
        let receipt = Self {
            route,
            source,
            canonical_root,
            inventory,
            tier: packed.0,
            group_size: packed.1,
            transformer_config: config_pin,
            transformer_config_sha256: config_sha256,
            transformer,
            text_encoder,
            vae,
            adapters,
            pid,
            components,
        };
        receipt.ensure_unchanged()?;
        Ok(receipt)
    }

    pub(crate) fn ensure_unchanged(&self) -> gen_core::Result<()> {
        let mut current = recursive_artifact_files(&self.canonical_root)?
            .into_iter()
            .map(std::fs::canonicalize)
            .collect::<std::io::Result<Vec<_>>>()?;
        current.sort();
        let expected = self
            .inventory
            .iter()
            .map(|(path, _, _)| std::fs::canonicalize(path))
            .collect::<std::io::Result<Vec<_>>>()?;
        let mut expected = expected;
        expected.sort();
        if current != expected {
            return Err(gen_core::Error::Unsupported(
                "chroma: artifact inventory changed after the immutable receipt was sealed".into(),
            ));
        }
        for (_, pin, digest) in &self.inventory {
            pin.ensure_unchanged()?;
            if pin.read_unchanged(sha256_file)? != *digest {
                return Err(gen_core::Error::Unsupported(
                    "chroma: artifact contents changed after the immutable receipt was sealed"
                        .into(),
                ));
            }
        }
        self.transformer_config.ensure_unchanged()?;
        let config_digest = self.transformer_config.read_unchanged(sha256_file)?;
        if config_digest != self.transformer_config_sha256 {
            return Err(gen_core::Error::Unsupported(
                "chroma: transformer config digest changed after receipt".into(),
            ));
        }
        for file in self
            .transformer
            .iter()
            .chain(&self.text_encoder)
            .chain(&self.vae)
        {
            file.ensure_unchanged()?;
        }
        for adapter in &self.adapters {
            adapter.file.ensure_unchanged()?;
        }
        if let Some(pid) = &self.pid {
            pid.student.ensure_unchanged()?;
            for file in &pid.gemma {
                file.ensure_unchanged()?;
            }
            pid.gemma_tokenizer.ensure_unchanged()?;
        }
        Ok(())
    }

    fn adapter_overlay_identity(&self) -> Option<String> {
        if self.adapters.is_empty() {
            return None;
        }
        let mut digest = Sha256::new();
        update_framed(&mut digest, self.route.provider.as_bytes());
        update_framed(&mut digest, self.source.repository.as_bytes());
        update_framed(&mut digest, self.source.revision.as_bytes());
        for adapter in &self.adapters {
            update_framed(&mut digest, &(adapter.order as u64).to_le_bytes());
            update_framed(
                &mut digest,
                match adapter.kind {
                    AdapterKind::Lora => b"lora",
                    AdapterKind::Lokr => b"lokr",
                },
            );
            update_framed(&mut digest, &adapter.scale_bits.to_le_bytes());
            update_framed(&mut digest, adapter.target.as_bytes());
            update_framed(&mut digest, &adapter.additive_resident_bytes.to_le_bytes());
            update_framed(
                &mut digest,
                adapter.file.lexical_path.as_os_str().as_encoded_bytes(),
            );
            update_framed(
                &mut digest,
                adapter.file.canonical_path.as_os_str().as_encoded_bytes(),
            );
            update_framed(&mut digest, &adapter.file.sha256);
        }
        Some(format!(
            "{ADAPTER_OVERLAY_PREFIX}{}",
            hex_lower(&digest.finalize())
        ))
    }
}

fn recursive_artifact_files(root: &Path) -> gen_core::Result<Vec<PathBuf>> {
    // Shared policy (sc-27253): the marker check now also covers symlinked entries.
    let files = collect_regular_files("chroma", root, InventoryPolicy::REJECT_MARKERS)?;
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "chroma: empty artifact inventory".into(),
        ));
    }
    Ok(files)
}

fn direct_safetensors_inventory(dir: &Path) -> gen_core::Result<Vec<PathBuf>> {
    let mut direct = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "chroma: cannot inventory {}: {error}",
            dir.display()
        ))
    })?;
    for entry in entries {
        let path = entry?.path();
        let ty = std::fs::symlink_metadata(&path)?.file_type();
        if ty.is_dir() {
            if contains_safetensors(&path)? {
                return Err(gen_core::Error::Unsupported(format!(
                    "chroma: nested safetensors are forbidden under {}",
                    path.display()
                )));
            }
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors")
            && !gen_core::weightsmeta::is_hidden_file(&path)
        {
            direct.push(path);
        }
    }
    direct.sort();
    if direct.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "chroma: {} contains no direct safetensors files",
            dir.display()
        )));
    }
    Ok(direct)
}

fn contains_safetensors(dir: &Path) -> gen_core::Result<bool> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            if contains_safetensors(&path)? {
                return Ok(true);
            }
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            return Ok(true);
        }
    }
    Ok(false)
}

fn ensure_unique_tensor_names(paths: &[PathBuf], component: &str) -> gen_core::Result<()> {
    let mut names = BTreeSet::new();
    for path in paths {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(path)? {
            if !names.insert(header.name.clone()) {
                return Err(gen_core::Error::Unsupported(format!(
                    "chroma: duplicate {component} tensor {} across direct shards",
                    header.name
                )));
            }
        }
    }
    Ok(())
}

fn route_identity(provider_id: &str) -> gen_core::Result<RouteIdentity> {
    ROUTES
        .iter()
        .copied()
        .find(|route| route.provider == provider_id)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!("unknown Chroma memory provider {provider_id}"))
        })
}

fn validate_load_shape(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<()> {
    route_identity(provider_id)?;
    if spec.resolved_route.as_deref() != Some(provider_id) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: exact resolved_route is required for Chroma memory admission"
        )));
    }
    if spec.precision != Precision::Bf16 || spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: turnkey q4/q8/bf16 all require precision=Bf16 and LoadSpec.quantize=None"
        )));
    }
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: Chroma requires a turnkey snapshot directory"
        )));
    }
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: unsupported control/identity/external-component composition"
        )));
    }
    Ok(())
}

/// Bind the tier root to one exact identity of `route`: its MLX tree at any tier, or its published
/// Candle twin at q4/q8 (SW-7285). Every other repository or revision is refused.
fn validate_snapshot_binding(
    root: &Path,
    route: RouteIdentity,
) -> gen_core::Result<SceneWorksSnapshot> {
    let components = path_components(root);
    let Some(tier) = components.last().map(String::as_str) else {
        return Err(gen_core::Error::Unsupported(
            "chroma: empty weights path".into(),
        ));
    };
    let sources = route.sources();
    sources
        .bind(&components, tier)
        .map(|(source, _)| source)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{}: weights path {} is not bound to {}",
                route.provider,
                root.display(),
                sources.describe(tier)
            ))
        })
}

/// The transformer config's packed `(bits, group)` and, for a stored-GGML tier, its width
/// declaration (`bits` plus any `overrides`, SW-7285).
type ConfigQuant = (
    Option<(u8, usize)>,
    Option<candle_gen::quant::stored_ggml::StoredGgmlWidths>,
);

fn config_quant(config_pin: &gen_core::PinnedWeightsFile) -> gen_core::Result<ConfigQuant> {
    config_pin.read_unchanged(|path| {
        let value: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)
            .map_err(|error| {
                gen_core::Error::Unsupported(format!(
                    "chroma: malformed transformer config {}: {error}",
                    path.display()
                ))
            })?;
        let widths = candle_gen::quant::stored_ggml::StoredGgmlWidths::from_config(&value)
            .map_err(|error| gen_core::Error::Unsupported(format!("chroma: {error}")))?;
        let Some(packed) = candle_gen::quant::PackedConfig::from_config(&value) else {
            return Ok((None, widths));
        };
        let bits = u8::try_from(packed.bits).map_err(|_| {
            gen_core::Error::Unsupported("chroma: transformer quantization bits overflow".into())
        })?;
        let group = usize::try_from(packed.group_size).map_err(|_| {
            gen_core::Error::Unsupported("chroma: transformer group size overflow".into())
        })?;
        Ok((Some((bits, group)), widths))
    })
}

fn inspect_transformer_tier(
    files: &[PathBuf],
    config: &gen_core::PinnedWeightsFile,
) -> gen_core::Result<(Option<Quant>, Option<usize>)> {
    use gen_core::weightsmeta::Dtype;
    let mut headers = BTreeMap::new();
    for file in files {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(file)? {
            if headers.insert(header.name.clone(), header).is_some() {
                return Err(gen_core::Error::Unsupported(
                    "chroma: duplicate transformer tensor across shards".into(),
                ));
            }
        }
    }
    let packed_bases = headers
        .keys()
        .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    let (config_packed, stored_widths) = config_quant(config)?;
    // A Candle-native GGML tier (SW-7285): `{base}.weight` stored as GGML blocks (`U8 [out, in /
    // 32, block_bytes]`, no affine sidecars), each admitted against the marker's declared widths
    // (`bits` plus any `overrides`) by the shared rule.
    let stored_bases = headers
        .values()
        .filter(|header| header.is_stored_ggml_block())
        .filter_map(|header| header.name.strip_suffix(".weight").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    if !stored_bases.is_empty() {
        let Some((bits, group)) = config_packed else {
            return Err(gen_core::Error::Unsupported(
                "chroma: stored GGML transformer has no matching config quantization block".into(),
            ));
        };
        for base in &stored_bases {
            if packed_bases.contains(base) || headers.contains_key(&format!("{base}.biases")) {
                return Err(gen_core::Error::Unsupported(format!(
                    "chroma: stored GGML {base} is also stored as an affine triple"
                )));
            }
        }
        candle_gen::quant::stored_ggml::StoredGgmlWidths::resolve(
            stored_widths.as_ref(),
            usize::from(bits),
        )
        .and_then(|widths| widths.admit_headers(headers.values()))
        .map_err(|error| gen_core::Error::Unsupported(format!("chroma: transformer: {error}")))?;
        if !packed_bases.is_empty() {
            return Err(gen_core::Error::Unsupported(
                "chroma: transformer mixes stored GGML blocks with affine triples".into(),
            ));
        }
        for (name, header) in &headers {
            let stored = name
                .strip_suffix(".weight")
                .is_some_and(|base| stored_bases.contains(base));
            if !stored && header.dtype != Dtype::BF16 {
                return Err(gen_core::Error::Unsupported(format!(
                    "chroma: non-packed transformer tensor {name} must be BF16"
                )));
            }
        }
        return Ok((
            Some(if bits == 4 { Quant::Q4 } else { Quant::Q8 }),
            Some(group),
        ));
    }
    if packed_bases.is_empty() {
        if config_packed.is_some() {
            return Err(gen_core::Error::Unsupported(
                "chroma: config declares packing but tensor headers are dense".into(),
            ));
        }
        if headers.values().any(|header| header.dtype != Dtype::BF16) {
            return Err(gen_core::Error::Unsupported(
                "chroma: dense turnkey transformer must contain BF16 tensors only".into(),
            ));
        }
        return Ok((None, None));
    }
    let Some((bits, group)) = config_packed else {
        return Err(gen_core::Error::Unsupported(
            "chroma: packed transformer has no matching config quantization block".into(),
        ));
    };
    if group != candle_gen::quant::MLX_GROUP_SIZE || !matches!(bits, 4 | 8) {
        return Err(gen_core::Error::Unsupported(format!(
            "chroma: unsupported packed transformer {bits}-bit/group-{group}"
        )));
    }
    for base in &packed_bases {
        let weight = headers.get(&format!("{base}.weight")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("chroma: {base}.scales is missing .weight"))
        })?;
        let scales = headers
            .get(&format!("{base}.scales"))
            .expect("base came from scales");
        let biases = headers.get(&format!("{base}.biases")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("chroma: packed {base} is missing .biases"))
        })?;
        if weight.dtype != Dtype::U32 || scales.dtype != Dtype::BF16 || biases.dtype != Dtype::BF16
        {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: packed {base} must use U32/BF16/BF16"
            )));
        }
        let [weight_rows, packed_columns] = weight.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: packed {base}.weight must be rank 2"
            )));
        };
        let [scale_rows, scale_columns] = scales.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: packed {base}.scales must be rank 2"
            )));
        };
        let input = scale_columns.checked_mul(group).ok_or_else(|| {
            gen_core::Error::Unsupported("chroma: packed input width overflow".into())
        })?;
        let encoded = packed_columns
            .checked_mul(32)
            .ok_or_else(|| gen_core::Error::Unsupported("chroma: packed width overflow".into()))?;
        let resolved = encoded
            .checked_div(input)
            .filter(|_| input > 0 && encoded.is_multiple_of(input));
        if weight_rows != scale_rows
            || resolved != Some(usize::from(bits))
            || scales.shape != biases.shape
        {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: packed {base} crosses config width or affine sidecar geometry"
            )));
        }
    }
    for (name, header) in &headers {
        let base = name
            .strip_suffix(".weight")
            .or_else(|| name.strip_suffix(".scales"))
            .or_else(|| name.strip_suffix(".biases"));
        if base.is_some_and(|base| packed_bases.contains(base)) {
            continue;
        }
        if header.dtype != Dtype::BF16 {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: non-packed transformer tensor {name} must be BF16"
            )));
        }
    }
    Ok((
        Some(if bits == 4 { Quant::Q4 } else { Quant::Q8 }),
        Some(group),
    ))
}

fn projected_transformer_header(
    header: &gen_core::weightsmeta::SafetensorsTensorHeader,
    by_name: &BTreeMap<String, gen_core::weightsmeta::SafetensorsTensorHeader>,
    packed_bases: &BTreeSet<String>,
    group_size: Option<usize>,
) -> gen_core::Result<u64> {
    if header
        .name
        .strip_suffix(".scales")
        .or_else(|| header.name.strip_suffix(".biases"))
        .is_some_and(|base| packed_bases.contains(base))
    {
        return Ok(0);
    }
    if let Some(base) = header
        .name
        .strip_suffix(".weight")
        .filter(|base| packed_bases.contains(*base))
    {
        let scales = by_name.get(&format!("{base}.scales")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("chroma: packed {base} lacks scales"))
        })?;
        let biases = by_name.get(&format!("{base}.biases")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("chroma: packed {base} lacks biases"))
        })?;
        return candle_gen::quant::mlx_packed_qtensor_resident_bytes(
            header,
            scales,
            biases,
            group_size.ok_or_else(|| {
                gen_core::Error::Unsupported("chroma: packed tensor lacks group size".into())
            })?,
        );
    }
    // A stored GGML block (SW-7285; validated by `inspect_transformer_tier`) is built as
    // published: its stored bytes are the resident weight.
    if header.name.ends_with(".weight") && header.is_stored_ggml_block() {
        return Ok(header.data_bytes);
    }
    if header.dtype != gen_core::weightsmeta::Dtype::BF16 {
        return Err(gen_core::Error::Unsupported(format!(
            "chroma: dense transformer tensor {:?} must be BF16, got {:?}",
            header.name, header.dtype
        )));
    }
    header.materialized_bytes(4)
}

fn bf16_projection(
    header: &gen_core::weightsmeta::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    if header.dtype != gen_core::weightsmeta::Dtype::BF16 {
        return Err(gen_core::Error::Unsupported(format!(
            "chroma: auxiliary tensor {:?} must be BF16, got {:?}",
            header.name, header.dtype
        )));
    }
    header.materialized_bytes(2)
}

fn f32_projection(
    header: &gen_core::weightsmeta::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    use gen_core::weightsmeta::Dtype;
    if !matches!(header.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
        return Err(gen_core::Error::Unsupported(format!(
            "chroma: overlay tensor {:?} has unsupported dtype {:?}",
            header.name, header.dtype
        )));
    }
    header.materialized_bytes(4)
}

fn capture_adapters(spec: &LoadSpec) -> gen_core::Result<Vec<AdapterReceipt>> {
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
                    "chroma: adapter {order} requires finite uniform scale and no pass/MoE target"
                )));
            }
            let file = FileReceipt::capture(spec, &adapter.path, f32_projection)?;
            if !lexical.insert(file.lexical_path.clone())
                || !canonical.insert(file.canonical_path.clone())
            {
                return Err(gen_core::Error::Unsupported(
                    "chroma: duplicate lexical or canonical adapter source".into(),
                ));
            }
            Ok(AdapterReceipt {
                order,
                additive_resident_bytes: file.projected_resident_bytes,
                file,
                kind: adapter.kind,
                scale_bits: adapter.scale.to_bits(),
                pass_scale_bits: None,
                target: "chroma.transformer",
            })
        })
        .collect()
}

fn path_has_identity(path: &Path, repo: &str, revision: &str, trailing: &[&str]) -> bool {
    let hf = format!("models--SceneWorks--{repo}");
    let app = format!("SceneWorks__{repo}");
    let parts = path
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>();
    let mut hf_suffix = vec![hf.as_str(), "snapshots", revision];
    hf_suffix.extend_from_slice(trailing);
    let mut app_suffix = vec![app.as_str(), revision];
    app_suffix.extend_from_slice(trailing);
    let mut plain_suffix = vec![repo, revision];
    plain_suffix.extend_from_slice(trailing);
    let owned = parts.iter().map(|part| part.as_ref()).collect::<Vec<_>>();
    owned.ends_with(&hf_suffix) || owned.ends_with(&app_suffix) || owned.ends_with(&plain_suffix)
}

fn capture_pid(spec: &LoadSpec) -> gen_core::Result<Option<PidReceipt>> {
    let Some(pid) = &spec.pid else {
        return Ok(None);
    };
    let WeightsSource::File(student_path) = &pid.checkpoint else {
        return Err(gen_core::Error::Unsupported(
            "chroma: PiD Flux student must be one exact safetensors file".into(),
        ));
    };
    let WeightsSource::Dir(gemma_dir) = &pid.gemma else {
        return Err(gen_core::Error::Unsupported(
            "chroma: PiD Gemma must be one exact snapshot directory".into(),
        ));
    };
    let name = student_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if !path_has_identity(student_path, "pid-flux", PID_FLUX_REVISION, &[name])
        || !path_has_identity(gemma_dir, "gemma-2-2b-it", PID_GEMMA_REVISION, &[])
    {
        return Err(gen_core::Error::Unsupported(
            "chroma: PiD requires exact SceneWorks/pid-flux and Gemma immutable revisions".into(),
        ));
    }
    let tier = match name {
        "pid_flux_2k.safetensors" => PidStudentTier::Res2k,
        "pid_flux_2kto4k.safetensors" | "pid_flux_2kto4k_v1pt5.safetensors" => {
            PidStudentTier::Res4k
        }
        _ => {
            return Err(gen_core::Error::Unsupported(format!(
                "chroma: unsupported PiD Flux student filename {name:?}"
            )))
        }
    };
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
    let projected_resident_bytes =
        student
            .projected_resident_bytes
            .saturating_add(gemma.iter().fold(0_u64, |total, file| {
                total.saturating_add(file.projected_resident_bytes)
            }));
    Ok(Some(PidReceipt {
        tier,
        student,
        gemma,
        gemma_tokenizer: tokenizer,
        projected_resident_bytes,
    }))
}

fn variant_for_provider(provider_id: &str) -> gen_core::Result<crate::ChromaVariant> {
    match provider_id {
        crate::CHROMA1_HD_ID => Ok(crate::ChromaVariant::Hd),
        crate::CHROMA1_BASE_ID => Ok(crate::ChromaVariant::Base),
        crate::CHROMA1_FLASH_ID => Ok(crate::ChromaVariant::Flash),
        _ => Err(gen_core::Error::Unsupported(format!(
            "unknown Chroma route '{provider_id}'"
        ))),
    }
}

pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    const FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
        MemoryFormulaVariable::AssetBytes,
        MemoryFormulaVariable::PixelCount,
        MemoryFormulaVariable::BatchCount,
        MemoryFormulaVariable::ConditioningTokenCount,
        MemoryFormulaVariable::OverlayBytes,
    ];
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: CHROMA_ADDITIONAL_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec::default(),
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: true,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn validate_load(provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    validate_load_shape(provider_id, spec)
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

fn runtime_facts_from_receipt(
    provider_id: &str,
    spec: &LoadSpec,
    receipt: &ChromaLoadReceipt,
) -> RouteMemoryRuntimeFacts {
    let mut overlays = Vec::new();
    let adapter_bytes = receipt.adapters.iter().fold(0_u64, |total, adapter| {
        total.saturating_add(adapter.additive_resident_bytes)
    });
    if adapter_bytes > 0 {
        overlays.push(MemoryResidentComponent {
            id: receipt
                .adapter_overlay_identity()
                .expect("non-empty adapter receipt has an exact overlay identity"),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: adapter_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    if let Some(pid) = &receipt.pid {
        overlays.push(MemoryResidentComponent {
            id: "chroma.pid.flux-student-and-gemma".into(),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: pid.projected_resident_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let overlay_bytes = overlays.iter().fold(0_u64, |total, component| {
        total.saturating_add(component.resident_bytes)
    });
    let calibration = production_calibration_fingerprint(provider_id, receipt.tier)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape));
    RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: receipt
                .components
                .text_encoder
                .saturating_add(receipt.components.dit)
                .saturating_add(receipt.components.vae),
            conditioning_bytes: receipt.components.text_encoder,
            transformer_bytes: receipt.components.dit,
            decoder_bytes: receipt.components.vae,
            overlay_bytes,
        },
        resident_components: overlays,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: Some(calibration),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: Some(architecture_facts_from_snapshot(
            provider_id,
            &receipt.canonical_root,
            spec,
        )),
        resolved_quant_override: None,
    }
}

pub(crate) fn runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let receipt = ChromaLoadReceipt::capture(provider_id, spec)?;
    Ok(runtime_facts_from_receipt(provider_id, spec, &receipt))
}

pub(crate) fn provider_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let variant = variant_for_provider(provider_id)?;
    crate::route_for(variant).memory_contract_for_route(spec)
}

pub(crate) fn contract_from_receipt(
    provider_id: &str,
    spec: &LoadSpec,
    receipt: &ChromaLoadReceipt,
) -> MemoryProviderContract {
    let variant = variant_for_provider(provider_id).expect("verified Chroma provider id");
    crate::route_for(variant)
        .derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            runtime_facts_from_receipt(provider_id, spec, receipt),
        )
        .expect("sealed Chroma receipt matches route load rules")
}

/// Production calibration identity table of the Candle Chroma routes, keyed on
/// **(provider, tier)** — sc-22731, epic sc-22723 E1/E4.
///
/// `tier` is the LOAD RECEIPT's, never a request knob: `ChromaLoadReceipt::capture` reads the path
/// tier and cross-checks it against the transformer's own packed marker, refusing the crossing by
/// name, so a string published here always names the artifact that was actually opened. That is why
/// this takes the tier rather than the `LoadSpec` — there is no way to call it with an unproven one.
///
/// `None` only for an id no route serves. The three routes are separate receipt/evidence domains
/// (SC-20788), so they take three separate identities, and each tier takes its own.
pub fn production_calibration_fingerprint(
    provider_id: &str,
    tier: Option<Quant>,
) -> Option<String> {
    MEMORY_PROFILE
        .fingerprint?
        .fingerprint(provider_id, Quant::affine_tier_label(tier)?)
}

/// The spelling of the identities above: `{route}-{tier}-cuda-{ladder revision}`, the route being
/// the provider id with dashes. The revision names the shape of the Candle Chroma ladder: the
/// request-scoped Resident/Staged surface SC-20788 sealed. Bump it when that shape changes, which
/// is what makes every Chroma anchor recaptured rather than silently re-bound.
const FINGERPRINTS: gen_core::MemoryFingerprintTable = gen_core::MemoryFingerprintTable {
    template: "{route}-{tier}-cuda-request-scoped-staged-residency-v1",
    routes: &[
        (crate::CHROMA1_HD_ID, "chroma1-hd"),
        (crate::CHROMA1_BASE_ID, "chroma1-base"),
        (crate::CHROMA1_FLASH_ID, "chroma1-flash"),
    ],
    pins: &[],
};

/// Activation dtype the loaded Chroma DiT computes in. `pipeline.rs` builds the transformer's
/// `VarBuilder` at `DType::F32` (`load_denoise_components`), so this is the provider's real
/// activation width rather than a memory-model literal.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::F32;

/// Architecture axes for the Chroma1 routes (epic SC-22657, E2).
///
/// The loader never parses `transformer/config.json`: `ChromaTransformer::new_gs` is handed the
/// hardcoded [`crate::config::ChromaTransformerConfig::default`] (HD, Base and Flash are one
/// architecture — only the weights and the sampling profile differ), and the decoder is built from
/// `crate::vae`'s own constants. Reading those same declarations keeps the published geometry
/// identical to the model actually built.
///
/// `transformer_blocks` is the **total** trunk depth: Chroma stacks the 19 double-stream blocks and
/// then the 38 single-stream blocks in one sequence. `patch_size` has no config field, so it is
/// *derived* from the pair that implies it: the FLUX-style packing outside the trunk is what makes
/// `in_channels` 64 = 16 latent channels x 2x2, and
/// [`candle_gen::architecture_facts::patch_size_from_channels`] recovers the packing edge from that
/// ratio rather than restating it as a literal that would survive a repack.
/// `vae_temporal_scale` stays `None`: Chroma decodes through the FLUX.1 image `AutoencoderKL`,
/// which has no temporal axis at all, and a structurally absent axis is declared absent, never
/// zero (E2).
///
/// Weights-free contract surfaces name a sentinel path that is deliberately not on disk: no
/// pipeline has been resolved there, so no axis is knowable and every one stays `None` (the
/// profile's snapshot guard). Chroma's real snapshot root is a tier subdirectory (`q4` / `q8` /
/// `bf16`); the gate is the same.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let dit = crate::config::ChromaTransformerConfig::default();
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_attention_heads),
        head_dim: af::declared(dit.attention_head_dim),
        transformer_blocks: af::declared(dit.num_layers + dit.num_single_layers),
        // The packing edge the trunk's own input width implies: `in_channels / LATENT_CHANNELS` is
        // the neighbourhood area, and its square root is the axis.
        patch_size: af::patch_size_from_channels(
            af::declared(dit.in_channels),
            af::declared(crate::vae::LATENT_CHANNELS),
        ),
        latent_channels: af::declared(crate::vae::LATENT_CHANNELS),
        // `vae::BLOCK_OUT` is four stages, so three halvings: x8.
        vae_spatial_scale: af::declared(crate::vae::BLOCK_OUT.len())
            .and_then(|stages| stages.checked_sub(1))
            .and_then(|downsamples| (downsamples <= 5).then(|| 1_u32 << downsamples)),
        // Structurally absent: the FLUX.1 image autoencoder has no frames-per-latent axis.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
        attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
    }
}

fn physical_tier_hint(spec: &LoadSpec) -> Option<Quant> {
    if spec.quantize.is_some() {
        return spec.quantize;
    }
    match &spec.weights {
        WeightsSource::Dir(root)
            if root.file_name().and_then(|name| name.to_str()) == Some("q4") =>
        {
            Some(Quant::Q4)
        }
        WeightsSource::Dir(root)
            if root.file_name().and_then(|name| name.to_str()) == Some("q8") =>
        {
            Some(Quant::Q8)
        }
        _ => None,
    }
}

fn contract_adapter_overlay_identity(
    contract: &MemoryProviderContract,
) -> gen_core::Result<Option<&str>> {
    let mut identities = contract
        .resident_components()
        .iter()
        .filter_map(|component| {
            component
                .id
                .starts_with(ADAPTER_OVERLAY_PREFIX)
                .then_some(component.id.as_str())
        });
    let identity = identities.next();
    if identities.next().is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: Chroma contract has multiple adapter overlay identities",
            contract.provider_id
        )));
    }
    Ok(identity)
}

fn validate_route(
    provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    if context.mode != MemoryMode::TextToImage
        || context.geometry.reference_count != 0
        || context.has_reference
        || context.has_phases
        || context.geometry.frames != 1
        || !matches!(context.geometry.batch, 1 | 2 | 4)
        || !PUBLIC_GEOMETRIES.contains(&(context.geometry.width, context.geometry.height))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: Chroma memory admission is exact T2I, refs=0, count 1/2/4, and one of the four public geometries only"
        )));
    }
    let expected_overlay = contract_adapter_overlay_identity(contract)?;
    if context.overlay.as_deref() != expected_overlay {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: Chroma adapter overlay identity does not match the sealed ordered LoRA/LoKr load receipt"
        )));
    }
    Ok(())
}

/// The Candle Chroma memory profile (sc-27307): the structural-estimate handshake refuses before the
/// shared pipeline and the exact-route/overlay gate ([`validate_route`]) after it, as the
/// hand-rolled gate ordered them. The registry tier, begin-request and fixtures stay
/// provider-owned: they re-seal the artifact receipt against the caller's contract and synthesize
/// an exact turnkey load spec, which the profile cannot express.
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
    validate_route(&contract.provider_id, contract, context)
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
    _provider_id: &str,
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

fn registered_tier_and_contract(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<Option<Quant>> {
    let provider_id = contract.provider_id.as_str();
    validate_load_shape(provider_id, spec)?;
    let route = route_identity(provider_id)?;
    let WeightsSource::Dir(root) = &spec.weights else {
        unreachable!("validated above")
    };
    validate_snapshot_binding(root, route)?;
    let tier = physical_tier_hint(spec);
    if contract.asset_facts == MemoryAssetFacts::default() {
        let expected = crate::route_for(variant_for_provider(provider_id)?)
            .weights_free_memory_contract(spec)?;
        if expected != *contract {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: caller contract differs from the exact registry witness"
            )));
        }
        Ok(tier)
    } else {
        let receipt = ChromaLoadReceipt::capture(provider_id, spec)?;
        let expected = contract_from_receipt(provider_id, spec, &receipt);
        if expected != *contract {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: caller contract differs from the sealed artifact receipt"
            )));
        }
        receipt.ensure_unchanged()?;
        Ok(receipt.tier)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestBinding {
    address: usize,
    geometry: MemoryGeometry,
    memory: Option<GenerationMemory>,
    use_pid: bool,
    has_phases: bool,
    prompt: String,
    negative_prompt: Option<String>,
    seed: Option<u64>,
    steps: Option<u32>,
    guidance_bits: Option<u32>,
    true_cfg_bits: Option<u32>,
    sampler: Option<String>,
    scheduler: Option<String>,
    shift_bits: Option<u32>,
    preview_active: bool,
}

impl RequestBinding {
    fn from_request(request: &GenerationRequest) -> Self {
        Self {
            address: std::ptr::from_ref(request).addr(),
            geometry: MemoryGeometry {
                width: request.width,
                height: request.height,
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
            negative_prompt: request.negative_prompt.clone(),
            seed: request.seed,
            steps: request.steps,
            guidance_bits: request.guidance.map(f32::to_bits),
            true_cfg_bits: request.true_cfg.map(f32::to_bits),
            sampler: request.sampler.as_deref().map(str::to_owned),
            scheduler: request.scheduler.as_deref().map(str::to_owned),
            shift_bits: request.scheduler_shift.map(f32::to_bits),
            preview_active: request.preview.is_active(),
        }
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
        if contract.provider_id != self.provider_id {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: memory contract belongs to {}",
                self.provider_id, contract.provider_id
            )));
        }
        let mut state = candle_gen::lock_recover(&self.inner);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: another memory request scope is active",
                self.provider_id
            )));
        }
        match state.approved_context.take() {
            Some(approved) if approved != *context => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: memory context changed after safety approval",
                    self.provider_id
                )));
            }
            None if require_pre_approved => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: memory request skipped the safety handshake",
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
        let mut binding = RequestBinding::from_request(request);
        binding.memory = effective_memory;
        if active.token != token
            || active.consumed
            || binding.geometry != active.context.geometry
            || !GenerationMemory::ladder_eq(
                effective_memory.as_ref(),
                active.expected_memory.as_ref(),
            )
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: stale or changed memory execution request",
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
        if active.binding.as_ref() != Some(&RequestBinding::from_request(request))
            || active.consumed
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request changed or admission was already consumed",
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

pub(crate) fn chroma_component_lifetimes() -> gen_core::ComponentLifetimes {
    gen_core::ComponentLifetimes::from_residency_surface(
        &crate::route_for(crate::ChromaVariant::Hd)
            .structure
            .residency,
    )
}

pub(crate) fn decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |use_pid, tile_edge, tile_overlap| {
        if use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: bounded PiD decode is unsupported"
            )));
        }
        if !DECODE_TILE_EDGES.contains(&tile_edge) || tile_overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: unsupported decode tile geometry ({tile_edge}, {tile_overlap})"
            )));
        }
        Ok(())
    }
}

pub(crate) struct ResolvedMemoryOptions {
    pub decode_tiling: Option<candle_gen::gen_core::tiling::TilingConfig>,
    pub attn_scores_budget: Option<usize>,
    pub stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    provider_id: &'static str,
    memory: &GenerationMemory,
    has_adapters: bool,
) -> gen_core::Result<ResolvedMemoryOptions> {
    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(candle_gen::gen_core::tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: decode tile parameters require tile_vae_decode=true"
            )));
        }
        None
    };

    let attn_scores_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if !ATTENTION_CHUNK_SIZES.contains(&chunk) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size={chunk} is outside published domain"
            )));
        }
        Some(chunk as usize)
    } else {
        if memory.attention_chunk_size.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size requires chunk_attention=true"
            )));
        }
        None
    };

    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: stream_transformer_blocks requires stage_residency=true"
            )));
        }
        if has_adapters {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: stream_transformer_blocks is unsupported with runtime adapters"
            )));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != gen_core::TransformerComponent::Dit {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: transformer_window_component={component:?} is unsupported (expected Dit)"
                )));
            }
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if !TRANSFORMER_WINDOW_SIZES.contains(&window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer_window_size={window} is outside published domain"
            )));
        }
        Some(window as usize)
    } else {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer window parameters require stream_transformer_blocks=true"
            )));
        }
        None
    };

    Ok(ResolvedMemoryOptions {
        decode_tiling,
        attn_scores_budget,
        stream_window_size,
    })
}

fn transformer_block_count() -> usize {
    crate::config::ChromaTransformerConfig::default().num_layers
        + crate::config::ChromaTransformerConfig::default().num_single_layers
}

pub(crate) fn prepare_bound_execution(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    admission: AdmissionRegistry,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let lifetimes = chroma_component_lifetimes();
    let blocks = transformer_block_count();
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        provider_id,
        device.clone(),
        contract,
        context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_transformer_blocks(blocks)?;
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
            contract.capability(strategy).map(|c| &c.support),
            Some(gen_core::MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let exact_spec = weights_free_behavior_spec(&contract.provider_id, spec)?;
    let context = estimated_behavior_context(
        contract,
        strategy,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: physical_tier_hint(&exact_spec),
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    Ok(vec![
        MemoryBehaviorFixture::new(context).with_load_spec(exact_spec)
    ])
}

fn weights_free_behavior_spec(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<LoadSpec> {
    let route = route_identity(provider_id)?;
    let tier = match physical_tier_hint(spec) {
        Some(Quant::Q4) => "q4",
        Some(Quant::Q8) => "q8",
        None => "bf16",
        Some(Quant::Nvfp4) => {
            return Err(gen_core::Error::Unsupported(
                "Chroma has no NVFP4 turnkey".into(),
            ))
        }
        Some(Quant::Fp8Rowwise) => {
            return Err(gen_core::Error::Unsupported(
                "Chroma has no FP8 rowwise turnkey".into(),
            ))
        }
    };
    let mut exact = spec.clone();
    exact.weights = WeightsSource::Dir(
        PathBuf::from(format!("models--SceneWorks--{}", route.repository))
            .join("snapshots")
            .join(route.revision)
            .join(tier),
    );
    exact.resolved_route = Some(provider_id.to_owned());
    exact.precision = Precision::Bf16;
    exact.quantize = None;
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
        // sc-22731: the handshake half is the contract's OWN identity, whatever it is — the empty
        // pair for a weights-free declaration that publishes none, and the production
        // (provider, tier) string for a load that does. It was hard-coded to the empty pair while
        // the production contract could never publish, which stopped being true here.
        calibration_abi: contract
            .calibration
            .as_ref()
            .map_or(0, |identity| identity.abi),
        calibration_fingerprint: contract
            .calibration
            .as_ref()
            .map_or_else(String::new, |identity| identity.fingerprint.clone()),
        load_shape: contract.load_shape,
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
            total_bytes: 8 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 1024 * 1024 * 1024,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: "chroma-structural-estimate".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        AdapterSpec, LoadShape, MemoryBudget, MemoryCacheState, MemorySelection,
        MemoryStrategyParameters, OffloadPolicy,
    };

    /// SW-7285: a Candle-native GGML Chroma transformer (stored `U8 [out, in / 32, block_bytes]`
    /// blocks under a `{bits, storage: "ggml"}` config) resolves to the tier its blocks encode and
    /// prices them at their stored bytes; the other width, a missing config and a both-forms
    /// projection are refused. Header-only.
    #[test]
    fn stored_ggml_transformer_resolves_and_prices_its_blocks() {
        let tmp = tempfile::tempdir().unwrap();
        for (bits, block, other) in [(4u8, 20usize, 34usize), (8, 34, 20)] {
            let dir = tmp.path().join(format!("q{bits}"));
            std::fs::create_dir_all(&dir).unwrap();
            let model = dir.join("model.safetensors");
            let config = dir.join("config.json");
            let write_config = |marker: bool| {
                let body = if marker {
                    format!(r#"{{"quantization":{{"bits":{bits},"storage":"ggml"}}}}"#)
                } else {
                    "{}".to_owned()
                };
                std::fs::write(&config, body).unwrap();
                gen_core::PinnedWeightsFile::pin(&config).unwrap()
            };
            write_safetensors(
                &model,
                &[
                    ("a.weight", "U8", &[4, 2, block], 4 * 2 * block),
                    ("n.weight", "BF16", &[4], 8),
                ],
            );
            let files = vec![model.clone()];
            let (tier, group) = inspect_transformer_tier(&files, &write_config(true)).unwrap();
            assert_eq!(tier.map(|q| q.bits()), Some(i32::from(bits)));
            assert_eq!(group, Some(candle_gen::quant::MLX_GROUP_SIZE));
            let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(&model).unwrap();
            let by_name = headers
                .iter()
                .map(|h| (h.name.clone(), h.clone()))
                .collect::<BTreeMap<_, _>>();
            let stored = headers.iter().find(|h| h.name == "a.weight").unwrap();
            assert_eq!(
                projected_transformer_header(stored, &by_name, &BTreeSet::new(), group).unwrap(),
                (4 * 2 * block) as u64
            );
            assert!(inspect_transformer_tier(&files, &write_config(false)).is_err());
            write_safetensors(&model, &[("a.weight", "U8", &[4, 2, other], 4 * 2 * other)]);
            assert!(inspect_transformer_tier(&files, &write_config(true)).is_err());
            write_safetensors(
                &model,
                &[
                    ("a.weight", "U8", &[4, 2, block], 4 * 2 * block),
                    ("a.scales", "BF16", &[4, 1], 8),
                    ("a.biases", "BF16", &[4, 1], 8),
                ],
            );
            assert!(inspect_transformer_tier(&files, &write_config(true)).is_err());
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

    fn fixture_root(tmp: &Path, route: RouteIdentity, tier: &str) -> PathBuf {
        let root = tmp
            .join(format!("models--SceneWorks--{}", route.repository))
            .join("snapshots")
            .join(route.revision)
            .join(tier);
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::create_dir_all(root.join("text_encoder")).unwrap();
        std::fs::create_dir_all(root.join("vae")).unwrap();
        write_safetensors(
            &root.join("text_encoder/model.safetensors"),
            &[("encoder.weight", "BF16", &[2], 4)],
        );
        write_safetensors(
            &root.join("vae/model.safetensors"),
            &[("decoder.weight", "BF16", &[2], 4)],
        );
        match tier {
            "bf16" => {
                std::fs::write(root.join("transformer/config.json"), b"{}").unwrap();
                write_safetensors(
                    &root.join("transformer/model.safetensors"),
                    &[
                        ("blocks.0.proj.weight", "BF16", &[2, 64], 256),
                        ("norm.weight", "BF16", &[2], 4),
                    ],
                );
            }
            "q4" | "q8" => {
                let bits = if tier == "q4" { 4 } else { 8 };
                std::fs::write(
                    root.join("transformer/config.json"),
                    serde_json::to_vec(&serde_json::json!({
                        "quantization": { "bits": bits, "group_size": 64 }
                    }))
                    .unwrap(),
                )
                .unwrap();
                let columns = if bits == 4 { 8 } else { 16 };
                write_safetensors(
                    &root.join("transformer/model.safetensors"),
                    &[
                        ("blocks.0.proj.weight", "U32", &[2, columns], 8 * columns),
                        ("blocks.0.proj.scales", "BF16", &[2, 1], 4),
                        ("blocks.0.proj.biases", "BF16", &[2, 1], 4),
                        ("norm.weight", "BF16", &[2], 4),
                    ],
                );
            }
            _ => unreachable!(),
        }
        root
    }

    fn spec(root: PathBuf, provider: &str) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root)).with_resolved_route(provider);
        spec.load_shape = LoadShape::DeferredMaterialization;
        spec.offload_policy = OffloadPolicy::Sequential;
        spec
    }

    /// AC (epic SC-22657, E2): every Chroma route publishes the geometry the loader actually builds
    /// — the `ChromaTransformerConfig::default` trunk and the `crate::vae` decoder constants — the
    /// contract passes the shared facts conformance check, and the weights-free surface (whose
    /// sentinel root is not on disk) publishes nothing at all.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let tmp = tempfile::tempdir().unwrap();
        // Chroma's real snapshot root is a tier subdirectory; the gate only asks that it exists.
        let root = tmp.path().join("bf16");
        std::fs::create_dir_all(&root).unwrap();
        for route in ROUTES {
            let route_record = crate::route_for(variant_for_provider(route.provider).unwrap());
            let contract = route_record
                .derive_memory_contract_with_overrides(
                    &spec(root.clone(), route.provider),
                    RouteMemoryDerivationMode::Production,
                    Default::default(),
                )
                .unwrap();
            assert_eq!(
                contract.architecture_facts,
                gen_core::MemoryArchitectureFacts {
                    // `ChromaTransformerConfig::default()`.
                    attention_heads: Some(24),
                    head_dim: Some(128),
                    // 19 double-stream + 38 single-stream blocks in one trunk.
                    transformer_blocks: Some(57),
                    // The 2x2 packing outside the trunk (`in_channels 64 = 16 * 2 * 2`).
                    patch_size: Some(2),
                    // `vae::LATENT_CHANNELS`.
                    latent_channels: Some(16),
                    // `vae::BLOCK_OUT` is four stages, so three halvings.
                    vae_spatial_scale: Some(8),
                    // Structurally absent: the FLUX.1 image autoencoder has no temporal axis.
                    vae_temporal_scale: None,
                    // `pipeline.rs` builds the DiT `VarBuilder` at `DType::F32`.
                    activation_dtype_width: Some(4),
                    attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
                },
                "{} architecture facts",
                route.provider
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);

            // The registry's weights-free surface resolves nothing on disk, so no axis is knowable.
            let weights_free = LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            ));
            let contract = route_record
                .weights_free_memory_contract(&weights_free)
                .unwrap();
            assert!(
                contract.architecture_facts.is_empty(),
                "{} weights-free facts must be empty",
                route.provider
            );
            // A weights-free contract legitimately declares nothing, so the E2 config-derived gate
            // does not apply to it; the byte-decomposition half of the conformance walk still does.
            gen_core_testkit::assert_memory_contract_asset_facts_conform(&contract);
        }
    }

    #[test]
    fn registry_behavior_fixtures_bind_each_exact_route_and_estimate_handshake() {
        let generic = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for route in ROUTES {
            let contract = crate::route_for(variant_for_provider(route.provider).unwrap())
                .weights_free_memory_contract(&generic)
                .unwrap();
            let fixture =
                registered_valid_fixture(&generic, &contract, MemoryStrategy::StagedResidency)
                    .unwrap()
                    .pop()
                    .unwrap();
            let exact = fixture
                .load_spec
                .as_ref()
                .expect("provider-owned load spec");
            assert_eq!(exact.resolved_route.as_deref(), Some(route.provider));
            assert!(matches!(
                registered_safety_check(exact, &contract, &fixture.context),
                MemorySafetyDecision::Accept
            ));
            let mut crossed = fixture.context.clone();
            crossed.calibration_fingerprint = "forged".into();
            assert!(matches!(
                registered_safety_check(exact, &contract, &crossed),
                MemorySafetyDecision::Reject { .. }
            ));
        }
    }

    #[test]
    fn every_route_and_physical_tier_has_an_exact_runtime_projection() {
        for route in ROUTES {
            for (tier, expected_quant, transformer_bytes) in [
                ("q4", Some(Quant::Q4), 88),
                ("q8", Some(Quant::Q8), 144),
                ("bf16", None, 520),
            ] {
                let tmp = tempfile::tempdir().unwrap();
                let root = fixture_root(tmp.path(), *route, tier);
                let receipt =
                    ChromaLoadReceipt::capture(route.provider, &spec(root, route.provider))
                        .unwrap();
                assert_eq!(receipt.route, *route);
                assert_eq!(receipt.tier, expected_quant);
                assert_eq!(receipt.components.dit, transformer_bytes);
                assert_eq!(receipt.components.text_encoder, 4);
                assert_eq!(receipt.components.vae, 4);
                assert!(receipt.adapters.is_empty());
                assert!(receipt.pid.is_none());
            }
        }
    }

    /// sc-22731 (epic sc-22723 E1/E4): every one of the nine shipped Candle Chroma cells (three
    /// routes x three tiers) publishes its OWN production calibration identity through the
    /// production contract builder, and the weights-free and finite-surface declarations still
    /// publish none.
    ///
    /// Before sc-22731 `build_contract` hard-coded `calibration: None`, so no Chroma anchor could
    /// be recorded on this lane at all — the lane could never become measured. The identity is a
    /// KEY, not a claim of measurement: whether a cell HAS evidence is the anchor store's answer,
    /// which is why the unmeasured weights-free declarations are unchanged.
    ///
    /// Mutation that fails this: restoring the unconditional `calibration: None` in
    /// `build_contract` — all nine cells lose their identity; or passing the identity through in
    /// `weights_free_contract` too — the declarations stop being unmeasured.
    #[test]
    fn every_shipped_candle_chroma_cell_publishes_its_own_identity_from_its_load_receipt() {
        let mut published = std::collections::BTreeSet::new();
        for route in ROUTES {
            for (tier, expected_quant) in [
                ("q4", Some(Quant::Q4)),
                ("q8", Some(Quant::Q8)),
                ("bf16", None),
            ] {
                let tmp = tempfile::tempdir().unwrap();
                let root = fixture_root(tmp.path(), *route, tier);
                let load = spec(root, route.provider);
                let label = format!("{} {tier}", route.provider);
                let contract = provider_contract(route.provider, &load).unwrap();
                let identity = contract
                    .calibration
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label}: no production identity"));
                assert_eq!(identity.load_shape, contract.load_shape, "{label}");
                assert_eq!(
                    Some(identity.fingerprint.clone()),
                    production_calibration_fingerprint(route.provider, expected_quant),
                    "{label}"
                );
                assert!(
                    identity.fingerprint.contains(tier),
                    "{label}: names its tier"
                );
                // The declarations the capability dumps are generated from stay unmeasured.
                assert!(
                    crate::route_for(variant_for_provider(route.provider).unwrap())
                        .weights_free_memory_contract(&load)
                        .unwrap()
                        .calibration
                        .is_none(),
                    "{label}: the weights-free declaration must publish no identity"
                );
                published.insert(identity.fingerprint.clone());
            }
        }
        assert_eq!(
            published.len(),
            ROUTES.len() * 3,
            "two (provider, tier) cells share one identity: {published:?}"
        );
        // An id no route serves, and a tier this family does not ship, have no cell at all.
        assert!(production_calibration_fingerprint("chroma1_unknown", None).is_none());
        assert!(
            production_calibration_fingerprint(crate::CHROMA1_HD_ID, Some(Quant::Nvfp4)).is_none()
        );
    }

    #[test]
    fn path_route_revision_and_tensor_tier_crossing_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let base = ROUTES[1];
        let root = fixture_root(tmp.path(), base, "q4");
        assert!(ChromaLoadReceipt::capture(
            crate::CHROMA1_HD_ID,
            &spec(root.clone(), crate::CHROMA1_HD_ID)
        )
        .is_err());

        let wrong_revision = tmp
            .path()
            .join(format!("models--SceneWorks--{}", base.repository))
            .join("snapshots/not-the-revision/q4");
        std::fs::create_dir_all(wrong_revision.parent().unwrap()).unwrap();
        assert!(
            ChromaLoadReceipt::capture(base.provider, &spec(wrong_revision, base.provider))
                .is_err()
        );

        let mut crossed = spec(root.clone(), base.provider);
        crossed.quantize = Some(Quant::Q4);
        assert!(ChromaLoadReceipt::capture(base.provider, &crossed).is_err());

        assert!(ChromaLoadReceipt::capture(
            base.provider,
            &spec(root.join("extra"), base.provider)
        )
        .is_err());

        std::fs::write(root.join("transformer/config.json"), b"{}").unwrap();
        assert!(ChromaLoadReceipt::capture(base.provider, &spec(root, base.provider)).is_err());
    }

    /// SW-7285: the tier root binds to the route's exact MLX tree at any tier, or to its exact
    /// published Candle twin at q4/q8 only. A twin not yet published, a crossed repository/revision
    /// pair, and any other repository or revision stay refused. Path parsing only.
    #[test]
    fn snapshot_binding_admits_the_mlx_tree_and_only_a_published_candle_twin() {
        let hf = |repository: &str, revision: &str, tier: &str| {
            PathBuf::from("hub")
                .join(format!("models--SceneWorks--{repository}"))
                .join("snapshots")
                .join(revision)
                .join(tier)
        };
        let foreign_revision = "0".repeat(40);
        for route in ROUTES.iter().copied() {
            for tier in ["q4", "q8", "bf16"] {
                let bound =
                    validate_snapshot_binding(&hf(route.repository, route.revision, tier), route)
                        .unwrap();
                assert_eq!(bound, route.sources().primary);
            }
            assert!(validate_snapshot_binding(
                &hf(route.repository, &foreign_revision, "q4"),
                route
            )
            .is_err());
            let twin_repository = route.repository.replace("-mlx", "-candle");
            match route.candle_twin {
                Some(twin) => {
                    assert_eq!(twin.repository, twin_repository);
                    for tier in ["q4", "q8"] {
                        assert_eq!(
                            validate_snapshot_binding(
                                &hf(twin.repository, twin.revision, tier),
                                route
                            )
                            .unwrap(),
                            twin
                        );
                    }
                    for crossed in [
                        hf(twin.repository, twin.revision, "bf16"),
                        hf(twin.repository, route.revision, "q4"),
                        hf(route.repository, twin.revision, "q4"),
                        hf(twin.repository, &foreign_revision, "q4"),
                    ] {
                        assert!(validate_snapshot_binding(&crossed, route).is_err());
                    }
                }
                None => {
                    for revision in [route.revision, foreign_revision.as_str()] {
                        assert!(validate_snapshot_binding(
                            &hf(&twin_repository, revision, "q4"),
                            route
                        )
                        .is_err());
                    }
                }
            }
        }
        // A sibling route's identity never binds this route.
        assert!(validate_snapshot_binding(
            &hf(ROUTES[0].repository, ROUTES[0].revision, "q4"),
            ROUTES[1]
        )
        .is_err());
    }

    #[test]
    fn nested_duplicate_fake_truncated_and_mutated_inventory_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let route = ROUTES[1];
        let root = fixture_root(tmp.path(), route, "bf16");
        write_safetensors(
            &root.join("transformer/nested/fake.safetensors"),
            &[("fake", "BF16", &[1], 2)],
        );
        assert!(
            ChromaLoadReceipt::capture(route.provider, &spec(root.clone(), route.provider))
                .is_err()
        );
        std::fs::remove_dir_all(root.join("transformer/nested")).unwrap();

        let receipt =
            ChromaLoadReceipt::capture(route.provider, &spec(root.clone(), route.provider))
                .unwrap();
        std::fs::write(root.join("transformer/model.safetensors"), b"truncated").unwrap();
        assert!(receipt.ensure_unchanged().is_err());

        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), route, "bf16");
        std::fs::write(root.join("vae/model.safetensors"), b"not safetensors").unwrap();
        assert!(ChromaLoadReceipt::capture(route.provider, &spec(root, route.provider)).is_err());

        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), route, "bf16");
        write_safetensors(
            &root.join("transformer/duplicate.safetensors"),
            &[("norm.weight", "BF16", &[2], 4)],
        );
        assert!(ChromaLoadReceipt::capture(route.provider, &spec(root, route.provider)).is_err());

        let tmp = tempfile::tempdir().unwrap();
        let root = fixture_root(tmp.path(), route, "bf16");
        std::fs::write(root.join("download.incomplete"), b"marker").unwrap();
        assert!(ChromaLoadReceipt::capture(route.provider, &spec(root, route.provider)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn hugging_face_blob_file_symlinks_are_pinned_not_rejected() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let route = ROUTES[1];
        let root = fixture_root(temp.path(), route, "bf16");
        let lexical = root.join("vae/model.safetensors");
        let blob = temp.path().join("blobs/vae");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::rename(&lexical, &blob).unwrap();
        symlink(&blob, &lexical).unwrap();

        let receipt = ChromaLoadReceipt::capture(route.provider, &spec(root, route.provider))
            .expect("HF snapshot file symlink remains an exact pinned member");
        receipt.ensure_unchanged().unwrap();
    }

    #[test]
    fn ordered_lora_lokr_receipts_pin_kind_scale_target_digest_and_additive_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        let route = ROUTES[0];
        let root = fixture_root(tmp.path(), route, "q8");
        let a = tmp.path().join("a.safetensors");
        let b = tmp.path().join("b.safetensors");
        write_safetensors(&a, &[("lora.down.weight", "F16", &[2, 2], 8)]);
        write_safetensors(&b, &[("layer.lokr_w1", "F32", &[3], 12)]);
        let mut load = spec(root, route.provider);
        load.adapters = vec![
            AdapterSpec::new(a.clone(), 0.5, AdapterKind::Lora),
            AdapterSpec::new(b, 1.25, AdapterKind::Lokr),
        ];
        let receipt = ChromaLoadReceipt::capture(route.provider, &load).unwrap();
        assert_eq!(receipt.adapters.len(), 2);
        assert_eq!(receipt.adapters[0].order, 0);
        assert_eq!(receipt.adapters[0].kind, AdapterKind::Lora);
        assert_eq!(receipt.adapters[0].scale_bits, 0.5_f32.to_bits());
        assert_eq!(receipt.adapters[0].target, "chroma.transformer");
        assert_eq!(receipt.adapters[0].additive_resident_bytes, 16);
        assert_eq!(receipt.adapters[1].kind, AdapterKind::Lokr);
        assert_eq!(receipt.adapters[1].additive_resident_bytes, 12);
        assert_ne!(receipt.adapters[0].file.sha256, [0; 32]);

        load.adapters
            .push(AdapterSpec::new(a, 1.0, AdapterKind::Lora));
        assert!(ChromaLoadReceipt::capture(route.provider, &load).is_err());
    }

    #[test]
    fn provider_handshake_binds_the_exact_materialized_adapter_load_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let route = ROUTES[1];
        let root = fixture_root(tmp.path(), route, "q4");
        let adapter = tmp.path().join("adapter.safetensors");
        write_safetensors(&adapter, &[("lora.down.weight", "F16", &[2, 2], 8)]);
        let mut load = spec(root, route.provider);
        load.adapters = vec![AdapterSpec::new(adapter.clone(), 0.75, AdapterKind::Lora)];

        let first = ChromaLoadReceipt::capture(route.provider, &load).unwrap();
        let first_contract = contract_from_receipt(route.provider, &load, &first);
        let first_identity = first.adapter_overlay_identity().unwrap();
        assert_eq!(
            contract_adapter_overlay_identity(&first_contract).unwrap(),
            Some(first_identity.as_str())
        );

        let mut bytes = std::fs::read(&adapter).unwrap();
        let last = bytes.last_mut().unwrap();
        *last ^= 0x5a;
        std::fs::write(&adapter, bytes).unwrap();
        let second = ChromaLoadReceipt::capture(route.provider, &load).unwrap();
        let second_contract = contract_from_receipt(route.provider, &load, &second);
        let second_identity = second.adapter_overlay_identity().unwrap();
        assert_ne!(first_identity, second_identity);

        let mut exact = context(&second_contract, 1);
        exact.overlay = Some(second_identity);
        assert!(
            validate_context(route.provider, &second_contract, &exact, Some(Quant::Q4)).is_ok()
        );

        let mut crossed = exact.clone();
        crossed.overlay = Some(first_identity);
        assert!(
            validate_context(route.provider, &second_contract, &crossed, Some(Quant::Q4)).is_err()
        );
        crossed.overlay = Some("lora".into());
        assert!(
            validate_context(route.provider, &second_contract, &crossed, Some(Quant::Q4)).is_err()
        );
    }

    #[test]
    fn pid_receipt_binds_flux_student_tier_and_gemma_revision() {
        let tmp = tempfile::tempdir().unwrap();
        let route = ROUTES[2];
        let root = fixture_root(tmp.path(), route, "q4");
        let pid_root = tmp
            .path()
            .join("models--SceneWorks--pid-flux/snapshots")
            .join(PID_FLUX_REVISION);
        let student = pid_root.join("pid_flux_2k.safetensors");
        write_safetensors(&student, &[("student.weight", "BF16", &[2], 4)]);
        let gemma = tmp
            .path()
            .join("models--SceneWorks--gemma-2-2b-it/snapshots")
            .join(PID_GEMMA_REVISION);
        write_safetensors(
            &gemma.join("gemma-2-2b-it.safetensors"),
            &[("model.weight", "BF16", &[2], 4)],
        );
        std::fs::write(gemma.join("tokenizer.json"), b"{}").unwrap();
        let load = spec(root, route.provider).with_pid(
            WeightsSource::File(student),
            WeightsSource::Dir(gemma.clone()),
        );
        let receipt = ChromaLoadReceipt::capture(route.provider, &load).unwrap();
        let pid = receipt.pid.unwrap();
        assert_eq!(pid.tier, PidStudentTier::Res2k);
        assert_eq!(pid.projected_resident_bytes, 16);

        let mut crossed = load;
        crossed.pid.as_mut().unwrap().gemma = WeightsSource::Dir(gemma.join("wrong"));
        assert!(ChromaLoadReceipt::capture(route.provider, &crossed).is_err());
    }

    fn context(contract: &MemoryProviderContract, count: u32) -> MemoryRunContext {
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
            // sc-22731: the contract's own identity, so this helper follows the production contract
            // whether or not it publishes one.
            calibration_abi: contract
                .calibration
                .as_ref()
                .map_or(0, |identity| identity.abi),
            calibration_fingerprint: contract
                .calibration
                .as_ref()
                .map_or_else(String::new, |identity| identity.fingerprint.clone()),
            load_shape: contract.load_shape,
            geometry: gen_core::MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: count,
                frames: 1,
                reference_count: 0,
            },
            mode: MemoryMode::TextToImage,
            budget: MemoryBudget {
                total_bytes: u64::MAX,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "test".into(),
            has_reference: false,
            use_pid: false,
            has_phases: false,
            overlay: None,
        }
    }

    #[test]
    fn staged_execution_requires_the_exact_provider_owned_request_scope() {
        let provider = crate::CHROMA1_BASE_ID;
        let mut surface = gen_core::candle_memory_contract_surface_specs()
            .into_iter()
            .find(|surface| {
                surface.selector.tier == gen_core::MemoryContractSurfaceTier::Q4
                    && surface.selector.load_shape == LoadShape::DeferredMaterialization
            })
            .unwrap();
        surface.spec.resolved_route = Some(provider.into());
        let contract = crate::route_for(variant_for_provider(provider).unwrap())
            .weights_free_memory_contract(&surface.spec)
            .unwrap();
        let context = context(&contract, 1);
        let admission = AdmissionRegistry::new(provider);

        let mut bypass = GenerationRequest {
            width: 1024,
            height: 1024,
            count: 1,
            ..Default::default()
        };
        bypass.memory = contract.generation_memory(&context.selection);
        assert!(admission.consume_for_generate(&bypass).is_err());

        admission.approve(&context).unwrap();
        let mut handle = prepare_bound_execution(
            provider,
            Device::Cpu,
            &contract,
            &context,
            admission.clone(),
        )
        .unwrap()
        .unwrap();
        let mut request = GenerationRequest {
            width: 1024,
            height: 1024,
            count: 1,
            ..Default::default()
        };
        handle.apply_to_request(&mut request).unwrap();

        let copied = GenerationRequest { ..request.clone() };
        assert!(admission.consume_for_generate(&copied).is_err());
        admission.consume_for_generate(&request).unwrap();
        assert!(admission.consume_for_generate(&request).is_err());
        handle.finish(MemoryRunOutcome::Complete).unwrap();

        // Also verify `ChromaGenerator::generate_planned_with_memory_execution` enforces
        // `consume_for_generate` even when `observer.is_some()`.
        let temp = tempfile::tempdir().unwrap();
        let route = ROUTES[1];
        let root = fixture_root(temp.path(), route, "q4");
        let load = spec(root, route.provider);
        let generator = crate::load_base(&load).unwrap();
        let contract = generator.memory_strategy_contract().unwrap().clone();
        let run = super::tests::context(&contract, 1);
        assert_eq!(
            generator.memory_strategy_safety_check(&run),
            MemorySafetyDecision::Accept
        );
        let mut req = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 1024,
            height: 1024,
            count: 1,
            steps: Some(4),
            ..Default::default()
        };
        let mut handle = generator
            .prepare_memory_execution(&req, &run, None)
            .unwrap()
            .unwrap();
        let plan = crate::compile_trajectory_for(crate::ChromaVariant::Base, &req)
            .unwrap()
            .bind_load(&load);
        handle.apply_to_request(&mut req).unwrap();
        let unsealed_copy = req.clone();
        let copy_err = {
            let mut observer = handle.execution().observer();
            generator.generate_planned_with_memory_execution(
                &unsealed_copy,
                &plan,
                Some(handle.execution()),
                Some(&mut observer),
                &mut |_| {},
            )
        }
        .unwrap_err()
        .to_string();
        assert!(
            copy_err.contains("request changed or admission was already consumed"),
            "generate_planned_with_memory_execution must reject an unsealed copy, got: {copy_err}"
        );
    }

    #[test]
    fn complete_cancel_error_and_panic_drop_all_release_the_admission() {
        let provider = crate::CHROMA1_BASE_ID;
        let mut surface = gen_core::candle_memory_contract_surface_specs()
            .into_iter()
            .find(|surface| {
                surface.selector.tier == gen_core::MemoryContractSurfaceTier::Q4
                    && surface.selector.load_shape == LoadShape::DeferredMaterialization
            })
            .unwrap();
        surface.spec.resolved_route = Some(provider.into());
        let contract = crate::route_for(variant_for_provider(provider).unwrap())
            .weights_free_memory_contract(&surface.spec)
            .unwrap();
        let run = context(&contract, 1);
        let admission = AdmissionRegistry::new(provider);

        for outcome in [
            MemoryRunOutcome::Complete,
            MemoryRunOutcome::Canceled,
            MemoryRunOutcome::Error {
                message: "expected".into(),
            },
        ] {
            admission.approve(&run).unwrap();
            let mut handle =
                prepare_bound_execution(provider, Device::Cpu, &contract, &run, admission.clone())
                    .unwrap()
                    .unwrap();
            handle.finish(outcome).unwrap();
        }

        admission.approve(&run).unwrap();
        let handle =
            prepare_bound_execution(provider, Device::Cpu, &contract, &run, admission.clone())
                .unwrap()
                .unwrap();
        drop(handle);
        admission.approve(&run).unwrap();
        let mut replacement =
            prepare_bound_execution(provider, Device::Cpu, &contract, &run, admission)
                .unwrap()
                .unwrap();
        replacement.finish(MemoryRunOutcome::Complete).unwrap();
    }

    #[test]
    fn request_binding_seals_prompt_sampling_seed_schedule_cfg_and_preview() {
        let baseline = GenerationRequest {
            prompt: "baseline".into(),
            negative_prompt: Some("negative".into()),
            width: 1024,
            height: 1024,
            count: 1,
            seed: Some(42),
            steps: Some(40),
            true_cfg: Some(3.0),
            sampler: Some("euler".into()),
            scheduler: Some("beta".into()),
            scheduler_shift: Some(1.25),
            ..Default::default()
        };
        let sealed = RequestBinding::from_request(&baseline);
        let mut crossed = baseline.clone();
        crossed.prompt.push_str(" changed");
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.negative_prompt = None;
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.seed = Some(43);
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.steps = Some(39);
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.true_cfg = Some(2.5);
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.sampler = Some("heun".into());
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.scheduler = Some("simple".into());
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline.clone();
        crossed.scheduler_shift = Some(1.5);
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
        let mut crossed = baseline;
        crossed.preview = gen_core::PreviewSink::new(|_| {});
        assert_ne!(sealed, RequestBinding::from_request(&crossed));
    }

    #[test]
    fn registry_admission_requires_the_sealed_contract_and_prepared_inventory() {
        let temp = tempfile::tempdir().unwrap();
        let route = ROUTES[1];
        let root = fixture_root(temp.path(), route, "q4");
        let mut load = spec(root.clone(), route.provider);
        let pins = recursive_artifact_files(&root)
            .unwrap()
            .into_iter()
            .map(gen_core::PinnedWeightsFile::pin)
            .collect::<gen_core::Result<Vec<_>>>()
            .unwrap();
        load.prepare_with_file_pins(pins).unwrap();
        let contract = provider_contract(route.provider, &load).unwrap();
        let run = context(&contract, 1);
        assert_eq!(
            registered_safety_check(&load, &contract, &run),
            MemorySafetyDecision::Accept
        );

        let mut forged = contract.clone();
        forged.asset_facts.base_bytes = forged.asset_facts.base_bytes.saturating_add(1);
        assert!(matches!(
            registered_safety_check(&load, &forged, &run),
            MemorySafetyDecision::Reject { .. }
        ));

        std::fs::write(
            root.join("transformer/config.json"),
            b"{\"quantization\":{\"bits\":4,\"group_size\":64},\"changed\":true}",
        )
        .unwrap();
        assert!(matches!(
            registered_safety_check(&load, &contract, &run),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn only_resident_and_staged_are_published_and_route_axes_are_exact() {
        for provider in [
            crate::CHROMA1_HD_ID,
            crate::CHROMA1_BASE_ID,
            crate::CHROMA1_FLASH_ID,
        ] {
            let mut surface = gen_core::candle_memory_contract_surface_specs()
                .into_iter()
                .find(|surface| {
                    surface.selector.tier == gen_core::MemoryContractSurfaceTier::Q4
                        && surface.selector.load_shape == LoadShape::DeferredMaterialization
                })
                .unwrap();
            surface.spec.resolved_route = Some(provider.into());
            let contract = crate::route_for(variant_for_provider(provider).unwrap())
                .weights_free_memory_contract(&surface.spec)
                .unwrap();
            assert!(contract.calibration.is_none());
            for strategy in MemoryStrategy::ALL {
                let support = &contract.capability(strategy).unwrap().support;
                assert_eq!(
                    matches!(support, MemoryStrategySupport::Implemented),
                    matches!(
                        strategy,
                        MemoryStrategy::Resident
                            | MemoryStrategy::StagedResidency
                            | MemoryStrategy::BoundedDecode
                            | MemoryStrategy::BoundedAttention
                            | MemoryStrategy::BoundedTransformerResidency
                    )
                );
            }
            for count in [1, 2, 4] {
                assert!(validate_context(
                    provider,
                    &contract,
                    &context(&contract, count),
                    Some(Quant::Q4)
                )
                .is_ok());
            }
            for &(width, height) in PUBLIC_GEOMETRIES {
                let mut exact = context(&contract, 1);
                exact.geometry.width = width;
                exact.geometry.height = height;
                assert!(validate_context(provider, &contract, &exact, Some(Quant::Q4)).is_ok());
            }
            for (width, height) in [(1280, 1280), (720, 720), (1024, 768)] {
                let mut crossed = context(&contract, 1);
                crossed.geometry.width = width;
                crossed.geometry.height = height;
                assert!(validate_context(provider, &contract, &crossed, Some(Quant::Q4)).is_err());
            }
            for count in [0, 3, 5] {
                assert!(validate_context(
                    provider,
                    &contract,
                    &context(&contract, count),
                    Some(Quant::Q4)
                )
                .is_err());
            }
            let mut alias = context(&contract, 1);
            alias.mode = MemoryMode::Other("style_variations".into());
            assert!(validate_context(provider, &contract, &alias, Some(Quant::Q4)).is_err());
            let mut crossed = context(&contract, 1);
            crossed.selection.tier.quant = Some(Quant::Q8);
            assert!(validate_context(provider, &contract, &crossed, Some(Quant::Q4)).is_err());
        }
    }

    #[test]
    fn resident_preserve_load_defaults_accepts_domains_and_calibration_and_failed_plan_never_leaks_token(
    ) {
        let provider = crate::CHROMA1_BASE_ID;
        let mut surface = gen_core::candle_memory_contract_surface_specs()
            .into_iter()
            .find(|surface| {
                surface.selector.tier == gen_core::MemoryContractSurfaceTier::Q4
                    && surface.selector.load_shape == LoadShape::DeferredMaterialization
            })
            .unwrap();
        surface.spec.resolved_route = Some(provider.into());
        let contract = crate::route_for(variant_for_provider(provider).unwrap())
            .weights_free_memory_contract(&surface.spec)
            .unwrap();

        let mut resident_ctx = context(&contract, 1);
        resident_ctx.selection = contract
            .representative_selection(MemoryStrategy::Resident, resident_ctx.selection.tier, false)
            .unwrap();
        assert!(contract
            .generation_memory(&resident_ctx.selection)
            .is_none());

        let admission = AdmissionRegistry::new(provider);
        let mut domains_and_fault = GenerationMemory {
            graph_eval_cadence: Some(gen_core::GraphEvalCadence::new(2).unwrap()),
            ffn_chunk: Some(gen_core::FfnChunk::new(4).unwrap()),
            cfg_batching: Some(gen_core::CfgBatching::Sequential),
            prefix_kv_cache: Some(gen_core::PrefixKvCacheMode::Cached),
            ..Default::default()
        };
        domains_and_fault.authorize_calibration_fault(gen_core::MemoryPhase::Denoise);

        // Standalone request (state.active == None) carrying only execution_domains + calibration
        // controls is not ladder-constrained and must pass `consume_for_generate`, whereas setting
        // any ladder field (including `transformer_window_component`) must be rejected.
        let standalone_req = GenerationRequest {
            width: 1024,
            height: 1024,
            count: 1,
            memory: Some(domains_and_fault),
            ..Default::default()
        };
        admission
            .consume_for_generate(&standalone_req)
            .expect("execution_domains/calibration-only request has no ladder constraint");

        let ladder_bypass = GenerationRequest {
            memory: Some(GenerationMemory {
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                ..Default::default()
            }),
            ..standalone_req.clone()
        };
        assert!(
            admission.consume_for_generate(&ladder_bypass).is_err(),
            "a request setting transformer_window_component without active admission must fail"
        );

        // Active Resident PreserveLoadDefaults admission accepts execution_domains + calibration.
        admission.approve(&resident_ctx).unwrap();
        let mut handle = prepare_bound_execution(
            provider,
            Device::Cpu,
            &contract,
            &resident_ctx,
            admission.clone(),
        )
        .unwrap()
        .unwrap();
        let mut admitted_req = standalone_req;
        handle.apply_to_request(&mut admitted_req).unwrap();
        assert_eq!(admitted_req.memory, Some(domains_and_fault));
        admission.consume_for_generate(&admitted_req).unwrap();
        handle.finish(MemoryRunOutcome::Complete).unwrap();

        // A failing plan construction (e.g. unimplemented strategy in contract) must not leak
        // `state.active`; a subsequent valid `prepare_bound_execution` must succeed.
        let mut invalid_ctx = resident_ctx.clone();
        invalid_ctx.selection.strategy = MemoryStrategy::BoundedDecode;
        assert!(prepare_bound_execution(
            provider,
            Device::Cpu,
            &contract,
            &invalid_ctx,
            admission.clone(),
        )
        .is_err());

        admission.approve(&resident_ctx).unwrap();
        let mut recovered =
            prepare_bound_execution(provider, Device::Cpu, &contract, &resident_ctx, admission)
                .unwrap()
                .expect("subsequent valid prepare_bound_execution must succeed after plan failure");
        recovered.finish(MemoryRunOutcome::Complete).unwrap();
    }
}

#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    /// sc-27307: every production calibration fingerprint this lane publishes, pinned byte for byte
    /// before the spelling moved into a `MemoryFingerprintTable`.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        for (provider_id, route) in [
            (crate::CHROMA1_HD_ID, "chroma1-hd"),
            (crate::CHROMA1_BASE_ID, "chroma1-base"),
            (crate::CHROMA1_FLASH_ID, "chroma1-flash"),
        ] {
            for (quant, tier) in [
                (None, "bf16"),
                (Some(Quant::Q4), "q4"),
                (Some(Quant::Q8), "q8"),
            ] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, quant).as_deref(),
                    Some(
                        format!("{route}-{tier}-cuda-request-scoped-staged-residency-v1").as_str()
                    )
                );
            }
            for quant in [Quant::Nvfp4, Quant::Fp8Rowwise] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, Some(quant)),
                    None
                );
            }
        }
        assert_eq!(
            production_calibration_fingerprint("chroma1_unknown", None),
            None
        );
    }
}
