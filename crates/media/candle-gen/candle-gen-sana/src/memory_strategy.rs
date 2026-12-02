//! Request-authoritative Candle/CUDA memory contract for dense SANA Base and Sprint.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::snapshot_inventory::hex_lower;
use candle_gen::gen_core::{
    self, GenerationMemory, GenerationRequest, LoadSpec, MemoryAssetFacts, MemoryComponentKind,
    MemoryComponentResidency, MemoryFormulaVariable, MemoryGeometry, MemoryMode, MemoryNumericTier,
    MemoryPrerequisiteScope, MemoryProviderContract, MemoryRequestScope, MemoryResidentComponent,
    MemoryRunContext, MemoryRunHandle, MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport,
    Precision, PreparedMemoryExecution, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RoutePrerequisiteEdge,
    RoutePrerequisiteEmission, RouteStagedResidencyMode, RouteSynchronizedPhaseRelease,
    RouteWindowOverlayPolicy, RouteWindowSequentialOffload, TransformerComponent, WeightsSource,
};
#[cfg(test)]
use candle_gen::gen_core::{MemoryFormulaKind, MemoryPhase};
use sha2::{Digest, Sha256};

pub const BASE_REPOSITORY: &str = "Efficient-Large-Model/Sana_1600M_1024px_diffusers";
pub const BASE_REVISION: &str = "ac0da2ff55fbe434795be0dce883042e4d49e2fc";
pub const SPRINT_REPOSITORY: &str = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers";
pub const SPRINT_REVISION: &str = "19683c58b7ea290e55cedd8950ae1d86ada7ef96";
pub const REQUEST_EVIDENCE_REVISION: &str = "sana-candle-dense-request-contract-v1";
// The released DC-AE bounded-decode domain is 192 px with one 48 px blend cell.
// Candle executes this exact singleton through `DcAeDecoder::decode_with`; unlike MLX it does
// not expose the larger measured menu, so publishing any additional edge here would advertise an
// unsupported request shape.
pub const DECODE_TILE_EDGE: u32 = 192;
pub const DECODE_OVERLAP: u32 = 48;
pub const ATTENTION_CHUNK_SIZES: &[u32] = &[4_194_304, 2_097_152, 1_048_576];
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 5, 10];
pub const TRANSFORMER_BLOCKS: u32 = 20;
pub const PHYSICAL_RECEIPT_PREFIX: &str = "sana.candle.dense.physical.sha256:";

const BASE_FILES: &[&str] = &[
    ".gitattributes",
    "LICENSE",
    "README.md",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "text_encoder/model.fp16-00001-of-00002.safetensors",
    "text_encoder/model.fp16-00002-of-00002.safetensors",
    "text_encoder/model.safetensors.index.fp16.json",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer.model",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.fp16.safetensors",
    "transformer/diffusion_pytorch_model.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
];

const SPRINT_FILES: &[&str] = &[
    ".gitattributes",
    "LICENSE",
    "README.md",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer.model",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SanaVariant {
    Base,
    Sprint,
}

impl SanaVariant {
    pub const fn provider_id(self) -> &'static str {
        match self {
            Self::Base => crate::MODEL_ID,
            Self::Sprint => crate::SPRINT_MODEL_ID,
        }
    }
    pub const fn repository(self) -> &'static str {
        match self {
            Self::Base => BASE_REPOSITORY,
            Self::Sprint => SPRINT_REPOSITORY,
        }
    }
    pub const fn revision(self) -> &'static str {
        match self {
            Self::Base => BASE_REVISION,
            Self::Sprint => SPRINT_REVISION,
        }
    }
    const fn inventory(self) -> &'static [&'static str] {
        match self {
            Self::Base => BASE_FILES,
            Self::Sprint => SPRINT_FILES,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SanaLoadSeal {
    variant: SanaVariant,
    root: PathBuf,
    paths: Vec<PathBuf>,
    files: Vec<gen_core::PinnedWeightsFile>,
    contract: MemoryProviderContract,
}

impl SanaLoadSeal {
    fn capture_facts(
        variant: SanaVariant,
        spec: &LoadSpec,
    ) -> gen_core::Result<(
        PathBuf,
        Vec<PathBuf>,
        Vec<gen_core::PinnedWeightsFile>,
        RouteMemoryRuntimeFacts,
    )> {
        validate_load_spec(variant, spec)?;
        let WeightsSource::Dir(root) = &spec.weights else {
            unreachable!()
        };
        validate_immutable_root(variant, root)?;
        let paths = exact_inventory(variant, root)?;
        validate_loader_tensor_formats(variant, root)?;
        let files = paths
            .iter()
            .map(gen_core::PinnedWeightsFile::pin)
            .collect::<gen_core::Result<Vec<_>>>()?;
        let (conditioning, transformer, decoder) = selected_component_bytes(variant, root)?;
        let mut assembly = Sha256::new();
        assembly.update(variant.repository().as_bytes());
        assembly.update(variant.revision().as_bytes());
        assembly.update(match variant {
            SanaVariant::Base => b"true-cfg-negative-prompt" as &[u8],
            SanaVariant::Sprint => b"cfg-free-embedded-guidance" as &[u8],
        });
        for pin in &files {
            assembly.update(pin.loader_path().to_string_lossy().as_bytes());
            assembly.update(pin.content_or_identity_digest());
        }
        let receipt_id = format!(
            "{PHYSICAL_RECEIPT_PREFIX}{}",
            hex_lower(&assembly.finalize())
        );
        let resident_components = if transformer == 0 {
            Vec::new()
        } else {
            vec![MemoryResidentComponent {
                id: receipt_id,
                kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
                resident_bytes: transformer,
                bounded_by: Some(MemoryStrategy::StagedResidency),
                residency: MemoryComponentResidency::WholeRender,
            }]
        };
        let runtime = RouteMemoryRuntimeFacts {
            asset_facts: MemoryAssetFacts {
                base_bytes: conditioning
                    .saturating_add(transformer)
                    .saturating_add(decoder),
                conditioning_bytes: conditioning,
                transformer_bytes: transformer,
                decoder_bytes: decoder,
                overlay_bytes: 0,
            },
            resident_components,
            replace_resident_components: true,
            include_overlay_variable: None,
            calibration_override: None,
            streamable_override: None,
            phase_facts_override: None,
            architecture_facts_override: Some(architecture_facts_from_snapshot(
                variant.provider_id(),
                root,
                spec,
            )),
            resolved_quant_override: None,
        };
        Ok((std::path::absolute(root)?, paths, files, runtime))
    }

    pub fn capture(variant: SanaVariant, spec: &LoadSpec) -> gen_core::Result<Self> {
        let (root, paths, files, runtime) = Self::capture_facts(variant, spec)?;
        let contract = crate::model::route_for_id(variant.provider_id())?
            .derive_memory_contract_with_overrides(
                spec,
                RouteMemoryDerivationMode::Production,
                runtime,
            )?;
        let seal = Self {
            variant,
            root,
            paths,
            files,
            contract,
        };
        seal.ensure_unchanged()?;
        Ok(seal)
    }

    pub fn contract(&self) -> &MemoryProviderContract {
        &self.contract
    }

    pub fn ensure_unchanged(&self) -> gen_core::Result<()> {
        let current = exact_inventory(self.variant, &self.root)?;
        if current != self.paths {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: immutable snapshot inventory changed after admission",
                self.variant.provider_id()
            )));
        }
        for pin in &self.files {
            pin.verify_unchanged()?;
        }
        validate_loader_tensor_formats(self.variant, &self.root)
    }
}

fn validate_load_spec(variant: SanaVariant, spec: &LoadSpec) -> gen_core::Result<()> {
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: requires an immutable snapshot directory",
            variant.provider_id()
        )));
    }
    if spec.precision != Precision::Bf16 || spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: Candle supports only the dense physical tier (precision=Bf16 sentinel, quant=None)",
            variant.provider_id()
        )));
    }
    if !spec.adapters.is_empty()
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: does not accept external components or adapters",
            variant.provider_id()
        )));
    }
    Ok(())
}

fn validate_immutable_root(variant: SanaVariant, root: &Path) -> gen_core::Result<()> {
    let parts = std::path::absolute(root)?
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let marker = format!("models--{}", variant.repository().replace('/', "--"));
    let app = variant.repository().replace('/', "__");
    let name = variant.repository().rsplit('/').next().unwrap_or_default();
    let revision = variant.revision();
    let valid = parts
        .windows(3)
        .any(|w| w == [marker.as_str(), "snapshots", revision])
        || parts.windows(2).any(|w| w == [app.as_str(), revision])
        || parts.windows(2).any(|w| w == [name, revision]);
    if valid {
        Ok(())
    } else {
        Err(gen_core::Error::Unsupported(format!(
            "{}: source must be exact immutable {}@{}",
            variant.provider_id(),
            variant.repository(),
            revision
        )))
    }
}

/// The shared snapshot-inventory policy (sc-27253). No marker refusal: the exact-inventory set
/// comparison already fails a stray partial-download file as an extra entry.
fn collect_files(root: &Path, out: &mut Vec<PathBuf>) -> gen_core::Result<()> {
    out.extend(gen_core::snapshot_inventory::collect_regular_files(
        "sana",
        root,
        gen_core::snapshot_inventory::InventoryPolicy::STRUCTURAL,
    )?);
    Ok(())
}

fn exact_inventory(variant: SanaVariant, root: &Path) -> gen_core::Result<Vec<PathBuf>> {
    let root = std::path::absolute(root)?;
    let mut paths = Vec::new();
    collect_files(&root, &mut paths)?;
    paths.sort();
    let actual = paths
        .iter()
        .map(|path| {
            path.strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect::<BTreeSet<_>>();
    let expected = variant
        .inventory()
        .iter()
        .map(|value| (*value).to_owned())
        .collect::<BTreeSet<_>>();
    if actual != expected {
        let missing = expected.difference(&actual).cloned().collect::<Vec<_>>();
        let extra = actual.difference(&expected).cloned().collect::<Vec<_>>();
        return Err(gen_core::Error::Unsupported(format!(
            "{}: snapshot inventory differs from {}@{}; missing={missing:?} extra={extra:?}",
            variant.provider_id(),
            variant.repository(),
            variant.revision()
        )));
    }
    Ok(paths)
}

fn validate_component_dtype(
    path: &Path,
    label: &str,
    allowed: &[gen_core::weightsmeta::Dtype],
) -> gen_core::Result<u64> {
    let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
    if headers.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "SANA {label} tensor inventory is empty"
        )));
    }
    let mut runtime = 0_u64;
    for header in headers {
        if !allowed.contains(&header.dtype) {
            return Err(gen_core::Error::Unsupported(format!(
                "SANA {label} tensor {} has forbidden physical dtype {:?}",
                header.name, header.dtype
            )));
        }
        let elements = header
            .shape
            .iter()
            .try_fold(1_u64, |n, dim| n.checked_mul(*dim as u64))
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!("SANA {label} tensor shape overflows"))
            })?;
        runtime = runtime.saturating_add(elements.saturating_mul(4));
    }
    Ok(runtime)
}

fn selected_component_bytes(
    variant: SanaVariant,
    root: &Path,
) -> gen_core::Result<(u64, u64, u64)> {
    let te = crate::pipeline::resolve_component_files(&root.join("text_encoder"))?;
    let transformer = crate::pipeline::resolve_component_files(&root.join("transformer"))?;
    let vae = crate::pipeline::resolve_component_files(&root.join("vae"))?;
    let te_bytes = te.iter().try_fold(0_u64, |sum, file| {
        validate_component_dtype(file, "text encoder", &[gen_core::weightsmeta::Dtype::BF16])
            .map(|n| sum.saturating_add(n))
    })?;
    let trunk_dtype = match variant {
        SanaVariant::Base => &[gen_core::weightsmeta::Dtype::F32][..],
        SanaVariant::Sprint => &[gen_core::weightsmeta::Dtype::BF16][..],
    };
    let transformer_bytes = transformer.iter().try_fold(0_u64, |sum, file| {
        validate_component_dtype(file, "transformer", trunk_dtype).map(|n| sum.saturating_add(n))
    })?;
    let vae_bytes = vae.iter().try_fold(0_u64, |sum, file| {
        validate_component_dtype(file, "VAE", &[gen_core::weightsmeta::Dtype::F32])
            .map(|n| sum.saturating_add(n))
    })?;
    Ok((te_bytes, transformer_bytes, vae_bytes))
}

fn validate_loader_tensor_formats(variant: SanaVariant, root: &Path) -> gen_core::Result<()> {
    selected_component_bytes(variant, root).map(|_| ())
}

const SANA_DECODE_TILE_EDGES: &[u32] = &[DECODE_TILE_EDGE];
const SANA_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const SANA_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const SANA_PREREQUISITES: &[RoutePrerequisiteEdge] = &[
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
        emission: RoutePrerequisiteEmission::WhenStrategyImplemented,
    },
];
const SANA_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];

/// Route-level memory contract specification for `sana_1600m` / `sana_sprint_1600m`.
pub(crate) fn memory_contract_spec(variant: SanaVariant) -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::CANDLE_STREAMABLE,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: SANA_DECODE_TILE_EDGES,
            overlaps: SANA_DECODE_OVERLAPS,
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
            components: SANA_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: SANA_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AlwaysComponentPhaseEnvelope,
            base_variables: SANA_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "sana-candle-dense-{route}-weights-free-conformance-v1",
                route_label: route_label(variant),
                pins: &[],
            },
            production_default: RouteCalibrationSource::Template {
                template: "sana-candle-dense-{route}-full-ladder-v1",
                route_label: route_label(variant),
                pins: &[],
            },
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: true,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: false,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

pub(crate) fn runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let variant = match provider_id {
        crate::MODEL_ID => SanaVariant::Base,
        crate::SPRINT_MODEL_ID => SanaVariant::Sprint,
        _ => {
            return Err(gen_core::Error::Unsupported(format!(
                "unknown SANA provider '{provider_id}'"
            )))
        }
    };
    SanaLoadSeal::capture_facts(variant, spec).map(|(_, _, _, runtime)| runtime)
}

/// The route label the identity strings carry.
const fn route_label(variant: SanaVariant) -> &'static str {
    match variant {
        SanaVariant::Base => "base",
        SanaVariant::Sprint => "sprint",
    }
}

/// The PRODUCTION calibration identity of one Candle SANA route (sc-22731, epic sc-22723 E1/E4):
/// `sana-candle-dense-{base|sprint}-full-ladder-v1`, the strings the SceneWorks manifest declares.
/// The lane loads exactly one tier (`validate_load_spec` refuses `quantize = Some(_)`), so the
/// tier is spelled `dense` rather than carried as an axis.
#[cfg(test)]
pub fn production_calibration_fingerprint(variant: SanaVariant) -> String {
    format!("sana-candle-dense-{}-full-ladder-v1", route_label(variant))
}

/// The weights-free registry-conformance identity: the same route in a namespace that can never
/// collide with [`production_calibration_fingerprint`], so a fixture contract can never be mistaken
/// for measured evidence of the load it describes.
#[cfg(test)]
pub fn weights_free_calibration_fingerprint(variant: SanaVariant) -> String {
    format!(
        "sana-candle-dense-{}-weights-free-conformance-v1",
        route_label(variant)
    )
}

/// Activation dtype the loaded SANA pipeline computes in. `pipeline.rs` coerces the trunk, the
/// DC-AE and the gemma-2-2b-it caption encoder to `DType::F32` on load — the parity precision and
/// the dense-GEMM-safe path — so this is the provider's real activation width.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::F32;

fn architecture_facts_from_snapshot(
    provider_id: &str,
    _root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    /// The config fields are `i32`; a negative or zero value is not an axis.
    fn declared_i32(value: i32) -> Option<u32> {
        usize::try_from(value).ok().and_then(af::declared)
    }

    // The profile's snapshot guard has already resolved a pipeline; `provider_id` is one of this
    // crate's two variant ids.
    let dit = if provider_id == SanaVariant::Sprint.provider_id() {
        crate::config::SanaTransformerConfig::sana_sprint_1600m()
    } else {
        crate::config::SanaTransformerConfig::sana_1600m()
    };
    let dc_ae = crate::config::DcAeConfig::sana_f32c32();
    gen_core::MemoryArchitectureFacts {
        attention_heads: declared_i32(dit.num_attention_heads),
        head_dim: declared_i32(dit.attention_head_dim),
        transformer_blocks: declared_i32(dit.num_layers),
        // SANA patchifies 1x1: the DC-AE has already compressed x32, so the trunk takes the latent
        // grid as-is.
        patch_size: declared_i32(dit.patch_size),
        latent_channels: declared_i32(dc_ae.latent_channels),
        vae_spatial_scale: declared_i32(dc_ae.spatial_compression()),
        // Structurally absent: the DC-AE is an image autoencoder with no frames-per-latent axis.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
    }
}

pub fn resolved_numeric_tier() -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    }
}

fn supported_route(context: &MemoryRunContext) -> bool {
    !context.use_pid
        && context.overlay.is_none()
        && context.geometry.batch >= 1
        && context.geometry.frames == 1
        && matches!(
            (
                context.mode.clone(),
                context.geometry.reference_count,
                context.has_reference
            ),
            (MemoryMode::TextToImage, 0, false) | (MemoryMode::ImageToImage, 1, true)
        )
}

pub fn validate_context(seal: &SanaLoadSeal, context: &MemoryRunContext) -> gen_core::Result<()> {
    seal.ensure_unchanged()?;
    validate_context_axes(seal.contract(), context)
}

/// Every route/tier/evidence axis check the sealed admission runs, minus the on-disk snapshot
/// re-verification. Split out so the weights-free registry seam runs the *same* admission logic
/// against a fixture contract instead of a parallel, weaker reimplementation.
fn validate_context_axes(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    if let MemorySafetyDecision::Reject { reason } = gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(resolved_numeric_tier()),
        None,
    ) {
        return Err(gen_core::Error::Unsupported(reason));
    }
    if !supported_route(context) {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: only exact T2I/ref0 and I2I/ref1 routes are admitted",
            contract.provider_id
        )));
    }
    if context.evidence_revision != REQUEST_EVIDENCE_REVISION {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: request evidence {} does not match {}",
            contract.provider_id, context.evidence_revision, REQUEST_EVIDENCE_REVISION
        )));
    }
    if context.has_phases && context.mode != MemoryMode::ImageToImage {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: a Hires final-pass context must be I2I/ref1",
            contract.provider_id
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Binding {
    address: usize,
    geometry: MemoryGeometry,
    memory: Option<GenerationMemory>,
    use_pid: bool,
    public_identity: [u8; 32],
}
impl Binding {
    fn new(req: &GenerationRequest) -> Self {
        let mut digest = Sha256::new();
        for bytes in [
            req.prompt.as_bytes(),
            req.negative_prompt
                .as_deref()
                .unwrap_or_default()
                .as_bytes(),
            req.sampler.as_deref().unwrap_or_default().as_bytes(),
            req.scheduler.as_deref().unwrap_or_default().as_bytes(),
            req.guidance_method
                .as_deref()
                .unwrap_or_default()
                .as_bytes(),
        ] {
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
        }
        for value in [
            req.width as u64,
            req.height as u64,
            req.count as u64,
            req.frames.unwrap_or(1) as u64,
            req.seed.unwrap_or_default(),
            req.steps.unwrap_or_default() as u64,
            req.guidance.map(f32::to_bits).unwrap_or_default() as u64,
            req.true_cfg.map(f32::to_bits).unwrap_or_default() as u64,
            req.scheduler_shift.map(f32::to_bits).unwrap_or_default() as u64,
            req.strength.map(f32::to_bits).unwrap_or_default() as u64,
        ] {
            digest.update(value.to_le_bytes());
        }
        for conditioning in &req.conditioning {
            if let gen_core::Conditioning::Reference { image, strength } = conditioning {
                digest.update(b"reference");
                digest.update(image.width.to_le_bytes());
                digest.update(image.height.to_le_bytes());
                digest.update((image.pixels.len() as u64).to_le_bytes());
                digest.update(&image.pixels);
                digest.update(strength.map(f32::to_bits).unwrap_or_default().to_le_bytes());
            } else {
                digest.update(format!("{conditioning:?}").as_bytes());
            }
        }
        Self {
            address: std::ptr::from_ref(req).addr(),
            geometry: MemoryGeometry {
                width: req.width,
                height: req.height,
                batch: req.count,
                frames: req.frames.unwrap_or(1),
                reference_count: req.memory_reference_count(),
            },
            memory: req.memory,
            use_pid: req.use_pid(),
            public_identity: digest.finalize().into(),
        }
    }
}
struct Active {
    token: u64,
    context: MemoryRunContext,
    expected: Option<GenerationMemory>,
    binding: Option<Binding>,
    consumed: bool,
}
#[derive(Default)]
struct AdmissionState {
    next: u64,
    approved: Option<MemoryRunContext>,
    active: Option<Active>,
}
#[derive(Clone)]
pub struct AdmissionRegistry {
    provider_id: &'static str,
    state: Arc<Mutex<AdmissionState>>,
}
fn same_ladder(lhs: Option<GenerationMemory>, rhs: Option<GenerationMemory>) -> bool {
    let normalize = |m: GenerationMemory| GenerationMemory {
        stage_residency: m.stage_residency,
        tile_vae_decode: m.tile_vae_decode,
        decode_tile_edge: m.decode_tile_edge,
        decode_overlap: m.decode_overlap,
        chunk_attention: m.chunk_attention,
        attention_chunk_size: m.attention_chunk_size,
        stream_transformer_blocks: m.stream_transformer_blocks,
        transformer_window_size: m.transformer_window_size,
        ..GenerationMemory::default()
    };
    lhs.map(normalize) == rhs.map(normalize)
}

impl AdmissionRegistry {
    pub fn new(provider_id: &'static str) -> Self {
        Self {
            provider_id,
            state: Arc::new(Mutex::new(AdmissionState::default())),
        }
    }
    pub fn approve(&self, context: &MemoryRunContext) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: another request is active",
                self.provider_id
            )));
        }
        state.approved = Some(context.clone());
        Ok(())
    }
    pub fn clear(&self) {
        candle_gen::lock_recover(&self.state).approved = None;
    }
    fn begin_inner(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
        require_pre_approved: bool,
    ) -> gen_core::Result<u64> {
        let mut state = candle_gen::lock_recover(&self.state);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: another request scope is active",
                self.provider_id
            )));
        }
        if contract.provider_id != self.provider_id {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: crossed or changed safety context",
                self.provider_id
            )));
        }
        match state.approved.take() {
            Some(approved) if approved != *context => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: crossed or changed safety context",
                    self.provider_id
                )));
            }
            None if require_pre_approved => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: request skipped safety approval",
                    self.provider_id
                )));
            }
            _ => {}
        }
        state.next = state.next.wrapping_add(1).max(1);
        let token = state.next;
        state.active = Some(Active {
            token,
            context: context.clone(),
            expected: contract.generation_memory(&context.selection),
            binding: None,
            consumed: false,
        });
        Ok(token)
    }
    fn begin(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> gen_core::Result<u64> {
        self.begin_inner(contract, context, true)
    }
    fn begin_execution(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> gen_core::Result<u64> {
        self.begin_inner(contract, context, false)
    }
    fn configure(&self, token: u64, request: &GenerationRequest) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        let active = state.active.as_mut().ok_or_else(|| {
            gen_core::Error::Unsupported(format!("{}: inactive request scope", self.provider_id))
        })?;
        let binding = Binding::new(request);
        if active.token != token
            || active.binding.is_some()
            || binding.geometry != active.context.geometry
            || binding.memory != active.expected
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: stale or changed request",
                self.provider_id
            )));
        }
        active.binding = Some(binding);
        Ok(())
    }
    fn configure_execution(
        &self,
        token: u64,
        execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        let active = state.active.as_mut().ok_or_else(|| {
            gen_core::Error::Unsupported(format!("{}: inactive execution guard", self.provider_id))
        })?;
        let effective_memory = execution.effective_memory_for(request);
        let mut binding = Binding::new(request);
        binding.memory = effective_memory;
        if active.token != token
            || active.consumed
            || binding.geometry != active.context.geometry
            || !same_ladder(effective_memory, active.expected)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: stale or changed request",
                self.provider_id
            )));
        }
        active.binding = Some(binding);
        Ok(())
    }
    pub fn consume(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        let constrained = request
            .memory
            .is_some_and(|memory| memory != GenerationMemory::default());
        let Some(active) = state.active.as_mut() else {
            return if constrained {
                Err(gen_core::Error::Unsupported(format!(
                    "{}: constrained request lacks admission",
                    self.provider_id
                )))
            } else {
                Ok(())
            };
        };
        if active.binding.as_ref() != Some(&Binding::new(request)) || active.consumed {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request changed or was already consumed",
                self.provider_id
            )));
        }
        active.consumed = true;
        Ok(())
    }
    fn finish(&self, token: u64) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        if state
            .active
            .as_ref()
            .is_some_and(|active| active.token == token)
        {
            state.active = None;
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: stale request token",
                self.provider_id
            )))
        }
    }
    fn abandon(&self, token: u64) {
        let mut state = candle_gen::lock_recover(&self.state);
        if state
            .active
            .as_ref()
            .is_some_and(|active| active.token == token)
        {
            state.active = None;
        }
    }
}

pub(crate) fn decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |use_pid, edge, overlap| {
        if use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: PiD decode is unavailable for SANA"
            )));
        }
        candle_gen::request_scope::validate_r2_decode_domain(
            provider_id,
            &gen_core::DCAE_TILING_LAW,
            &[DECODE_TILE_EDGE],
            DECODE_OVERLAP,
            Some(edge),
            Some(overlap),
        )
    }
}

fn leak_provider_id(id: &str) -> &'static str {
    if id == crate::SPRINT_MODEL_ID {
        crate::SPRINT_MODEL_ID
    } else {
        crate::MODEL_ID
    }
}

fn legacy_scope(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    admission: AdmissionRegistry,
    token: u64,
) -> gen_core::Result<Box<dyn MemoryRequestScope>> {
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        provider_id,
        device.clone(),
        context.geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        TRANSFORMER_BLOCKS as usize,
        decode_validator(provider_id),
    )?;
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedAttention) {
        config.attention_chunk_size = Some(
            context
                .selection
                .parameters
                .attention_chunk_size
                .unwrap_or(ATTENTION_CHUNK_SIZES[0]),
        );
    }
    if contract.engages(
        context.selection.strategy,
        MemoryStrategy::BoundedTransformerResidency,
    ) {
        config.transformer_window = Some(
            context
                .selection
                .parameters
                .transformer_window_size
                .unwrap_or(1),
        );
    }
    let sync_device = device.clone();
    config.set_phase_leave_hook(move |_| {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
        )
        .map_err(gen_core::Error::from)
    });
    let admission_for_config = admission.clone();
    config.set_post_configure_hook(move |request| admission_for_config.configure(token, request));
    let admission_for_cleanup = admission;
    let core = candle_gen::request_scope::CandleRequestScopeCore::with_outcome_cleanup(
        config,
        move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
            )
            .map_err(gen_core::Error::from);
            let finish = admission_for_cleanup.finish(token);
            sync.and(finish)
        },
    );
    Ok(Box::new(core))
}

pub fn begin_request(
    seal: &SanaLoadSeal,
    admission: AdmissionRegistry,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    validate_context(seal, context)?;
    let token = admission.begin(seal.contract(), context)?;
    let provider_id = leak_provider_id(&seal.contract().provider_id);
    legacy_scope(
        provider_id,
        device,
        seal.contract(),
        context,
        admission,
        token,
    )
    .map(Some)
}

pub fn prepare_execution(
    seal: &SanaLoadSeal,
    admission: AdmissionRegistry,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    validate_context(seal, context)?;
    let token = admission.begin_execution(seal.contract(), context)?;
    let provider_id = leak_provider_id(&seal.contract().provider_id);
    prepare_bound_execution(
        provider_id,
        device,
        seal.contract(),
        context,
        admission,
        token,
    )
}

fn prepare_bound_execution(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    admission: AdmissionRegistry,
    token: u64,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let lifetimes = gen_core::ComponentLifetimes::from_residency_surface(
        &crate::model::route_for_id(provider_id)?.structure.residency,
    );
    let sync_device = device.clone();
    let admission_for_apply = admission.clone();
    let admission_for_cleanup = admission;
    candle_gen::request_scope::prepare_candle_execution_with_cleanup(
        MemorySafetyDecision::Accept,
        provider_id,
        device,
        contract,
        context,
        move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
            )
            .map_err(gen_core::Error::from);
            admission_for_cleanup.abandon(token);
            sync
        },
        move |plan| {
            Ok(plan
                .with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(TRANSFORMER_BLOCKS as usize)?
                .with_on_apply(move |execution, request| {
                    admission_for_apply.configure_execution(token, execution, request)
                }))
        },
    )
}

pub fn safety_check(
    seal: &SanaLoadSeal,
    admission: &AdmissionRegistry,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    match validate_context(seal, context).and_then(|()| admission.approve(context)) {
        Ok(()) => MemorySafetyDecision::Accept,
        Err(error) => {
            admission.clear();
            MemorySafetyDecision::rejected(error)
        }
    }
}

pub fn registered_valid_fixture(
    seal: &SanaLoadSeal,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let mut context = gen_core::standard_memory_behavior_context(
        seal.contract(),
        strategy,
        resolved_numeric_tier(),
        gen_core::MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    context.evidence_revision = REQUEST_EVIDENCE_REVISION.to_owned();
    Ok(vec![gen_core::MemoryBehaviorFixture::new(context)])
}

// -------------------------------------------------------------------------------------------------
// Pre-load registry seams (sc-19753 feature review, BLOCKER 4)
//
// Without these a selector cannot price SANA before weights land: the crate registered two
// generators and nothing else, so `ProviderRegistry` memory resolution had no SANA route at all.
// Construction is deliberately CUDA-free — everything below runs on a host with no GPU, so
// `register_memory_contract_surfaces` is called unconditionally from `register_providers`.
// -------------------------------------------------------------------------------------------------

/// Production, pre-load contract for one variant: seals the immutable snapshot exactly as `load`
/// does, so the registered contract is the one the loaded generator will publish.
pub fn provider_contract(
    variant: SanaVariant,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    Ok(SanaLoadSeal::capture(variant, spec)?.contract().clone())
}

/// The loaded generator's real admission check, reachable before weights are opened.
///
/// Weights-free fixture contracts (zero [`MemoryAssetFacts`]) take the axis-only path; a real
/// contract re-seals the snapshot, so this is the same decision [`safety_check`] returns.
pub fn registered_safety_check(
    variant: SanaVariant,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let result = if contract.asset_facts == MemoryAssetFacts::default() {
        validate_context_axes(contract, context)
    } else {
        SanaLoadSeal::capture(variant, spec).and_then(|seal| validate_context(&seal, context))
    };
    MemorySafetyDecision::from_validation(result)
}

/// Executable conformance entry point. Only rungs this contract actually declares `Implemented`
/// produce a fixture, so a non-streamable spec yields none for
/// [`MemoryStrategy::BoundedTransformerResidency`].
pub fn registered_valid_fixtures(
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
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
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        resolved_numeric_tier(),
        gen_core::MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    context.evidence_revision = REQUEST_EVIDENCE_REVISION.to_owned();
    Ok(vec![gen_core::MemoryBehaviorFixture::new(context)])
}

/// Open a conformance request scope through the same admission state machine production uses:
/// validate, `approve`, then `begin`. `Device::Cpu` keeps construction GPU-free — the scope's only
/// device interaction is a `synchronize()` on `finish`, a no-op on CPU.
pub fn registered_begin_request(
    variant: SanaVariant,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    let admission = AdmissionRegistry::new(variant.provider_id());
    if contract.asset_facts == MemoryAssetFacts::default() {
        validate_context_axes(contract, context)?;
        admission.approve(context)?;
        let token = admission.begin(contract, context)?;
        return legacy_scope(
            variant.provider_id(),
            Device::Cpu,
            contract,
            context,
            admission,
            token,
        )
        .map(Some);
    }
    let seal = SanaLoadSeal::capture(variant, spec)?;
    validate_context(&seal, context)?;
    admission.approve(context)?;
    begin_request(&seal, admission, Device::Cpu, context)
}

pub fn registered_prepare_execution(
    variant: SanaVariant,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let admission = AdmissionRegistry::new(variant.provider_id());
    if contract.asset_facts == MemoryAssetFacts::default() {
        validate_context_axes(contract, context)?;
        admission.approve(context)?;
        let token = admission.begin_execution(contract, context)?;
        return prepare_bound_execution(
            variant.provider_id(),
            Device::Cpu,
            contract,
            context,
            admission,
            token,
        );
    }
    let seal = SanaLoadSeal::capture(variant, spec)?;
    validate_context(&seal, context)?;
    admission.approve(context)?;
    prepare_execution(&seal, admission, Device::Cpu, context)
}

pub const CANDLE_BASE_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: crate::MODEL_ID,
        contract: |spec| provider_contract(SanaVariant::Base, spec),
        safety_check: |spec, contract, context| {
            registered_safety_check(SanaVariant::Base, spec, contract, context)
        },
    };

pub const CANDLE_SPRINT_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: crate::SPRINT_MODEL_ID,
        contract: |spec| provider_contract(SanaVariant::Sprint, spec),
        safety_check: |spec, contract, context| {
            registered_safety_check(SanaVariant::Sprint, spec, contract, context)
        },
    };

pub const BASE_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: crate::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        begin_request: |spec, contract, context| {
            registered_begin_request(SanaVariant::Base, spec, contract, context)
        },
    };

pub const SPRINT_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: crate::SPRINT_MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        begin_request: |spec, contract, context| {
            registered_begin_request(SanaVariant::Sprint, spec, contract, context)
        },
    };

pub(crate) const fn base_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(SanaVariant::Base, spec, contract, context)
        },
    }
}

pub(crate) const fn sprint_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::SPRINT_MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(SanaVariant::Sprint, spec, contract, context)
        },
    }
}

#[cfg(test)]
pub(crate) fn fixture_snapshot(variant: SanaVariant) -> (tempfile::TempDir, PathBuf) {
    let temp = tempfile::tempdir().unwrap();
    let marker = format!("models--{}", variant.repository().replace('/', "--"));
    let root = temp
        .path()
        .join(marker)
        .join("snapshots")
        .join(variant.revision());
    for relative in variant.inventory() {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let selected = match variant {
            SanaVariant::Base => matches!(
                *relative,
                "text_encoder/model-00001-of-00002.safetensors"
                    | "text_encoder/model-00002-of-00002.safetensors"
                    | "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
                    | "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"
                    | "vae/diffusion_pytorch_model.safetensors"
            ),
            SanaVariant::Sprint => matches!(
                *relative,
                "text_encoder/model-00001-of-00002.safetensors"
                    | "text_encoder/model-00002-of-00002.safetensors"
                    | "transformer/diffusion_pytorch_model.safetensors"
                    | "vae/diffusion_pytorch_model.safetensors"
            ),
        };
        if selected {
            let dtype = if relative.starts_with("text_encoder/")
                || (variant == SanaVariant::Sprint && relative.starts_with("transformer/"))
            {
                safetensors::Dtype::BF16
            } else {
                safetensors::Dtype::F32
            };
            let bytes = vec![
                0_u8;
                if dtype == safetensors::Dtype::F32 {
                    4
                } else {
                    2
                }
            ];
            let view = safetensors::tensor::TensorView::new(dtype, vec![1], &bytes).unwrap();
            safetensors::serialize_to_file(
                vec![(format!("fixture.{relative}"), view)],
                &None,
                &path,
            )
            .unwrap();
        } else {
            std::fs::write(path, b"fixture").unwrap();
        }
    }
    (temp, root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{LoadShape, Quant};

    /// AC (epic SC-22657, E2): both SANA variants publish the geometry the loader actually builds —
    /// the `SanaTransformerConfig` trunk and the `DcAeConfig` decoder — the contract passes the
    /// shared facts conformance check, and the weights-free surface (whose sentinel root is not on
    /// disk) publishes nothing at all.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        for variant in [SanaVariant::Base, SanaVariant::Sprint] {
            let (_temp, root) = fixture_snapshot(variant);
            let mut spec = LoadSpec::new(WeightsSource::Dir(root));
            spec.load_shape = LoadShape::DeferredMaterialization;
            let contract = provider_contract(variant, &spec).unwrap();
            assert_eq!(
                contract.architecture_facts,
                gen_core::MemoryArchitectureFacts {
                    // `SanaTransformerConfig::sana_1600m()` — Sprint inherits the same trunk.
                    attention_heads: Some(70),
                    head_dim: Some(32),
                    transformer_blocks: Some(20),
                    // 1x1: the DC-AE already applied the x32 compression.
                    patch_size: Some(1),
                    // `DcAeConfig::sana_f32c32().latent_channels`.
                    latent_channels: Some(32),
                    // `DcAeConfig::spatial_compression()` — six stages, five x2 rungs.
                    vae_spatial_scale: Some(32),
                    // Structurally absent: the DC-AE is an image autoencoder, no temporal axis.
                    vae_temporal_scale: None,
                    // `pipeline.rs` loads every component at `DType::F32`.
                    activation_dtype_width: Some(4),
                },
                "{variant:?} architecture facts"
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            // The facts walk also re-checks the E1 byte decomposition, and `fixture_snapshot`
            // writes every component at the same synthetic size — a fixture artifact, not a
            // contract defect. Run the full walk over the same-facts contract that publishes no
            // asset bytes at all, so the E2 gate is exercised without that collision.
            let route = crate::model::route_for_id(variant.provider_id()).unwrap();
            let axes_only = route
                .derive_memory_contract_with_overrides(
                    &spec,
                    RouteMemoryDerivationMode::Production,
                    Default::default(),
                )
                .unwrap();
            assert_eq!(axes_only.architecture_facts, contract.architecture_facts);
            gen_core_testkit::assert_memory_contract_facts_conform(&axes_only);

            // The registry's weights-free surface resolves nothing on disk, so no axis is knowable.
            let weights_free = LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            ));
            let contract = route.weights_free_memory_contract(&weights_free).unwrap();
            assert!(
                contract.architecture_facts.is_empty(),
                "{variant:?} weights-free facts must be empty"
            );
            // A weights-free contract legitimately declares nothing, so the E2 config-derived gate
            // does not apply to it; the byte-decomposition half of the conformance walk still does.
            gen_core_testkit::assert_memory_contract_asset_facts_conform(&contract);
        }
    }

    fn sealed(variant: SanaVariant) -> (tempfile::TempDir, Arc<SanaLoadSeal>) {
        let (temp, root) = fixture_snapshot(variant);
        let mut spec = LoadSpec::new(WeightsSource::Dir(root));
        spec.load_shape = LoadShape::DeferredMaterialization;
        (
            temp,
            Arc::new(SanaLoadSeal::capture(variant, &spec).unwrap()),
        )
    }

    fn context(
        seal: &SanaLoadSeal,
        strategy: MemoryStrategy,
        mode: MemoryMode,
        refs: u32,
    ) -> MemoryRunContext {
        let mut context = gen_core::standard_memory_behavior_context(
            seal.contract(),
            strategy,
            resolved_numeric_tier(),
            gen_core::MemoryBehaviorRoute {
                mode,
                reference_count: refs,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        context.evidence_revision = REQUEST_EVIDENCE_REVISION.to_owned();
        context
    }

    /// sc-19753 feature review, MAJOR 10 — rung 4 is only executable when the load can re-open its
    /// transformer shards.
    ///
    /// `SanaTransformer::from_files_windowed` pins every transformer file and re-opens it per
    /// denoise forward to materialize the selected block window. An eager load has already
    /// bulk-materialized the stack, so the rung is not executable there and declaring it
    /// `Implemented` would let a selector price and then select a window SANA cannot honor. Both
    /// arms use the identical snapshot; only `load_shape` differs, so the rung declaration is
    /// attributable to streamability alone.
    #[test]
    fn block_windowing_is_declared_only_for_a_streamable_load() {
        for variant in [SanaVariant::Base, SanaVariant::Sprint] {
            let (_temp, root) = fixture_snapshot(variant);
            let capability = |shape| {
                let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
                spec.load_shape = shape;
                let contract = SanaLoadSeal::capture(variant, &spec)
                    .unwrap()
                    .contract()
                    .clone();
                assert!(
                    contract.conformance_errors().is_empty(),
                    "{:?}",
                    contract.conformance_errors()
                );
                contract
            };

            let eager = capability(LoadShape::EagerMaterialization);
            let rung = eager
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap();
            assert_eq!(
                rung.support,
                MemoryStrategySupport::Missing,
                "{}: an eager load holds no re-openable pinned shards, so block windowing is not \
                 executable and must not be advertised",
                variant.provider_id()
            );
            assert!(
                rung.parameters.transformer_window_sizes.is_empty()
                    && rung.parameters.transformer_window_components.is_empty(),
                "{}: a Missing rung must not publish a selectable window menu",
                variant.provider_id()
            );
            assert!(
                !eager.lifecycle.transformer_window_materialization,
                "{}: the lifecycle hook must agree with the rung declaration",
                variant.provider_id()
            );
            assert!(
                !eager
                    .additional_prerequisites
                    .iter()
                    .any(|(strategy, _)| *strategy == MemoryStrategy::BoundedTransformerResidency),
                "{}: an undeclared rung must not carry a prerequisite",
                variant.provider_id()
            );
            // Every other optimized rung is unaffected by load shape.
            for strategy in [
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedAttention,
            ] {
                assert_eq!(
                    eager.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented,
                    "{}: {strategy:?} does not depend on streamability",
                    variant.provider_id()
                );
            }

            let deferred = capability(LoadShape::DeferredMaterialization);
            let rung = deferred
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap();
            assert_eq!(
                rung.support,
                MemoryStrategySupport::Implemented,
                "{}: a deferred load CAN re-open its shards, so the rung must stay available",
                variant.provider_id()
            );
            assert_eq!(
                rung.parameters.transformer_window_sizes,
                TRANSFORMER_WINDOW_SIZES.to_vec()
            );
            assert!(deferred.lifecycle.transformer_window_materialization);
        }
    }

    /// sc-19753 feature review, BLOCKER 4 — the fixture contract must be usable with no weights and
    /// no filesystem, and must still publish the same route declaration as the sealed contract.
    #[test]
    fn the_weights_free_contract_needs_no_snapshot_and_keeps_the_route_declaration() {
        for variant in [SanaVariant::Base, SanaVariant::Sprint] {
            let missing = tempfile::tempdir().unwrap().path().join("never-created");
            assert!(!missing.exists());
            let mut spec = LoadSpec::new(WeightsSource::Dir(missing));
            spec.load_shape = LoadShape::DeferredMaterialization;

            let route = crate::model::route_for_id(variant.provider_id()).unwrap();
            let fixture = route.weights_free_memory_contract(&spec).unwrap();
            assert_eq!(fixture.provider_id, variant.provider_id());
            assert_eq!(
                fixture.asset_facts,
                MemoryAssetFacts::default(),
                "a fixture must inject zero asset facts"
            );
            assert!(
                fixture.conformance_errors().is_empty(),
                "{:?}",
                fixture.conformance_errors()
            );
            for strategy in MemoryStrategy::ALL {
                assert_eq!(
                    fixture.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented,
                    "{}: {strategy:?}",
                    variant.provider_id()
                );
            }
            assert_eq!(
                fixture
                    .capability(MemoryStrategy::BoundedDecode)
                    .unwrap()
                    .parameters
                    .decode_tile_edges,
                vec![DECODE_TILE_EDGE]
            );

            // An eager fixture drops rung 4 exactly as the sealed contract does.
            let mut eager = spec.clone();
            eager.load_shape = LoadShape::EagerMaterialization;
            assert_eq!(
                route
                    .weights_free_memory_contract(&eager)
                    .unwrap()
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            );
        }

        // The two routes must stay distinguishable without assets, and must not silently claim a
        // physical receipt they never measured.
        let mut spec = LoadSpec::new(WeightsSource::Dir("unused".into()));
        spec.load_shape = LoadShape::DeferredMaterialization;
        let base = crate::model::route_base()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let sprint = crate::model::route_sprint()
            .weights_free_memory_contract(&spec)
            .unwrap();
        assert_ne!(base.provider_id, sprint.provider_id);
        assert_ne!(base.calibration, sprint.calibration);
        for contract in [&base, &sprint] {
            let MemoryFormulaKind::ComponentPhaseEnvelope {
                resident_components,
                ..
            } = &contract.formula
            else {
                panic!("SANA publishes a component-phase envelope");
            };
            assert!(
                resident_components.is_empty(),
                "{}: a weights-free contract has no measured resident bytes to attest",
                contract.provider_id
            );
        }
    }

    /// **A weights-free declaration never publishes the string a production load publishes**
    /// (sc-22731). The sealed contract carries `sana-candle-dense-{base|sprint}-full-ladder-v1` —
    /// the strings the SceneWorks manifest declares — and the registry-only contract carries the
    /// same route in the `…-weights-free-conformance-v1` namespace, so a fixture contract can never
    /// be filed as evidence of a real load.
    ///
    /// Mutation that fails this: passing `production_calibration_fingerprint` from
    /// `weights_free_contract` (or hard-coding the string back into `assemble_contract`) — the
    /// two contracts publish one identity.
    #[test]
    fn the_weights_free_identity_is_never_the_production_identity() {
        for (variant, production, conformance) in [
            (
                SanaVariant::Base,
                "sana-candle-dense-base-full-ladder-v1",
                "sana-candle-dense-base-weights-free-conformance-v1",
            ),
            (
                SanaVariant::Sprint,
                "sana-candle-dense-sprint-full-ladder-v1",
                "sana-candle-dense-sprint-weights-free-conformance-v1",
            ),
        ] {
            let (_temp, seal) = sealed(variant);
            let sealed_identity = seal.contract().calibration.clone().unwrap();
            assert_eq!(sealed_identity.fingerprint, production);
            assert_eq!(
                sealed_identity.load_shape,
                LoadShape::DeferredMaterialization
            );

            let mut spec = LoadSpec::new(WeightsSource::Dir("unused".into()));
            spec.load_shape = LoadShape::EagerMaterialization;
            let fixture = crate::model::route_for_id(variant.provider_id())
                .unwrap()
                .weights_free_memory_contract(&spec)
                .unwrap();
            let fixture_identity = fixture.calibration.clone().unwrap();
            assert_eq!(fixture_identity.fingerprint, conformance);
            assert_eq!(fixture_identity.load_shape, LoadShape::EagerMaterialization);
            assert_ne!(fixture_identity.fingerprint, sealed_identity.fingerprint);
            assert_eq!(production_calibration_fingerprint(variant), production);
            assert_eq!(weights_free_calibration_fingerprint(variant), conformance);
        }
    }

    #[test]
    fn base_and_sprint_are_distinct_conformant_dense_full_ladders() {
        let (_base_temp, base) = sealed(SanaVariant::Base);
        let (_sprint_temp, sprint) = sealed(SanaVariant::Sprint);
        for contract in [base.contract(), sprint.contract()] {
            assert!(
                contract.conformance_errors().is_empty(),
                "{:?}",
                contract.conformance_errors()
            );
            assert_eq!(contract.asset_facts.overlay_bytes, 0);
            assert_eq!(
                contract.lifecycle.phases,
                vec![
                    MemoryPhase::Conditioning,
                    MemoryPhase::Denoise,
                    MemoryPhase::Decode
                ]
            );
            assert!(contract.lifecycle.synchronized_phase_release);
            assert!(contract.lifecycle.decode_tiling);
            assert!(contract.lifecycle.attention_chunking);
            assert!(contract.lifecycle.transformer_window_materialization);
            for strategy in MemoryStrategy::ALL {
                assert_eq!(
                    contract.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented
                );
            }
        }
        assert_ne!(base.contract().provider_id, sprint.contract().provider_id);
        assert_ne!(base.contract().calibration, sprint.contract().calibration);
        assert_ne!(
            base.contract().formula,
            sprint.contract().formula,
            "physical receipts must not cross"
        );
        assert_eq!(BASE_REVISION.len(), 40);
        assert_eq!(SPRINT_REVISION.len(), 40);
    }

    #[test]
    fn packed_tiers_mutable_sources_and_forged_tensor_headers_fail_closed() {
        let (_temp, root) = fixture_snapshot(SanaVariant::Base);
        let q4 = LoadSpec::new(WeightsSource::Dir(root.clone())).with_quant(Quant::Q4);
        assert!(SanaLoadSeal::capture(SanaVariant::Base, &q4).is_err());
        let mutable = tempfile::tempdir().unwrap();
        assert!(SanaLoadSeal::capture(
            SanaVariant::Base,
            &LoadSpec::new(WeightsSource::Dir(mutable.path().into()))
        )
        .is_err());

        let (_forged_temp, forged) = fixture_snapshot(SanaVariant::Base);
        let path = forged.join("transformer/diffusion_pytorch_model-00001-of-00002.safetensors");
        let bytes = [0_u8; 2];
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &bytes)
            .unwrap();
        safetensors::serialize_to_file(vec![("forged", view)], &None, &path).unwrap();
        assert!(SanaLoadSeal::capture(
            SanaVariant::Base,
            &LoadSpec::new(WeightsSource::Dir(forged))
        )
        .is_err());
    }

    #[test]
    fn mutation_after_admission_is_rejected_before_lazy_load() {
        let (_temp, seal) = sealed(SanaVariant::Sprint);
        std::fs::write(seal.root.join("README.md"), b"mutated").unwrap();
        assert!(seal.ensure_unchanged().is_err());
    }

    #[test]
    fn exact_routes_and_evidence_do_not_cross() {
        let (_temp, seal) = sealed(SanaVariant::Base);
        assert!(validate_context(
            &seal,
            &context(&seal, MemoryStrategy::Resident, MemoryMode::TextToImage, 0)
        )
        .is_ok());
        assert!(validate_context(
            &seal,
            &context(
                &seal,
                MemoryStrategy::BoundedDecode,
                MemoryMode::ImageToImage,
                1
            )
        )
        .is_ok());
        let mut crossed = context(&seal, MemoryStrategy::Resident, MemoryMode::Edit, 1);
        assert!(validate_context(&seal, &crossed).is_err());
        crossed = context(&seal, MemoryStrategy::Resident, MemoryMode::TextToImage, 0);
        crossed.evidence_revision = "legacy-cannot-grant".into();
        assert!(validate_context(&seal, &crossed).is_err());
    }

    #[test]
    fn request_identity_concurrency_and_cleanup_are_authoritative() {
        let (_temp, seal) = sealed(SanaVariant::Base);
        let admission = AdmissionRegistry::new(crate::MODEL_ID);
        let context = context(
            &seal,
            MemoryStrategy::BoundedAttention,
            MemoryMode::TextToImage,
            0,
        );
        assert_eq!(
            safety_check(&seal, &admission, &context),
            MemorySafetyDecision::Accept
        );
        let mut handle = prepare_execution(&seal, admission.clone(), Device::Cpu, &context)
            .unwrap()
            .unwrap();
        assert!(prepare_execution(&seal, admission.clone(), Device::Cpu, &context).is_err());
        let mut request = GenerationRequest {
            prompt: "sealed prompt".into(),
            width: 1024,
            height: 1024,
            count: 1,
            ..Default::default()
        };
        handle.apply_to_request(&mut request).unwrap();
        request.prompt.push_str(" crossed");
        assert!(admission.consume(&request).is_err());
        handle
            .finish(gen_core::MemoryRunOutcome::Error {
                message: "fixture".into(),
            })
            .unwrap();
        for (index, outcome) in [
            gen_core::MemoryRunOutcome::Complete,
            gen_core::MemoryRunOutcome::Canceled,
            gen_core::MemoryRunOutcome::Error {
                message: "fixture".into(),
            },
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                safety_check(&seal, &admission, &context),
                MemorySafetyDecision::Accept
            );
            let mut handle = prepare_execution(&seal, admission.clone(), Device::Cpu, &context)
                .unwrap()
                .unwrap();
            let mut request = GenerationRequest {
                prompt: format!("warm request {index}"),
                width: 1024,
                height: 1024,
                count: 1,
                ..Default::default()
            };
            handle.apply_to_request(&mut request).unwrap();
            admission.consume(&request).unwrap();
            handle.finish(outcome).unwrap();
        }
        assert_eq!(
            safety_check(&seal, &admission, &context),
            MemorySafetyDecision::Accept
        );
        let abandoned = prepare_execution(&seal, admission.clone(), Device::Cpu, &context).unwrap();
        drop(abandoned);
        assert_eq!(
            safety_check(&seal, &admission, &context),
            MemorySafetyDecision::Accept
        );
    }

    /// sc-27307: every production calibration fingerprint, byte for byte, pinned before the table
    /// conversion and after it.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        assert_eq!(
            production_calibration_fingerprint(SanaVariant::Base),
            "sana-candle-dense-base-full-ladder-v1"
        );
        assert_eq!(
            production_calibration_fingerprint(SanaVariant::Sprint),
            "sana-candle-dense-sprint-full-ladder-v1"
        );
    }
}
