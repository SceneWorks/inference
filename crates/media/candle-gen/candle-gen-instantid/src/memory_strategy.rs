//! Request-scoped memory contract for the bespoke InstantID Candle/CUDA route.
//!
//! This contract deliberately does not inherit SDXL or PuLID evidence. InstantID's IdentityNet,
//! face IP adapter, optional OpenPose branch, adapters, PiD decoder, and restoration pass form one
//! exact composition identity and must be admitted together.

use std::path::Path;

#[cfg(test)]
use candle_gen::gen_core::MemoryStrategySupport;
use candle_gen::gen_core::{
    self, AdapterResidencyMode, LoadShape, LoadSpec, MemoryAssetFacts, MemoryFormulaVariable,
    MemoryMode, MemoryNumericTier, MemoryProviderContract, MemoryRunContext, MemorySafetyDecision,
    OffloadPolicy, Precision, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};

use crate::model::InstantIdPaths;

pub const PROVIDER_ID: &str = "instantid";
/// Revision of the shared InstantID request/evidence schema. Backend is an independent identity
/// axis, so encoding Candle here would split otherwise identical cross-backend evidence semantics.
pub const REQUEST_EVIDENCE_REVISION: &str = "instantid-request-contract-v1";
/// Identity of the *executable memory semantics* this contract calibrates — deliberately a separate
/// string from [`REQUEST_EVIDENCE_REVISION`], which versions the request/evidence schema. They are
/// two independent axes: sharing one literal made a bump to either silently restate the other.
const CALIBRATION_FINGERPRINT: &str = "instantid-candle-staged-conditioning-v1";

/// InstantID materializes fp16 weights ([`crate::model`]'s `DTYPE`), so each float element of every
/// component costs two bytes once loaded.
const FLOAT_WIDTH: u64 = 2;

fn source_path(source: &WeightsSource) -> &Path {
    match source {
        WeightsSource::Dir(path) | WeightsSource::File(path) => path,
    }
}

/// Bytes one resolved component occupies once loaded: float tensors at the compute width, integer
/// tensors at their stored width. Header-only — no tensor data is materialized.
fn component_bytes(path: &Path) -> gen_core::Result<u64> {
    candle_gen::logical_weights::selected_component_bytes(path, FLOAT_WIDTH, |_| true)
}

/// Bytes the [`candle_gen_face`] SCRFD + ArcFace stack occupies once `candle_gen_face::load_on`
/// materializes it.
///
/// That loader reads exactly the two files [`candle_gen_face::ANALYSIS_STACK_FILES`] names and
/// coerces every tensor to **f32**, so the stack is priced at 4 bytes per float element and NOT at
/// [`FLOAT_WIDTH`] — it is not part of the fp16 diffusion graph. Pricing the whole dir instead would
/// also charge a `bisenet_parsing.safetensors` that shares the layout but that InstantID never loads.
fn face_stack_bytes(dir: &Path) -> gen_core::Result<u64> {
    candle_gen_face::ANALYSIS_STACK_FILES
        .iter()
        .try_fold(0_u64, |sum, file| {
            let bytes = candle_gen::logical_weights::component_f32_bytes(
                &dir.join(file),
                false,
                candle_gen::logical_weights::standard_linear_weight,
            )?;
            sum.checked_add(bytes).ok_or_else(|| {
                gen_core::Error::Msg("instantid: face stack byte sum overflow".into())
            })
        })
}

/// Load-exact component bytes for the exact InstantID composition.
///
/// IdentityNet, the face IP-Adapter, the optional OpenPose ControlNet and the optional
/// face-analysis stack are auxiliary networks resident alongside the SDXL base, so they are
/// declared in `overlay_bytes` (the aggregate this contract's
/// [`MemoryFormulaVariable::OverlayBytes`] makes load-bearing) rather than folded into the three
/// base-model fields. User LoRA/LoKr adapters are folded onto the UNet at load and therefore add no
/// resident bytes of their own on the dense fold. Packed adapters retain additive residuals
/// priced through the shared SDXL adapter formula. Control overlays are priced from the
/// same dense source and native GGML fold as the model loader.
///
/// OpenPose and the face stack are priced **because the served generator holds them**:
/// `InstantId::with_openpose` loads a second full SDXL ControlNet through the same
/// `load_sdxl_controlnet` as IdentityNet, `with_face` loads SCRFD + ArcFace, and a staged reload
/// re-materializes both. Before epic SC-22657 neither had a field on [`InstantIdPaths`] at all, so
/// this function could not have charged them even in principle — an under-price of two whole
/// networks, which is exactly the defect class E1 excludes. A composition that attaches neither
/// leaves both `None` and pays nothing.
pub fn asset_facts(paths: &InstantIdPaths) -> gen_core::Result<MemoryAssetFacts> {
    asset_facts_for_tier(paths, resolved_backbone_tier(&paths.sdxl_base)?)
}

pub(crate) fn asset_facts_for_tier(
    paths: &InstantIdPaths,
    tier: MemoryNumericTier,
) -> gen_core::Result<MemoryAssetFacts> {
    let (conditioning, transformer) =
        candle_gen_sdxl::snapshot_backbone_resident_bytes(&paths.sdxl_base, tier)?;
    let decoder = component_bytes(source_path(paths.sdxl.vae_fp16_fix()))?;
    let overlay = candle_gen_sdxl::controlnet_resident_bytes(&paths.identitynet, tier.quant)?
        .saturating_add(component_bytes(&paths.ip_adapter)?)
        .saturating_add(
            gen_core::adapter_stack_upcast_resident_bytes(
                &paths.adapters,
                if tier.quant.is_some() {
                    AdapterResidencyMode::Additive
                } else {
                    AdapterResidencyMode::Folded
                },
                FLOAT_WIDTH,
                gen_core::UpcastLoraCopy::PerForward,
            )
            .ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "instantid: every resident adapter must have an exact non-zero size".into(),
                )
            })?,
        );
    let overlay = match &paths.openpose {
        Some(source) => overlay.saturating_add(candle_gen_sdxl::controlnet_resident_bytes(
            source, tier.quant,
        )?),
        None => overlay,
    };
    let overlay = match &paths.face_dir {
        Some(dir) => overlay.saturating_add(face_stack_bytes(dir)?),
        None => overlay,
    };
    Ok(MemoryAssetFacts {
        base_bytes: conditioning
            .saturating_add(transformer)
            .saturating_add(decoder),
        conditioning_bytes: conditioning,
        transformer_bytes: transformer,
        decoder_bytes: decoder,
        overlay_bytes: overlay,
    })
}

/// The executable contract for a real InstantID composition: identical to [`provider_contract`]
/// except that its declared [`MemoryFormulaVariable::AssetBytes`] / [`MemoryFormulaVariable::OverlayBytes`]
/// inputs are the exact on-disk component inventory rather than zero placeholders.
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_TILE_EDGE: u32 = 768;
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
const INSTANTID_TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const INSTANTID_TRANSFORMER_WINDOW_COMPONENTS: &[TransformerComponent] =
    &[TransformerComponent::Dit];

pub fn provider_contract_for_paths(
    paths: &InstantIdPaths,
) -> gen_core::Result<MemoryProviderContract> {
    provider_contract_for_paths_with_load_shape(
        paths,
        OffloadPolicy::Resident,
        LoadShape::EagerMaterialization,
    )
}

pub fn provider_contract_for_paths_with_load_shape(
    paths: &InstantIdPaths,
    offload_policy: OffloadPolicy,
    load_shape: LoadShape,
) -> gen_core::Result<MemoryProviderContract> {
    let tier = resolved_backbone_tier(&paths.sdxl_base)?;
    provider_contract_for_resolved_tier(paths, tier, offload_policy, load_shape)
}

pub(crate) fn provider_contract_for_resolved_tier(
    paths: &InstantIdPaths,
    tier: MemoryNumericTier,
    offload_policy: OffloadPolicy,
    load_shape: LoadShape,
) -> gen_core::Result<MemoryProviderContract> {
    let mut spec = LoadSpec::new(WeightsSource::Dir(paths.sdxl_base.clone()));
    spec.quantize = tier.quant;
    spec.offload_policy = offload_policy;
    spec.load_shape = load_shape;
    spec.adapters = paths.adapters.clone();
    crate::registry::route_instantid().derive_memory_contract_with_overrides(
        &spec,
        RouteMemoryDerivationMode::Production,
        RouteMemoryRuntimeFacts {
            asset_facts: asset_facts_for_tier(paths, tier)?,
            architecture_facts_override: Some(architecture_facts(paths)),
            ..Default::default()
        },
    )
}

/// Architecture axes for a resolved InstantID composition (epic SC-22657, E2).
///
/// InstantID's denoiser is the **vendored SDXL UNet** and its decoder the staged
/// `madebyollin/sdxl-vae-fp16-fix` `AutoencoderKL`: it loads both through [`candle_gen_sdxl`]
/// (`model.rs` → `candle_gen_sdxl::load_instantid_unet`), so the axes come from that crate's own
/// [`candle_gen_sdxl::sdxl_unet_family_architecture_facts`] rather than from duplicated constants
/// or from a snapshot `config.json` the vendored stack never reads. The IdentityNet and face
/// IP-Adapter are auxiliary networks bolted onto that same UNet; they change none of these axes.
///
/// That helper declines the four axes a UNet denoiser structurally lacks — a per-stage head count
/// (5/10/20) is not a uniform `attention_heads`; a down/mid/up trunk is not a `transformer_blocks`
/// stack; the UNet consumes the latent grid unpatchified; and the image `AutoencoderKL` has no
/// temporal axis. The activation width is [`crate::model::DTYPE`] (fp16), what InstantID
/// materializes at.
///
/// `paths.sdxl_base` is the proof of a materialized snapshot: [`provider_contract`] is the
/// weights-free form, has resolved nothing, and keeps every axis `None`.
fn architecture_facts(paths: &InstantIdPaths) -> gen_core::MemoryArchitectureFacts {
    if !paths.sdxl_base.is_dir() {
        return gen_core::MemoryArchitectureFacts::default();
    }
    candle_gen_sdxl::sdxl_unet_family_architecture_facts(crate::model::DTYPE)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstantIdRoute {
    Identity,
    Angle,
    Pose,
}

impl InstantIdRoute {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Angle => "angle",
            Self::Pose => "pose-openpose",
        }
    }
}

/// Immutable identity of everything that can change InstantID residency or execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstantIdMemoryIdentity {
    pub route: InstantIdRoute,
    pub adapter_count: usize,
    pub use_pid: bool,
    pub face_restore: bool,
    pub artifact_fingerprint: String,
}

impl InstantIdMemoryIdentity {
    pub fn overlay_key(&self) -> String {
        format!(
            "instantid-v1/{}/a{}/p{}/r{}/{}",
            self.route.as_key(),
            self.adapter_count,
            u8::from(self.use_pid),
            u8::from(self.face_restore),
            self.artifact_fingerprint
        )
    }
}

const INSTANTID_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
];

/// Declarative [`RouteMemoryContractSpec`] for Candle `instantid` (`SW-7013`).
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: &[DECODE_OVERLAP],
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: INSTANTID_TRANSFORMER_WINDOW_SIZES,
            components: INSTANTID_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: INSTANTID_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::Fixed(CALIBRATION_FINGERPRINT),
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

pub fn provider_contract() -> MemoryProviderContract {
    provider_contract_for_tier(resolved_numeric_tier())
}

pub fn provider_contract_for_tier(tier: MemoryNumericTier) -> MemoryProviderContract {
    let mut spec = LoadSpec::new(WeightsSource::Dir(
        "/__sceneworks_memory_contract_surface__".into(),
    ));
    spec.quantize = tier.quant;
    crate::registry::route_instantid()
        .weights_free_memory_contract(&spec)
        .expect("instantid weights-free route contract derivation is infallible")
}

/// Resolve the selected tier from all three real SDXL configuration files and tensor headers.
pub fn resolved_backbone_tier(root: &Path) -> gen_core::Result<MemoryNumericTier> {
    candle_gen_sdxl::resolved_numeric_tier(&LoadSpec::new(WeightsSource::Dir(root.to_owned())))
}

/// Dense catalog tier retained for existing callers.
pub const fn resolved_numeric_tier() -> MemoryNumericTier {
    MemoryNumericTier {
        // `Bf16` is gen-core's dense-default sentinel; InstantID materializes fp16 weights.
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    }
}

pub fn safety_check(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    identity: &InstantIdMemoryIdentity,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let route = || {
        if context.mode != MemoryMode::Other("character_image".into())
            || !context.has_reference
            || context.geometry.reference_count != 1
            || context.geometry.batch != 1
            || context.geometry.frames != 1
            || context.use_pid != identity.use_pid
            || context.has_phases != identity.face_restore
            || context.overlay.as_deref() != Some(identity.overlay_key().as_str())
            || context.evidence_revision != REQUEST_EVIDENCE_REVISION
        {
            return Err(gen_core::Error::Msg(format!(
                "{PROVIDER_ID}: context does not match the exact character_image composition"
            )));
        }
        Ok(())
    };
    gen_core::standard_memory_strategy_safety_check(contract, context, Some(tier), Some(&route))
}

pub fn validate_context(
    contract: &MemoryProviderContract,
    identity: &InstantIdMemoryIdentity,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    validate_context_for_tier(contract, resolved_numeric_tier(), identity, context)
}

pub fn validate_context_for_tier(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    identity: &InstantIdMemoryIdentity,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    candle_gen::request_scope::admit(safety_check(contract, tier, identity, context))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use candle_gen::gen_core::{MemoryBehaviorRoute, MemoryStrategy};
    use std::path::PathBuf;

    #[test]
    fn eager_resident_selects_s_d_a_and_deferred_sequential_adds_t() {
        let contract = provider_contract();
        for capability in contract.strategies {
            assert_eq!(
                matches!(capability.support, MemoryStrategySupport::Implemented),
                matches!(
                    capability.strategy,
                    MemoryStrategy::Resident
                        | MemoryStrategy::StagedResidency
                        | MemoryStrategy::BoundedDecode
                        | MemoryStrategy::BoundedAttention
                )
            );
        }
        assert!(contract.lifecycle.decode_tiling);
        assert!(contract.lifecycle.attention_chunking);
        assert!(!contract.lifecycle.transformer_window_materialization);
        let deferred = LoadSpec::new(WeightsSource::Dir(PathBuf::new()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        let deferred_contract = crate::registry::route_instantid()
            .weights_free_memory_contract(&deferred)
            .unwrap();
        assert_eq!(
            deferred_contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Implemented
        );
        assert!(
            deferred_contract
                .lifecycle
                .transformer_window_materialization
        );
    }

    #[test]
    fn composition_identity_distinguishes_every_overlay_axis() {
        let base = InstantIdMemoryIdentity {
            route: InstantIdRoute::Identity,
            adapter_count: 0,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "a".into(),
        };
        let mut variants = vec![];
        let mut value = base.clone();
        value.route = InstantIdRoute::Angle;
        variants.push(value);
        let mut value = base.clone();
        value.adapter_count = 1;
        variants.push(value);
        let mut value = base.clone();
        value.use_pid = true;
        variants.push(value);
        let mut value = base.clone();
        value.face_restore = true;
        variants.push(value);
        let mut value = base.clone();
        value.artifact_fingerprint = "b".into();
        variants.push(value);
        assert!(variants
            .iter()
            .all(|variant| variant.overlay_key() != base.overlay_key()));
    }

    #[test]
    fn exact_route_context_accepts_and_crossed_evidence_fails_closed() {
        let contract = provider_contract();
        let identity = InstantIdMemoryIdentity {
            route: InstantIdRoute::Pose,
            adapter_count: 2,
            use_pid: true,
            face_restore: true,
            artifact_fingerprint: "artifacts-a".into(),
        };
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            resolved_numeric_tier(),
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("character_image".into()),
                reference_count: 1,
                use_pid: true,
                has_phases: true,
                overlay: Some(identity.overlay_key()),
            },
        )
        .unwrap();
        context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
        assert_eq!(
            safety_check(&contract, resolved_numeric_tier(), &identity, &context),
            MemorySafetyDecision::Accept
        );
        context.evidence_revision = "borrowed-sdxl-evidence".into();
        assert!(matches!(
            safety_check(&contract, resolved_numeric_tier(), &identity, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
        context.overlay = Some("instantid-v1/identity/a2/p1/r1/artifacts-a".into());
        assert!(matches!(
            safety_check(&contract, resolved_numeric_tier(), &identity, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// Executable memory semantics and the request/evidence schema are independent axes. Sharing one
    /// literal made a bump to either silently restate the other.
    #[test]
    fn calibration_identity_is_not_the_request_evidence_revision() {
        let fingerprint = provider_contract().calibration.unwrap().fingerprint;
        assert_ne!(fingerprint, REQUEST_EVIDENCE_REVISION);
        assert!(!fingerprint.is_empty());
    }

    /// Write a synthetic composition whose components have deliberately distinct element counts, so
    /// a swapped assignment cannot pass. Returns the paths plus the exact per-field byte totals
    /// derived from the tensors actually written.
    pub(crate) fn priced_paths(temp: &tempfile::TempDir) -> (InstantIdPaths, u64, u64, u64, u64) {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;

        let root = temp.path().join("instantid_priced");
        let write = |relative: &str, rows: usize, columns: usize| -> u64 {
            let path = root.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let mut tensors = HashMap::new();
            tensors.insert(
                "x.weight".to_string(),
                Tensor::zeros((rows, columns), DType::F32, &Device::Cpu).unwrap(),
            );
            candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
            // Written F32, materialized fp16: two bytes per element, derived from the shape written
            // here rather than pinned to a literal.
            (rows as u64) * (columns as u64) * FLOAT_WIDTH
        };
        let conditioning = write("sdxl/text_encoder/model.fp16.safetensors", 16, 8)
            + write("sdxl/text_encoder_2/model.fp16.safetensors", 12, 8);
        let transformer = write("sdxl/unet/diffusion_pytorch_model.fp16.safetensors", 64, 32);
        for component in ["unet", "text_encoder", "text_encoder_2"] {
            std::fs::write(root.join("sdxl").join(component).join("config.json"), b"{}").unwrap();
        }
        let decoder = write("vae/diffusion_pytorch_model.safetensors", 4, 2);
        let overlay = write("identitynet/diffusion_pytorch_model.safetensors", 24, 16)
            + write("ip-adapter.safetensors", 6, 4);
        let paths = InstantIdPaths {
            sdxl_base: root.join("sdxl"),
            identitynet: WeightsSource::Dir(root.join("identitynet")),
            ip_adapter: root.join("ip-adapter.safetensors"),
            adapters: Vec::new(),
            sdxl: crate::model::SdxlComponents::for_test(
                WeightsSource::Dir(root.join("sdxl")),
                WeightsSource::Dir(root.join("sdxl")),
                WeightsSource::File(root.join("vae/diffusion_pytorch_model.safetensors")),
            ),
            openpose: None,
            face_dir: None,
        };
        (paths, conditioning, transformer, decoder, overlay)
    }

    #[test]
    fn packed_tiers_bind_actual_headers_and_native_resident_bytes() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use gen_core::{MemoryBehaviorRoute, MemoryStrategy, Quant};
        use std::collections::HashMap;

        for (bits, quant, packed_block_bytes, folded_block_bytes) in
            [(4, Quant::Q4, 20, 18), (8, Quant::Q8, 34, 34)]
        {
            let temp = tempfile::tempdir().unwrap();
            let (paths, _, _, decoder, _) = priced_paths(&temp);
            for (component, file) in [
                ("unet", "diffusion_pytorch_model.safetensors"),
                ("text_encoder", "model.safetensors"),
                ("text_encoder_2", "model.safetensors"),
            ] {
                let dir = paths.sdxl_base.join(component);
                std::fs::write(
                    dir.join("config.json"),
                    format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
                )
                .unwrap();
                let tensors = HashMap::from([
                    (
                        "linear.weight".to_owned(),
                        Tensor::zeros((2, bits * 2), DType::U32, &Device::Cpu).unwrap(),
                    ),
                    (
                        "linear.scales".to_owned(),
                        Tensor::ones((2, 1), DType::F16, &Device::Cpu).unwrap(),
                    ),
                    (
                        "linear.biases".to_owned(),
                        Tensor::zeros((2, 1), DType::F16, &Device::Cpu).unwrap(),
                    ),
                    (
                        "conv.weight".to_owned(),
                        Tensor::zeros((2, 2, 1, 1), DType::F16, &Device::Cpu).unwrap(),
                    ),
                ]);
                candle_gen::candle_core::safetensors::save(&tensors, dir.join(file)).unwrap();
            }
            let control_tensors = HashMap::from([
                (
                    "time_embedding.linear_1.weight".to_owned(),
                    Tensor::zeros((2, 64), DType::F16, &Device::Cpu).unwrap(),
                ),
                (
                    "time_embedding.linear_1.bias".to_owned(),
                    Tensor::zeros((2,), DType::F16, &Device::Cpu).unwrap(),
                ),
                (
                    "conv_in.weight".to_owned(),
                    Tensor::zeros((2, 2, 1, 1), DType::F16, &Device::Cpu).unwrap(),
                ),
            ]);
            candle_gen::candle_core::safetensors::save(
                &control_tensors,
                source_path(&paths.identitynet).join("diffusion_pytorch_model.safetensors"),
            )
            .unwrap();
            let tier = resolved_backbone_tier(&paths.sdxl_base).unwrap();
            assert_eq!(tier.quant, Some(quant));
            let assets = asset_facts(&paths).unwrap();
            let backbone_component = 4 * packed_block_bytes + 8;
            assert_eq!(assets.transformer_bytes, backbone_component);
            assert_eq!(assets.conditioning_bytes, 2 * backbone_component);
            assert_eq!(assets.decoder_bytes, decoder);
            assert_eq!(
                assets.overlay_bytes,
                4 * folded_block_bytes + 8 + 8 + 6 * 4 * 2
            );
            let identity = InstantIdMemoryIdentity {
                route: InstantIdRoute::Identity,
                adapter_count: 0,
                use_pid: false,
                face_restore: false,
                artifact_fingerprint: format!("q{bits}-fixture"),
            };
            let contract = provider_contract_for_tier(tier);
            let mut context = gen_core::standard_memory_behavior_context(
                &contract,
                MemoryStrategy::StagedResidency,
                tier,
                MemoryBehaviorRoute {
                    mode: MemoryMode::Other("character_image".into()),
                    reference_count: 1,
                    use_pid: false,
                    has_phases: false,
                    overlay: Some(identity.overlay_key()),
                },
            )
            .unwrap();
            context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
            assert!(validate_context_for_tier(&contract, tier, &identity, &context).is_ok());
            assert!(validate_context_for_tier(
                &contract,
                resolved_numeric_tier(),
                &identity,
                &context
            )
            .is_err());
            #[cfg(not(any(feature = "cuda", feature = "metal")))]
            assert!(crate::model::InstantId::load_with_memory_context(
                &paths,
                identity.clone(),
                context
            )
            .is_ok());
            // A mislabeled physical tier is rejected even when all component configs agree.
            for component in ["unet", "text_encoder", "text_encoder_2"] {
                std::fs::write(
                    paths.sdxl_base.join(component).join("config.json"),
                    format!(
                        r#"{{"quantization":{{"bits":{},"group_size":64}}}}"#,
                        if bits == 4 { 8 } else { 4 }
                    ),
                )
                .unwrap();
            }
            assert!(resolved_backbone_tier(&paths.sdxl_base)
                .unwrap_err()
                .to_string()
                .contains("declared"));
        }
    }

    /// The two auxiliary networks, written as a synthetic tree beside a [`priced_paths`] fixture.
    /// Returns the OpenPose source, the face dir, and the exact bytes each must add to the overlay.
    pub(crate) fn priced_extras(temp: &tempfile::TempDir) -> (WeightsSource, PathBuf, u64, u64) {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;

        let extra = temp.path().join("instantid_extras");
        let write = |path: PathBuf, rows: usize, columns: usize| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let tensors = HashMap::from([(
                "x.weight".to_owned(),
                Tensor::zeros((rows, columns), DType::F32, &Device::Cpu).unwrap(),
            )]);
            candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
        };
        write(
            extra.join("openpose/diffusion_pytorch_model.safetensors"),
            10,
            8,
        );
        let face = extra.join("face");
        write(face.join(candle_gen_face::ANALYSIS_STACK_FILES[0]), 5, 4);
        write(face.join(candle_gen_face::ANALYSIS_STACK_FILES[1]), 7, 4);
        // A file the shared face layout may hold but `load_on` never reads: never charged.
        write(face.join("bisenet_parsing.safetensors"), 100, 100);
        (
            WeightsSource::Dir(extra.join("openpose")),
            face,
            10 * 8 * FLOAT_WIDTH, // fp16, like every other diffusion component
            (5 * 4 + 7 * 4) * 4,  // f32, the width `candle_gen_face::load_on` coerces to
        )
    }

    /// AC (epic SC-22657, E1): the OpenPose ControlNet and the face-analysis stack are networks the
    /// served generator holds resident on the priced route, so attaching them must move
    /// `overlay_bytes` STRICTLY up — by the OpenPose ControlNet at the fp16 compute width and by the
    /// SCRFD + ArcFace pair at the f32 width `candle_gen_face::load_on` coerces them to.
    ///
    /// Before this they had no field on `InstantIdPaths` at all, so the pose route was admitted with
    /// two whole networks charged nowhere.
    #[test]
    fn openpose_and_the_face_stack_are_priced_into_the_overlay() {
        let temp = tempfile::tempdir().unwrap();
        let (bare, _, _, _, overlay) = priced_paths(&temp);
        let (openpose, face, openpose_bytes, face_bytes) = priced_extras(&temp);

        // Bare composition first — nothing attached, nothing extra charged.
        assert_eq!(asset_facts(&bare).unwrap().overlay_bytes, overlay);

        let mut posed = bare.clone();
        posed.openpose = Some(openpose.clone());
        posed.face_dir = Some(face.clone());
        let priced = asset_facts(&posed).unwrap();
        assert_eq!(priced.overlay_bytes, overlay + openpose_bytes + face_bytes);
        assert!(
            priced.overlay_bytes > overlay,
            "attaching two resident networks must raise the declared overlay"
        );
        // The base fields describe the SDXL trunk only; overlays never leak into them.
        assert_eq!(priced.base_bytes, asset_facts(&bare).unwrap().base_bytes);

        // Each axis moves the price on its own, so one covering for the other cannot pass.
        let mut only_pose = bare.clone();
        only_pose.openpose = Some(openpose);
        assert_eq!(
            asset_facts(&only_pose).unwrap().overlay_bytes,
            overlay + openpose_bytes
        );
        let mut only_face = bare.clone();
        only_face.face_dir = Some(face);
        assert_eq!(
            asset_facts(&only_face).unwrap().overlay_bytes,
            overlay + face_bytes
        );
    }

    /// AC (epic SC-22657, E2): a resolved InstantID composition publishes the SDXL UNet + VAE axes
    /// it actually loads, declines the four a UNet denoiser structurally lacks, and the
    /// weights-free contract publishes none.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let temp = tempfile::tempdir().unwrap();
        let (paths, ..) = priced_paths(&temp);
        let contract = provider_contract_for_paths(&paths).unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // `sdxl_unet_config()` heads are per stage (5/10/20): no uniform head count exists.
                attention_heads: None,
                // Every stage's `out_channels / attention_head_dim` is 64 (320/5, 640/10, 1280/20).
                head_dim: Some(64),
                // A UNet down/mid/up trunk is not a uniform transformer-block stack.
                transformer_blocks: None,
                // The UNet consumes the latent grid directly; nothing is patchified.
                patch_size: None,
                // `sdxl_vae_config().latent_channels` (the staged `sdxl-vae-fp16-fix`).
                latent_channels: Some(4),
                // `block_out_channels` `[128,256,512,512]` = 4 stages => 3 halvings => x8.
                vae_spatial_scale: Some(8),
                // The SDXL `AutoencoderKL` is an image VAE: no temporal axis exists to declare.
                vae_temporal_scale: None,
                // `model::DTYPE` is fp16, the width InstantID materializes at.
                activation_dtype_width: Some(2),
                // The SDXL UNet family's attention: flash at fp16, budget-chunked otherwise.
                attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
            }
        );
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The weights-free contract has resolved no snapshot, so no axis is knowable there.
        assert!(provider_contract().architecture_facts.is_empty());
        let mut unresolved = paths.clone();
        unresolved.sdxl_base = "/__sceneworks_memory_contract_surface__".into();
        assert!(architecture_facts(&unresolved).is_empty());
    }

    #[test]
    fn the_contract_prices_its_declared_asset_and_overlay_bytes_from_disk() {
        let temp = tempfile::tempdir().unwrap();
        let (paths, conditioning, transformer, decoder, overlay) = priced_paths(&temp);
        let contract = provider_contract_for_paths(&paths).unwrap();

        assert!(contract.formula.uses(MemoryFormulaVariable::AssetBytes));
        assert!(contract.formula.uses(MemoryFormulaVariable::OverlayBytes));
        assert_eq!(contract.asset_facts.conditioning_bytes, conditioning);
        assert_eq!(contract.asset_facts.transformer_bytes, transformer);
        assert_eq!(contract.asset_facts.decoder_bytes, decoder);
        assert_eq!(contract.asset_facts.overlay_bytes, overlay);
        assert_eq!(
            contract.asset_facts.base_bytes,
            conditioning + transformer + decoder
        );
        assert_ne!(
            contract.asset_facts,
            MemoryAssetFacts::default(),
            "declared AssetBytes/OverlayBytes variables must not be pinned at zero"
        );
    }
}
