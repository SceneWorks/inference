//! Route-derived request-memory contract for Candle Kandinsky ImageSR 2.0 (`SW-7279`).
//!
//! | rung | strategy | `kandinsky_imagesr_2` |
//! |---|---|---|
//! | 0 | `Resident` | **implemented** — baked transformer + bundled FLUX.1 VAE resident on device |
//! | 1 | `StagedResidency` | structurally not applicable — no text encoder; both transformer and VAE run on every tile |
//! | 2 | `BoundedDecode` | structurally not applicable — unconditional fixed `baked_latent_size * 8` (1024 px) tiling bounds VAE decode per tile |
//! | 3 | `BoundedAttention` | **implemented** — self-attention routes through `AttentionOp` with request-scoped query-row chunking |
//! | 4 | `BoundedTransformerResidency` | missing — no block-streaming loader |

use std::path::Path;

use candle_gen::candle_core::DType;
use candle_gen::gen_core::weightsmeta::{safetensors_path_tensor_headers, SafetensorsTensorHeader};
use candle_gen::gen_core::{
    self, GenerationMemory, LoadSpec, MemoryArchitectureFacts, MemoryArchitectureSource,
    MemoryAssetFacts, MemoryBehaviorFixture, MemoryFixtureMode, MemoryFixtureRoute,
    MemoryFormulaVariable, MemoryGeometry, MemoryNumericTier, MemoryProfileFixtures,
    MemoryProfileGates, MemoryProviderContract, MemoryRunContext, MemoryRunHandle,
    MemorySafetyDecision, MemoryStrategy, ProviderMemoryProfile, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease,
};
use gen_core_kandinsky_imagesr::{
    ImageSrPlan, ImageSrResources, TransformerConfig, VaeConfig, CONFIG_JSON_FILE, MODEL_ID,
    TRANSFORMER_SUBDIR, VAE_SUBDIR,
};

use crate::transform::compute_dtype;
use crate::transformer::is_fp32_module_key;

/// Content fingerprint of the BF16 Kandinsky ImageSR 2.0 Candle memory contract.
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "kandinsky-imagesr-2-candle-derived-2026-12-16-v1";

/// Shared rung-3 attention score budget (64 Mi elements), matching `CONSTRAINED_ATTN_SCORES_BUDGET`.
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;

/// `MemoryRunContext::mode` key for the Kandinsky ImageSR 2.0 super-resolution transform.
pub const MEMORY_MODE: &str = "super_resolution";

const ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
];
const CALIBRATION_PINS: &[(&str, &str)] = &[
    ("bf16", MEMORY_CALIBRATION_FINGERPRINT),
    (
        "fp32",
        "kandinsky-imagesr-2-fp32-candle-derived-2026-12-16-v1",
    ),
];
const STAGED_REASON: &str = "kandinsky_imagesr_2 loads no text encoder; its bundled FLUX.1 VAE encodes and decodes every tile around the transformer forward, so both components stay resident";
const DECODE_REASON: &str = "kandinsky_imagesr_2 unconditionally tiles inputs into fixed baked_latent_size * 8 (1024 px) tiles before VAE encode/decode, so decoder scratch is already bounded per tile";

/// The dtype this build materializes weights in on its production device (`candle_gen::default_device`).
pub fn production_compute_dtype(spec: &LoadSpec) -> DType {
    if cfg!(any(feature = "cuda", feature = "metal")) {
        compute_dtype(spec)
    } else {
        DType::F32
    }
}

fn tensor_bytes(header: &SafetensorsTensorHeader, float_width: u64) -> gen_core::Result<u64> {
    if header.is_float() {
        header.materialized_bytes(float_width)
    } else {
        Ok(header.data_bytes)
    }
}

/// Price the Kandinsky ImageSR transformer safetensors file at its actual loaded widths:
/// FP32 for `_keep_in_fp32_modules` keys and `compute_width` for the remaining tensors.
pub fn transformer_bytes(file: &Path, compute_width: u64) -> gen_core::Result<u64> {
    let headers = safetensors_path_tensor_headers(file)?;
    let parts = headers
        .iter()
        .map(|h| {
            let width = if is_fp32_module_key(&h.name) {
                4
            } else {
                compute_width
            };
            tensor_bytes(h, width)
        })
        .collect::<gen_core::Result<Vec<_>>>()?;
    gen_core::checked_byte_total(MODEL_ID, "transformer", parts)
}

/// Price the bundled FLUX.1 VAE safetensors file at `vae_width` bytes per float element.
pub fn vae_bytes(file: &Path, vae_width: u64) -> gen_core::Result<u64> {
    let headers = safetensors_path_tensor_headers(file)?;
    let parts = headers
        .iter()
        .map(|h| tensor_bytes(h, vae_width))
        .collect::<gen_core::Result<Vec<_>>>()?;
    gen_core::checked_byte_total(MODEL_ID, "vae", parts)
}

fn architecture_facts_from_snapshot(
    _model_id: &str,
    root: &Path,
    spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let Ok(tf) =
        TransformerConfig::from_path(&root.join(TRANSFORMER_SUBDIR).join(CONFIG_JSON_FILE))
    else {
        return MemoryArchitectureFacts::default();
    };
    let vae = VaeConfig::from_path(&root.join(VAE_SUBDIR).join(CONFIG_JSON_FILE)).ok();
    MemoryArchitectureFacts {
        attention_heads: af::declared(tf.num_heads()),
        head_dim: af::declared(tf.head_dim()),
        transformer_blocks: af::declared(tf.num_visual_blocks),
        patch_size: af::declared(tf.patch_size[1]),
        latent_channels: af::declared(tf.in_visual_dim),
        vae_spatial_scale: vae.as_ref().map(VaeConfig::spatial_downsample_factor),
        vae_temporal_scale: vae.as_ref().map(|_| 1),
        activation_dtype_width: u32::try_from(production_compute_dtype(spec).size_in_bytes()).ok(),
        attention_score_budget_elements: None,
    }
}

const FIXTURE_ROUTES: &[MemoryFixtureRoute] = &[MemoryFixtureRoute::new(
    MemoryFixtureMode::Other(MEMORY_MODE),
    0,
)];

fn route_gate(
    _contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    if context.mode.as_key() != MEMORY_MODE {
        return Err(unsupported(format!(
            "{MODEL_ID}: this route's memory mode is `{MEMORY_MODE}`; got `{}`",
            context.mode.as_key()
        )));
    }
    if context.geometry.reference_count != 0 || context.geometry.batch != 1 {
        return Err(unsupported(format!(
            "{MODEL_ID}: one source image per request and no reference images"
        )));
    }
    if context.geometry.frames > 1 {
        return Err(unsupported(format!(
            "{MODEL_ID}: a still-image route cannot admit {} frames",
            context.geometry.frames
        )));
    }
    if context.use_pid {
        return Err(unsupported(format!(
            "{MODEL_ID}: there is no PiD decoder on this route"
        )));
    }
    Ok(())
}

const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(FIXTURE_ROUTES).implemented_only(),
    architecture: Some(MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..ProviderMemoryProfile::STANDARD
};

pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::StructurallyNotApplicable(STAGED_REASON),
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::StructurallyNotApplicable(DECODE_REASON),
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::Affine,
            base_variables: FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "kandinsky-imagesr-2-{tier}-candle-derived-2026-12-16-v1",
                route_label: "",
                pins: CALIBRATION_PINS,
            },
            production_default: RouteCalibrationSource::Template {
                template: "kandinsky-imagesr-2-{tier}-candle-derived-2026-12-16-v1",
                route_label: "",
                pins: CALIBRATION_PINS,
            },
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: false,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: true,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: Some(&[]),
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

pub(crate) fn runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let resources = ImageSrResources::from_spec(spec)?;
    let width = production_compute_dtype(spec).size_in_bytes() as u64;
    let transformer = transformer_bytes(&resources.transformer_weights_path, width)?;
    let decoder = vae_bytes(&resources.vae_weights_path, width)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: transformer.saturating_add(decoder),
            conditioning_bytes: 0,
            transformer_bytes: transformer,
            decoder_bytes: decoder,
            overlay_bytes: 0,
        },
        ..Default::default()
    })
}

/// Weights-free memory contract for registry conformance checks.
pub fn weights_free_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::transform::refuse_unsupported_spec(spec)?;
    crate::route_composed().weights_free_memory_contract(spec)
}

/// Executable memory contract for a real on-disk snapshot load.
pub fn contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_composed().memory_contract_for_route(spec)
}

/// Admission geometry of one planned Kandinsky ImageSR 2.0 request.
pub fn memory_geometry(plan: &ImageSrPlan) -> MemoryGeometry {
    MemoryGeometry {
        width: plan.output.width,
        height: plan.output.height,
        batch: 1,
        frames: 1,
        reference_count: 0,
    }
}

fn unsupported(message: String) -> gen_core::Error {
    gen_core::Error::Unsupported(message)
}

/// Shared-handshake safety check for `kandinsky_imagesr_2`.
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// Validate and resolve the optional request-scoped attention budget on `TransformRequest::memory`.
pub(crate) fn request_attention_budget(
    memory: Option<GenerationMemory>,
) -> gen_core::Result<Option<usize>> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    if memory.stage_residency {
        return Err(unsupported(format!(
            "{MODEL_ID}: staged residency is structurally not applicable on this encoder-free route"
        )));
    }
    if memory.tile_vae_decode
        || memory.decode_tile_edge.is_some()
        || memory.decode_overlap.is_some()
    {
        return Err(unsupported(format!(
            "{MODEL_ID}: bounded decode is structurally not applicable; tiling is unconditional at fixed tile_size"
        )));
    }
    if memory.stream_transformer_blocks
        || memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(unsupported(format!(
            "{MODEL_ID}: bounded transformer residency is not implemented on this route"
        )));
    }
    if !memory.chunk_attention {
        if memory.attention_chunk_size.is_some() {
            return Err(unsupported(format!(
                "{MODEL_ID}: attention_chunk_size was provided with chunk_attention=false"
            )));
        }
        return Ok(None);
    }
    let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
    if chunk != ATTENTION_CHUNK_SIZE {
        return Err(unsupported(format!(
            "{MODEL_ID}: attention_chunk_size={chunk} is outside [{ATTENTION_CHUNK_SIZE}]"
        )));
    }
    Ok(Some(chunk as usize))
}

fn valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

fn build_candle_execution(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    if !context.selection.strategy.is_optimized() {
        return Ok(None);
    }
    candle_gen::request_scope::prepare_candle_execution(
        MemorySafetyDecision::Accept,
        provider_id,
        candle_gen::default_device()?,
        contract,
        context,
        Ok,
    )
}

fn prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        build_candle_execution,
    )
}

/// Shared-ladder memory registration for `kandinsky_imagesr_2`.
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract,
    safety_check,
};

pub(crate) const fn memory_execution_registration() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures,
        prepare_execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        MemoryBehaviorRoute, MemoryMode, MemoryStrategySupport, OffloadPolicy, Precision, Quant,
        WeightsSource,
    };

    #[test]
    fn weights_free_contract_and_safety_check_conform() {
        let spec = LoadSpec::new(WeightsSource::Dir("/__nonexistent_kandinsky__".into()));
        let contract = weights_free_contract(&spec).unwrap();
        assert_eq!(contract.provider_id, MODEL_ID);
        assert_eq!(
            contract.architecture_facts,
            MemoryArchitectureFacts::default()
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::Resident)
                .unwrap()
                .support,
            MemoryStrategySupport::Implemented
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .support,
            MemoryStrategySupport::Implemented
        );
        assert!(matches!(
            contract
                .capability(MemoryStrategy::StagedResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::StructurallyNotApplicable { .. }
        ));
        assert!(matches!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .support,
            MemoryStrategySupport::StructurallyNotApplicable { .. }
        ));

        let ctx = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedAttention,
            MEMORY_PROFILE.tier.resolve(&spec, &contract).unwrap(),
            MemoryBehaviorRoute {
                mode: MemoryMode::Other(MEMORY_MODE.to_owned()),
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        assert_eq!(
            safety_check(&spec, &contract, &ctx),
            MemorySafetyDecision::Accept
        );

        let mut bad_mode = ctx.clone();
        bad_mode.mode = MemoryMode::TextToImage;
        assert!(matches!(
            safety_check(&spec, &contract, &bad_mode),
            MemorySafetyDecision::Reject { .. }
        ));

        let mut bad_spec = spec.clone();
        bad_spec.quantize = Some(Quant::Q4);
        assert!(weights_free_contract(&bad_spec).is_err());

        let mut fp32_spec = LoadSpec::new(WeightsSource::Dir("/__nonexistent_kandinsky__".into()))
            .with_offload_policy(OffloadPolicy::Sequential);
        fp32_spec.precision = Precision::Fp32;
        let fp32_contract = weights_free_contract(&fp32_spec).unwrap();
        assert_eq!(
            fp32_contract.calibration.as_ref().unwrap().fingerprint,
            "kandinsky-imagesr-2-fp32-candle-derived-2026-12-16-v1"
        );
    }

    #[test]
    fn request_attention_budget_validates_memory_knobs() {
        assert_eq!(request_attention_budget(None).unwrap(), None);
        assert_eq!(
            request_attention_budget(Some(GenerationMemory::default())).unwrap(),
            None
        );

        let bounded = GenerationMemory {
            chunk_attention: true,
            ..Default::default()
        };
        assert_eq!(
            request_attention_budget(Some(bounded)).unwrap(),
            Some(ATTENTION_CHUNK_SIZE as usize)
        );

        let bad_chunk = GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(1024),
            ..Default::default()
        };
        assert!(request_attention_budget(Some(bad_chunk)).is_err());

        let staged = GenerationMemory {
            stage_residency: true,
            ..Default::default()
        };
        assert!(request_attention_budget(Some(staged)).is_err());

        let decode = GenerationMemory {
            tile_vae_decode: true,
            ..Default::default()
        };
        assert!(request_attention_budget(Some(decode)).is_err());

        let streamed = GenerationMemory {
            stream_transformer_blocks: true,
            ..Default::default()
        };
        assert!(request_attention_budget(Some(streamed)).is_err());
    }
}
