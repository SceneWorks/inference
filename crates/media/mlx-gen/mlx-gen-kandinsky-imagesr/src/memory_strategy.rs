//! Route-derived request-memory contract and admission surface for Kandinsky ImageSR 2.0 on MLX
//! (`kandinsky_imagesr_2`, SW-7278).
//!
//! Uses [`RouteMemoryContractSpec`] + [`ProviderMemoryProfile`] + `gen_core::standard_*` with zero
//! hand-authored `MemoryProviderContract` construction.
//!
//! ## Rung summary
//!
//! - **Rung 0 (`Resident`)**: Implemented — baked 50-block DiT + 16ch FLUX `AutoencoderKl2d`.
//! - **Rung 1 (`StagedResidency`)**: Structurally not applicable — zero-text conditioning is
//!   pre-baked into safetensors tables (no text encoder exists), and every tile runs VAE encode →
//!   DiT → VAE decode.
//! - **Rung 2 (`BoundedDecode`)**: Structurally not applicable — Kandinsky ImageSR 2.0 tiles every
//!   request unconditionally at the fixed baked output tile size (`1024×1024`, `128×128` latent),
//!   so per-tile VAE decode is already the resident baseline rather than a selectable rung.
//! - **Rung 3 (`BoundedAttention`)**: Implemented — self-attention routes through
//!   `mlx_layers::attention::AttentionOp::attend`, honoring query-row chunking when selected via
//!   `GenerationMemory::chunk_attention`.
//! - **Rung 4 (`BoundedTransformerResidency`)**: Missing — the transformer is loaded eagerly.

use gen_core_kandinsky_imagesr::{
    ImageSrResources, TransformerConfig, HEAD_DIM, IN_VISUAL_DIM, MODEL_ID, NUM_HEADS,
    NUM_VISUAL_BLOCKS, PATCH_SIZE, VAE_SPATIAL_DOWNSAMPLE,
};
use mlx_gen::asset_facts::{projected_safetensors_bytes, ResidentProjection};
use mlx_gen::gen_core::{
    self, ComponentLifetimes, Error as CoreError, GenerationMemory, LoadSpec,
    MemoryArchitectureFacts, MemoryAssetFacts, MemoryBehaviorFixture, MemoryExecutionRegistration,
    MemoryFixtureMode, MemoryFixtureRoute, MemoryFormulaVariable, MemoryMode, MemoryNumericTier,
    MemoryProfileFixtures, MemoryProfileGates, MemoryProfileTier, MemoryProviderContract,
    MemoryRegistration, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision, MemoryStrategy,
    Precision, ProviderMemoryProfile, ResidentRequestMemory, Result as CoreResult,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteStaticArchitectureFacts, RouteSynchronizedPhaseRelease,
};
use mlx_gen::{AttentionBudget, AttentionPlan, CancelFlag};

/// Static weights-free / derived calibration fingerprint for `kandinsky_imagesr_2` on MLX.
///
/// No measured activation anchor is claimed here; terminal campaigns own measured anchors.
pub const STATIC_CALIBRATION_FINGERPRINT: &str = "kandinsky-imagesr-2-mlx-derived-v1";

/// [`MemoryMode::Other`] key for Kandinsky ImageSR 2.0 super-resolution requests.
pub const SUPER_RESOLUTION_MEMORY_MODE: &str = "super_resolution";

/// Score-element budget for Rung-3 query-row bounded self-attention (`64 Mi` score elements).
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;

const FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
];

const STAGED_RESIDENCY_REASON: &str = "kandinsky_imagesr_2 has no text encoder: zero-text conditioning is pre-baked into safetensors tables, and every tile runs VAE encode -> DiT -> VAE decode";

const BOUNDED_DECODE_REASON: &str = "kandinsky_imagesr_2 unconditionally tiles at the fixed baked 1024x1024 tile geometry (128x128 latent), so per-tile VAE decode is the resident baseline rather than a selectable rung";

fn static_architecture_facts() -> RouteStaticArchitectureFacts {
    RouteStaticArchitectureFacts {
        attention_heads: Some(NUM_HEADS as u32),
        head_dim: Some(HEAD_DIM as u32),
        transformer_blocks: Some(NUM_VISUAL_BLOCKS as u32),
        patch_size: Some(PATCH_SIZE[1] as u32),
        latent_channels: Some(IN_VISUAL_DIM as u32),
        vae_spatial_scale: Some(VAE_SPATIAL_DOWNSAMPLE),
        vae_temporal_scale: Some(1),
        activation_dtype_width: Some(2),
    }
}

pub(crate) fn architecture_facts_for(
    transformer: &TransformerConfig,
    precision: Precision,
) -> MemoryArchitectureFacts {
    MemoryArchitectureFacts {
        attention_heads: u32::try_from(transformer.num_heads()).ok(),
        head_dim: u32::try_from(transformer.head_dim()).ok(),
        transformer_blocks: u32::try_from(transformer.num_visual_blocks).ok(),
        patch_size: u32::try_from(transformer.patch_size[1]).ok(),
        latent_channels: u32::try_from(transformer.in_visual_dim).ok(),
        vae_spatial_scale: Some(VAE_SPATIAL_DOWNSAMPLE),
        vae_temporal_scale: Some(1),
        activation_dtype_width: Some(match precision {
            Precision::Fp32 => 4,
            Precision::Bf16 => 2,
        }),
        attention_score_budget_elements: None,
    }
}

/// Declarative [`RouteMemoryContractSpec`] attached to [`crate::transform::route`].
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::StructurallyNotApplicable(
            STAGED_RESIDENCY_REASON,
        ),
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::StructurallyNotApplicable(BOUNDED_DECODE_REASON),
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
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
            weights_free: RouteCalibrationSource::Fixed(STATIC_CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::Fixed(STATIC_CALIBRATION_FINGERPRINT),
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_architecture_facts()),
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

/// Validate [`LoadSpec`] axes before touching disk or building a contract.
pub fn validate_load(provider_id: &str, spec: &LoadSpec) -> CoreResult<()> {
    if provider_id != MODEL_ID {
        return Err(CoreError::Unsupported(format!(
            "{provider_id}: not the MLX Kandinsky ImageSR 2.0 provider"
        )));
    }
    if let Some(quant) = spec.quantize {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: LoadSpec::quantize {quant:?} is not supported — Kandinsky ImageSR 2.0 runs dense BF16/FP32"
        )));
    }
    if !matches!(spec.precision, Precision::Bf16 | Precision::Fp32) {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: LoadSpec::precision {:?} is not supported (expected Bf16 or Fp32)",
            spec.precision
        )));
    }
    let unsupported = [
        ("adapters", !spec.adapters.is_empty()),
        ("control", spec.control.is_some()),
        ("extra_controls", !spec.extra_controls.is_empty()),
        ("ip_adapter", spec.ip_adapter.is_some()),
        ("pid", spec.pid.is_some()),
        ("identity", spec.identity.is_some()),
        ("text_encoder", spec.text_encoder.is_some()),
    ];
    for (slot, set) in unsupported {
        if set {
            return Err(CoreError::Unsupported(format!(
                "{MODEL_ID}: LoadSpec::{slot} is not supported by Kandinsky ImageSR 2.0"
            )));
        }
    }
    Ok(())
}

fn is_fp32_transformer_tensor(name: &str) -> bool {
    name == "time_embed_table"
        || name.contains("xattn_bias_table")
        || name.contains("out_layer.modulation")
        || name.contains("visual_modulation.out_layer")
}

/// Price materialized safetensors bytes for `resources` at `precision`.
pub(crate) fn asset_facts_for(
    resources: &ImageSrResources,
    precision: Precision,
) -> CoreResult<MemoryAssetFacts> {
    let transformer_bytes =
        projected_safetensors_bytes(&resources.transformer_weights_path, |h| {
            if precision == Precision::Fp32 || is_fp32_transformer_tensor(&h.name) {
                ResidentProjection::Float32
            } else {
                ResidentProjection::Bfloat16
            }
        })?;
    let vae_bytes = projected_safetensors_bytes(&resources.vae_weights_path, |_| {
        if precision == Precision::Fp32 {
            ResidentProjection::Float32
        } else {
            ResidentProjection::Bfloat16
        }
    })?;
    let base_bytes = transformer_bytes.checked_add(vae_bytes).ok_or_else(|| {
        CoreError::Msg(format!("{MODEL_ID}: resident component byte sum overflow"))
    })?;
    Ok(MemoryAssetFacts {
        base_bytes,
        conditioning_bytes: 0,
        transformer_bytes,
        decoder_bytes: vae_bytes,
        overlay_bytes: 0,
    })
}

pub(crate) fn runtime_facts_for(
    resources: &ImageSrResources,
    precision: Precision,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: asset_facts_for(resources, precision)?,
        architecture_facts_override: Some(architecture_facts_for(
            &resources.transformer,
            precision,
        )),
        ..RouteMemoryRuntimeFacts::default()
    })
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    validate_load(provider_id, spec)?;
    let resources = ImageSrResources::from_spec(spec)?;
    runtime_facts_for(&resources, spec.precision)
}

/// Derive the production [`MemoryProviderContract`] from the route record and live snapshot facts.
pub fn contract_for(spec: &LoadSpec) -> CoreResult<MemoryProviderContract> {
    crate::transform::route()
        .derive_memory_contract(spec, gen_core::RouteMemoryDerivationMode::Production)
}

/// Derive the [`MemoryProviderContract`] from already-resolved [`ImageSrResources`].
pub(crate) fn contract_for_resources(
    spec: &LoadSpec,
    resources: &ImageSrResources,
) -> CoreResult<MemoryProviderContract> {
    let facts = runtime_facts_for(resources, spec.precision)?;
    crate::transform::route().derive_memory_contract_with_overrides(
        spec,
        gen_core::RouteMemoryDerivationMode::Production,
        facts,
    )
}

/// Memory mode used for admission on `kandinsky_imagesr_2`.
pub fn memory_mode() -> MemoryMode {
    MemoryMode::Other(SUPER_RESOLUTION_MEMORY_MODE.to_owned())
}

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<()> {
    if contract.provider_id != MODEL_ID {
        return Err(CoreError::Unsupported(format!(
            "{}: not the MLX Kandinsky ImageSR 2.0 contract",
            contract.provider_id
        )));
    }
    if context.mode != memory_mode() {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: this route's request surface is {:?}; got {:?}",
            SUPER_RESOLUTION_MEMORY_MODE,
            context.mode.as_key()
        )));
    }
    if context.geometry.reference_count > 0 {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: the super-resolution route takes no reference images"
        )));
    }
    if context.use_pid {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: there is no PiD decoder on this route"
        )));
    }
    if context.geometry.frames > 1 {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: a still-image route cannot admit {} frames",
            context.geometry.frames
        )));
    }
    if context.geometry.batch != 1 {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: one image per request, got batch {}",
            context.geometry.batch
        )));
    }
    Ok(())
}

const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    tier: MemoryProfileTier::Requested,
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::new(
        MemoryFixtureMode::Other(SUPER_RESOLUTION_MEMORY_MODE),
        0,
    )])
    .implemented_only(),
    ..ProviderMemoryProfile::STANDARD
};

/// Provider safety check shared between registry admission and loaded [`crate::KandinskyImageSR`].
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// Safety check for an already-loaded [`crate::KandinskyImageSR`] holding its compute precision.
pub(crate) fn loaded_safety_check(
    precision: Precision,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let tier = MemoryNumericTier {
        precision,
        quant: None,
        component_precision_floors: &[],
    };
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, tier)
}

pub(crate) fn valid_behavior_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

fn admitted_execution(
    _family_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    if !context.selection.strategy.is_optimized() {
        return Ok(None);
    }
    let blocks = contract
        .architecture_facts
        .transformer_blocks
        .map_or(NUM_VISUAL_BLOCKS, |b| b as usize);
    let lifetimes =
        ComponentLifetimes::from_residency_surface(&crate::transform::route().structure.residency);
    let mut plan =
        mlx_gen::request_scope::MlxExecutionPlan::from_contract(MODEL_ID, contract, context)?
            .with_component_lifetimes(Some(lifetimes))
            .with_transformer_blocks(blocks)?;
    plan.authorize_selected_geometry_decode(contract, context)?;
    Ok(Some(plan.into_handle(
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )))
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        admitted_execution,
    )
}

/// Resolve the request-scoped [`AttentionPlan`] from optional `TransformRequest::memory`.
pub(crate) fn resolve_attention_plan<'a>(
    memory: Option<GenerationMemory>,
    cancel: &'a CancelFlag,
) -> mlx_gen::Result<AttentionPlan<'a>> {
    let Some(memory) = memory else {
        return Ok(AttentionPlan::UNBOUNDED.with_cancel(cancel));
    };
    if memory.stage_residency {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{MODEL_ID}: staged residency is structurally not applicable on this route"
        )));
    }
    if memory.tile_vae_decode
        || memory.decode_tile_edge.is_some()
        || memory.decode_overlap.is_some()
    {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{MODEL_ID}: bounded VAE decode tiling is structurally not applicable (1024x1024 tiles are the resident baseline)"
        )));
    }
    if memory.stream_transformer_blocks
        || memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{MODEL_ID}: bounded transformer residency (block streaming) is not implemented on this route"
        )));
    }
    if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{MODEL_ID}: attention_chunk_size {chunk} is outside published domain ({ATTENTION_CHUNK_SIZE})"
            )));
        }
        return Ok(
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(u64::from(chunk), true))
                .with_cancel(cancel),
        );
    }
    if memory.attention_chunk_size.is_some() {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{MODEL_ID}: attention_chunk_size requires chunk_attention = true"
        )));
    }
    Ok(AttentionPlan::UNBOUNDED.with_cancel(cancel))
}

/// Composed memory-strategy registration paired with [`crate::transform::route`].
pub const MEMORY_REGISTRATION: MemoryRegistration = MemoryRegistration {
    provider_id: MODEL_ID,
    contract: contract_for,
    safety_check,
};

/// Memory-execution registration paired with [`crate::transform::route`].
pub const MEMORY_EXECUTION_REGISTRATION: MemoryExecutionRegistration =
    MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: valid_behavior_fixtures,
        prepare_execution: registered_prepare_execution,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::{MemoryStrategySupport, WeightsSource};

    #[test]
    fn weights_free_contract_derives_published_architecture_and_rungs() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-kandinsky".into()));
        let contract = crate::transform::route()
            .weights_free_memory_contract(&spec)
            .unwrap();
        assert_eq!(contract.provider_id, MODEL_ID);
        assert_eq!(contract.asset_facts, MemoryAssetFacts::default());
        assert_eq!(contract.architecture_facts.attention_heads, Some(20));
        assert_eq!(contract.architecture_facts.head_dim, Some(128));
        assert_eq!(contract.architecture_facts.transformer_blocks, Some(50));
        assert_eq!(contract.architecture_facts.patch_size, Some(2));
        assert_eq!(contract.architecture_facts.latent_channels, Some(16));
        assert_eq!(contract.architecture_facts.vae_spatial_scale, Some(8));
        assert!(matches!(
            contract
                .capability(MemoryStrategy::StagedResidency)
                .map(|c| &c.support),
            Some(MemoryStrategySupport::StructurallyNotApplicable { .. })
        ));
        assert!(matches!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .map(|c| &c.support),
            Some(MemoryStrategySupport::StructurallyNotApplicable { .. })
        ));
        assert!(matches!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .map(|c| &c.support),
            Some(MemoryStrategySupport::Implemented)
        ));
        assert!(matches!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .map(|c| &c.support),
            Some(MemoryStrategySupport::Missing)
        ));
        assert_eq!(
            crate::transform::route()
                .memory_contract_surface_specs()
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn safety_check_admits_super_resolution_and_refuses_invalid_modes() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-kandinsky".into()));
        let contract = crate::transform::route()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let fixtures =
            valid_behavior_fixtures(&spec, &contract, MemoryStrategy::BoundedAttention).unwrap();
        assert_eq!(fixtures.len(), 1);
        let ok = safety_check(&spec, &contract, &fixtures[0].context);
        assert!(
            matches!(ok, MemorySafetyDecision::Accept),
            "expected allowed, got {ok:?}"
        );

        let mut wrong_mode = fixtures[0].context.clone();
        wrong_mode.mode = MemoryMode::TextToImage;
        let rejected = safety_check(&spec, &contract, &wrong_mode);
        assert!(
            matches!(rejected, MemorySafetyDecision::Reject { .. }),
            "wrong mode must be refused, got {rejected:?}"
        );
    }

    #[test]
    fn resolve_attention_plan_validates_memory_knobs() {
        let cancel = CancelFlag::new();
        assert!(resolve_attention_plan(None, &cancel)
            .unwrap()
            .budget
            .is_unbounded());

        let chunked = GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
            ..Default::default()
        };
        let plan = resolve_attention_plan(Some(chunked), &cancel).unwrap();
        assert!(!plan.budget.is_unbounded());

        let bad_chunk = GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(1024),
            ..Default::default()
        };
        assert!(resolve_attention_plan(Some(bad_chunk), &cancel).is_err());

        let staged = GenerationMemory {
            stage_residency: true,
            ..Default::default()
        };
        assert!(resolve_attention_plan(Some(staged), &cancel).is_err());

        let streamed = GenerationMemory {
            stream_transformer_blocks: true,
            ..Default::default()
        };
        assert!(resolve_attention_plan(Some(streamed), &cancel).is_err());
    }
}
