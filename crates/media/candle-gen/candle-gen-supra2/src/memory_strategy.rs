//! Structural resident memory contract: byte facts from the safetensors headers of exactly the
//! tensors the provider materializes (shared with the MLX twin through
//! [`gen_core_checkpoint::supra2::memory_asset_facts`]). No calibration is claimed (the terminal campaign
//! measures).
//!
//! [`gen_core_checkpoint::supra2::memory_asset_facts`]: gen_core_checkpoint::supra2::memory_asset_facts

use candle_gen::gen_core::*;
use gen_core_checkpoint::supra2::{
    memory_architecture_facts, memory_asset_facts, BundleCheck, Supra2Config, Supra2Sources,
    PROVIDER_ID,
};

pub const DECODE_TILE_EDGES: &[u32] = &[256, 192, 128];
pub const DECODE_TILE_EDGE: u32 = 256;
pub const DECODE_OVERLAP: u32 = 64;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
pub const STATIC_CALIBRATION_FINGERPRINT: &str = "supra2-candle-v1";

const SUPRA2_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::ConditioningTokenCount,
];

const SUPRA2_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const SUPRA2_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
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
            window_sizes: SUPRA2_WINDOW_SIZES,
            components: SUPRA2_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
            withheld_reason: None,
            dense_only: true,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: SUPRA2_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(STATIC_CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::Fixed(STATIC_CALIBRATION_FINGERPRINT),
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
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
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)
        .map(|sources| architecture_facts(&sources.bundle.manifest.config))
        .unwrap_or_default()
}

pub(crate) fn runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> Result<RouteMemoryRuntimeFacts> {
    let sources = Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: memory_asset_facts(&sources)?,
        architecture_facts_override: Some(architecture_facts(&sources.bundle.manifest.config)),
        ..Default::default()
    })
}

pub(crate) fn contract_with_facts_for_spec(
    spec: &LoadSpec,
    cfg: &Supra2Config,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    crate::model::route()
        .derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                asset_facts: f,
                architecture_facts_override: Some(architecture_facts(cfg)),
                ..Default::default()
            },
        )
        .expect("supra2 memory contract derivation should not fail")
}

pub(crate) fn contract_with_facts(
    cfg: &Supra2Config,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    contract_with_facts_for_spec(
        &LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new())),
        cfg,
        f,
    )
}

pub(crate) fn contract_for(spec: &LoadSpec, s: &Supra2Sources) -> Result<MemoryProviderContract> {
    Ok(contract_with_facts_for_spec(
        spec,
        &s.bundle.manifest.config,
        memory_asset_facts(s)?,
    ))
}

/// Admission queries read sizes only; the load re-verifies every digest.
pub(crate) fn contract(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::model::route().memory_contract_for_route(spec)
}

/// The DiT + SD VAE architecture axes of a resolved bundle (shared derivation:
/// [`memory_architecture_facts`]). Candle publishes them only from a materialized bundle; the
/// weights-free witness carries `MemoryArchitectureFacts::default()`.
pub(crate) fn architecture_facts(cfg: &Supra2Config) -> MemoryArchitectureFacts {
    memory_architecture_facts(cfg)
}

/// Text-to-image only (shared with MLX: [`supra2::memory_safety`]).
///
/// [`supra2::memory_safety`]: gen_core_checkpoint::supra2::memory_safety
pub(crate) fn safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core_checkpoint::supra2::memory_safety(spec, contract, context)
}

fn route_gate(
    _contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> Result<()> {
    if context.geometry.reference_count != 0 || context.use_pid || context.has_phases {
        return Err(Error::Unsupported(
            "Supra2-IMG supports text-to-image only".into(),
        ));
    }
    Ok(())
}

const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    tier: MemoryProfileTier::Requested,
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::TEXT_TO_IMAGE])
        .implemented_only(),
    ..ProviderMemoryProfile::STANDARD
};

pub(crate) fn valid_behavior_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> Result<Vec<MemoryBehaviorFixture>> {
    standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn prepare_execution_with_device(
    spec: &LoadSpec,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Result<Option<MemoryRunHandle<'static>>> {
    let decision = safety(spec, contract, context);
    let blocks = contract
        .architecture_facts
        .transformer_blocks
        .unwrap_or(Supra2Config::published().depth as u32) as usize;
    candle_gen::request_scope::prepare_candle_execution(
        decision,
        PROVIDER_ID,
        device,
        contract,
        context,
        |plan| {
            plan.with_component_lifetimes(Some(ComponentLifetimes::for_staged_schedule(
                StagedWeightSchedule::ThreeStage,
            )))
            .with_transformer_blocks(blocks)
        },
    )
}

fn prepare_admitted_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_device(
        spec,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
    )
}

pub(crate) const fn memory_execution() -> MemoryExecutionRegistration {
    MemoryExecutionRegistration {
        provider_id: PROVIDER_ID,
        valid_fixtures: valid_behavior_fixtures,
        prepare_execution: prepare_admitted_execution,
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Supra2MemoryOptions {
    pub(crate) stage_residency: bool,
    pub(crate) decode_tiling: Option<tiling::TilingConfig>,
    pub(crate) attn_scores_budget: Option<usize>,
    pub(crate) stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> Result<Supra2MemoryOptions> {
    let Some(memory) = req.memory else {
        return Ok(Supra2MemoryOptions {
            stage_residency: spec.offload_policy == OffloadPolicy::Sequential,
            decode_tiling: None,
            attn_scores_budget: None,
            stream_window_size: (spec.load_shape == LoadShape::DeferredMaterialization)
                .then_some(TRANSFORMER_WINDOW_SIZE as usize),
        });
    };

    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(Error::Unsupported(format!(
            "{PROVIDER_ID}: decode tile geometry requires tile_vae_decode = true"
        )));
    } else {
        None
    };

    let attn_scores_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: attention chunk size {chunk} is outside published domain ({ATTENTION_CHUNK_SIZE})"
            )));
        }
        Some(chunk as usize)
    } else if memory.attention_chunk_size.is_some() {
        return Err(Error::Unsupported(format!(
            "{PROVIDER_ID}: attention_chunk_size requires chunk_attention = true"
        )));
    } else {
        None
    };

    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: stream_transformer_blocks requires stage_residency = true"
            )));
        }
        if spec.load_shape != LoadShape::DeferredMaterialization {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: stream_transformer_blocks requires DeferredMaterialization"
            )));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != TransformerComponent::Dit {
                return Err(Error::Unsupported(format!(
                    "{PROVIDER_ID}: unsupported transformer_window_component {component:?}"
                )));
            }
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if window != TRANSFORMER_WINDOW_SIZE {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: transformer_window_size {window} is outside published domain ({TRANSFORMER_WINDOW_SIZE})"
            )));
        }
        Some(window as usize)
    } else if memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(Error::Unsupported(format!(
            "{PROVIDER_ID}: transformer window parameters require stream_transformer_blocks = true"
        )));
    } else if spec.load_shape == LoadShape::DeferredMaterialization {
        Some(TRANSFORMER_WINDOW_SIZE as usize)
    } else {
        None
    };

    Ok(Supra2MemoryOptions {
        stage_residency: memory.stage_residency || spec.offload_policy == OffloadPolicy::Sequential,
        decode_tiling,
        attn_scores_budget,
        stream_window_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn architecture_facts_follow_the_published_geometry() {
        let a = architecture_facts(&Supra2Config::published());
        assert_eq!(a.attention_heads, Some(9));
        assert_eq!(a.head_dim, Some(64));
        assert_eq!(a.transformer_blocks, Some(14));
        assert_eq!(a.patch_size, Some(2));
        assert_eq!(a.latent_channels, Some(4));
        assert_eq!(a.vae_spatial_scale, Some(8));
        assert_eq!(a.activation_dtype_width, Some(4));
    }

    #[test]
    fn weights_free_witness_is_dense_staged_and_fact_free() {
        let route = crate::model::route();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()));
        let c = route.weights_free_memory_contract(&spec).unwrap();
        assert_eq!(c.asset_facts, MemoryAssetFacts::default());
        assert_eq!(c.architecture_facts, MemoryArchitectureFacts::default());
        assert!(matches!(
            c.backend,
            MemoryBackendRealization::CandleCuda {
                device_residency: true,
                ..
            }
        ));
        assert!(matches!(
            c.capability(MemoryStrategy::StagedResidency)
                .map(|cap| &cap.support),
            Some(MemoryStrategySupport::Implemented)
        ));
        assert!(matches!(
            c.capability(MemoryStrategy::BoundedDecode)
                .map(|cap| &cap.support),
            Some(MemoryStrategySupport::Implemented)
        ));
        assert!(matches!(
            c.capability(MemoryStrategy::BoundedAttention)
                .map(|cap| &cap.support),
            Some(MemoryStrategySupport::Implemented)
        ));
        let mut q = spec.clone();
        q.quantize = Some(Quant::Q4);
        assert!(route.weights_free_memory_contract(&q).is_err());
        let with_components = spec
            .clone()
            .with_component(
                gen_core_checkpoint::supra2::TEXT_ENCODER_COMPONENT,
                WeightsSource::Dir("/nonexistent-flan-t5".into()),
            )
            .with_component(
                gen_core_checkpoint::supra2::VAE_COMPONENT,
                WeightsSource::Dir("/nonexistent-sd-vae".into()),
            );
        assert!(route.weights_free_memory_contract(&with_components).is_ok());
        let specs = route.memory_contract_surface_specs().unwrap();
        assert_eq!(specs.len(), 4);
        assert!(specs
            .iter()
            .all(|s| s.selector.tier == MemoryContractSurfaceTier::Bf16));
    }

    #[test]
    fn resident_deferred_load_and_memory_options_align_with_surface() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_load_shape(LoadShape::DeferredMaterialization);
        let load_err =
            crate::Supra2Image::load_on_device(&spec, candle_gen::candle_core::Device::Cpu)
                .err()
                .expect("nonexistent dir still fails source resolution");
        assert!(
            !load_err.to_string().contains("OffloadPolicy::Sequential"),
            "unexpected offload-policy rejection: {load_err}"
        );

        let req = GenerationRequest::default();
        let default_opts = resolve_request_memory_options(&spec, &req).unwrap();
        assert!(!default_opts.stage_residency);
        assert_eq!(
            default_opts.stream_window_size,
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );

        let mut non_staged = req.clone();
        non_staged.memory = Some(GenerationMemory::default());
        let non_staged_opts = resolve_request_memory_options(&spec, &non_staged).unwrap();
        assert!(!non_staged_opts.stage_residency);
        assert_eq!(
            non_staged_opts.stream_window_size,
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );

        let mut streamed = req.clone();
        streamed.memory = Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(TRANSFORMER_WINDOW_SIZE),
            transformer_window_component: Some(TransformerComponent::Dit),
            ..Default::default()
        });
        let streamed_opts = resolve_request_memory_options(&spec, &streamed).unwrap();
        assert!(streamed_opts.stage_residency);
        assert_eq!(
            streamed_opts.stream_window_size,
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );

        let eager_spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::EagerMaterialization);
        assert!(resolve_request_memory_options(&eager_spec, &streamed).is_err());
    }
}
