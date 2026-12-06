//! Structural resident memory contract: byte facts from the safetensors headers of exactly the
//! tensors the provider materializes. No calibration is claimed (the terminal campaign measures).

use gen_core_checkpoint::supra2::{
    memory_architecture_facts, memory_asset_facts, BundleCheck, Supra2Config, PROVIDER_ID,
};
use mlx_gen::gen_core::*;

use crate::model::Supra2Sources;

pub const DECODE_TILE_EDGES: &[u32] = &[256, 192, 128];
pub const DECODE_TILE_EDGE: u32 = 256;
pub const DECODE_OVERLAP: u32 = 64;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
pub const STATIC_CALIBRATION_FINGERPRINT: &str = "supra2-mlx-v1";

const SUPRA2_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::ConditioningTokenCount,
];

const SUPRA2_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const SUPRA2_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

fn static_architecture_facts() -> RouteStaticArchitectureFacts {
    let arch = memory_architecture_facts(&Supra2Config::published());
    RouteStaticArchitectureFacts {
        attention_heads: arch.attention_heads,
        head_dim: arch.head_dim,
        transformer_blocks: arch.transformer_blocks,
        patch_size: arch.patch_size,
        latent_channels: arch.latent_channels,
        vae_spatial_scale: arch.vae_spatial_scale,
        vae_temporal_scale: arch.vae_temporal_scale,
        activation_dtype_width: arch.activation_dtype_width,
    }
}

pub(crate) fn supra2_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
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
        architecture: RouteMemoryArchitectureSpec::Static(static_architecture_facts()),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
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
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// Resident bytes (shared with the Candle port): see [`memory_asset_facts`].
pub(crate) fn facts(s: &Supra2Sources) -> Result<MemoryAssetFacts> {
    memory_asset_facts(s)
}

pub(crate) fn runtime_facts(provider_id: &str, spec: &LoadSpec) -> Result<RouteMemoryRuntimeFacts> {
    if provider_id != PROVIDER_ID {
        return Err(Error::Unsupported(format!(
            "unknown Supra2 provider {provider_id}"
        )));
    }
    let sources = Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: facts(&sources)?,
        architecture_facts_override: Some(memory_architecture_facts(
            &sources.bundle.manifest.config,
        )),
        ..RouteMemoryRuntimeFacts::default()
    })
}

pub(crate) fn contract_with_facts_for_spec(
    spec: &LoadSpec,
    cfg: &Supra2Config,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    let runtime = RouteMemoryRuntimeFacts {
        asset_facts: f,
        architecture_facts_override: Some(memory_architecture_facts(cfg)),
        ..RouteMemoryRuntimeFacts::default()
    };
    crate::model::route_supra2()
        .derive_memory_contract_with_overrides(spec, RouteMemoryDerivationMode::Production, runtime)
        .expect("Supra2 route contract derivation")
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
        facts(s)?,
    ))
}

pub(crate) fn contract(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    contract_for(
        spec,
        &Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)?,
    )
}

/// Weights-free surface: derived from [`crate::model::route_supra2()`].
#[cfg(test)]
pub(crate) fn fixture(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::model::route_supra2().weights_free_memory_contract(spec)
}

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

pub(crate) fn prepare_execution_with_cleanup(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> Result<Option<MemoryRunHandle<'static>>> {
    let blocks = contract
        .architecture_facts
        .transformer_blocks
        .unwrap_or(Supra2Config::published().depth as u32) as usize;
    let lifetimes = ComponentLifetimes::from_residency_surface(
        &crate::model::route_supra2().structure.residency,
    );
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety(spec, contract, context),
        cleanup,
        PROVIDER_ID,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(blocks)
        },
    )
}

fn prepare_admitted_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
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
    pub(crate) decode_tiling: Option<mlx_gen::tiling::TilingConfig>,
    pub(crate) attn_budget: Option<u64>,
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
            attn_budget: None,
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
        Some(mlx_gen::tiling::TilingConfig::spatial_only(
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

    let attn_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: attention chunk size {chunk} is outside published domain ({ATTENTION_CHUNK_SIZE})"
            )));
        }
        Some(chunk as u64)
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
        attn_budget,
        stream_window_size,
    })
}

#[cfg(test)]
mod cpu_tests {
    use super::*;

    #[test]
    fn weights_free_surface_carries_the_published_geometry() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()));
        let c = fixture(&spec).unwrap();
        assert_eq!(c.asset_facts, MemoryAssetFacts::default());
        let a = c.architecture_facts;
        assert_eq!(a.attention_heads, Some(9));
        assert_eq!(a.head_dim, Some(64));
        assert_eq!(a.transformer_blocks, Some(14));
        assert_eq!(a.patch_size, Some(2));
        assert_eq!(a.latent_channels, Some(4));
        assert_eq!(a.vae_spatial_scale, Some(8));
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
        assert_eq!(
            crate::model::route_supra2()
                .memory_contract_surface_specs()
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn resident_deferred_load_and_memory_options_align_with_surface() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_load_shape(LoadShape::DeferredMaterialization);
        let load_err = crate::Supra2Image::load(&spec)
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
