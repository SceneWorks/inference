//! Shared residency vocabulary, route-derived memory contract builders, and execution-observer
//! helpers for the Candle audio lane (`SW-7018`, `E1`, `MEM-1`, `MEM-2`).
//!
//! All Candle audio routes derive their [`MemoryProviderContract`] mechanically from
//! [`RouteMemoryContractSpec`] via `gen_core::route::memory_derive::derive_memory_contract` —
//! zero legacy fixtures and zero hand-authored `MemoryProviderContract` structs.

pub use gen_core::residency::{
    ComponentLifetimeEdge, ComponentLifetimes, ComponentResidencyPolicy, Residency,
    ResidencyRuntime, ResidencyStageDriver, StagedHeavy,
};
pub use gen_core::{
    GenerationMemory, LoadShape, LoadSpec, MemoryAssetFacts, MemoryBackendRealization,
    MemoryBudget, MemoryCacheState, MemoryContractSurfaceSelector, MemoryContractSurfaceTier,
    MemoryExecutionRegistration, MemoryGeometry, MemoryMode, MemoryNumericTier,
    MemoryOptimizationAuthority, MemoryPhase, MemoryProviderContract, MemoryRegistration,
    MemoryRunContext, MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport, OffloadPolicy,
    PhaseObserver, Precision, PreparedExecutionObserver, PreparedMemoryExecution, Quant,
    ResidencyPhaseKind, ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteCudaCapabilityMode, RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryDerivationMode, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteRecord, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease,
};

use crate::AudioError;

/// Shared Candle audio [`ResidencyRuntime`] implementation for [`Residency`] and
/// [`ResidencyStageDriver`] (`SW-7018`).
///
/// Mirrors `candle_gen::residency::CandleResidencyRuntime`: Candle device synchronization is
/// request-local and fallible, so `after_component_drop` is a no-op hook.
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioResidencyRuntime;

impl ResidencyRuntime for AudioResidencyRuntime {
    type Error = AudioError;

    fn after_component_drop() {}
}

/// Eager-only `bf16` selector universe for resident-only audio routes.
pub const AUDIO_RESIDENT_EAGER_BF16_SELECTORS: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
];

/// Eager-only `bf16` / `q8` / `q4` selector universe for quantized audio routes (`yue`, `yue2`).
pub const AUDIO_QUANTIZED_EAGER_SELECTORS: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
];

/// Declarative options for a resident-only Candle audio [`RouteMemoryContractSpec`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioResidentMemoryOptions {
    /// Whether the route accepts runtime adapters (`true` for Stable Audio 3).
    pub allow_adapters: bool,
    /// Whether the route accepts named `LoadSpec::components` entries.
    pub allow_named_components: bool,
    /// Whether the route accepts `Q4` / `Q8` quantized tiers in addition to dense loads.
    pub supports_quantized_tiers: bool,
}

/// Build a canonical resident-only [`RouteMemoryContractSpec`] for a Candle audio generator route
/// (`SW-7018`, `E1`, `MEM-1`, `MEM-2`).
pub fn resident_memory_contract_spec(opts: AudioResidentMemoryOptions) -> RouteMemoryContractSpec {
    let surface_universe = if opts.supports_quantized_tiers {
        RouteMemorySurfaceUniverse::Custom(AUDIO_QUANTIZED_EAGER_SELECTORS)
    } else {
        RouteMemorySurfaceUniverse::Custom(AUDIO_RESIDENT_EAGER_BF16_SELECTORS)
    };
    RouteMemoryContractSpec {
        resident_only: true,
        surface_universe,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unsupported,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::Missing,
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AssetBytesPlusHeadroom,
            base_variables: &[],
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
            allow_adapters: opts.allow_adapters,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: opts.allow_named_components,
        },
        pinned_load_shape: Some(LoadShape::EagerMaterialization),
        lifecycle_phases_override: Some(&[]),
    }
}

/// Derive typed [`ComponentLifetimes`] from an audio route's primary [`gen_core::ResidencySurface`].
pub fn component_lifetimes_for_route(route: &RouteRecord) -> ComponentLifetimes {
    ComponentLifetimes::from_residency_surface(&route.structure.residency)
}

/// Derive a weights-free [`MemoryProviderContract`] for an audio route.
pub fn derive_audio_memory_contract(
    route: &RouteRecord,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    route.memory_contract_for_route(spec)
}

/// Default structural memory safety check for an audio route whose derived contract validates
/// strategy selections against the route's declared rung capabilities.
pub fn default_audio_memory_safety(
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let errors = contract.conformance_errors();
    if !errors.is_empty() {
        return MemorySafetyDecision::rejected(format!(
            "{}: derived audio memory contract failed conformance: {}",
            contract.provider_id,
            errors.join("; ")
        ));
    }
    MemorySafetyDecision::from_validation(contract.validate_selection(&context.selection))
}

fn contract_implements(contract: &MemoryProviderContract, strategy: MemoryStrategy) -> bool {
    contract
        .capability(strategy)
        .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented)
}

/// Build an owned [`PreparedExecutionObserver`] from an audio route's derived contract and
/// component lifetimes (`SW-7018`).
pub fn prepared_audio_execution_observer(
    route: &RouteRecord,
    spec: &LoadSpec,
    request_memory: Option<&GenerationMemory>,
) -> gen_core::Result<PreparedExecutionObserver<'static>> {
    let contract = route.memory_contract_for_route(spec)?;
    let lifetimes = component_lifetimes_for_route(route);
    let strategy = match request_memory {
        Some(mem)
            if mem.stream_transformer_blocks
                && contract_implements(&contract, MemoryStrategy::BoundedTransformerResidency) =>
        {
            MemoryStrategy::BoundedTransformerResidency
        }
        Some(mem)
            if mem.chunk_attention
                && contract_implements(&contract, MemoryStrategy::BoundedAttention) =>
        {
            MemoryStrategy::BoundedAttention
        }
        Some(mem)
            if mem.tile_vae_decode
                && contract_implements(&contract, MemoryStrategy::BoundedDecode) =>
        {
            MemoryStrategy::BoundedDecode
        }
        Some(mem)
            if mem.stage_residency
                && contract_implements(&contract, MemoryStrategy::StagedResidency) =>
        {
            MemoryStrategy::StagedResidency
        }
        _ => MemoryStrategy::Resident,
    };
    let effective_lifetimes = if request_memory.is_some_and(|mem| mem.stage_residency)
        && contract_implements(&contract, MemoryStrategy::StagedResidency)
    {
        lifetimes
    } else {
        lifetimes.as_resident()
    };
    let tier = MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    };
    let selection = contract.representative_selection(strategy, tier, false)?;
    let (calibration_abi, calibration_fingerprint) = contract
        .calibration
        .as_ref()
        .map(|cal| (cal.abi, cal.fingerprint.clone()))
        .unwrap_or_else(|| (gen_core::MEMORY_CALIBRATION_ABI, String::new()));
    let context = MemoryRunContext {
        selection,
        optimization_authority: if strategy == MemoryStrategy::Resident {
            MemoryOptimizationAuthority::Resident
        } else {
            MemoryOptimizationAuthority::Estimated
        },
        calibration_abi,
        calibration_fingerprint,
        load_shape: spec.load_shape,
        mode: MemoryMode::Other("audio".into()),
        has_reference: false,
        use_pid: false,
        has_phases: false,
        geometry: MemoryGeometry {
            width: 1,
            height: 1,
            batch: 1,
            frames: 1,
            reference_count: 0,
        },
        reference_resources: None,
        overlay: None,
        budget: MemoryBudget {
            total_bytes: u64::MAX,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 0,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: "audio-route-derived".into(),
        low_res_start: None,
    };
    let execution = PreparedMemoryExecution::from_contract(&contract, &context)?
        .with_component_lifetimes(Some(effective_lifetimes));
    Ok(PreparedExecutionObserver::owned(execution))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{
        AudioSurface, LatentCodecDeclaration, Modality, ModelBinding, ProductLimits,
        ResidencyPhaseNode, ResidencySurface, RouteBindings, RouteDefaults, RouteStructure,
        SeedAndBatchSemantics, SeedScheme, WeightPlanDeclaration, WeightSourceKind, WeightsSource,
    };
    use std::path::PathBuf;

    fn sample_audio_route() -> RouteRecord {
        fn desc() -> gen_core::ModelDescriptor {
            sample_audio_route().compute_descriptor()
        }
        fn load(_: &LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
            Err(gen_core::Error::Unsupported("fixture".into()))
        }
        RouteRecord {
            route_id: "audio_residency_fixture",
            family: "fixture",
            backend: "candle",
            modality: Modality::Audio,
            mac_only: false,
            structure: RouteStructure {
                denoiser: ModelBinding::non_diffusion("fixture_ar"),
                latent_codec: LatentCodecDeclaration {
                    codec_id: Some("fixture_vocoder"),
                    ..Default::default()
                }
                .with_tiling_law(&crate::codec::AUDIO_CODEC_TILING_LAW),
                adapters: gen_core::AdapterSurface::unsupported(),
                residency: ResidencySurface {
                    lifetime_graph: vec![
                        ResidencyPhaseNode::new(
                            ResidencyPhaseKind::AudioSynthesize,
                            ["fixture_ar"],
                            false,
                        ),
                        ResidencyPhaseNode::new(
                            ResidencyPhaseKind::Decode,
                            ["fixture_vocoder"],
                            false,
                        ),
                    ],
                    ..Default::default()
                },
                weight_plan: WeightPlanDeclaration {
                    source_kind: WeightSourceKind::SnapshotDirectory,
                    ..Default::default()
                },
                audio: AudioSurface {
                    sample_rates: vec![24_000],
                    ..Default::default()
                },
                memory_contract: Some(resident_memory_contract_spec(
                    AudioResidentMemoryOptions::default(),
                )),
                ..Default::default()
            },
            limits: ProductLimits::default(),
            seed_and_batch: SeedAndBatchSemantics {
                seed_scheme: SeedScheme::DeterministicSynthesis,
                max_count: 1,
                supports_prompt_batch: false,
            },
            defaults: RouteDefaults {
                audio_sample_rate: Some(24_000),
                ..Default::default()
            },
            bindings: RouteBindings::generator(desc, load),
        }
    }

    #[test]
    fn resident_audio_route_derives_conforming_memory_contract_and_lifetimes() {
        let route = sample_audio_route();
        gen_core::verify_route_conformance(&route).unwrap();
        let lifetimes = component_lifetimes_for_route(&route);
        assert_eq!(
            lifetimes.policy_for("fixture_ar"),
            Some(ComponentResidencyPolicy::KeepResident)
        );
        assert_eq!(
            lifetimes.components_live_in_phase(ResidencyPhaseKind::AudioSynthesize),
            vec!["fixture_ar".to_string(), "fixture_vocoder".to_string()]
        );

        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/nonexistent-audio")));
        let contract = derive_audio_memory_contract(&route, &spec).unwrap();
        assert_eq!(contract.provider_id, "audio_residency_fixture");
        assert!(contract.conformance_errors().is_empty());

        let observer = prepared_audio_execution_observer(&route, &spec, None).unwrap();
        assert_eq!(
            observer.execution().selection.strategy,
            MemoryStrategy::Resident
        );
    }

    #[test]
    fn audio_residency_stage_driver_runs_warm_and_staged_phases() {
        let residency: Residency<&'static str, &'static str, AudioResidencyRuntime> =
            Residency::request_scoped(|_| Ok("encoder"), |_, _| Ok("synth"));
        let lifetimes = ComponentLifetimes {
            edges: vec![
                ComponentLifetimeEdge::new(
                    "encoder",
                    ResidencyPhaseKind::ConditioningEncode,
                    ComponentResidencyPolicy::DropAfterPhase(
                        ResidencyPhaseKind::ConditioningEncode,
                    ),
                ),
                ComponentLifetimeEdge::new(
                    "synth",
                    ResidencyPhaseKind::AudioSynthesize,
                    ComponentResidencyPolicy::ReloadPerRequest,
                ),
            ],
        };
        let driver = residency
            .stage_driver(None, lifetimes, true, false)
            .unwrap();
        assert!(driver.stage_residency());
        let cancel = gen_core::CancelFlag::new();
        let mut progress = Vec::new();
        let out = driver
            .run_two_phase(
                &cancel,
                false,
                &mut |p| progress.push(p),
                |enc| Ok(format!("{enc}:cond")),
                |_| Ok(()),
                |synth, cond, _| Ok(format!("{synth}({cond})")),
            )
            .unwrap();
        assert_eq!(out, "synth(encoder:cond)");
        assert!(!progress.is_empty());
    }
}
