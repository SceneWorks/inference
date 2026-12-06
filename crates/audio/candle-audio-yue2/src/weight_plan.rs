//! Declarative [`WeightPlan`], route-derived [`RouteMemoryContractSpec`], and shared
//! [`ComponentLifetimes`] helpers for YuE2 (`SW-7018`, `E1`, `WGT-1`, `MEM-1`, `MEM-2`).

use std::path::PathBuf;

use candle_audio::gen_core::{
    CancelFlag, LoadSpec, MemoryFormulaVariable, MemoryPhase, MemoryProviderContract,
    MemoryRegistration, MemoryRunContext, MemorySafetyDecision, Quant, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteCudaCapabilityMode,
    RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent,
};
use candle_audio::residency::{
    component_lifetimes_for_route, default_audio_memory_safety, ComponentLifetimes,
    ComponentResidencyPolicy, ResidencyPhaseKind,
};
use candle_audio::weight_plan::{
    audio_component_plan, execute_audio_weight_lifecycle_for_paths, BlockLayout, ComponentPlan,
    ComponentTier, NoopLifecycleHooks, PlannedDtype, WeightPlan, WeightPlanReceipt,
};
use candle_audio::Result;

use crate::provider::{route, PROVIDER_ID};

/// YuE2-3B Mixture-of-Transformers (AR + NAR) component plan.
pub fn yue2_mot_component_plan() -> ComponentPlan {
    audio_component_plan(
        "mot_backbone",
        true,
        None,
        "yue2-3b-mot-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::follow_selected(),
        BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: 28,
            streamable: true,
        },
        &[],
    )
}

/// YuE2 Oobleck VAE component plan (standard or legacy decoder, always F32).
pub fn yue2_vae_component_plan() -> ComponentPlan {
    audio_component_plan(
        "vae",
        true,
        None,
        "yue2-oobleck-vae-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "yue2-vae-f32-floor",
            "YuE2 Oobleck VAE runs dense in F32 across all MoT quantization tiers",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for YuE2.
pub fn yue2_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "yue2_candle",
        vec![yue2_mot_component_plan(), yue2_vae_component_plan()],
    )
}

/// Execute the 10-stage Candle [`WeightPlan`] lifecycle over a resolved YuE2 `.safetensors` file.
pub fn execute_yue2_safetensors_lifecycle<T>(
    component_id: &str,
    path: PathBuf,
    selected_tier: Option<Quant>,
    load: impl FnOnce() -> Result<T>,
) -> Result<(T, WeightPlanReceipt)> {
    let plan = yue2_weight_plan();
    let dir = path
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let cancel = CancelFlag::new();
    let mut hooks = NoopLifecycleHooks;
    execute_audio_weight_lifecycle_for_paths(
        &plan,
        component_id,
        &dir,
        &[path],
        selected_tier,
        None,
        &cancel,
        &mut hooks,
        |_compiled| load(),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |v, receipt| Ok((v, receipt)),
    )
}

const YUE2_3B_ATTENTION_HEADS: u32 = 16;
const YUE2_MIN_ATTENTION_SCORE_ELEMENTS: u32 =
    YUE2_3B_ATTENTION_HEADS * (crate::protocol::CONTEXT as u32);
const YUE2_DECODE_TILE_EDGES: &[u32] = &[256, 512, 1024];
const YUE2_DECODE_OVERLAPS: &[u32] = &[crate::vae::DEFAULT_HALO_FRAMES as u32];
const YUE2_ATTENTION_CHUNK_SIZES: &[u32] = &[
    YUE2_MIN_ATTENTION_SCORE_ELEMENTS * 64,
    YUE2_MIN_ATTENTION_SCORE_ELEMENTS * 128,
    YUE2_MIN_ATTENTION_SCORE_ELEMENTS * (crate::nar::UPSTREAM_QUERY_TILE as u32),
];
const YUE2_LIFECYCLE_PHASES: &[MemoryPhase] = &[
    MemoryPhase::Conditioning,
    MemoryPhase::Denoise,
    MemoryPhase::Decode,
];
const YUE2_FORMULA_VARS: &[MemoryFormulaVariable] = &[MemoryFormulaVariable::AssetBytes];
/// Supported MoT decoder layer streaming windows (`OPT-20`).
pub const YUE2_MOT_WINDOW_SIZES: &[u32] = &[1, 2, 4];
const YUE2_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

/// Declarative [`RouteMemoryContractSpec`] for YuE2 covering Rung 1 (`StagedResidency` /
/// `offload_ar`), Rung 2 (`BoundedDecode` / halo-crop VAE tiling), Rung 3
/// (`BoundedAttention` / query-tiled acoustic attention), and Rung 4
/// (`BoundedTransformerResidency` / host-streamed MoT layers under
/// `LoadShape::DeferredMaterialization`).
pub fn yue2_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Always,
            host_to_device_block_materialization: RouteCudaCapabilityMode::WhenStreamable,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: YUE2_DECODE_TILE_EDGES,
            overlaps: YUE2_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: YUE2_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: YUE2_MOT_WINDOW_SIZES,
            components: YUE2_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AssetBytesPlusHeadroom,
            base_variables: YUE2_FORMULA_VARS,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: true,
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
        lifecycle_phases_override: Some(YUE2_LIFECYCLE_PHASES),
    }
}

/// Derive typed [`ComponentLifetimes`] for YuE2 from the route's
/// [`candle_audio::gen_core::ResidencySurface`], toggling `"yue2_3b_ar"` between
/// `DropAfterPhase(AudioSynthesize)` (staged `offload_ar`) and `KeepResident` (resident baseline).
pub fn yue2_component_lifetimes(stage_residency: bool) -> ComponentLifetimes {
    let base = component_lifetimes_for_route(&route());
    if stage_residency {
        base
    } else {
        base.as_resident()
    }
}

/// True when `lifetimes` requests shedding the AR component during the acoustic stage
/// (`offload_ar`).
pub fn ar_offload_enabled(lifetimes: &ComponentLifetimes) -> bool {
    matches!(
        lifetimes.policy_for("yue2_3b_ar"),
        Some(ComponentResidencyPolicy::DropAfterPhase(
            ResidencyPhaseKind::AudioSynthesize
        ))
    )
}

fn memory_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route().memory_contract_for_route(spec)
}

fn memory_safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    default_audio_memory_safety(spec, contract, context)
}

pub(crate) const MEMORY_REGISTRATION: MemoryRegistration = MemoryRegistration {
    provider_id: PROVIDER_ID,
    contract: memory_contract,
    safety_check: memory_safety,
};

#[cfg(test)]
mod tests {
    use super::*;
    use candle_audio::gen_core::{LoadShape, MemoryStrategy, OffloadPolicy, WeightsSource};

    #[test]
    fn yue2_route_carries_valid_weight_plan_and_computed_memory_contract_surfaces() {
        let r = route();
        let plan = r.structure.weight_plan.plan.as_ref().unwrap();
        plan.validate_definition().unwrap();
        candle_audio::gen_core::verify_route_conformance(&r).unwrap();

        let surfaces = r.derive_memory_contract_surfaces().unwrap();
        assert_eq!(
            surfaces.len(),
            12,
            "bf16/q8/q4 x resident/sequential x eager/deferred"
        );
        let has = |contract: &MemoryProviderContract, strat: MemoryStrategy| {
            contract.capability(strat).is_some_and(|c| {
                c.support == candle_audio::residency::MemoryStrategySupport::Implemented
            })
        };
        for s in &surfaces {
            assert!(s.contract.conformance_errors().is_empty());
            assert!(has(&s.contract, MemoryStrategy::BoundedDecode));
            assert!(has(&s.contract, MemoryStrategy::BoundedAttention));
            let expected_staged = s.selector.offload_policy == OffloadPolicy::Sequential;
            assert_eq!(
                has(&s.contract, MemoryStrategy::StagedResidency),
                expected_staged
            );
            let expected_stream = s.selector.load_shape == LoadShape::DeferredMaterialization;
            assert_eq!(
                has(&s.contract, MemoryStrategy::BoundedTransformerResidency),
                expected_stream
            );
        }

        let staged = yue2_component_lifetimes(true);
        assert!(ar_offload_enabled(&staged));
        let resident = yue2_component_lifetimes(false);
        assert!(!ar_offload_enabled(&resident));

        let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/nonexistent-yue2")));
        spec.offload_policy = OffloadPolicy::Sequential;
        spec.load_shape = LoadShape::DeferredMaterialization;
        let obs = candle_audio::residency::prepared_audio_execution_observer(
            &r,
            &spec,
            Some(&candle_audio::residency::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
        )
        .unwrap();
        assert_eq!(
            obs.execution().selection.strategy,
            MemoryStrategy::StagedResidency
        );

        let obs_r2 = candle_audio::residency::prepared_audio_execution_observer(
            &r,
            &spec,
            Some(&candle_audio::residency::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                ..Default::default()
            }),
        )
        .unwrap();
        assert_eq!(
            obs_r2.execution().selection.strategy,
            MemoryStrategy::BoundedDecode
        );

        let obs_r3 = candle_audio::residency::prepared_audio_execution_observer(
            &r,
            &spec,
            Some(&candle_audio::residency::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                chunk_attention: true,
                ..Default::default()
            }),
        )
        .unwrap();
        assert_eq!(
            obs_r3.execution().selection.strategy,
            MemoryStrategy::BoundedAttention
        );

        let obs_r4 = candle_audio::residency::prepared_audio_execution_observer(
            &r,
            &spec,
            Some(&candle_audio::residency::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                chunk_attention: true,
                stream_transformer_blocks: true,
                transformer_window_size: Some(1),
                ..Default::default()
            }),
        )
        .unwrap();
        assert_eq!(
            obs_r4.execution().selection.strategy,
            MemoryStrategy::BoundedTransformerResidency
        );
    }

    #[test]
    fn yue2_contract_representative_selections_are_accepted_by_provider_memory_options() {
        let r = route();
        let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/nonexistent-yue2")));
        spec.offload_policy = OffloadPolicy::Sequential;
        spec.load_shape = LoadShape::DeferredMaterialization;
        let contract = r.memory_contract_for_route(&spec).unwrap();
        let tier = candle_audio::residency::MemoryNumericTier {
            precision: spec.precision,
            quant: spec.quantize,
            component_precision_floors: &[],
        };
        let base = crate::provider::engine_options(&spec);
        let attention = (YUE2_3B_ATTENTION_HEADS as usize, crate::protocol::CONTEXT);

        // R1: StagedResidency
        let sel_r1 = contract
            .representative_selection(MemoryStrategy::StagedResidency, tier, false)
            .unwrap();
        let mem_r1 = contract.generation_memory(&sel_r1);
        let opts_r1 = crate::provider::memory_options(mem_r1.as_ref(), &base, attention)
            .unwrap()
            .expect("R1 yields EngineOptions");
        assert!(opts_r1.nar.offload_ar);

        // R2: BoundedDecode
        let sel_r2 = contract
            .representative_selection(MemoryStrategy::BoundedDecode, tier, false)
            .unwrap();
        let mem_r2 = contract.generation_memory(&sel_r2);
        let opts_r2 = crate::provider::memory_options(mem_r2.as_ref(), &base, attention)
            .unwrap()
            .expect("R2 yields EngineOptions");
        assert_eq!(opts_r2.decode.halo_frames, crate::vae::DEFAULT_HALO_FRAMES);
        assert_eq!(
            opts_r2.decode.core_frames(),
            Some(YUE2_DECODE_TILE_EDGES[0] as usize)
        );

        // R3: BoundedAttention
        let sel_r3 = contract
            .representative_selection(MemoryStrategy::BoundedAttention, tier, false)
            .unwrap();
        let mem_r3 = contract.generation_memory(&sel_r3);
        let opts_r3 = crate::provider::memory_options(mem_r3.as_ref(), &base, attention)
            .unwrap()
            .expect("R3 yields EngineOptions");
        assert_eq!(
            opts_r3.nar.query_tile,
            crate::nar::QueryTile::ScoreElements(YUE2_ATTENTION_CHUNK_SIZES[0] as usize)
        );

        // R4: BoundedTransformerResidency
        let sel_r4 = contract
            .representative_selection(MemoryStrategy::BoundedTransformerResidency, tier, false)
            .unwrap();
        let mem_r4 = contract.generation_memory(&sel_r4);
        let opts_r4 = crate::provider::memory_options(mem_r4.as_ref(), &base, attention)
            .unwrap()
            .expect("R4 yields EngineOptions");
        assert_eq!(
            opts_r4.layer_residency,
            crate::model::LayerResidency::HostStreamed {
                window: YUE2_MOT_WINDOW_SIZES[0] as usize,
            }
        );
    }
}
