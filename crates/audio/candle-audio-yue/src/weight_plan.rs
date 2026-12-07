//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for YuE lyrics2song
//! (all six language × mode routes; `SW-7018`, `E1`, `WGT-1`, `REG-1`).

use candle_audio::gen_core::{
    LoadSpec, MemoryFormulaVariable, MemoryProviderContract, MemoryRegistration, MemoryRunContext,
    MemorySafetyDecision, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteCudaCapabilityMode, RouteCudaWindowMaterialization,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent,
};
use candle_audio::residency::default_audio_memory_safety;
use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

use crate::config::{Language, Mode, Variant};
use crate::model::route_for;

/// Supported stage-1 decoder layer streaming windows (`OPT-20`).
pub const YUE_STAGE1_WINDOW_SIZES: &[u32] = &[1, 2, 4];
const YUE_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const YUE_FORMULA_VARS: &[MemoryFormulaVariable] = &[MemoryFormulaVariable::AssetBytes];

pub fn yue_stage1_component_plan() -> ComponentPlan {
    audio_component_plan(
        "stage1_7b",
        true,
        None,
        "yue-stage1-7b-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::follow_selected(),
        BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: 32,
            streamable: true,
        },
        &[],
    )
}

pub fn yue_stage2_component_plan() -> ComponentPlan {
    audio_component_plan(
        "stage2_1b",
        true,
        None,
        "yue-stage2-1b-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::follow_selected(),
        BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: 16,
            streamable: false,
        },
        &[],
    )
}

pub fn yue_codec_component_plan() -> ComponentPlan {
    audio_component_plan(
        "xcodec_vocos",
        true,
        None,
        "yue-xcodec-vocos-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "yue-codec-f32-floor",
            "YuE XCodec + Vocos upsamplers run dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for YuE routes.
pub fn yue_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "yue_candle",
        vec![
            yue_stage1_component_plan(),
            yue_stage2_component_plan(),
            yue_codec_component_plan(),
        ],
    )
}

/// Declarative [`RouteMemoryContractSpec`] for all six YuE routes (`OPT-20` Rung 4
/// `BoundedTransformerResidency` host-streamed stage-1 decoder layers under
/// `LoadShape::DeferredMaterialization`).
pub fn yue_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Always,
            host_to_device_block_materialization: RouteCudaCapabilityMode::WhenStreamable,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unsupported,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::Missing,
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: YUE_STAGE1_WINDOW_SIZES,
            components: YUE_WINDOW_COMPONENTS,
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
            base_variables: YUE_FORMULA_VARS,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: true,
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

fn memory_safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    default_audio_memory_safety(spec, contract, context)
}

fn contract_en_cot(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(Variant::new(Language::En, Mode::Cot)).memory_contract_for_route(spec)
}
fn contract_en_icl(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(Variant::new(Language::En, Mode::Icl)).memory_contract_for_route(spec)
}
fn contract_zh_cot(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(Variant::new(Language::Zh, Mode::Cot)).memory_contract_for_route(spec)
}
fn contract_zh_icl(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(Variant::new(Language::Zh, Mode::Icl)).memory_contract_for_route(spec)
}
fn contract_jp_kr_cot(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(Variant::new(Language::JpKr, Mode::Cot)).memory_contract_for_route(spec)
}
fn contract_jp_kr_icl(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(Variant::new(Language::JpKr, Mode::Icl)).memory_contract_for_route(spec)
}

pub(crate) fn memory_registration_for(variant: Variant) -> MemoryRegistration {
    let contract = match (variant.language, variant.mode) {
        (Language::En, Mode::Cot) => contract_en_cot,
        (Language::En, Mode::Icl) => contract_en_icl,
        (Language::Zh, Mode::Cot) => contract_zh_cot,
        (Language::Zh, Mode::Icl) => contract_zh_icl,
        (Language::JpKr, Mode::Cot) => contract_jp_kr_cot,
        (Language::JpKr, Mode::Icl) => contract_jp_kr_icl,
    };
    MemoryRegistration {
        provider_id: variant.id(),
        contract,
        safety_check: memory_safety,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use candle_audio::gen_core::{
        LoadShape, LoadSpec, MemoryStrategy, MemoryStrategySupport, WeightsSource,
    };

    use super::*;

    #[test]
    fn all_yue_routes_carry_valid_weight_plan_and_memory_contracts() {
        let reg = crate::provider_registry().unwrap();
        assert_eq!(reg.route_records().len(), 6);
        for r in reg.route_records() {
            r.structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap()
                .validate_definition()
                .unwrap();
            assert!(r.structure.memory_contract.is_some());
            candle_audio::gen_core::verify_route_conformance(r).unwrap();

            let surfaces = r.derive_memory_contract_surfaces().unwrap();
            assert_eq!(
                surfaces.len(),
                12,
                "bf16/q8/q4 x resident/sequential x eager/deferred"
            );
            for s in &surfaces {
                assert!(s.contract.conformance_errors().is_empty());
                let r4 = s
                    .contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .is_some_and(|c| c.support == MemoryStrategySupport::Implemented);
                assert_eq!(
                    r4,
                    s.selector.load_shape == LoadShape::DeferredMaterialization
                );
            }
        }
        reg.memory_contract_surfaces().unwrap();
    }

    #[test]
    fn yue_r4_representative_selection_is_accepted_by_stage1_residency_mapping() {
        let r = route_for(Variant::new(Language::En, Mode::Cot));
        let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/nonexistent-yue")));
        spec.load_shape = LoadShape::DeferredMaterialization;
        let contract = r.memory_contract_for_route(&spec).unwrap();
        let tier = candle_audio::residency::MemoryNumericTier {
            precision: spec.precision,
            quant: spec.quantize,
            component_precision_floors: &[],
        };
        let sel = contract
            .representative_selection(MemoryStrategy::BoundedTransformerResidency, tier, false)
            .unwrap();
        let mem = contract.generation_memory(&sel);
        let residency = crate::model::stage1_residency_for_memory(
            r.route_id,
            crate::stage1::LayerResidency::SINGLE_LAYER,
            mem.as_ref(),
        )
        .unwrap();
        assert_eq!(
            residency,
            crate::stage1::LayerResidency::HostStreamed {
                window: YUE_STAGE1_WINDOW_SIZES[0] as usize,
            }
        );

        let obs =
            candle_audio::residency::prepared_audio_execution_observer(&r, &spec, mem.as_ref())
                .unwrap();
        assert_eq!(
            obs.execution().selection.strategy,
            MemoryStrategy::BoundedTransformerResidency
        );
    }
}
