//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for YuE lyrics2song
//! (all six language × mode routes; `SW-7018`, `E1`, `WGT-1`, `REG-1`).

use candle_audio::gen_core::{
    LoadSpec, MemoryProviderContract, MemoryRegistration, MemoryRunContext, MemorySafetyDecision,
    RouteMemoryContractSpec,
};
use candle_audio::residency::{
    default_audio_memory_safety, resident_memory_contract_spec, AudioResidentMemoryOptions,
};
use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

use crate::config::{Language, Mode, Variant};
use crate::model::route_for;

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
            streamable: false,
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

/// Declarative [`RouteMemoryContractSpec`] for all six YuE routes.
pub fn yue_memory_contract_spec() -> RouteMemoryContractSpec {
    resident_memory_contract_spec(AudioResidentMemoryOptions {
        allow_adapters: false,
        allow_named_components: true,
        supports_quantized_tiers: true,
    })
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
        }
        reg.memory_contract_surfaces().unwrap();
    }
}
