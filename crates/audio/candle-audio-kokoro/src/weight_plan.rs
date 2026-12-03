//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for Kokoro-82M TTS
//! (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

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

use crate::model::{route, MODEL_ID};

/// Kokoro-82M StyleTTS2 + ALBERT + iSTFTNet checkpoint component plan.
pub fn kokoro_model_component_plan() -> ComponentPlan {
    audio_component_plan(
        "kokoro_model",
        true,
        None,
        "kokoro-82m-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "kokoro-f32-dense-floor",
            "Kokoro-82M StyleTTS2 + ALBERT + iSTFTNet runs dense in F32",
        ),
        BlockLayout::NamedGroups {
            groups: vec![
                "bert".into(),
                "bert_encoder".into(),
                "text_encoder".into(),
                "predictor".into(),
                "decoder".into(),
            ],
        },
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for Kokoro-82M.
pub fn kokoro_weight_plan() -> WeightPlan {
    WeightPlan::new("kokoro_82m_candle", vec![kokoro_model_component_plan()])
}

/// Declarative [`RouteMemoryContractSpec`] for Kokoro-82M.
pub fn kokoro_memory_contract_spec() -> RouteMemoryContractSpec {
    resident_memory_contract_spec(AudioResidentMemoryOptions {
        allow_adapters: false,
        allow_named_components: false,
        supports_quantized_tiers: false,
    })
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
    provider_id: MODEL_ID,
    contract: memory_contract,
    safety_check: memory_safety,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_route_carries_valid_weight_plan_and_memory_contract() {
        let r = route();
        r.structure
            .weight_plan
            .plan
            .as_ref()
            .unwrap()
            .validate_definition()
            .unwrap();
        assert!(r.structure.memory_contract.is_some());
        candle_audio::gen_core::verify_route_conformance(&r).unwrap();
    }
}
