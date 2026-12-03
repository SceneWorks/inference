//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for Chatterbox
//! clone-TTS (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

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

pub fn chatterbox_t3_component_plan() -> ComponentPlan {
    audio_component_plan(
        "t3_llama",
        true,
        None,
        "chatterbox-t3-llama-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "chatterbox-t3-dense-floor",
            "Chatterbox T3 Llama AR backbone loads dense/native weights",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "tfmr.layers.".into(),
            count: 30,
            streamable: false,
        },
        &[],
    )
}

pub fn chatterbox_s3gen_component_plan() -> ComponentPlan {
    audio_component_plan(
        "s3gen",
        true,
        None,
        "chatterbox-s3gen-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "chatterbox-s3gen-f32-floor",
            "Chatterbox S3Gen flow + HiFT + CAMPPlus + S3Tokenizer run dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

pub fn chatterbox_perth_component_plan() -> ComponentPlan {
    audio_component_plan(
        "perth",
        true,
        None,
        "chatterbox-perth-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "chatterbox-perth-f32-floor",
            "Chatterbox PerTh watermarker runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for Chatterbox clone-TTS.
pub fn chatterbox_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "chatterbox_tts_candle",
        vec![
            chatterbox_t3_component_plan(),
            chatterbox_s3gen_component_plan(),
            chatterbox_perth_component_plan(),
        ],
    )
}

/// Declarative [`RouteMemoryContractSpec`] for Chatterbox clone-TTS.
pub fn chatterbox_memory_contract_spec() -> RouteMemoryContractSpec {
    resident_memory_contract_spec(AudioResidentMemoryOptions {
        allow_adapters: false,
        allow_named_components: true,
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
    fn chatterbox_route_carries_valid_weight_plan_and_memory_contract() {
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
