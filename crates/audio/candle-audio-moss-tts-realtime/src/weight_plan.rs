//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for
//! MOSS-TTS-Realtime (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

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

pub fn moss_tts_realtime_backbone_component_plan() -> ComponentPlan {
    audio_component_plan(
        "backbone",
        true,
        None,
        "moss-tts-realtime-qwen3-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "moss-tts-realtime-backbone-dense-floor",
            "MOSS-TTS-Realtime Qwen3-1.7B backbone + local transformer load dense/native weights",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: 28,
            streamable: false,
        },
        &[],
    )
}

pub fn moss_tts_realtime_codec_component_plan() -> ComponentPlan {
    audio_component_plan(
        "codec",
        true,
        None,
        "moss-audio-tokenizer-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "moss-tts-realtime-codec-f32-floor",
            "MOSS-Audio-Tokenizer RLFQ codec runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for MOSS-TTS-Realtime.
pub fn moss_tts_realtime_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "moss_tts_realtime_candle",
        vec![
            moss_tts_realtime_backbone_component_plan(),
            moss_tts_realtime_codec_component_plan(),
        ],
    )
}

/// Declarative [`RouteMemoryContractSpec`] for MOSS-TTS-Realtime.
pub fn moss_tts_realtime_memory_contract_spec() -> RouteMemoryContractSpec {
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
    fn moss_tts_realtime_route_carries_valid_weight_plan_and_memory_contract() {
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
