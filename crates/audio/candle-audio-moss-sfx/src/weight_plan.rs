//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for MOSS-SoundEffect
//! v2.0 (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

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

pub fn moss_sfx_dit_component_plan() -> ComponentPlan {
    audio_component_plan(
        "dit",
        true,
        Some("transformer"),
        "moss-sfx-wan-1d-dit-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "moss-sfx-dit-dense-floor",
            "MOSS-SoundEffect 1-D Wan DiT loads dense/native weights",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: 24,
            streamable: false,
        },
        &[],
    )
}

pub fn moss_sfx_text_encoder_component_plan() -> ComponentPlan {
    audio_component_plan(
        "text_encoder",
        true,
        Some("text_encoder"),
        "moss-sfx-qwen3-1-7b-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "moss-sfx-qwen3-dense-floor",
            "MOSS-SoundEffect Qwen3-1.7B text encoder loads dense/native weights",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "layers.".into(),
            count: 28,
            streamable: false,
        },
        &[],
    )
}

pub fn moss_sfx_vae_component_plan() -> ComponentPlan {
    audio_component_plan(
        "vae",
        true,
        Some("vae"),
        "moss-sfx-dac-vae-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "moss-sfx-vae-f32-floor",
            "MOSS-SoundEffect DAC continuous VAE runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for MOSS-SoundEffect v2.0.
pub fn moss_sfx_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "moss_sfx_v2_candle",
        vec![
            moss_sfx_dit_component_plan(),
            moss_sfx_text_encoder_component_plan(),
            moss_sfx_vae_component_plan(),
        ],
    )
}

/// Declarative [`RouteMemoryContractSpec`] for MOSS-SoundEffect v2.0.
pub fn moss_sfx_memory_contract_spec() -> RouteMemoryContractSpec {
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
    fn moss_sfx_route_carries_valid_weight_plan_and_memory_contract() {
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
