//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for ACE-Step v1.5
//! turbo (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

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

pub fn acestep_dit_component_plan() -> ComponentPlan {
    audio_component_plan(
        "dit",
        true,
        None,
        "acestep-v15-dit-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "acestep-dit-dense-floor",
            "ACE-Step v1.5 turbo DiT + condition encoder load dense/native weights",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "decoder.layers.".into(),
            count: 24,
            streamable: false,
        },
        &[],
    )
}

pub fn acestep_text_encoder_component_plan() -> ComponentPlan {
    audio_component_plan(
        "text_encoder",
        true,
        Some("Qwen3-Embedding-0.6B"),
        "acestep-qwen3-0-6b-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "acestep-qwen3-dense-floor",
            "ACE-Step Qwen3-Embedding-0.6B text encoder loads dense/native weights",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "layers.".into(),
            count: 28,
            streamable: false,
        },
        &[],
    )
}

pub fn acestep_vae_component_plan() -> ComponentPlan {
    audio_component_plan(
        "vae",
        true,
        Some("vae"),
        "acestep-oobleck-vae-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "acestep-vae-f32-floor",
            "ACE-Step Oobleck VAE runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for ACE-Step v1.5 turbo.
pub fn acestep_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "acestep_v15_turbo_candle",
        vec![
            acestep_dit_component_plan(),
            acestep_text_encoder_component_plan(),
            acestep_vae_component_plan(),
        ],
    )
}

/// Declarative [`RouteMemoryContractSpec`] for ACE-Step v1.5 turbo.
pub fn acestep_memory_contract_spec() -> RouteMemoryContractSpec {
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
    fn acestep_route_carries_valid_weight_plan_and_memory_contract() {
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
