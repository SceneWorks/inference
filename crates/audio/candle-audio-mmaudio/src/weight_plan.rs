//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for MMAudio 16 kHz
//! and 44.1 kHz video→audio Foley (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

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

pub fn mmaudio_clip_component_plan() -> ComponentPlan {
    audio_component_plan(
        "clip",
        true,
        None,
        "mmaudio-dfn5b-clip-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "mmaudio-clip-dense-floor",
            "MMAudio DFN5B-CLIP conditioner runs dense/native",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

pub fn mmaudio_synchformer_component_plan() -> ComponentPlan {
    audio_component_plan(
        "synchformer",
        true,
        None,
        "mmaudio-synchformer-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "mmaudio-synchformer-dense-floor",
            "MMAudio Synchformer conditioner runs dense/native",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

pub fn mmaudio_dit_component_plan() -> ComponentPlan {
    audio_component_plan(
        "dit",
        true,
        None,
        "mmaudio-mmdit-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "mmaudio-mmdit-dense-floor",
            "MMAudio MM-DiT runs dense/native",
        ),
        BlockLayout::NamedGroups {
            groups: vec!["joint_blocks".into(), "fused_blocks".into()],
        },
        &[],
    )
}

pub fn mmaudio_vae_component_plan() -> ComponentPlan {
    audio_component_plan(
        "vae",
        true,
        None,
        "mmaudio-mel-vae-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only("mmaudio-vae-f32-floor", "MMAudio Mel-VAE runs dense in F32"),
        BlockLayout::Monolithic,
        &[],
    )
}

pub fn mmaudio_vocoder_component_plan() -> ComponentPlan {
    audio_component_plan(
        "vocoder",
        true,
        None,
        "mmaudio-bigvgan-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "mmaudio-vocoder-f32-floor",
            "MMAudio BigVGAN vocoder runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for MMAudio routes.
pub fn mmaudio_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "mmaudio_candle",
        vec![
            mmaudio_clip_component_plan(),
            mmaudio_synchformer_component_plan(),
            mmaudio_dit_component_plan(),
            mmaudio_vae_component_plan(),
            mmaudio_vocoder_component_plan(),
        ],
    )
}

/// Declarative [`RouteMemoryContractSpec`] for MMAudio routes.
pub fn mmaudio_memory_contract_spec() -> RouteMemoryContractSpec {
    resident_memory_contract_spec(AudioResidentMemoryOptions {
        allow_adapters: false,
        allow_named_components: true,
        supports_quantized_tiers: false,
    })
}

fn memory_contract_16k(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    crate::generator::route().memory_contract_for_route(spec)
}

fn memory_contract_44k(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    crate::generator_44k::route().memory_contract_for_route(spec)
}

fn memory_safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    default_audio_memory_safety(spec, contract, context)
}

pub(crate) const MEMORY_REGISTRATION_16K: MemoryRegistration = MemoryRegistration {
    provider_id: crate::generator::MODEL_ID,
    contract: memory_contract_16k,
    safety_check: memory_safety,
};

pub(crate) const MEMORY_REGISTRATION_44K: MemoryRegistration = MemoryRegistration {
    provider_id: crate::generator_44k::MODEL_ID,
    contract: memory_contract_44k,
    safety_check: memory_safety,
};

#[cfg(test)]
mod tests {
    #[test]
    fn mmaudio_routes_carry_valid_weight_plan_and_memory_contracts() {
        for r in [crate::generator::route(), crate::generator_44k::route()] {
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
}
