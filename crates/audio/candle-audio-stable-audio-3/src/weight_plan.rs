//! Declarative [`WeightPlan`] and route-derived [`RouteMemoryContractSpec`] for Stable Audio 3
//! (`SW-7018`, `E1`, `WGT-1`, `REG-1`).

use std::path::PathBuf;

use candle_audio::gen_core::{
    CancelFlag, LoadSpec, MemoryProviderContract, MemoryRegistration, MemoryRunContext,
    MemorySafetyDecision, PreparedFilePins, Quant, RouteMemoryContractSpec, WeightsSource,
};
use candle_audio::residency::{
    default_audio_memory_safety, resident_memory_contract_spec, AudioResidentMemoryOptions,
};
use candle_audio::weight_plan::{
    audio_component_plan, compile_audio_component_source, execute_audio_weight_lifecycle_for_paths,
    BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, NoopLifecycleHooks,
    PlannedDtype, WeightLifecycleHooks, WeightPlan, WeightPlanReceipt,
};
use candle_audio::Result;

use crate::model::{route_for, Variant};

/// Root Stable Audio 3 checkpoint component (`model.safetensors`: DiT + conditioner + SAME).
pub fn sa3_root_component_plan() -> ComponentPlan {
    audio_component_plan(
        "transformer",
        true,
        None,
        "stable-audio-3-root-candle-v1",
        PlannedDtype::Bf16,
        ComponentTier::dense_only(
            "sa3-root-dense-floor",
            "Stable Audio 3 DiT + conditioner + SAME load in checkpoint-native or dense precision",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "model.model.transformer.layers.".into(),
            count: 16,
            streamable: false,
        },
        &[],
    )
}

/// Bundled T5Gemma encoder component (`t5gemma-b-b-ul2/model.safetensors`).
pub fn sa3_text_encoder_component_plan() -> ComponentPlan {
    audio_component_plan(
        "text_encoder",
        true,
        Some("t5gemma-b-b-ul2"),
        "stable-audio-3-t5gemma-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "sa3-t5gemma-dense-floor",
            "Stable Audio 3 T5Gemma text encoder runs dense in f32/bf16",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "model.encoder.layers.".into(),
            count: 12,
            streamable: false,
        },
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for Stable Audio 3 routes.
pub fn sa3_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "stable_audio_3_candle",
        vec![sa3_root_component_plan(), sa3_text_encoder_component_plan()],
    )
}

/// Compile one Stable Audio 3 component purely from safetensors headers (Stages 1–3).
pub fn compile_sa3_component(
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    let plan = sa3_weight_plan();
    compile_audio_component_source(
        &plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
}

/// Execute the 10-stage Candle [`WeightPlan`] lifecycle over one resolved Stable Audio 3
/// `.safetensors` file.
pub fn execute_sa3_safetensors_lifecycle<T>(
    component_id: &str,
    path: PathBuf,
    load: impl FnOnce() -> Result<T>,
) -> Result<(T, WeightPlanReceipt)> {
    let plan = sa3_weight_plan();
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
        None,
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

/// Declarative [`RouteMemoryContractSpec`] for all six Stable Audio 3 routes.
pub fn sa3_memory_contract_spec() -> RouteMemoryContractSpec {
    resident_memory_contract_spec(AudioResidentMemoryOptions {
        allow_adapters: true,
        allow_named_components: false,
        supports_quantized_tiers: false,
    })
}

fn memory_contract_for(
    variant: Variant,
    spec: &LoadSpec,
) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    route_for(variant).memory_contract_for_route(spec)
}

fn memory_safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    default_audio_memory_safety(spec, contract, context)
}

fn music_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    memory_contract_for(Variant::SmallMusic, spec)
}
fn sfx_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    memory_contract_for(Variant::SmallSfx, spec)
}
fn medium_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    memory_contract_for(Variant::Medium, spec)
}
fn music_base_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    memory_contract_for(Variant::SmallMusicBase, spec)
}
fn sfx_base_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    memory_contract_for(Variant::SmallSfxBase, spec)
}
fn medium_base_contract(spec: &LoadSpec) -> candle_audio::gen_core::Result<MemoryProviderContract> {
    memory_contract_for(Variant::MediumBase, spec)
}

pub(crate) fn memory_registration_for(variant: Variant) -> MemoryRegistration {
    let contract = match variant {
        Variant::SmallMusic => music_contract,
        Variant::SmallSfx => sfx_contract,
        Variant::Medium => medium_contract,
        Variant::SmallMusicBase => music_base_contract,
        Variant::SmallSfxBase => sfx_base_contract,
        Variant::MediumBase => medium_base_contract,
    };
    MemoryRegistration {
        provider_id: variant.model_id(),
        contract,
        safety_check: memory_safety,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_sa3_routes_carry_valid_weight_plan_and_derived_memory_contracts() {
        let reg = crate::provider_registry().unwrap();
        assert_eq!(reg.route_records().len(), 6);
        for route in reg.route_records() {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("SA3 route must declare WeightPlan");
            plan.validate_definition().unwrap();
            assert!(
                route.structure.memory_contract.is_some(),
                "SA3 route {} must declare memory_contract",
                route.route_id
            );
            candle_audio::gen_core::verify_route_conformance(route).unwrap();
        }
        reg.memory_contract_surfaces().unwrap();
    }
}
