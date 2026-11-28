//! Declarative [`WeightPlan`] for PuLID-FLUX (`candle-gen-pulid`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Composes the FLUX.1-dev backbone with the F32 identity conditioning stack (EVA-CLIP + IDFormer
//! + PuLID cross-attention residual modules).

use candle_gen::gen_core::weight_plan::{
    BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn pulid_eva_clip_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "eva_clip".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Pth,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("pulid-eva-clip-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "pulid-cond-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "pulid-eva-clip-f32-dense-floor",
            "PuLID EVA-CLIP face tower runs dense in f32 for identity fidelity",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

pub fn pulid_identity_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "pulid".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Pth,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("pulid-idformer-ca-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "pulid-cond-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "pulid-identity-f32-dense-floor",
            "PuLID IDFormer and CA injection modules stay dense in f32 for identity fidelity",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative [`WeightPlan`] for `pulid_flux` (`REG-1`).
pub fn pulid_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "pulid_flux_candle",
        vec![
            candle_gen_flux::weight_plan::flux1_transformer_component_plan(),
            candle_gen_flux::weight_plan::flux1_clip_component_plan(),
            candle_gen_flux::weight_plan::flux1_t5_component_plan(),
            candle_gen_flux::weight_plan::flux1_vae_component_plan(),
            pulid_eva_clip_component_plan(),
            pulid_identity_component_plan(),
        ],
    )
}

pub fn eva_load_plan() -> WeightPlan {
    WeightPlan::new(
        "pulid_eva_clip_candle",
        vec![pulid_eva_clip_component_plan()],
    )
}

pub fn pulid_load_plan() -> WeightPlan {
    WeightPlan::new(
        "pulid_identity_candle",
        vec![pulid_identity_component_plan()],
    )
}

pub fn compile_pulid_component(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    candle_gen::weight_plan::compile_candle_component_source(
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use candle_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanBackend,
        WeightPlanCompileTarget,
    };
    use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

    #[test]
    fn pulid_route_carries_valid_weight_plan_and_enforces_f32_conditioning() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "pulid",
            SourceDialect::SingleFile,
            vec![SafetensorsTensorHeader {
                name: "id_adapter.0.weight".into(),
                dtype: Dtype::F32,
                shape: vec![64, 64],
                data_bytes: 64 * 64 * 4,
            }],
        ));
        let compiled = compile_weight_plan(
            &pulid_load_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            compiled.receipt.components[0].dtype_counts.get("f32"),
            Some(&1)
        );
    }
}
