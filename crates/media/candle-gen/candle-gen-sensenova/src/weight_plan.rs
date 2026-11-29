//! Declarative [`WeightPlan`] for Candle SenseNova-U1 (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! SenseNova-U1 is a unified MoT Qwen3 + flow-matching backbone stored as sharded safetensors in
//! the snapshot root (`bf16/`, `q8/`, or `q4/` MLX-packed tiers). Norms, convs, and FM/timestep
//! linears remain dense at f32 while the 588 layer projections follow the selected tier.

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, PlannedDtype, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn sensenova_backbone_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "backbone".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sensenova-mot-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "sensenova-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "language_model.model.layers.".into(),
            count: 36,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

pub fn sensenova_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(plan_id, vec![sensenova_backbone_component_plan()])
}

pub fn compile_sensenova_backbone(
    plan: &WeightPlan,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    candle_gen::weight_plan::compile_candle_component_source(
        plan,
        "backbone",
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
    fn all_sensenova_routes_carry_valid_weight_plans_and_compile_headers() {
        let reg = crate::register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new())
            .build()
            .unwrap();
        assert_eq!(reg.route_records().len(), 2);
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }

        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "backbone",
            SourceDialect::ShardedSafetensors,
            vec![
                SafetensorsTensorHeader {
                    name: "language_model.model.norm.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4096],
                    data_bytes: 4096 * 2,
                },
                SafetensorsTensorHeader {
                    name: "language_model.model.layers.0.self_attn.q_proj.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4096, 4096],
                    data_bytes: 4096 * 4096 * 2,
                },
            ],
        ));
        let compiled = compile_weight_plan(
            &sensenova_weight_plan("sensenova_u1_8b"),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();
        assert_eq!(compiled.receipt.components[0].tensor_count, 2);
        let norm = compiled
            .component("backbone")
            .unwrap()
            .tensors
            .iter()
            .find(|t| t.logical_key == "language_model.model.norm.weight")
            .unwrap();
        assert_eq!(norm.planned_dtype, "f32");
        assert_eq!(norm.dtype_island.as_deref(), Some("sensenova-norm-f32"));
    }
}
