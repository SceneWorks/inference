//! Declarative [`WeightPlan`] for Iris 3B (`candle-gen-iris`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Explicitly enforces the **Iris f32 norms** [`DtypeIsland`] (`iris-norm-f32`) across generation,
//! depth, and restoration routes, plus `.pth` support for perceptual/critic training checkpoints.

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, PlannedDtype, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Declarative Iris 3B DiT backbone [`ComponentPlan`] with explicit **Iris f32 norms** island.
pub fn iris_backbone_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("iris-3b-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "iris-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "iris-ln-f32".into(),
                    matcher: KeyMatcher::contains("ln_"),
                    dtype: PlannedDtype::F32,
                },
            ],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::contains("ln_"),
                KeyMatcher::suffix(".bias"),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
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

/// Declarative Iris Qwen3-VL text encoder [`ComponentPlan`].
pub fn iris_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("iris-qwen3-vl-te-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "iris-te-norm-f32".into(),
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

/// Declarative Iris perceptual/critic `.pth` [`ComponentPlan`] (`Pth` + `SingleFile`).
pub fn iris_pth_auxiliary_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "auxiliary_pth".into(),
        required: false,
        subdir: None,
        accepted_dialects: vec![SourceDialect::Pth, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("iris-pth-aux-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "iris-aux-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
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

pub fn iris_generation_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "iris_3b_candle",
        vec![
            iris_backbone_component_plan(),
            iris_text_encoder_component_plan(),
        ],
    )
}

pub fn iris_backbone_only_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(plan_id, vec![iris_backbone_component_plan()])
}

pub fn compile_iris_component(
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
    fn all_iris_routes_carry_valid_weight_plans_and_enforce_f32_norms_and_pth() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::Diffusers,
            vec![
                SafetensorsTensorHeader {
                    name: "blocks.0.norm1.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![64],
                    data_bytes: 64 * 2,
                },
                SafetensorsTensorHeader {
                    name: "blocks.0.attn.qkv.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![64, 64],
                    data_bytes: 64 * 64 * 2,
                },
            ],
        ));
        let compiled = compile_weight_plan(
            &iris_backbone_only_weight_plan("iris_norm_test"),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();
        let comp = compiled.component("transformer").unwrap();
        let norm = comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "blocks.0.norm1.weight")
            .unwrap();
        assert_eq!(norm.planned_dtype, "f32");
        assert_eq!(norm.dtype_island.as_deref(), Some("iris-norm-f32"));
        let qkv = comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "blocks.0.attn.qkv.weight")
            .unwrap();
        assert_eq!(qkv.planned_dtype, "bf16");
        assert!(iris_pth_auxiliary_component_plan()
            .accepted_dialects
            .contains(&SourceDialect::Pth));
    }
}
