//! Declarative [`WeightPlan`] for SeedVR2 (`candle-gen-seedvr2`, `SW-6993`, `WGT-1`, `REG-1`).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn seedvr2_dit_component_plan() -> ComponentPlan {
    seedvr2_dit_component_plan_for_blocks(32)
}

pub fn seedvr2_dit_component_plan_for_blocks(blocks: usize) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("seedvr2-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "seedvr2-norm-f32".into(),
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
            prefix: "blocks.".into(),
            count: blocks,
            streamable: true,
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

pub fn seedvr2_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("seedvr2-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "seedvr2-vae-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "seedvr2-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "seedvr2-vae-dense-floor",
            "SeedVR2 causal-Conv3d VAE runs dense in f32",
        ),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["encoder".into(), "decoder".into()],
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

pub fn seedvr2_weight_plan(plan_id: &str) -> WeightPlan {
    let blocks = if plan_id.contains("7b") { 36 } else { 32 };
    WeightPlan::new(
        plan_id,
        vec![
            seedvr2_dit_component_plan_for_blocks(blocks),
            seedvr2_vae_component_plan(),
        ],
    )
}

pub fn single_file_load_plan() -> WeightPlan {
    WeightPlan::new("seedvr2_file_candle", vec![seedvr2_dit_component_plan()])
}

pub fn compile_seedvr2_component(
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
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, KeyExpectation,
        WeightPlanCompileTarget,
    };
    use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

    #[test]
    fn all_seedvr2_routes_carry_valid_weight_plans_and_compile_single_file() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let mut dit = seedvr2_dit_component_plan();
        dit.expectations.required_keys = vec![KeyExpectation::required("blocks.0.attn.qkv.weight")];
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::SingleFile,
            vec![SafetensorsTensorHeader {
                name: "blocks.0.attn.qkv.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![64, 64],
                data_bytes: 64 * 64 * 2,
            }],
        ));
        let compiled = compile_weight_plan(
            &WeightPlan::new("seedvr2_strict", vec![dit]),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();
        assert_eq!(
            compiled.receipt.components[0].dialect,
            SourceDialect::SingleFile
        );
    }
}
