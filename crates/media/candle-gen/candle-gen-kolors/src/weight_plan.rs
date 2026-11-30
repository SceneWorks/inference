//! Declarative [`WeightPlan`] for Kolors (`candle-gen-kolors`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Preserves the SDXL/Kolors **fp16 under bf16** dtype island (`kolors-fp16-under-bf16`), Candle
//! `OIHW` Conv2d layout, ChatGLM3 text encoder, ControlNet, and IP-Adapter (`.safetensors`/`.bin`).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn kolors_unet_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "unet".into(),
        required: true,
        subdir: Some("unet".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("kolors-unet-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "kolors-unet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![
                DtypeIsland {
                    island_id: "kolors-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kolors-fp16-under-bf16".into(),
                    matcher: KeyMatcher::Any,
                    dtype: PlannedDtype::F16,
                },
            ],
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
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["down_blocks".into(), "mid_block".into(), "up_blocks".into()],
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

pub fn kolors_chatglm3_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("kolors-chatglm3-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "kolors-fp16-under-bf16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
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
            prefix: "encoder.layers.".into(),
            count: 28,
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

pub fn kolors_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("kolors-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "kolors-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "kolors-fp16-under-bf16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "kolors-vae-fp16-dense-floor",
            "Kolors SDXL fp16 VAE runs dense in f16",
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

pub fn kolors_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "kolors_candle",
        vec![
            kolors_unet_component_plan(),
            kolors_chatglm3_component_plan(),
            kolors_vae_component_plan(),
        ],
    )
}

pub fn unet_load_plan() -> WeightPlan {
    WeightPlan::new("kolors_unet_candle", vec![kolors_unet_component_plan()])
}

pub fn controlnet_load_plan() -> WeightPlan {
    let mut comp = candle_gen_sdxl::weight_plan::sdxl_controlnet_component_plan();
    comp.key_rules = KeyRules::identity("kolors-controlnet-candle-v1");
    WeightPlan::new("kolors_controlnet_candle", vec![comp])
}

pub fn compile_kolors_component(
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
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

    #[test]
    fn all_kolors_routes_carry_valid_weight_plans_and_enforce_fp16_island() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "unet",
            SourceDialect::Diffusers,
            vec![SafetensorsTensorHeader {
                name: "conv_in.weight".into(),
                dtype: Dtype::F16,
                shape: vec![320, 4, 3, 3],
                data_bytes: 320 * 4 * 9 * 2,
            }],
        ));
        let compiled = compile_weight_plan(
            &unet_load_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();
        let conv = &compiled.component("unet").unwrap().tensors[0];
        assert_eq!(conv.planned_dtype, "f16");
        assert_eq!(conv.dtype_island.as_deref(), Some("kolors-fp16-under-bf16"));
        assert_eq!(conv.layout_transform, LayoutTransform::Identity);
    }
}
