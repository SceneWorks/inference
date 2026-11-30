//! Declarative [`WeightPlan`] for Candle Qwen-Image 2.1 (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Qwen-Image 2.1 loads a 32-layer single-stream DiT (`transformer/`, dense or MLX-packed q4/q8),
//! a Qwen3-VL-8B language+vision encoder (`text_encoder/`), and a 64-channel RGBA autoencoder
//! (`vae/`, always dense at every installable tier in Candle NCHW/OIHW layout).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn qwen_image_2_1_transformer_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("qwen-image-2-1-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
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
            prefix: "transformer_blocks.".into(),
            count: 32,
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

pub fn qwen_image_2_1_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("qwen-image-2-1-qwen3-vl-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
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
            prefix: "model.language_model.layers.".into(),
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

pub fn qwen_image_2_1_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("qwen-image-2-1-rgba-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "qwen-image-2-1-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "qwen-image-2-1-vae-dense-floor",
            "Qwen-Image 2.1 all-conv RGBA VAE stays dense across every installable tier",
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

pub fn qwen_image_2_1_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            qwen_image_2_1_transformer_component_plan(),
            qwen_image_2_1_text_encoder_component_plan(),
            qwen_image_2_1_vae_component_plan(),
        ],
    )
}

pub fn transformer_load_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_2_1_transformer_candle",
        vec![qwen_image_2_1_transformer_component_plan()],
    )
}

pub fn text_encoder_load_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_2_1_text_encoder_candle",
        vec![qwen_image_2_1_text_encoder_component_plan()],
    )
}

pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_2_1_vae_candle",
        vec![qwen_image_2_1_vae_component_plan()],
    )
}

pub fn compile_qwen_image_2_1_component(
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
    fn all_qwen_image_2_1_routes_carry_valid_weight_plans_and_enforce_vae_dense_floor() {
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
            "vae",
            SourceDialect::Diffusers,
            vec![SafetensorsTensorHeader {
                name: "decoder.conv_in.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![128, 64, 3, 3],
                data_bytes: 128 * 64 * 3 * 3 * 2,
            }],
        ));
        let compiled = compile_weight_plan(
            &vae_load_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        let vae_rec = &compiled.receipt.components[0];
        assert_eq!(vae_rec.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(vae_rec.layout_transforms_applied, 0);
        assert_eq!(
            vae_rec.tier_floor_exception.as_deref(),
            Some("qwen-image-2-1-vae-dense-floor")
        );
    }
}
