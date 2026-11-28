//! Declarative [`WeightPlan`] for Candle JoyCaption (`SW-6993`, `WGT-1`).
//!
//! JoyCaption loads a sharded Hugging Face LLaVA snapshot (`SigLIP-so400m` vision tower +
//! multimodal projector + Llama-3.1 language model) as dense safetensors, validating headers
//! before handing off to `candle-llm`'s `candle-llava` provider.

use candle_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan, WeightPlanBackend,
};

pub fn joycaption_llava_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "llava".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("joycaption-llava-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "joycaption-vision-conv2d-mlx-ohwi".into(),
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
            "joycaption-dense-only",
            "Candle JoyCaption LLaVA runs dense safetensors without on-the-fly quantization",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "language_model.model.layers.".into(),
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

pub fn joycaption_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "joycaption_llava_candle",
        vec![joycaption_llava_component_plan()],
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
    use candle_gen::gen_core::Quant;

    #[test]
    fn joycaption_weight_plan_validates_and_compiles_sharded_llava_headers() {
        let plan = joycaption_weight_plan();
        plan.validate_definition().unwrap();

        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "llava",
            SourceDialect::ShardedSafetensors,
            vec![
                SafetensorsTensorHeader {
                    name: "vision_tower.vision_model.embeddings.patch_embedding.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![1152, 3, 14, 14],
                    data_bytes: 1152 * 3 * 14 * 14 * 2,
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
            &plan,
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(compiled.receipt.components[0].tensor_count, 2);
        assert_eq!(
            compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Dense
        );
        assert_eq!(compiled.receipt.components[0].layout_transforms_applied, 0);

        // Refusal: unaccepted GGUF dialect fails closed before payload movement.
        let bad_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "llava",
                SourceDialect::Gguf,
                vec![SafetensorsTensorHeader {
                    name: "language_model.model.layers.0.self_attn.q_proj.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4096, 4096],
                    data_bytes: 4096 * 4096 * 2,
                }],
            ));
        assert!(compile_weight_plan(
            &plan,
            &bad_inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .is_err());
    }
}
