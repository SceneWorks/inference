//! Declarative [`WeightPlan`] for MLX Qwen-Image 2.1 (`qwen_image_2_1`, `qwen_image_2_1_turbo`;
//! `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Three snapshot components:
//! - `text_encoder`: Qwen3-VL-8B language tower + optional `model.visual.*` ViT tower (SplitTier /
//!   Diffusers / ShardedSafetensors; MLX `OIDHW -> ODHWI` on 3-D vision patch convs),
//! - `transformer`: 32-layer single-stream block-causal DiT (SplitTier / Diffusers / Sharded),
//! - `vae`: 64-channel 16× RGBA AutoencoderKL (dense floor + MLX `OIHW -> OHWI`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher,
    KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate,
    SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn text_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("qwen-image-2-1-qwen3-vl-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "qwen21-vision-patch-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::contains("embed_tokens"),
                KeyMatcher::contains("visual"),
            ],
            min_rank: 2,
            group_size: 64,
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

fn transformer_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("qwen-image-2-1-dit-mlx-v1"),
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
            group_size: 64,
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

fn vae_component() -> ComponentPlan {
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
        key_rules: KeyRules::identity("qwen-image-2-1-rgba-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "qwen21-vae-conv2d-mlx-ohwi".into(),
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
            "qwen21-rgba-vae-dense-floor",
            "Qwen-Image 2.1 64-channel RGBA autoencoder stays dense on MLX",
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

/// Complete multi-component declarative [`WeightPlan`] attached to Qwen-Image 2.1 routes.
pub fn qwen_image_2_1_weight_plan(route_id: &'static str) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![
            text_encoder_component(),
            transformer_component(),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for `text_encoder/`.
pub fn qwen_image_2_1_text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_2_1_text_encoder_mlx",
        vec![text_encoder_component()],
    )
}

/// Single-component declarative plan for `transformer/`.
pub fn qwen_image_2_1_transformer_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_2_1_transformer_mlx",
        vec![transformer_component()],
    )
}

/// Single-component declarative plan for `vae/`.
pub fn qwen_image_2_1_vae_plan() -> WeightPlan {
    WeightPlan::new("qwen_image_2_1_vae_mlx", vec![vae_component()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use mlx_gen::gen_core::weightsmeta::{Dtype as StoredDtype, SafetensorsTensorHeader};
    use mlx_gen::Quant;

    fn hdr(name: &str, dtype: StoredDtype, shape: Vec<usize>) -> SafetensorsTensorHeader {
        let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
        SafetensorsTensorHeader {
            name: name.to_owned(),
            dtype,
            shape,
            data_bytes: elems * (dtype.size() as u64),
        }
    }

    #[test]
    fn base_and_turbo_routes_carry_valid_declarative_weight_plans() {
        for route in [crate::model::route_base(), crate::model::route_turbo()] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("qwen21 route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn compiles_split_tier_dit_and_dense_rgba_vae_with_conv2d() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::Diffusers,
                vec![hdr(
                    "model.visual.patch_embed.proj.weight",
                    StoredDtype::BF16,
                    vec![1152, 3, 2, 16, 16],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SplitTier,
                vec![
                    hdr(
                        "transformer_blocks.0.attn.to_q.weight",
                        StoredDtype::U32,
                        vec![3072, 384],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_q.scales",
                        StoredDtype::BF16,
                        vec![3072, 48],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_q.biases",
                        StoredDtype::BF16,
                        vec![3072, 48],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::BF16,
                    vec![512, 64, 3, 3],
                )],
            ));
        let compiled = compile_weight_plan(
            &qwen_image_2_1_weight_plan(crate::model::MODEL_ID),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("qwen21 compiles under Q4");
        assert_eq!(
            compiled.component("text_encoder").unwrap().tensors[0].layout_transform,
            LayoutTransform::OidhwToOdhwi
        );
        assert_eq!(
            compiled.component("transformer").unwrap().effective_tier,
            PlannedQuantTier::Q4
        );
        let vae = compiled.component("vae").unwrap();
        assert_eq!(vae.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(vae.tensors[0].layout_transform, LayoutTransform::OihwToOhwi);
    }
}
