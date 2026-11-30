//! Declarative [`WeightPlan`] for the MLX Chroma family (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Chroma is a FLUX.1-schnell-derived DiT with T5-XXL-only conditioning (`text_encoder/`,
//! often packed at `group_size=32` declared in `config.json`), the 19 dual + 38 single block
//! Chroma MMDiT (`transformer/`), and the shared FLUX.1 AutoencoderKL (`vae/`, dense F32 floor
//! with MLX `OIHW -> OHWI` conv layout). Both T5 and DiT support Rung-4 block streaming.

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
        key_rules: KeyRules::identity("chroma-t5-xxl-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("layer_norm"),
                KeyMatcher::contains("shared"),
                KeyMatcher::contains("embed_tokens"),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: 24,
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
        key_rules: KeyRules::identity("chroma-mmdit-mlx-v1"),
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
            count: 19,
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

fn vae_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("chroma-flux1-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "chroma-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "chroma-vae-dense-floor",
            "FLUX.1 AutoencoderKL stays dense on MLX to preserve image decode fidelity",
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

/// Complete multi-component declarative [`WeightPlan`] attached to each Chroma [`RouteRecord`](mlx_gen::gen_core::RouteRecord).
pub fn chroma_weight_plan(route_id: &'static str) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![
            text_encoder_component(),
            transformer_component(),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for Chroma's T5-XXL text encoder (`text_encoder/`).
pub fn chroma_text_encoder_plan() -> WeightPlan {
    WeightPlan::new("chroma_text_encoder_mlx", vec![text_encoder_component()])
}

/// Single-component declarative plan for Chroma's MMDiT (`transformer/`).
pub fn chroma_transformer_plan() -> WeightPlan {
    WeightPlan::new("chroma_transformer_mlx", vec![transformer_component()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
        WeightPlanError,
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
    fn all_chroma_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route_hd(),
            crate::model::route_base(),
            crate::model::route_flash(),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("chroma route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn compiles_split_tier_t5_with_group_size_32_and_streamable_blocks() {
        let plan = chroma_text_encoder_plan();
        let inv = HeaderInventory::new().with_component(
            ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::SplitTier,
                vec![
                    hdr(
                        "encoder.block.0.layer.0.SelfAttention.q.weight",
                        StoredDtype::U32,
                        vec![4096, 512],
                    ),
                    hdr(
                        "encoder.block.0.layer.0.SelfAttention.q.scales",
                        StoredDtype::BF16,
                        vec![4096, 128],
                    ),
                    hdr(
                        "encoder.block.0.layer.0.SelfAttention.q.biases",
                        StoredDtype::BF16,
                        vec![4096, 128],
                    ),
                    hdr(
                        "encoder.block.0.layer.0.layer_norm.weight",
                        StoredDtype::BF16,
                        vec![4096],
                    ),
                ],
            )
            .with_config(serde_json::json!({
                "quantization": { "bits": 4, "group_size": 32 }
            })),
        );
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("chroma T5 Q4 g32 compiles header-only");
        let comp = compiled.component("text_encoder").expect("text_encoder");
        assert_eq!(comp.effective_tier, PlannedQuantTier::Q4);
        assert!(matches!(
            plan.components[0].block_layout,
            BlockLayout::IndexedBlocks {
                streamable: true,
                ..
            }
        ));
    }

    #[test]
    fn vae_applies_mlx_conv2d_layout_and_refuses_empty_inventory() {
        let plan = chroma_weight_plan(crate::CHROMA1_HD_ID);
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let err = compile_weight_plan(
            &plan,
            &HeaderInventory::new(),
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .expect_err("empty inventory must fail closed");
        assert!(matches!(
            err,
            WeightPlanError::MissingRequiredComponent { .. }
        ));

        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::Diffusers,
                vec![hdr("shared.weight", StoredDtype::BF16, vec![32128, 4096])],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::Diffusers,
                vec![hdr("img_in.weight", StoredDtype::BF16, vec![3072, 64])],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::F32,
                    vec![512, 16, 3, 3],
                )],
            ));
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("full chroma plan compiles with dense VAE floor");
        let vae = compiled.component("vae").expect("vae component");
        assert_eq!(vae.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(vae.tensors[0].layout_transform, LayoutTransform::OihwToOhwi);
    }
}
