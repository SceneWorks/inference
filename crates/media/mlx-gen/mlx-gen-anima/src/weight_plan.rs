//! Declarative [`WeightPlan`] for Anima (`anima_base`, `anima_aesthetic`, `anima_turbo`;
//! `mlx-gen-anima`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Captures the `split_files/` single-file & SplitTier layout:
//! - Cosmos DiT + bundled `llm_adapter` (`diffusion_models/`, `net.` or `model.diffusion_model.`
//!   prefix, 28 Rung-4 streamable blocks).
//! - Qwen3-0.6B text encoder (`text_encoders/qwen_3_06b_base.safetensors`).
//! - Qwen-Image VAE (`vae/qwen_image_vae.safetensors`, dense F32 floor, MLX Conv3d/Conv2d).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRule, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend,
};

const ANIMA_DIT_BLOCKS: usize = 28;

/// Declarative Anima Cosmos DiT + bundled `llm_adapter` [`ComponentPlan`].
pub fn anima_dit_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("diffusion_models".into()),
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "anima-cosmos-dit-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: vec![
                    KeyRule::StripPrefix {
                        prefix: "model.diffusion_model.".into(),
                    },
                    KeyRule::StripPrefix {
                        prefix: "net.".into(),
                    },
                ],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "anima-dit-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("x_embedder"),
                KeyMatcher::contains("final_layer"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: ANIMA_DIT_BLOCKS,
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

/// Declarative Qwen3-0.6B text-encoder [`ComponentPlan`] for Anima.
pub fn anima_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoders".into()),
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("anima-qwen3-06b-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "anima-te-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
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
            prefix: "model.layers.".into(),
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

/// Declarative Anima Qwen-Image VAE [`ComponentPlan`] (dense F32 floor, MLX Conv3d/Conv2d).
pub fn anima_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("anima-qwen-vae-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "anima-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "anima-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "anima-vae-dense-f32",
            "Anima Qwen-Image VAE casts to dense f32 across Q4/Q8 tiers",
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

/// Full declarative Anima [`WeightPlan`] attached to `route_for` (`REG-1`).
pub fn anima_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "anima_mlx",
        vec![
            anima_dit_component_plan(),
            anima_text_encoder_component_plan(),
            anima_vae_component_plan(),
        ],
    )
}

/// Single-component plans for lifecycle execution.
pub fn dit_plan() -> WeightPlan {
    WeightPlan::new("anima_dit_mlx", vec![anima_dit_component_plan()])
}

pub fn text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "anima_text_encoder_mlx",
        vec![anima_text_encoder_component_plan()],
    )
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
    fn all_anima_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route_base(),
            crate::model::route_aesthetic(),
            crate::model::route_turbo(),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing WeightPlan", route.route_id));
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn anima_strips_net_and_diffusion_model_prefixes_header_only() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        for prefix in ["net.", "model.diffusion_model."] {
            let inv =
                HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                    "transformer",
                    SourceDialect::SingleFile,
                    vec![
                        hdr(
                            &format!("{prefix}x_embedder.proj.1.weight"),
                            StoredDtype::BF16,
                            vec![64, 64],
                        ),
                        hdr(
                            &format!("{prefix}blocks.0.self_attn.q_proj.weight"),
                            StoredDtype::BF16,
                            vec![64, 64],
                        ),
                    ],
                ));
            let compiled = compile_weight_plan(
                &dit_plan(),
                &inv,
                &codecs,
                WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
            )
            .unwrap();
            assert!(compiled
                .component("transformer")
                .unwrap()
                .tensors
                .iter()
                .any(|t| t.logical_key == "x_embedder.proj.1.weight"));
        }
    }
}
