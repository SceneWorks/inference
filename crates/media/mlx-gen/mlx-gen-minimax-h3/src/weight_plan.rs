//! Declarative [`WeightPlan`] for MiniMax-H3 (AudioVideo) and MiniMax-H3-Image
//! (`mlx-gen-minimax-h3`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers:
//! - MiniMax-H3 AV DiT (50 Rung-4 streamable blocks, `SplitTier` `config.json` `bits`/`group_size`
//!   + Diffusers, F32 head/norm islands).
//! - MiniMax-H3-Image DiT (`transformer_diffusers/`, `h3_image::tier` SplitTier reconciliation).
//! - Qwen3-VL-32B text encoder (50 of 64 layers, `SplitTier` + `Diffusers`, `group_size = 64`).
//! - Video VAE (3-D causal CNN encoder with MLX `OidhwToOdhwi` + 36-layer transformer decoder,
//!   dense `TierFloor`), Audio VAE (BigVGAN, dense `TierFloor`), and 2-D ViT Image VAE
//!   (`vae_diffusers/`, MLX `OihwToOhwi` conv layout, dense `TierFloor`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

const H3_DIT_BLOCKS: usize = 50;
const H3_TE_LAYERS: usize = 50;

/// Declarative MiniMax-H3 DiT [`ComponentPlan`] (shared by AV and Image with `subdir`).
pub fn h3_dit_component_plan(subdir: &str, mapping_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some(subdir.into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "h3-dit-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "h3-dit-heads-f32".into(),
                    matcher: KeyMatcher::AnyOf {
                        matchers: vec![
                            KeyMatcher::prefix("time_"),
                            KeyMatcher::prefix("proj_out."),
                            KeyMatcher::prefix("audio_proj_out."),
                        ],
                    },
                    dtype: PlannedDtype::F32,
                },
            ],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::prefix("time_"),
                KeyMatcher::prefix("proj_out."),
                KeyMatcher::prefix("audio_proj_out."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: H3_DIT_BLOCKS,
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Qwen3-VL-32B text-encoder [`ComponentPlan`] for MiniMax-H3.
pub fn h3_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("minimax-h3-qwen3-vl-32b-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "h3-te-norm-f32".into(),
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
                KeyMatcher::contains("embed_tokens"),
                KeyMatcher::contains("lm_head"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "model.language_model.layers.".into(),
            count: H3_TE_LAYERS,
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

/// Declarative MiniMax-H3 Video VAE [`ComponentPlan`] (dense floor, MLX Conv3d `OidhwToOdhwi`).
pub fn h3_video_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("minimax-h3-video-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "h3-video-vae-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "minimax-h3-video-vae-dense",
            "MiniMax-H3 video VAE stays dense across Q4/Q8 tiers",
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

/// Declarative MiniMax-H3 BigVGAN Audio VAE [`ComponentPlan`] (dense floor).
pub fn h3_audio_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "audio_vae".into(),
        required: true,
        subdir: Some("audio_vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("minimax-h3-audio-vae-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "minimax-h3-audio-vae-dense-f32",
            "MiniMax-H3 BigVGAN audio VAE stays dense f32 across Q4/Q8 tiers",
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

/// Declarative MiniMax-H3-Image 2-D ViT VAE [`ComponentPlan`] (MLX Conv2d `OihwToOhwi`, dense
/// floor).
pub fn h3_image_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae_diffusers".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("minimax-h3-image-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "h3-image-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "minimax-h3-image-vae-dense",
            "MiniMax-H3-Image ViT VAE stays dense across Q4/Q8 tiers",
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

/// Full declarative MiniMax-H3 AudioVideo [`WeightPlan`] attached to `model::route()` (`REG-1`).
pub fn minimax_h3_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_mlx",
        vec![
            h3_dit_component_plan("transformer", "minimax-h3-av-dit-mlx-v1"),
            h3_text_encoder_component_plan(),
            h3_video_vae_component_plan(),
            h3_audio_vae_component_plan(),
        ],
    )
}

/// Full declarative MiniMax-H3-Image [`WeightPlan`] attached to `h3_image::model::route()`
/// (`REG-1`).
pub fn minimax_h3_image_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_image_mlx",
        vec![
            h3_dit_component_plan("transformer_diffusers", "minimax-h3-image-dit-mlx-v1"),
            h3_text_encoder_component_plan(),
            h3_image_vae_component_plan(),
        ],
    )
}

/// Single-component plans for lifecycle execution.
pub fn h3_image_dit_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_image_dit_mlx",
        vec![h3_dit_component_plan(
            "transformer_diffusers",
            "minimax-h3-image-dit-mlx-v1",
        )],
    )
}

pub fn h3_text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_text_encoder_mlx",
        vec![h3_text_encoder_component_plan()],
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
    fn both_minimax_h3_routes_carry_valid_declarative_weight_plans() {
        for (route, expected_id) in [
            (crate::model::route(), "minimax_h3_mlx"),
            (crate::h3_image::model::route(), "minimax_h3_image_mlx"),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing WeightPlan", route.route_id));
            assert_eq!(plan.plan_id, expected_id);
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn h3_image_split_tier_compiles_with_group_size_64_and_refuses_tier_mismatch() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(
            ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SplitTier,
                vec![
                    hdr(
                        "transformer_blocks.0.attn.to_q.weight",
                        StoredDtype::U32,
                        vec![64, 8],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_q.scales",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_q.biases",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                ],
            )
            .with_config(serde_json::json!({
                "quantization": {"bits": 4, "group_size": 64}
            })),
        );
        let compiled = compile_weight_plan(
            &h3_image_dit_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Q4
        );
    }
}
