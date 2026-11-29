//! Declarative [`WeightPlan`] for Qwen-Image, Qwen-Image-Edit, and Qwen-Image-Control
//! (`mlx-gen-qwen-image`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Captures:
//! - 60-block MMDiT (`transformer_blocks.{0..60}.*`) with declarative diffusers → internal segment
//!   rewrites, Rung-4 streamable `BlockLayout`, and MLX affine `Q4`/`Q8` SplitTier + Diffusers
//!   support.
//! - Qwen2.5-VL language + vision encoder (`visual.patch_embed.proj.weight` 5-D `OidhwToOdhwi` on
//!   MLX, `visual.merger.mlp.{0,2}` → `mlp_{0,1}` alias rules, dense `TierFloor`).
//! - Causal-Conv3d VAE (MLX-only `OidhwToOdhwi` rank-5 and `OihwToOhwi` rank-4 conv layouts,
//!   dense `TierFloor`).
//! - Fun-Controlnet-Union VACE branch (`control_blocks.{0..5}.*`) for `qwen_image_control`.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules, LayoutRule, LayoutTransform,
    PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend,
};

use crate::transformer::QwenTransformerConfig;

const QWEN_IMAGE_DIT_BLOCKS: usize = 60;
const QWEN_CONTROL_BLOCKS: usize = 5;

fn qwen_transformer_key_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::ReplaceSegment {
            from: ".attn.to_out.0.".into(),
            to: ".attn.attn_to_out.0.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".img_mod.1.".into(),
            to: ".img_mod_linear.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".txt_mod.1.".into(),
            to: ".txt_mod_linear.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".img_mlp.net.0.proj.".into(),
            to: ".img_ff.mlp_in.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".img_mlp.net.2.".into(),
            to: ".img_ff.mlp_out.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".txt_mlp.net.0.proj.".into(),
            to: ".txt_ff.mlp_in.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".txt_mlp.net.2.".into(),
            to: ".txt_ff.mlp_out.".into(),
        },
    ]
}

fn qwen_vision_key_rules() -> Vec<KeyRule> {
    let suffixes = vec![
        ".weight".into(),
        ".bias".into(),
        ".scales".into(),
        ".biases".into(),
    ];
    vec![
        KeyRule::AliasBase {
            from: "visual.merger.mlp.0".into(),
            to: "visual.merger.mlp_0".into(),
            suffixes: suffixes.clone(),
            overwrite: true,
        },
        KeyRule::AliasBase {
            from: "visual.merger.mlp.2".into(),
            to: "visual.merger.mlp_1".into(),
            suffixes,
            overwrite: true,
        },
    ]
}

/// Declarative Qwen-Image MMDiT [`ComponentPlan`].
pub fn qwen_transformer_component_plan(num_layers: usize) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "qwen-image-dit-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: qwen_transformer_key_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "qwen-dit-norm-f32".into(),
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
                KeyMatcher::prefix("img_in."),
                KeyMatcher::prefix("txt_in."),
                KeyMatcher::prefix("time_text_embed."),
                KeyMatcher::prefix("proj_out."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: num_layers.max(1),
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("img_in.weight"),
                KeyExpectation::required("proj_out.weight"),
            ],
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: num_layers > 0,
        },
    }
}

/// Declarative Qwen2.5-VL text/vision encoder [`ComponentPlan`].
pub fn qwen_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "qwen-image-vl-te-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: qwen_vision_key_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "qwen-vision-patch-embed-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::exact("visual.patch_embed.proj.weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: vec![DtypeIsland {
                island_id: "qwen-te-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "qwen-image-te-dense",
            "Qwen-Image transformer-only quant keeps Qwen2.5-VL text/vision encoder dense (sc-2565)",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: 28,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("model.embed_tokens.weight")],
            required_prefixes: vec!["model.layers.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Qwen2.5-VL vision-only [`ComponentPlan`] for standalone vision loading.
pub fn qwen_vision_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vision_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "qwen-image-vision-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: qwen_vision_key_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "qwen-vision-patch-embed-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::exact("visual.patch_embed.proj.weight"),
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
            "qwen-image-vision-dense",
            "Qwen-Image-Edit vision encoder stays dense across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("visual.patch_embed.proj.weight").with_rank(5)
            ],
            required_prefixes: vec!["visual.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Qwen-Image causal-Conv3d VAE [`ComponentPlan`].
pub fn qwen_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("qwen-image-vae-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "qwen-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "qwen-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "qwen-image-vae-dense",
            "Qwen-Image causal-Conv3d VAE stays dense across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["encoder".into(), "decoder".into()],
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["decoder.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Qwen-Image Fun-Controlnet-Union VACE control branch [`ComponentPlan`].
pub fn qwen_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "qwen-image-control-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: qwen_transformer_key_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "qwen-control-norm-f32".into(),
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
                KeyMatcher::prefix("control_img_in."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "control_blocks.".into(),
            count: QWEN_CONTROL_BLOCKS,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("control_img_in.weight")],
            required_prefixes: vec!["control_blocks.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative Qwen-Image [`WeightPlan`] attached to `route_qwen_image` and
/// `route_qwen_image_edit` (`REG-1`).
pub fn qwen_image_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_mlx",
        vec![
            qwen_transformer_component_plan(QWEN_IMAGE_DIT_BLOCKS),
            qwen_text_encoder_component_plan(),
            qwen_vae_component_plan(),
        ],
    )
}

/// Full declarative Qwen-Image ControlNet [`WeightPlan`] attached to `route_qwen_image_control`
/// (`REG-1`).
pub fn qwen_image_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_control_mlx",
        vec![
            qwen_transformer_component_plan(QWEN_IMAGE_DIT_BLOCKS),
            qwen_text_encoder_component_plan(),
            qwen_vae_component_plan(),
            qwen_control_component_plan(),
        ],
    )
}

/// Single-component DiT plan parameterized by [`QwenTransformerConfig`].
pub fn transformer_plan_for_config(cfg: &QwenTransformerConfig) -> WeightPlan {
    WeightPlan::new(
        "qwen_image_transformer_mlx",
        vec![qwen_transformer_component_plan(cfg.num_layers)],
    )
}

/// Single-component text-encoder plan.
pub fn text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_text_encoder_mlx",
        vec![qwen_text_encoder_component_plan()],
    )
}

/// Single-component vision-encoder plan.
pub fn vision_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_vision_encoder_mlx",
        vec![qwen_vision_component_plan()],
    )
}

/// Single-component VAE plan.
pub fn vae_plan() -> WeightPlan {
    WeightPlan::new("qwen_image_vae_mlx", vec![qwen_vae_component_plan()])
}

/// Single-component Fun-Controlnet-Union control branch plan.
pub fn control_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_control_branch_mlx",
        vec![qwen_control_component_plan()],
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
    fn all_qwen_image_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route_qwen_image(),
            crate::model_edit::route_qwen_image_edit(),
            crate::model_control::route_qwen_image_control(),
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
    fn qwen_image_transformer_remaps_and_vae_conv3d_layout_compile_header_only() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let mut cfg = QwenTransformerConfig::qwen_image();
        cfg.num_layers = 1;

        let dit_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::Diffusers,
                vec![
                    hdr("img_in.weight", StoredDtype::BF16, vec![64, 64]),
                    hdr("proj_out.weight", StoredDtype::BF16, vec![64, 64]),
                    hdr(
                        "transformer_blocks.0.attn.to_out.0.weight",
                        StoredDtype::BF16,
                        vec![64, 64],
                    ),
                    hdr(
                        "transformer_blocks.0.img_mlp.net.0.proj.weight",
                        StoredDtype::BF16,
                        vec![128, 64],
                    ),
                ],
            ));
        let compiled = compile_weight_plan(
            &transformer_plan_for_config(&cfg),
            &dit_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        let dit = compiled.component("transformer").unwrap();
        assert!(dit
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.attn.attn_to_out.0.weight"));
        assert!(dit
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.img_ff.mlp_in.weight"));

        // VAE applies OidhwToOdhwi on 5-D CausalConv3d weights and OihwToOhwi on 4-D spatial convs
        // under MLX, and keeps dense floor under Q4.
        let vae_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![
                    hdr(
                        "decoder.conv_in.weight",
                        StoredDtype::BF16,
                        vec![16, 16, 3, 3, 3],
                    ),
                    hdr(
                        "decoder.mid_block.attentions.0.to_qkv.weight",
                        StoredDtype::BF16,
                        vec![48, 16, 1, 1],
                    ),
                ],
            ));
        let vae_compiled = compile_weight_plan(
            &vae_plan(),
            &vae_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            vae_compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("qwen-image-vae-dense")
        );
        let conv3d = vae_compiled
            .component("vae")
            .unwrap()
            .tensors
            .iter()
            .find(|t| t.logical_key == "decoder.conv_in.weight")
            .unwrap();
        assert_eq!(conv3d.layout_transform, LayoutTransform::OidhwToOdhwi);
        assert_eq!(conv3d.logical_shape, vec![16, 3, 3, 3, 16]);
    }
}
