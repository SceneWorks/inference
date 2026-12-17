//! Declarative [`WeightPlan`] for Stable Diffusion XL (`mlx-gen-sdxl`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Covers Diffusers multi-component snapshots, SceneWorks SplitTier (MLX affine `Q4`/`Q8` with
//! `config.json` `group_size`), Sharded safetensors, and fused LDM/A1111 `SingleFile` checkpoints:
//! - U-Net & dual CLIP encoders default to `F16` under the `Precision::Bf16` dense sentinel.
//! - Stock SDXL VAE stays dense `F32` with an explicit [`ComponentTier`] floor; the optional
//!   `vae_fp16_fix` component runs dense `F16`.
//! - Conv2d weights declare backend-conditional `OihwToOhwi` (`WeightPlanBackend::Mlx` only).
//! - Fused LDM/A1111 checkpoints declare `SingleFile` key-remap rules, OpenCLIP fused QKV row
//!   splits, `text_projection` 2-D transpose, and VAE 1×1 conv attention matrix reshape.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, RowSplitOutput, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use mlx_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use mlx_gen::Result;
use mlx_rs::Dtype;

const OPENCLIP_BIGG_DIM: usize = 1280;

/// Map an MLX runtime [`Dtype`] to its declarative [`PlannedDtype`].
pub fn planned_dtype_from_mlx(dtype: Dtype) -> PlannedDtype {
    match dtype {
        Dtype::Float16 => PlannedDtype::F16,
        Dtype::Bfloat16 => PlannedDtype::Bf16,
        Dtype::Float32 => PlannedDtype::F32,
        _ => PlannedDtype::PreserveSource,
    }
}

/// Declarative LDM/A1111 → Diffusers U-Net key rules (`WGT-1`).
fn ldm_unet_rules() -> Vec<KeyRule> {
    let mut rules = vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "model.diffusion_model.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "time_embed.0.".into(),
            to: "time_embedding.linear_1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "time_embed.2.".into(),
            to: "time_embedding.linear_2.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "input_blocks.0.0.".into(),
            to: "conv_in.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "out.0.".into(),
            to: "conv_norm_out.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "out.2.".into(),
            to: "conv_out.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "label_emb.0.0.".into(),
            to: "add_embedding.linear_1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "label_emb.0.2.".into(),
            to: "add_embedding.linear_2.".into(),
        },
    ];
    for i in 1..=9usize {
        let block = (i - 1) / 3;
        let layer = (i - 1) % 3;
        rules.push(KeyRule::ReplacePrefix {
            from: format!("input_blocks.{i}.0.op."),
            to: format!("down_blocks.{block}.downsamplers.0.conv."),
        });
        rules.push(KeyRule::ReplacePrefix {
            from: format!("input_blocks.{i}.0."),
            to: format!("down_blocks.{block}.resnets.{layer}."),
        });
        rules.push(KeyRule::ReplacePrefix {
            from: format!("input_blocks.{i}.1."),
            to: format!("down_blocks.{block}.attentions.{layer}."),
        });
    }
    rules.push(KeyRule::ReplacePrefix {
        from: "middle_block.0.".into(),
        to: "mid_block.resnets.0.".into(),
    });
    rules.push(KeyRule::ReplacePrefix {
        from: "middle_block.1.".into(),
        to: "mid_block.attentions.0.".into(),
    });
    rules.push(KeyRule::ReplacePrefix {
        from: "middle_block.2.".into(),
        to: "mid_block.resnets.1.".into(),
    });
    for i in 0..=8usize {
        let block = i / 3;
        let layer = i % 3;
        rules.push(KeyRule::ReplacePrefix {
            from: format!("output_blocks.{i}.0."),
            to: format!("up_blocks.{block}.resnets.{layer}."),
        });
        for slot in [1usize, 2] {
            rules.push(KeyRule::ReplacePrefix {
                from: format!("output_blocks.{i}.{slot}.conv."),
                to: format!("up_blocks.{block}.upsamplers.0.conv."),
            });
        }
        rules.push(KeyRule::ReplacePrefix {
            from: format!("output_blocks.{i}.1."),
            to: format!("up_blocks.{block}.attentions.{layer}."),
        });
    }
    for (from, to) in [
        ("in_layers.0", "norm1"),
        ("in_layers.2", "conv1"),
        ("out_layers.0", "norm2"),
        ("out_layers.3", "conv2"),
        ("emb_layers.1", "time_emb_proj"),
        ("skip_connection", "conv_shortcut"),
    ] {
        rules.push(KeyRule::ReplaceSegment {
            from: from.into(),
            to: to.into(),
        });
    }
    rules
}

/// Declarative LDM/A1111 → Diffusers OpenCLIP-bigG key rules (`WGT-1`).
fn ldm_openclip_rules(qkv_dim: usize) -> Vec<KeyRule> {
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "conditioner.embedders.1.model.".into(),
        },
        KeyRule::ReplaceExact {
            from: "text_projection".into(),
            to: "text_projection.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "positional_embedding".into(),
            to: "text_model.embeddings.position_embedding.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "token_embedding.weight".into(),
            to: "text_model.embeddings.token_embedding.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "ln_final.weight".into(),
            to: "text_model.final_layer_norm.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "ln_final.bias".into(),
            to: "text_model.final_layer_norm.bias".into(),
        },
        KeyRule::StripPrefix {
            prefix: "transformer.".into(),
        },
        KeyRule::ReplaceSegment {
            from: "resblocks.".into(),
            to: "text_model.encoder.layers.".into(),
        },
        KeyRule::ReplaceSegment {
            from: "ln_1".into(),
            to: "layer_norm1".into(),
        },
        KeyRule::ReplaceSegment {
            from: "ln_2".into(),
            to: "layer_norm2".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".mlp.c_fc.".into(),
            to: ".mlp.fc1.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".mlp.c_proj.".into(),
            to: ".mlp.fc2.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn".into(),
            to: ".self_attn".into(),
        },
        KeyRule::SplitRows {
            suffix: ".in_proj_weight".into(),
            outputs: vec![
                RowSplitOutput {
                    output_suffix: ".q_proj.weight".into(),
                    row_start: 0,
                    row_len: qkv_dim,
                    half_swap: false,
                },
                RowSplitOutput {
                    output_suffix: ".k_proj.weight".into(),
                    row_start: qkv_dim,
                    row_len: qkv_dim,
                    half_swap: false,
                },
                RowSplitOutput {
                    output_suffix: ".v_proj.weight".into(),
                    row_start: 2 * qkv_dim,
                    row_len: qkv_dim,
                    half_swap: false,
                },
            ],
        },
        KeyRule::SplitRows {
            suffix: ".in_proj_bias".into(),
            outputs: vec![
                RowSplitOutput {
                    output_suffix: ".q_proj.bias".into(),
                    row_start: 0,
                    row_len: qkv_dim,
                    half_swap: false,
                },
                RowSplitOutput {
                    output_suffix: ".k_proj.bias".into(),
                    row_start: qkv_dim,
                    row_len: qkv_dim,
                    half_swap: false,
                },
                RowSplitOutput {
                    output_suffix: ".v_proj.bias".into(),
                    row_start: 2 * qkv_dim,
                    row_len: qkv_dim,
                    half_swap: false,
                },
            ],
        },
    ]
}

/// Declarative LDM/A1111 → Diffusers SDXL VAE key rules (`WGT-1`).
fn ldm_vae_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "first_stage_model.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.norm_out.".into(),
            to: "encoder.conv_norm_out.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.norm_out.".into(),
            to: "decoder.conv_norm_out.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.block_1.".into(),
            to: "encoder.mid_block.resnets.0.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.block_2.".into(),
            to: "encoder.mid_block.resnets.1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.block_1.".into(),
            to: "decoder.mid_block.resnets.0.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.block_2.".into(),
            to: "decoder.mid_block.resnets.1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.attn_1.norm.".into(),
            to: "encoder.mid_block.attentions.0.group_norm.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.attn_1.q.".into(),
            to: "encoder.mid_block.attentions.0.to_q.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.attn_1.k.".into(),
            to: "encoder.mid_block.attentions.0.to_k.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.attn_1.v.".into(),
            to: "encoder.mid_block.attentions.0.to_v.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.mid.attn_1.proj_out.".into(),
            to: "encoder.mid_block.attentions.0.to_out.0.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.attn_1.norm.".into(),
            to: "decoder.mid_block.attentions.0.group_norm.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.attn_1.q.".into(),
            to: "decoder.mid_block.attentions.0.to_q.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.attn_1.k.".into(),
            to: "decoder.mid_block.attentions.0.to_k.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.attn_1.v.".into(),
            to: "decoder.mid_block.attentions.0.to_v.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.mid.attn_1.proj_out.".into(),
            to: "decoder.mid_block.attentions.0.to_out.0.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "encoder.down.".into(),
            to: "encoder.down_blocks.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.up.0.".into(),
            to: "decoder.up_blocks.3.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.up.1.".into(),
            to: "decoder.up_blocks.2.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.up.2.".into(),
            to: "decoder.up_blocks.1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "decoder.up.3.".into(),
            to: "decoder.up_blocks.0.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".block.".into(),
            to: ".resnets.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".nin_shortcut.".into(),
            to: ".conv_shortcut.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".downsample.conv.".into(),
            to: ".downsamplers.0.conv.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".upsample.conv.".into(),
            to: ".upsamplers.0.conv.".into(),
        },
    ]
}

/// Declarative U-Net [`ComponentPlan`] for SDXL (`F16` under `Precision::Bf16`, MLX Conv2d
/// `OihwToOhwi`, selective quant over attention/FFN Linears, Diffusers + SplitTier + SingleFile).
pub fn sdxl_unet_component_plan(dtype: PlannedDtype) -> ComponentPlan {
    ComponentPlan {
        component_id: "unet".into(),
        required: true,
        subdir: Some("unet".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "sdxl-unet-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: ldm_unet_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "sdxl-unet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("conv"),
                KeyMatcher::prefix("time_embedding."),
                KeyMatcher::prefix("add_embedding."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["down_blocks".into(), "mid_block".into(), "up_blocks".into()],
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("conv_in.weight").with_rank(4),
                KeyExpectation::required("conv_out.weight").with_rank(4),
            ],
            required_prefixes: Vec::new(),
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative CLIP-L (`text_encoder`) [`ComponentPlan`] for SDXL.
pub fn sdxl_clip_l_component_plan(dtype: PlannedDtype) -> ComponentPlan {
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
            mapping_id: "sdxl-clip-l-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![
                    KeyRule::DropExact {
                        exact: "scaled_fp8".into(),
                    },
                    KeyRule::StripPrefix {
                        prefix: "conditioner.embedders.0.transformer.".into(),
                    },
                ],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("position_embedding"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "text_model.encoder.layers.".into(),
            count: 12,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("text_model.embeddings.token_embedding.weight"),
                KeyExpectation::required("text_model.final_layer_norm.weight"),
            ],
            required_prefixes: Vec::new(),
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative OpenCLIP-bigG (`text_encoder_2`) [`ComponentPlan`] for SDXL.
pub fn sdxl_clip_bigg_component_plan(dtype: PlannedDtype) -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder_2".into(),
        required: true,
        subdir: Some("text_encoder_2".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "sdxl-clip-bigg-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: ldm_openclip_rules(OPENCLIP_BIGG_DIM),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "sdxl-openclip-text-projection-transpose".into(),
            backend: None,
            dialect: Some(SourceDialect::SingleFile),
            key_matcher: KeyMatcher::exact("text_projection.weight"),
            rank: Some(2),
            transform: LayoutTransform::Transpose2d,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("position_embedding"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "text_model.encoder.layers.".into(),
            count: 32,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("text_model.embeddings.token_embedding.weight"),
                KeyExpectation::required("text_model.final_layer_norm.weight"),
            ],
            required_prefixes: Vec::new(),
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative SDXL VAE [`ComponentPlan`] (dense `F32` by default, or dense `F16` for
/// `vae_fp16_fix`; MLX Conv2d `OihwToOhwi` + LDM 1×1 conv attention matrix reshape).
pub fn sdxl_vae_component_plan(dtype: PlannedDtype) -> ComponentPlan {
    let (exception_id, rationale) = if dtype == PlannedDtype::F16 {
        (
            "sdxl-vae-fp16-fix-dense",
            "SDXL fp16-fix VAE runs dense f16 across Q4/Q8 tiers for decode stability",
        )
    } else {
        (
            "sdxl-vae-dense-f32",
            "SDXL stock VAE overflows in fp16 and stays dense f32 across Q4/Q8 tiers",
        )
    };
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
        key_rules: KeyRules {
            mapping_id: "sdxl-vae-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: ldm_vae_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![
            LayoutRule {
                rule_id: "sdxl-vae-ldm-attn-1x1-matrix".into(),
                backend: None,
                dialect: Some(SourceDialect::SingleFile),
                key_matcher: KeyMatcher::All {
                    matchers: vec![
                        KeyMatcher::contains(".attentions."),
                        KeyMatcher::suffix(".weight"),
                    ],
                },
                rank: Some(4),
                transform: LayoutTransform::ReshapeMatrixFromConv1x1,
            },
            LayoutRule {
                rule_id: "sdxl-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(PlannedQuantTier::Dense, exception_id, rationale),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["encoder".into(), "decoder".into()],
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("decoder.conv_in.weight").with_rank(4),
                KeyExpectation::required("decoder.conv_out.weight").with_rank(4),
            ],
            required_prefixes: vec!["decoder.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative SDXL ControlNet [`ComponentPlan`].
pub fn sdxl_controlnet_component_plan(dtype: PlannedDtype) -> ComponentPlan {
    ComponentPlan {
        component_id: "controlnet".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("sdxl-controlnet-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sdxl-controlnet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("conv"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("conv_in.weight").with_rank(4)],
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative SDXL [`WeightPlan`] attached to `route_sdxl().structure.weight_plan.plan`
/// (`REG-1`).
pub fn sdxl_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "sdxl_mlx",
        vec![
            sdxl_unet_component_plan(PlannedDtype::F16),
            sdxl_clip_l_component_plan(PlannedDtype::F16),
            sdxl_clip_bigg_component_plan(PlannedDtype::F16),
            sdxl_vae_component_plan(PlannedDtype::F32),
        ],
    )
}

/// Single-component U-Net plan at `dtype`.
pub fn unet_plan(dtype: PlannedDtype) -> WeightPlan {
    WeightPlan::new("sdxl_unet_mlx", vec![sdxl_unet_component_plan(dtype)])
}

/// Single-component CLIP-L or OpenCLIP-bigG plan at `dtype`.
pub fn clip_plan(subdir: &str, dtype: PlannedDtype) -> WeightPlan {
    let comp = if subdir == "text_encoder_2" {
        sdxl_clip_bigg_component_plan(dtype)
    } else {
        sdxl_clip_l_component_plan(dtype)
    };
    WeightPlan::new(format!("sdxl_{subdir}_mlx"), vec![comp])
}

/// Single-component VAE plan at `dtype`.
pub fn vae_plan(dtype: PlannedDtype) -> WeightPlan {
    WeightPlan::new("sdxl_vae_mlx", vec![sdxl_vae_component_plan(dtype)])
}

/// Single-component ControlNet plan at `dtype`.
pub fn controlnet_plan(dtype: PlannedDtype) -> WeightPlan {
    WeightPlan::new(
        "sdxl_controlnet_mlx",
        vec![sdxl_controlnet_component_plan(dtype)],
    )
}

/// Fused LDM/A1111 single-file [`WeightPlan`] slicing `unet`, `text_encoder`, `text_encoder_2`,
/// and `vae` from one `.safetensors` file via `fused_component_prefixes`.
pub fn sdxl_fused_ldm_plan() -> WeightPlan {
    let mut unet = sdxl_unet_component_plan(PlannedDtype::F16);
    if let Some(sf) = unet
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["model.diffusion_model.".into()];
        sf.ignore_other_fused_components = true;
    }

    let mut clip_l = sdxl_clip_l_component_plan(PlannedDtype::F16);
    if let Some(sf) = clip_l
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["conditioner.embedders.0.transformer.".into()];
        sf.ignore_other_fused_components = true;
    }

    let mut clip_bigg = sdxl_clip_bigg_component_plan(PlannedDtype::F16);
    if let Some(sf) = clip_bigg
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["conditioner.embedders.1.model.".into()];
        sf.ignore_other_fused_components = true;
    }

    let mut vae = sdxl_vae_component_plan(PlannedDtype::F32);
    if let Some(sf) = vae
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["first_stage_model.".into()];
        sf.ignore_other_fused_components = true;
    }

    WeightPlan::new("sdxl_fused_ldm_mlx", vec![unet, clip_l, clip_bigg, vae])
}

/// Compile a fused LDM/A1111 `.safetensors` file header-only across all 4 SDXL components
/// (`unet`, `text_encoder`, `text_encoder_2`, `vae`) before MLX opens any tensor payload.
///
/// Preserves symlink-extension lexical dispatch (`SourceDialect::from_lexical_file_path`, never
/// canonicalized), verifies artifact seals, partitions fused headers and `.comfy_quant`
/// descriptors per component prefix, and normalizes OpenCLIP's `in_proj_weight` ↔
/// `in_proj.comfy_quant` naming convention for header-level codec validation.
pub fn compile_sdxl_fused_ldm_preflight(
    path: &std::path::Path,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
) -> Result<CompiledWeightPlan> {
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, WeightPlanCompileTarget,
    };

    // Header-only inspection with `acquire_seals = false` so the hot path never hashes a 6.5 GB
    // checkpoint file when caller-supplied `prepared_pins` are absent; caller pins are still
    // verified unchanged whenever supplied.
    let raw = ComponentHeaderInventory::inspect_single_file_cancelable(
        "fused_ldm",
        path,
        prepared_pins,
        false,
        cancel,
        |_| Ok(()),
    )
    .map_err(mlx_gen::gen_core::Error::from)?;

    let mut plan = sdxl_fused_ldm_plan();
    plan.plan_id = "sdxl_fused_ldm_preflight_mlx".into();
    for comp in &mut plan.components {
        comp.expectations.required_keys.clear();
        comp.expectations.required_prefixes.clear();
        comp.expectations.min_tensor_count = 1;
        comp.layout_rules.clear();
        for dr in &mut comp.key_rules.dialect_rules {
            dr.rules
                .retain(|rule| !matches!(rule, KeyRule::SplitRows { .. }));
        }
    }

    let inventory = gen_core_family::sdxl_ldm::partition_fused_ldm_inventory(&raw);

    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let target =
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, selected_tier).with_cancel(cancel);
    compile_weight_plan(&plan, &inventory, &codecs, target).map_err(|err| match &err {
        mlx_gen::gen_core::weight_plan::WeightPlanError::InsufficientTensors {
            component_id,
            actual: 0,
            ..
        } => {
            let label = match component_id.as_str() {
                "unet" => "UNet",
                "text_encoder" => "CLIP-L",
                "text_encoder_2" => "OpenCLIP-bigG",
                "vae" => "VAE",
                other => other,
            };
            mlx_gen::Error::Msg(format!(
                "sdxl LDM checkpoint is missing the {label} component ({err})"
            ))
        }
        _ => mlx_gen::Error::from(mlx_gen::gen_core::Error::from(err)),
    })
}

/// Compile one SDXL component source header-only before MLX reads any weight payload.
pub fn compile_sdxl_component_source(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    mlx_gen::weight_plan::compile_mlx_component_source(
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
    use std::path::Path;

    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, RecordingLifecycleHooks,
        WeightLifecycleStage, WeightPlanCompileTarget,
    };
    use mlx_gen::gen_core::weightsmeta::{Dtype as StoredDtype, SafetensorsTensorHeader};

    fn hdr(name: &str, dtype: StoredDtype, shape: Vec<usize>) -> SafetensorsTensorHeader {
        let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
        SafetensorsTensorHeader {
            name: name.to_owned(),
            dtype,
            shape,
            data_bytes: elems * (dtype.size() as u64),
        }
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, usize)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in tensors {
            let end = offset + byte_len;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.resize(out.len() + offset, 0);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn route_record_carries_valid_declarative_sdxl_weight_plan() {
        let route = crate::model::route_sdxl();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("route_sdxl carries declarative WeightPlan");
        assert_eq!(plan.plan_id, "sdxl_mlx");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn sdxl_split_tier_and_diffusers_compile_with_f16_unet_f32_vae_and_mlx_conv_ohwi() {
        let tmp = tempfile::tempdir().unwrap();
        let unet_dir = tmp.path().join("unet");
        std::fs::create_dir_all(&unet_dir).unwrap();
        std::fs::write(
            unet_dir.join("config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        write_safetensors(
            &unet_dir.join("diffusion_pytorch_model.safetensors"),
            &[
                ("conv_in.weight", "F16", vec![320, 4, 3, 3], 320 * 4 * 9 * 2),
                (
                    "conv_out.weight",
                    "F16",
                    vec![4, 320, 3, 3],
                    4 * 320 * 9 * 2,
                ),
                (
                    "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight",
                    "U32",
                    vec![64, 8],
                    64 * 8 * 4,
                ),
                (
                    "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.scales",
                    "F16",
                    vec![64, 1],
                    64 * 2,
                ),
                (
                    "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.biases",
                    "F16",
                    vec![64, 1],
                    64 * 2,
                ),
            ],
        );

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_sdxl_component_source(
            &unet_plan(PlannedDtype::F16),
            "unet",
            &WeightsSource::Dir(unet_dir),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap();
        assert_eq!(
            hooks.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );
        assert_eq!(
            compiled.receipt.components[0].dialect,
            SourceDialect::SplitTier
        );
        assert_eq!(
            compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Q4
        );
        assert_eq!(compiled.receipt.components[0].layout_transforms_applied, 2);
        let conv_in = compiled
            .component("unet")
            .unwrap()
            .tensors
            .iter()
            .find(|t| t.logical_key == "conv_in.weight")
            .unwrap();
        assert_eq!(conv_in.layout_transform, LayoutTransform::OihwToOhwi);
        assert_eq!(conv_in.logical_shape, vec![320, 3, 3, 4]);
        assert_eq!(conv_in.planned_dtype, "f16");

        // VAE stays dense F32 under Q4 via its declared TierFloor exception.
        let vae_dir = tmp.path().join("vae");
        std::fs::create_dir_all(&vae_dir).unwrap();
        write_safetensors(
            &vae_dir.join("diffusion_pytorch_model.safetensors"),
            &[
                (
                    "decoder.conv_in.weight",
                    "F16",
                    vec![512, 4, 3, 3],
                    512 * 4 * 9 * 2,
                ),
                (
                    "decoder.conv_out.weight",
                    "F16",
                    vec![3, 128, 3, 3],
                    3 * 128 * 9 * 2,
                ),
            ],
        );
        let mut vae_hooks = RecordingLifecycleHooks::new();
        let vae_compiled = compile_sdxl_component_source(
            &vae_plan(PlannedDtype::F32),
            "vae",
            &WeightsSource::Dir(vae_dir),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut vae_hooks,
        )
        .unwrap();
        assert_eq!(
            vae_compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Dense
        );
        assert_eq!(
            vae_compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("sdxl-vae-dense-f32")
        );
        assert_eq!(
            vae_compiled.component("vae").unwrap().tensors[0].planned_dtype,
            "f32"
        );
    }

    #[test]
    fn sdxl_fused_ldm_single_file_maps_all_four_components_and_refuses_bad_dialect() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let raw_headers = vec![
            hdr(
                "model.diffusion_model.input_blocks.0.0.weight",
                StoredDtype::F16,
                vec![320, 4, 3, 3],
            ),
            hdr(
                "model.diffusion_model.out.2.weight",
                StoredDtype::F16,
                vec![4, 320, 3, 3],
            ),
            hdr(
                "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
                StoredDtype::F16,
                vec![49408, 768],
            ),
            hdr(
                "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
                StoredDtype::F16,
                vec![768],
            ),
            hdr(
                "conditioner.embedders.1.model.token_embedding.weight",
                StoredDtype::F16,
                vec![49408, 1280],
            ),
            hdr(
                "conditioner.embedders.1.model.ln_final.weight",
                StoredDtype::F16,
                vec![1280],
            ),
            hdr(
                "conditioner.embedders.1.model.text_projection",
                StoredDtype::F16,
                vec![1280, 1280],
            ),
            hdr(
                "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
                StoredDtype::F16,
                vec![3 * OPENCLIP_BIGG_DIM, OPENCLIP_BIGG_DIM],
            ),
            hdr(
                "first_stage_model.decoder.conv_in.weight",
                StoredDtype::F16,
                vec![512, 4, 3, 3],
            ),
            hdr(
                "first_stage_model.decoder.conv_out.weight",
                StoredDtype::F16,
                vec![3, 128, 3, 3],
            ),
            hdr(
                "first_stage_model.decoder.mid.attn_1.q.weight",
                StoredDtype::F16,
                vec![512, 512, 1, 1],
            ),
        ];

        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "unet",
                SourceDialect::SingleFile,
                raw_headers.clone(),
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::SingleFile,
                raw_headers.clone(),
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder_2",
                SourceDialect::SingleFile,
                raw_headers.clone(),
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::SingleFile,
                raw_headers,
            ));

        let compiled = compile_weight_plan(
            &sdxl_fused_ldm_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .unwrap();
        assert_eq!(compiled.components.len(), 4);

        let te2 = compiled.component("text_encoder_2").unwrap();
        let proj = te2
            .tensors
            .iter()
            .find(|t| t.logical_key == "text_projection.weight")
            .unwrap();
        assert_eq!(proj.layout_transform, LayoutTransform::Transpose2d);
        assert!(te2
            .tensors
            .iter()
            .any(|t| t.logical_key == "text_model.encoder.layers.0.self_attn.q_proj.weight"));

        let vae = compiled.component("vae").unwrap();
        let attn_q = vae
            .tensors
            .iter()
            .find(|t| t.logical_key == "decoder.mid_block.attentions.0.to_q.weight")
            .unwrap();
        assert_eq!(
            attn_q.layout_transform,
            LayoutTransform::ReshapeMatrixFromConv1x1
        );
        assert_eq!(attn_q.logical_shape, vec![512, 512]);

        // GGUF single-file is refused header-only with dialect mismatch.
        let tmp = tempfile::tempdir().unwrap();
        let gguf = tmp.path().join("sdxl.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let err = compile_sdxl_component_source(
            &unet_plan(PlannedDtype::F16),
            "unet",
            &WeightsSource::File(gguf),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("dialect mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn fused_ldm_preflight_scopes_fp8_metadata_normalizes_bare_weight_scale_in_proj_and_skips_unpinned_hashing(
    ) {
        fn write_st(
            path: &std::path::Path,
            metadata: Option<&str>,
            tensors: &[(&str, &str, Vec<usize>, usize)],
        ) {
            let mut header = serde_json::Map::new();
            if let Some(meta) = metadata {
                header.insert(
                    "__metadata__".into(),
                    serde_json::json!({ "_quantization_metadata": meta }),
                );
            }
            let mut offset = 0usize;
            for (name, dtype, shape, byte_len) in tensors {
                let end = offset + byte_len;
                header.insert(
                    (*name).to_owned(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [offset, end],
                    }),
                );
                offset = end;
            }
            let header_bytes = serde_json::to_vec(&header).unwrap();
            let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
            out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&header_bytes);
            out.resize(out.len() + offset, 0);
            std::fs::write(path, out).unwrap();
        }

        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancelFlag::new();

        // 1. Metadata-scoped UNet-only FP8 (relative layer name) + dense VAE + OpenCLIP
        //    `in_proj_weight` with bare `.in_proj.weight_scale` (NO `.comfy_quant`!).
        let meta_path = tmp.path().join("meta_unet_fp8.safetensors");
        let unet_only_meta =
            r#"{"format_version":"1.0","layers":{"input_blocks.0.0":{"format":"float8_e4m3fn"}}}"#;
        write_st(
            &meta_path,
            Some(unet_only_meta),
            &[
                (
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "F8_E4M3",
                    vec![16, 16],
                    16 * 16,
                ),
                (
                    "model.diffusion_model.input_blocks.0.0.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
                    "F16",
                    vec![16],
                    32,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
                    "F8_E4M3",
                    vec![48, 16],
                    48 * 16,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "first_stage_model.decoder.conv_in.weight",
                    "F16",
                    vec![16, 4, 3, 3],
                    16 * 4 * 9 * 2,
                ),
            ],
        );
        let compiled = compile_sdxl_fused_ldm_preflight(&meta_path, None, None, &cancel)
            .expect("UNet-only _quantization_metadata + bare in_proj.weight_scale must compile");
        assert_eq!(compiled.components.len(), 4);
        // No full-file SHA-256 hashing on hot path when `prepared_pins` is `None`.
        assert!(
            compiled
                .receipt
                .components
                .iter()
                .all(|c| c.artifact_seals.is_empty()),
            "hot-path preflight without prepared_pins must not acquire full-file SHA-256 seals"
        );

        // 2. Pure bare-`.weight_scale` FP8 (no `_quantization_metadata`, no `.comfy_quant`) with
        //    OpenCLIP `in_proj_weight` + `.in_proj.weight_scale` + `.in_proj.input_scale`.
        let bare_path = tmp.path().join("bare_fp8.safetensors");
        write_st(
            &bare_path,
            None,
            &[
                (
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "F8_E4M3",
                    vec![16, 16],
                    16 * 16,
                ),
                (
                    "model.diffusion_model.input_blocks.0.0.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
                    "F16",
                    vec![16],
                    32,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
                    "F8_E4M3",
                    vec![48, 16],
                    48 * 16,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj.input_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "first_stage_model.decoder.conv_in.weight",
                    "F16",
                    vec![16, 4, 3, 3],
                    16 * 4 * 9 * 2,
                ),
            ],
        );
        let bare = compile_sdxl_fused_ldm_preflight(&bare_path, None, None, &cancel)
            .expect("bare-weight_scale fused SDXL checkpoint must compile cleanly");
        assert_eq!(bare.components.len(), 4);
    }

    #[test]
    fn clip_l_preflight_admits_i64_position_ids_and_rejects_undescribed_u8() {
        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancelFlag::new();
        let clip_plan = WeightPlan::new(
            "sdxl_clip_l_test",
            vec![sdxl_clip_l_component_plan(PlannedDtype::F16)],
        );

        let clip_dir = tmp.path().join("text_encoder");
        std::fs::create_dir_all(&clip_dir).unwrap();
        let clip_path = clip_dir.join("model.safetensors");
        {
            let mut header = serde_json::Map::new();
            header.insert(
                "text_model.embeddings.token_embedding.weight".into(),
                serde_json::json!({
                    "dtype": "F16",
                    "shape": [16, 8],
                    "data_offsets": [0, 256],
                }),
            );
            header.insert(
                "text_model.embeddings.position_ids".into(),
                serde_json::json!({
                    "dtype": "I64",
                    "shape": [1, 77],
                    "data_offsets": [256, 256 + 77 * 8],
                }),
            );
            // The CLIP-L plan's second required logical key: without it the compile fails closed
            // with `MissingRequiredKey` before the I64 admission this test pins is observable.
            header.insert(
                "text_model.final_layer_norm.weight".into(),
                serde_json::json!({
                    "dtype": "F16",
                    "shape": [8],
                    "data_offsets": [256 + 77 * 8, 256 + 77 * 8 + 16],
                }),
            );
            let data_len = 256 + 77 * 8 + 16;
            let hb = serde_json::to_vec(&header).unwrap();
            let mut out = Vec::with_capacity(8 + hb.len() + data_len);
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(&hb);
            out.resize(out.len() + data_len, 0);
            std::fs::write(&clip_path, out).unwrap();
        }

        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_sdxl_component_source(
            &clip_plan,
            "text_encoder",
            &WeightsSource::Dir(clip_dir),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .expect("MLX SDXL CLIP-L preflight must accept I64 position_ids");
        let te = compiled.component("text_encoder").unwrap();
        assert!(te.tensors.iter().any(|t| {
            t.physical_key == "text_model.embeddings.position_ids" && t.planned_dtype == "i64"
        }));

        // Undescribed U8 weight matrix MUST still fail closed with UnsupportedCodec.
        let bad_dir = tmp.path().join("bad_text_encoder");
        std::fs::create_dir_all(&bad_dir).unwrap();
        let bad_path = bad_dir.join("model.safetensors");
        {
            let mut header = serde_json::Map::new();
            header.insert(
                "text_model.bad.weight".into(),
                serde_json::json!({
                    "dtype": "U8",
                    "shape": [16, 16],
                    "data_offsets": [0, 256],
                }),
            );
            let hb = serde_json::to_vec(&header).unwrap();
            let mut out = Vec::with_capacity(8 + hb.len() + 256);
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(&hb);
            out.resize(out.len() + 256, 0);
            std::fs::write(&bad_path, out).unwrap();
        }
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_sdxl_component_source(
            &clip_plan,
            "text_encoder",
            &WeightsSource::Dir(bad_dir),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("unsupported") || err.to_string().contains("uint8"),
            "undescribed U8 must fail closed with UnsupportedCodec, got: {err}"
        );
    }
}
