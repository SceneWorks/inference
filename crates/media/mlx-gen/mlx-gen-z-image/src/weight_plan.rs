//! Declarative [`WeightPlan`] for Z-Image (`mlx-gen-z-image`, `SW-6992`, `WGT-1`, `WGT-2`,
//! `REG-1`).
//!
//! Compiles purely from safetensors headers before any MLX array is allocated or Metal payload is
//! moved, failing closed on missing required keys, missing transformer blocks, dialect mismatches,
//! unsupported codecs, or tier-integrity violations, and emitting a deterministic typed
//! [`WeightPlanReceipt`](mlx_gen::gen_core::weight_plan::WeightPlanReceipt).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, QuantPredicate, RowSplitOutput, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use mlx_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use mlx_gen::Result;

use crate::transformer::ZImageTransformerConfig;

/// Default production transformer block count for Z-Image.
pub const Z_IMAGE_TRANSFORMER_BLOCKS: usize = 30;
/// Hidden width of Z-Image DiT attention projections (used by ComfyUI fused QKV split).
const Z_IMAGE_DIT_DIM: usize = 3840;

/// Declarative transformer [`ComponentPlan`] for Z-Image with configurable layer count and
/// patch-embed key (production uses `n_layers = 30`, `embed_key = "2-1"`).
pub fn z_image_transformer_component_plan(n_layers: usize, embed_key: &str) -> ComponentPlan {
    let companion_suffixes = vec![
        ".weight".into(),
        ".bias".into(),
        ".scales".into(),
        ".biases".into(),
    ];
    let diffusers_rules = vec![
        KeyRule::AliasBase {
            from: "t_embedder.mlp.0".into(),
            to: "t_embedder.linear1".into(),
            suffixes: companion_suffixes.clone(),
            overwrite: true,
        },
        KeyRule::AliasBase {
            from: "t_embedder.mlp.2".into(),
            to: "t_embedder.linear2".into(),
            suffixes: companion_suffixes.clone(),
            overwrite: true,
        },
        KeyRule::AliasBase {
            from: format!("all_final_layer.{embed_key}.adaLN_modulation.1"),
            to: format!("all_final_layer.{embed_key}.adaLN_modulation.0"),
            suffixes: companion_suffixes,
            overwrite: true,
        },
    ];
    let mut comfy_rules = vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "model.diffusion_model.".into(),
        },
        KeyRule::StripPrefix {
            prefix: "transformer.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "x_embedder.".into(),
            to: format!("all_x_embedder.{embed_key}."),
        },
        KeyRule::ReplacePrefix {
            from: "final_layer.".into(),
            to: format!("all_final_layer.{embed_key}."),
        },
        KeyRule::ReplaceSegment {
            from: ".attention.out.0.".into(),
            to: ".attention.to_out.0.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attention.out.".into(),
            to: ".attention.to_out.0.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attention.q_norm.".into(),
            to: ".attention.norm_q.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attention.k_norm.".into(),
            to: ".attention.norm_k.".into(),
        },
        KeyRule::SplitRows {
            suffix: ".attention.qkv.weight".into(),
            outputs: vec![
                RowSplitOutput {
                    output_suffix: ".attention.to_q.weight".into(),
                    row_start: 0,
                    row_len: Z_IMAGE_DIT_DIM,
                    half_swap: false,
                },
                RowSplitOutput {
                    output_suffix: ".attention.to_k.weight".into(),
                    row_start: Z_IMAGE_DIT_DIM,
                    row_len: Z_IMAGE_DIT_DIM,
                    half_swap: false,
                },
                RowSplitOutput {
                    output_suffix: ".attention.to_v.weight".into(),
                    row_start: 2 * Z_IMAGE_DIT_DIM,
                    row_len: Z_IMAGE_DIT_DIM,
                    half_swap: false,
                },
            ],
        },
    ];
    // Append MLX internal alias rules (`mlp.0 -> linear1`, `mlp.2 -> linear2`,
    // `adaLN_modulation.1 -> .0`) so ComfyUI `SingleFile` keys satisfy MLX expectations!
    comfy_rules.extend(diffusers_rules.iter().cloned());

    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "z-image-dit-mlx-v1".into(),
            dialect_rules: vec![
                DialectKeyRules {
                    dialect: Some(SourceDialect::Diffusers),
                    rules: diffusers_rules.clone(),
                    fused_component_prefixes: Vec::new(),
                    ignore_other_fused_components: false,
                },
                DialectKeyRules {
                    dialect: Some(SourceDialect::SplitTier),
                    rules: diffusers_rules,
                    fused_component_prefixes: Vec::new(),
                    ignore_other_fused_components: false,
                },
                DialectKeyRules {
                    dialect: Some(SourceDialect::SingleFile),
                    rules: comfy_rules,
                    fused_component_prefixes: Vec::new(),
                    ignore_other_fused_components: false,
                },
            ],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: vec![
                DtypeIsland {
                    island_id: "norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "t-embedder-f32".into(),
                    matcher: KeyMatcher::prefix("t_embedder."),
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
                KeyMatcher::prefix("t_embedder."),
                KeyMatcher::prefix("all_final_layer."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "layers.".into(),
            count: n_layers.max(1),
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required(format!("all_x_embedder.{embed_key}.weight")),
                KeyExpectation::required("cap_embedder.0.weight"),
                KeyExpectation::required("cap_embedder.1.weight"),
                KeyExpectation::required("t_embedder.linear1.weight"),
                KeyExpectation::required("t_embedder.linear2.weight"),
                KeyExpectation::required(format!(
                    "all_final_layer.{embed_key}.adaLN_modulation.0.weight"
                )),
            ],
            required_prefixes: vec!["layers.0.".into()],
            min_tensor_count: 7,
            allow_extra_keys: true,
            require_all_indexed_blocks: n_layers > 0,
        },
    }
}

/// Declarative ComfyUI/LDM → Diffusers VAE key remap rules (`SW-6992`, `WGT-1`).
fn comfy_vae_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "first_stage_model.".into(),
        },
        KeyRule::StripPrefix {
            prefix: "vae.".into(),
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

/// Declarative VAE [`ComponentPlan`] for Z-Image with backend-conditional Conv2d layout
/// (`OihwToOhwi` on MLX vs `Identity` on Candle) and ComfyUI 1×1 conv attention matrix reshape.
pub fn z_image_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "z-image-vae-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: comfy_vae_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![
            LayoutRule {
                rule_id: "vae-comfy-attn-1x1-matrix".into(),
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
                rule_id: "vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: vec![DtypeIsland {
                island_id: "vae-norm-f32".into(),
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
                KeyMatcher::contains("conv"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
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

/// Declarative Qwen3 text-encoder [`ComponentPlan`] for Z-Image.
pub fn z_image_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("z-image-qwen3-te-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "te-norm-f32".into(),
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
            count: 36,
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("model.embed_tokens.weight"),
                KeyExpectation::required("model.layers.0.self_attn.q_proj.weight"),
            ],
            required_prefixes: vec!["model.layers.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative Z-Image [`WeightPlan`] attached to `RouteStructure.weight_plan.plan` (`REG-1`).
pub fn z_image_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "z_image_mlx",
        vec![
            z_image_transformer_component_plan(Z_IMAGE_TRANSFORMER_BLOCKS, "2-1"),
            z_image_vae_component_plan(),
            z_image_text_encoder_component_plan(),
        ],
    )
}

/// Single-component [`WeightPlan`] matching an explicit [`ZImageTransformerConfig`] (supports both
/// production 30-block snapshots and compact fixture geometries).
pub fn transformer_plan_for_config(cfg: &ZImageTransformerConfig) -> WeightPlan {
    WeightPlan::new(
        "z_image_transformer_mlx",
        vec![z_image_transformer_component_plan(
            cfg.n_layers,
            &cfg.embed_key(),
        )],
    )
}

/// Single-component [`WeightPlan`] for the transformer slice of a fused ComfyUI single-file
/// Z-Image checkpoint.
pub fn transformer_plan_for_config_fused(cfg: &ZImageTransformerConfig) -> WeightPlan {
    let mut comp = z_image_transformer_component_plan(cfg.n_layers, &cfg.embed_key());
    if let Some(sf) = comp
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["model.diffusion_model.".into(), "transformer.".into()];
        sf.ignore_other_fused_components = true;
    }
    WeightPlan::new("z_image_transformer_mlx_fused", vec![comp])
}

/// Single-component [`WeightPlan`] for the Z-Image VAE.
pub fn vae_plan() -> WeightPlan {
    WeightPlan::new("z_image_vae_mlx", vec![z_image_vae_component_plan()])
}

/// Single-component [`WeightPlan`] for the VAE slice of a fused ComfyUI single-file checkpoint.
pub fn vae_plan_fused() -> WeightPlan {
    let mut comp = z_image_vae_component_plan();
    if let Some(sf) = comp
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["first_stage_model.".into(), "vae.".into()];
        sf.ignore_other_fused_components = true;
    }
    WeightPlan::new("z_image_vae_mlx_fused", vec![comp])
}

/// Single-component [`WeightPlan`] for the Z-Image Qwen3 text encoder.
pub fn text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "z_image_text_encoder_mlx",
        vec![z_image_text_encoder_component_plan()],
    )
}

/// Single-component [`WeightPlan`] for the text-encoder slice of a fused ComfyUI checkpoint.
pub fn text_encoder_plan_fused() -> WeightPlan {
    let mut comp = z_image_text_encoder_component_plan();
    comp.key_rules.dialect_rules.push(DialectKeyRules {
        dialect: Some(SourceDialect::SingleFile),
        rules: vec![KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        }],
        fused_component_prefixes: vec![
            "conditioner.embedders.0.transformer.".into(),
            "text_encoders.qwen3_4b.transformer.".into(),
            "text_encoders.qwen_3_4b.transformer.".into(),
            "text_encoder.".into(),
        ],
        ignore_other_fused_components: true,
    });
    WeightPlan::new("z_image_text_encoder_mlx_fused", vec![comp])
}

/// Compile and validate the Z-Image transformer from headers ONLY before MLX reads payloads.
pub fn compile_transformer_weight_plan(
    source: &WeightsSource,
    cfg: &ZImageTransformerConfig,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    let plan = transformer_plan_for_config(cfg);
    mlx_gen::weight_plan::compile_mlx_component_source(
        &plan,
        "transformer",
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
}

/// Compile and validate the Z-Image VAE from headers ONLY before MLX reads payloads.
pub fn compile_vae_weight_plan(
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    let plan = vae_plan();
    mlx_gen::weight_plan::compile_mlx_component_source(
        &plan,
        "vae",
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
    use mlx_gen::gen_core::weight_plan::{RecordingLifecycleHooks, WeightLifecycleStage};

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
    fn route_record_carries_valid_declarative_z_image_weight_plan() {
        let route = crate::model::route_turbo();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("route_turbo carries declarative WeightPlan");
        assert_eq!(plan.plan_id, "z_image_mlx");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn mlx_z_image_loader_compiles_headers_records_receipt_and_refuses_missing_key_before_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = ZImageTransformerConfig::turbo();
        cfg.n_layers = 1;
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "all_x_embedder.2-1.weight",
                    "F32",
                    vec![64, 64],
                    64 * 64 * 4,
                ),
                ("cap_embedder.0.weight", "F32", vec![64], 64 * 4),
                ("cap_embedder.1.weight", "F32", vec![64, 64], 64 * 64 * 4),
                ("t_embedder.mlp.0.weight", "F32", vec![64, 64], 64 * 64 * 4),
                ("t_embedder.mlp.2.weight", "F32", vec![64, 64], 64 * 64 * 4),
                (
                    "all_final_layer.2-1.adaLN_modulation.1.weight",
                    "F32",
                    vec![64, 64],
                    64 * 64 * 4,
                ),
                (
                    "layers.0.attention.to_q.weight",
                    "F32",
                    vec![64, 64],
                    64 * 64 * 4,
                ),
            ],
        );

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_transformer_weight_plan(
            &WeightsSource::Dir(dir.path().to_path_buf()),
            &cfg,
            None,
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
        assert_eq!(compiled.receipt.backend, WeightPlanBackend::Mlx);
        assert_eq!(compiled.receipt.components[0].tensor_count, 7);
        assert!(compiled
            .component("transformer")
            .unwrap()
            .tensors
            .iter()
            .any(|t| t.logical_key == "t_embedder.linear1.weight"
                && t.physical_key == "t_embedder.mlp.0.weight"));

        // VAE compiles with MLX Conv2d OIHW->OHWI layout transform.
        let vae_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &vae_dir.path().join("diffusion_pytorch_model.safetensors"),
            &[
                (
                    "decoder.conv_in.weight",
                    "BF16",
                    vec![16, 16, 3, 3],
                    16 * 16 * 9 * 2,
                ),
                (
                    "decoder.conv_out.weight",
                    "BF16",
                    vec![3, 16, 3, 3],
                    3 * 16 * 9 * 2,
                ),
            ],
        );
        let mut vae_hooks = RecordingLifecycleHooks::new();
        let vae_compiled = compile_vae_weight_plan(
            &WeightsSource::Dir(vae_dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut vae_hooks,
        )
        .unwrap();
        assert_eq!(
            vae_compiled.receipt.components[0].layout_transforms_applied,
            2
        );
        let conv_in = vae_compiled
            .component("vae")
            .unwrap()
            .tensors
            .iter()
            .find(|t| t.logical_key == "decoder.conv_in.weight")
            .unwrap();
        assert_eq!(conv_in.layout_transform, LayoutTransform::OihwToOhwi);
        assert_eq!(conv_in.logical_shape, vec![16, 3, 3, 16]);

        // Missing required key refuses BEFORE GPU payload movement (even in the real loader entry).
        let bad_root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(bad_root.path().join("transformer")).unwrap();
        write_safetensors(
            &bad_root
                .path()
                .join("transformer")
                .join("model.safetensors"),
            &[(
                "layers.0.attention.to_q.weight",
                "F32",
                vec![64, 64],
                64 * 64 * 4,
            )],
        );
        let err =
            crate::loader::load_transformer_with_stream_cfg(bad_root.path(), cfg, false, false)
                .err()
                .expect("missing required keys must fail closed before MLX reads payloads");
        assert!(
            err.to_string().contains("all_x_embedder.2-1.weight"),
            "unexpected error: {err}"
        );

        // Dialect mismatch (.gguf single file against Diffusers/SplitTier/SingleFile-only plan)
        let gguf_dir = tempfile::tempdir().unwrap();
        let gguf_file = gguf_dir.path().join("z_image.gguf");
        std::fs::write(&gguf_file, b"GGUF").unwrap();
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_transformer_weight_plan(
            &WeightsSource::File(gguf_file),
            &ZImageTransformerConfig::turbo(),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("dialect mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn mlx_z_image_comfyui_single_file_transformer_and_vae_compile_cleanly() {
        use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
        use mlx_gen::gen_core::weight_plan::{
            compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
        };
        use mlx_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

        fn hdr(name: &str, dtype: Dtype, shape: Vec<usize>) -> SafetensorsTensorHeader {
            let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
            SafetensorsTensorHeader {
                name: name.to_owned(),
                dtype,
                shape,
                data_bytes: elems * (dtype.size() as u64),
            }
        }

        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let mut cfg = ZImageTransformerConfig::turbo();
        cfg.n_layers = 1;

        // 1. Realistic ComfyUI single-file Z-Image transformer: MLX `SingleFile` rules MUST apply
        //    both ComfyUI remaps AND MLX aliases (`mlp.0 -> linear1`, `mlp.2 -> linear2`,
        //    `final_layer.adaLN_modulation.1 -> all_final_layer.2-1.adaLN_modulation.0`).
        let dit_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![
                    hdr("scaled_fp8", Dtype::BF16, vec![1]),
                    hdr(
                        "model.diffusion_model.x_embedder.weight",
                        Dtype::BF16,
                        vec![3840, 64],
                    ),
                    hdr(
                        "model.diffusion_model.cap_embedder.0.weight",
                        Dtype::BF16,
                        vec![2560],
                    ),
                    hdr(
                        "model.diffusion_model.cap_embedder.1.weight",
                        Dtype::BF16,
                        vec![3840, 2560],
                    ),
                    hdr(
                        "model.diffusion_model.t_embedder.mlp.0.weight",
                        Dtype::BF16,
                        vec![1024, 256],
                    ),
                    hdr(
                        "model.diffusion_model.t_embedder.mlp.2.weight",
                        Dtype::BF16,
                        vec![256, 1024],
                    ),
                    hdr(
                        "model.diffusion_model.final_layer.adaLN_modulation.1.weight",
                        Dtype::BF16,
                        vec![3840, 256],
                    ),
                    hdr(
                        "model.diffusion_model.layers.0.attention.qkv.weight",
                        Dtype::BF16,
                        vec![3 * 3840, 3840],
                    ),
                    hdr(
                        "model.diffusion_model.layers.0.attention.out.weight",
                        Dtype::BF16,
                        vec![3840, 3840],
                    ),
                    hdr(
                        "model.diffusion_model.layers.0.attention.q_norm.weight",
                        Dtype::BF16,
                        vec![128],
                    ),
                    hdr(
                        "model.diffusion_model.layers.0.attention.k_norm.weight",
                        Dtype::BF16,
                        vec![128],
                    ),
                ],
            ));
        let dit_compiled = compile_weight_plan(
            &transformer_plan_for_config(&cfg),
            &dit_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .unwrap();
        let dit_keys: Vec<&str> = dit_compiled
            .component("transformer")
            .unwrap()
            .tensors
            .iter()
            .map(|t| t.logical_key.as_str())
            .collect();
        for expected in [
            "all_x_embedder.2-1.weight",
            "t_embedder.linear1.weight",
            "t_embedder.linear2.weight",
            "all_final_layer.2-1.adaLN_modulation.0.weight",
            "layers.0.attention.to_q.weight",
            "layers.0.attention.to_k.weight",
            "layers.0.attention.to_v.weight",
            "layers.0.attention.to_out.0.weight",
            "layers.0.attention.norm_q.weight",
            "layers.0.attention.norm_k.weight",
        ] {
            assert!(
                dit_keys.contains(&expected),
                "missing MLX mapped key '{expected}' in {dit_keys:?}"
            );
        }

        // 2. Realistic ComfyUI/LDM single-file VAE on MLX: 1x1 mid-attention convs reshape to
        //    [O, I] matrices while spatial convs transpose OIHW -> OHWI.
        let dir = tempfile::tempdir().unwrap();
        let vae_file = dir.path().join("ae.safetensors");
        write_safetensors(
            &vae_file,
            &[
                (
                    "first_stage_model.decoder.conv_in.weight",
                    "BF16",
                    vec![16, 16, 3, 3],
                    16 * 16 * 9 * 2,
                ),
                (
                    "first_stage_model.decoder.conv_out.weight",
                    "BF16",
                    vec![3, 16, 3, 3],
                    3 * 16 * 9 * 2,
                ),
                (
                    "first_stage_model.decoder.mid.attn_1.q.weight",
                    "BF16",
                    vec![16, 16, 1, 1],
                    16 * 16 * 2,
                ),
                (
                    "first_stage_model.decoder.up.3.upsample.conv.weight",
                    "BF16",
                    vec![16, 16, 3, 3],
                    16 * 16 * 9 * 2,
                ),
            ],
        );
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let vae_compiled = compile_vae_weight_plan(
            &WeightsSource::File(vae_file),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap();
        let vae_tensors = &vae_compiled.component("vae").unwrap().tensors;
        let attn_q = vae_tensors
            .iter()
            .find(|t| t.logical_key == "decoder.mid_block.attentions.0.to_q.weight")
            .unwrap();
        assert_eq!(
            attn_q.layout_transform,
            LayoutTransform::ReshapeMatrixFromConv1x1
        );
        assert_eq!(attn_q.logical_shape, vec![16, 16]);
        let conv_in = vae_tensors
            .iter()
            .find(|t| t.logical_key == "decoder.conv_in.weight")
            .unwrap();
        assert_eq!(conv_in.layout_transform, LayoutTransform::OihwToOhwi);
        assert_eq!(conv_in.logical_shape, vec![16, 3, 3, 16]);
        assert!(vae_tensors
            .iter()
            .any(|t| t.logical_key == "decoder.up_blocks.0.upsamplers.0.conv.weight"));
    }

    #[test]
    fn mlx_z_image_real_loader_executes_ten_stages_enforces_tier_pins_cancel_and_retains_receipt() {
        use mlx_gen::gen_core::LoadSpec;

        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());

        // Build a tiny valid 1-layer MLX Z-Image transformer snapshot on disk (zero forward compute).
        let dim = 64usize;
        let ff = 128usize;
        let patch = 2 * 2 * 16; // patch_size=2, in_channels=16 -> 64
        let cfg = ZImageTransformerConfig {
            patch_size: 2,
            f_patch_size: 1,
            in_channels: 16,
            dim: dim as i32,
            n_layers: 1,
            n_refiner_layers: 0,
            n_heads: 4,
            norm_eps: 1e-5,
            cap_feat_dim: dim as i32,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: vec![8, 4, 4],
            axes_lens: vec![128, 64, 64],
            frequency_embedding_size: 64,
        };
        let root = tempfile::tempdir().unwrap();
        let tr_dir = root.path().join("transformer");
        std::fs::create_dir_all(&tr_dir).unwrap();
        let mut specs: Vec<(&str, &str, Vec<usize>, usize)> = vec![
            (
                "all_x_embedder.2-1.weight",
                "F32",
                vec![dim, patch],
                dim * patch * 4,
            ),
            ("all_x_embedder.2-1.bias", "F32", vec![dim], dim * 4),
            (
                "t_embedder.mlp.0.weight",
                "F32",
                vec![1024, 64],
                1024 * 64 * 4,
            ),
            ("t_embedder.mlp.0.bias", "F32", vec![1024], 1024 * 4),
            (
                "t_embedder.mlp.2.weight",
                "F32",
                vec![dim, 1024],
                dim * 1024 * 4,
            ),
            ("t_embedder.mlp.2.bias", "F32", vec![dim], dim * 4),
            ("cap_embedder.0.weight", "F32", vec![dim], dim * 4),
            (
                "cap_embedder.1.weight",
                "F32",
                vec![dim, dim],
                dim * dim * 4,
            ),
            ("cap_embedder.1.bias", "F32", vec![dim], dim * 4),
            ("x_pad_token", "F32", vec![1, dim], dim * 4),
            ("cap_pad_token", "F32", vec![1, dim], dim * 4),
            (
                "all_final_layer.2-1.linear.weight",
                "F32",
                vec![patch, dim],
                patch * dim * 4,
            ),
            (
                "all_final_layer.2-1.linear.bias",
                "F32",
                vec![patch],
                patch * 4,
            ),
            (
                "all_final_layer.2-1.adaLN_modulation.1.weight",
                "F32",
                vec![dim, dim],
                dim * dim * 4,
            ),
            (
                "all_final_layer.2-1.adaLN_modulation.1.bias",
                "F32",
                vec![dim],
                dim * 4,
            ),
            (
                "layers.0.attention.to_q.weight",
                "F32",
                vec![dim, dim],
                dim * dim * 4,
            ),
            (
                "layers.0.attention.to_k.weight",
                "F32",
                vec![dim, dim],
                dim * dim * 4,
            ),
            (
                "layers.0.attention.to_v.weight",
                "F32",
                vec![dim, dim],
                dim * dim * 4,
            ),
            (
                "layers.0.attention.to_out.0.weight",
                "F32",
                vec![dim, dim],
                dim * dim * 4,
            ),
            (
                "layers.0.attention.norm_q.weight",
                "F32",
                vec![dim / 4],
                (dim / 4) * 4,
            ),
            (
                "layers.0.attention.norm_k.weight",
                "F32",
                vec![dim / 4],
                (dim / 4) * 4,
            ),
            ("layers.0.attention_norm1.weight", "F32", vec![dim], dim * 4),
            ("layers.0.attention_norm2.weight", "F32", vec![dim], dim * 4),
            ("layers.0.ffn_norm1.weight", "F32", vec![dim], dim * 4),
            ("layers.0.ffn_norm2.weight", "F32", vec![dim], dim * 4),
            (
                "layers.0.feed_forward.w1.weight",
                "F32",
                vec![ff, dim],
                ff * dim * 4,
            ),
            (
                "layers.0.feed_forward.w2.weight",
                "F32",
                vec![dim, ff],
                dim * ff * 4,
            ),
            (
                "layers.0.feed_forward.w3.weight",
                "F32",
                vec![ff, dim],
                ff * dim * 4,
            ),
            (
                "layers.0.adaLN_modulation.0.weight",
                "F32",
                vec![4 * dim, dim],
                4 * dim * dim * 4,
            ),
            (
                "layers.0.adaLN_modulation.0.bias",
                "F32",
                vec![4 * dim],
                4 * dim * 4,
            ),
        ];
        let model_file = tr_dir.join("model.safetensors");
        write_safetensors(&model_file, &specs);
        specs.clear();

        // 1. Full 10-stage execution on the real MLX loader retains typed WeightPlanReceipt.
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let (_transformer, receipt) = crate::loader::load_transformer_with_plan(
            root.path(),
            cfg.clone(),
            false,
            false,
            None,
            None,
            &cancel,
            &mut hooks,
            &[],
        )
        .expect("tiny valid MLX DiT executes all 10 lifecycle stages");
        assert_eq!(hooks.entered_stages(), WeightLifecycleStage::ALL.to_vec());
        assert_eq!(receipt.backend, WeightPlanBackend::Mlx);
        assert_eq!(receipt.components[0].component_id, "transformer");
        assert_eq!(receipt.plan_digest_sha256.len(), 64);

        // 2. Cooperative CancelFlag refuses at Stage 1 before reading headers.
        let canceled = CancelFlag::new();
        canceled.cancel();
        let mut cancel_hooks = RecordingLifecycleHooks::new();
        let err = crate::loader::load_transformer_with_plan(
            root.path(),
            cfg.clone(),
            false,
            false,
            None,
            None,
            &canceled,
            &mut cancel_hooks,
            &[],
        )
        .err()
        .expect("pre-cancelled load must fail with Canceled");
        assert!(matches!(err, mlx_gen::Error::Canceled), "got: {err:?}");

        // 3. PreparedFilePins missing the shard fails closed at Stage 2 (PinSeal).
        let other = root.path().join("other.safetensors");
        write_safetensors(&other, &[("x", "F32", vec![1], 4)]);
        let mut pin_spec = LoadSpec::new(WeightsSource::File(other));
        pin_spec.prepare_file_sources().unwrap();
        let mut pin_hooks = RecordingLifecycleHooks::new();
        let err = crate::loader::load_transformer_with_plan(
            root.path(),
            cfg.clone(),
            false,
            false,
            None,
            Some(pin_spec.prepared_file_pins()),
            &cancel,
            &mut pin_hooks,
            &[],
        )
        .err()
        .expect("missing prepared pin must fail closed at PinSeal");
        assert!(
            err.to_string().contains("artifact seal drift"),
            "unexpected pin error: {err}"
        );

        // 4. Caller's real selected_tier is enforced (Q4 over Q8 artifact -> TierIntegrityViolation).
        std::fs::write(
            tr_dir.join("config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let mut tier_hooks = RecordingLifecycleHooks::new();
        let err = crate::loader::load_transformer_with_plan(
            root.path(),
            cfg,
            false,
            false,
            Some(Quant::Q4),
            None,
            &cancel,
            &mut tier_hooks,
            &[],
        )
        .err()
        .expect("Q4 selected_tier over Q8 artifact must refuse at Plan stage");
        assert!(
            err.to_string().contains("tier-integrity violation"),
            "unexpected tier error: {err}"
        );
        assert_eq!(
            tier_hooks.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );

        // 5. Real MLX VAE loader refuses missing required keys BEFORE Weights::from_dir.
        let vae_dir = root.path().join("vae");
        std::fs::create_dir_all(&vae_dir).unwrap();
        write_safetensors(
            &vae_dir.join("model.safetensors"),
            &[(
                "decoder.conv_in.weight",
                "BF16",
                vec![4, 4, 3, 3],
                4 * 4 * 9 * 2,
            )],
        );
        let mut vae_hooks = RecordingLifecycleHooks::new();
        let err =
            crate::loader::load_vae_with_plan(root.path(), None, None, &cancel, &mut vae_hooks)
                .err()
                .expect("missing VAE required key must fail closed at Plan stage");
        assert!(
            err.to_string().contains("decoder.conv_out.weight"),
            "unexpected VAE error: {err}"
        );
        assert_eq!(
            vae_hooks.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );
    }
}
