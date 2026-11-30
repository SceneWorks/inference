//! Declarative [`WeightPlan`] for Z-Image (`candle-gen-z-image`, `SW-6992`, `WGT-1`, `WGT-2`,
//! `REG-1`).
//!
//! Compiles purely from safetensors headers before `mmap_var_builder` / `PackedWeightSidecars`
//! opens or moves any GPU payload, failing closed on missing required keys, missing transformer
//! blocks, dialect mismatches, unsupported codecs, or tier-integrity violations, and emitting a
//! deterministic typed [`WeightPlanReceipt`](candle_gen::gen_core::weight_plan::WeightPlanReceipt).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, RowSplitOutput,
    SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Default production transformer block count for Z-Image.
pub const Z_IMAGE_TRANSFORMER_BLOCKS: usize = 30;
/// Hidden width of Z-Image DiT attention projections (ComfyUI fused QKV split).
const Z_IMAGE_DIT_DIM: usize = 3840;

/// Declarative transformer [`ComponentPlan`] for Candle Z-Image.
pub fn z_image_transformer_component_plan(n_layers: usize) -> ComponentPlan {
    let comfy_rules = vec![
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
            to: "all_x_embedder.2-1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "final_layer.".into(),
            to: "all_final_layer.2-1.".into(),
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
            mapping_id: "z-image-dit-candle-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: comfy_rules,
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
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
            group_size: 32,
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
                KeyExpectation::required("all_x_embedder.2-1.weight"),
                KeyExpectation::required("cap_embedder.0.weight"),
                KeyExpectation::required("cap_embedder.1.weight"),
                KeyExpectation::required("t_embedder.mlp.0.weight"),
                KeyExpectation::required("t_embedder.mlp.2.weight"),
                KeyExpectation::required("all_final_layer.2-1.adaLN_modulation.1.weight"),
            ],
            required_prefixes: vec!["layers.0.".into()],
            min_tensor_count: 7,
            allow_extra_keys: true,
            require_all_indexed_blocks: n_layers > 0,
        },
    }
}

/// Declarative ComfyUI/LDM → Diffusers VAE key remap rules (`SW-6992`, `WGT-1`).
///
/// Mirrors `crate::comfyui::remap_vae_key`: strips optional `first_stage_model.` / `vae.`
/// prefixes, reverses `decoder.up.{0..3}` → `decoder.up_blocks.{3..0}`, remaps
/// `mid.attn_1.{norm,q,k,v,proj_out}` → `mid_block.attentions.0.{group_norm,to_q,to_k,to_v,to_out.0}`,
/// and renames `norm_out`, `block.`, `nin_shortcut`, `downsample.conv`, `upsample.conv`.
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

/// Declarative VAE [`ComponentPlan`] for Candle Z-Image.
///
/// Conv2d stays OIHW (`Identity`) on Candle while MLX uses `OihwToOhwi`, and ComfyUI 1×1 conv
/// attention projections reshape to `[O, I]` matrices. Declares an explicit dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor)
/// because Candle's `AutoEncoderKL` executes dense (even on packed tiers, the 8 tiny mid-block
/// projections dequantize on load).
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
            mapping_id: "z-image-vae-candle-v1".into(),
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
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "vae-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "z-image-vae-dense-floor",
            "Candle Z-Image AutoEncoderKL runs dense (packed mid-block projections dequantize on load)",
        ),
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

/// Declarative Qwen3 text-encoder [`ComponentPlan`] for Candle Z-Image.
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
            group_size: 32,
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
        "z_image_candle",
        vec![
            z_image_transformer_component_plan(Z_IMAGE_TRANSFORMER_BLOCKS),
            z_image_vae_component_plan(),
            z_image_text_encoder_component_plan(),
        ],
    )
}

/// Single-component [`WeightPlan`] for Candle Z-Image transformer with explicit block count.
pub fn transformer_plan_for_layers(n_layers: usize) -> WeightPlan {
    WeightPlan::new(
        "z_image_transformer_candle",
        vec![z_image_transformer_component_plan(n_layers)],
    )
}

/// Single-component [`WeightPlan`] for a fused ComfyUI single-file Z-Image checkpoint carrying
/// transformer, text encoder, and VAE tensors under component prefixes.
pub fn transformer_plan_for_layers_fused(n_layers: usize) -> WeightPlan {
    let mut comp = z_image_transformer_component_plan(n_layers);
    if let Some(sf) = comp
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["model.diffusion_model.".into(), "transformer.".into()];
        sf.ignore_other_fused_components = true;
    }
    WeightPlan::new("z_image_transformer_candle_fused", vec![comp])
}

/// Single-component [`WeightPlan`] for Candle Z-Image VAE.
pub fn vae_plan() -> WeightPlan {
    WeightPlan::new("z_image_vae_candle", vec![z_image_vae_component_plan()])
}

/// Single-component [`WeightPlan`] for the VAE slice of a fused ComfyUI Z-Image checkpoint.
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
    WeightPlan::new("z_image_vae_candle_fused", vec![comp])
}

/// Single-component [`WeightPlan`] for Candle Z-Image Qwen3 text encoder.
pub fn text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "z_image_text_encoder_candle",
        vec![z_image_text_encoder_component_plan()],
    )
}

/// Single-component [`WeightPlan`] for the text-encoder slice of a fused ComfyUI Z-Image checkpoint.
pub fn text_encoder_plan_fused() -> WeightPlan {
    let mut comp = z_image_text_encoder_component_plan();
    comp.key_rules.dialect_rules.push(DialectKeyRules {
        dialect: Some(SourceDialect::SingleFile),
        rules: vec![KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        }],
        fused_component_prefixes: crate::comfyui::COMBINED_TEXT_ENCODER_PREFIXES
            .iter()
            .map(|p| (*p).to_owned())
            .collect(),
        ignore_other_fused_components: true,
    });
    WeightPlan::new("z_image_text_encoder_candle_fused", vec![comp])
}

/// Compile and validate the Candle Z-Image transformer from headers ONLY before payload movement.
pub fn compile_transformer_weight_plan(
    source: &WeightsSource,
    n_layers: usize,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    let plan = transformer_plan_for_layers(n_layers);
    candle_gen::weight_plan::compile_candle_component_source(
        &plan,
        "transformer",
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
}

/// Compile and validate the Candle Z-Image VAE from headers ONLY before payload movement.
pub fn compile_vae_weight_plan(
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    let plan = vae_plan();
    candle_gen::weight_plan::compile_candle_component_source(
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
    use candle_gen::candle_core::{DType, Device};
    use candle_gen::gen_core::weight_plan::{RecordingLifecycleHooks, WeightLifecycleStage};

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
    fn route_records_carry_valid_declarative_z_image_weight_plan() {
        for route in [crate::route_turbo(), crate::base::route_base()] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("route carries declarative WeightPlan");
            assert_eq!(plan.plan_id, "z_image_candle");
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn candle_z_image_loader_compiles_headers_records_receipt_and_refuses_missing_key_before_gpu() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "all_x_embedder.2-1.weight",
                    "BF16",
                    vec![64, 64],
                    64 * 64 * 2,
                ),
                ("cap_embedder.0.weight", "BF16", vec![64], 64 * 2),
                ("cap_embedder.1.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                ("t_embedder.mlp.0.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                ("t_embedder.mlp.2.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                (
                    "all_final_layer.2-1.adaLN_modulation.1.weight",
                    "BF16",
                    vec![64, 64],
                    64 * 64 * 2,
                ),
                // Stored GGML Q4_1 block tensor (`U8 [64, 2, 20]`)
                (
                    "layers.0.attention.to_q.weight",
                    "U8",
                    vec![64, 2, 20],
                    64 * 2 * 20,
                ),
            ],
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_transformer_weight_plan(
            &WeightsSource::Dir(dir.path().to_path_buf()),
            1,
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
        assert_eq!(compiled.receipt.backend, WeightPlanBackend::Candle);
        assert_eq!(
            compiled.receipt.components[0].dialect,
            SourceDialect::SplitTier
        );
        assert!(compiled.receipt.components[0]
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));

        // VAE on Candle preserves OIHW (Identity layout, 0 transforms).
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
            0
        );
        let conv_in = vae_compiled
            .component("vae")
            .unwrap()
            .tensors
            .iter()
            .find(|t| t.logical_key == "decoder.conv_in.weight")
            .unwrap();
        assert_eq!(conv_in.layout_transform, LayoutTransform::Identity);
        assert_eq!(conv_in.logical_shape, vec![16, 16, 3, 3]);

        // Real Candle Pipeline::load_transformer fails closed BEFORE mmap/GPU on missing keys!
        let bad_root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(bad_root.path().join("transformer")).unwrap();
        std::fs::create_dir_all(bad_root.path().join("tokenizer")).unwrap();
        write_safetensors(
            &bad_root
                .path()
                .join("transformer")
                .join("model.safetensors"),
            &[(
                "layers.0.attention.to_q.weight",
                "BF16",
                vec![64, 64],
                64 * 64 * 2,
            )],
        );
        let pipeline =
            crate::pipeline::Pipeline::load(bad_root.path(), &Device::Cpu, DType::BF16, &[], None);
        let err = pipeline
            .load_transformer(false, false)
            .err()
            .expect("missing required keys must fail closed before Candle mmap/GPU");
        assert!(
            err.to_string().contains("all_x_embedder.2-1.weight"),
            "unexpected error: {err}"
        );

        // Dialect mismatch (.gguf file against Diffusers/SplitTier/SingleFile-only plan)
        let gguf_dir = tempfile::tempdir().unwrap();
        let gguf_file = gguf_dir.path().join("z_image.gguf");
        std::fs::write(&gguf_file, b"GGUF").unwrap();
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_transformer_weight_plan(
            &WeightsSource::File(gguf_file),
            Z_IMAGE_TRANSFORMER_BLOCKS,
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
    fn candle_z_image_comfyui_single_file_transformer_and_vae_compile_cleanly() {
        use candle_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
        use candle_gen::gen_core::weight_plan::{
            compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
        };
        use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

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

        // 1. Realistic ComfyUI single-file transformer (fused QKV [3*3840, 3840], .attention.out.weight,
        //    q_norm/k_norm, x_embedder, final_layer, scaled_fp8 sentinel).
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
            &transformer_plan_for_layers(1),
            &dit_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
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
            "all_final_layer.2-1.adaLN_modulation.1.weight",
            "layers.0.attention.to_q.weight",
            "layers.0.attention.to_k.weight",
            "layers.0.attention.to_v.weight",
            "layers.0.attention.to_out.0.weight",
            "layers.0.attention.norm_q.weight",
            "layers.0.attention.norm_k.weight",
        ] {
            assert!(
                dit_keys.contains(&expected),
                "missing mapped key '{expected}' in {dit_keys:?}"
            );
        }

        // 2. Realistic ComfyUI/LDM single-file VAE on disk with `first_stage_model.`,
        //    `decoder.mid.attn_1.*` 1x1 convs -> diffusers `.attentions.` [O, I] matrices,
        //    and `decoder.up.3.upsample.conv.weight` reversal.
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
                    "first_stage_model.decoder.mid.attn_1.proj_out.weight",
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
                (
                    "first_stage_model.encoder.down.2.block.1.nin_shortcut.weight",
                    "BF16",
                    vec![16, 16, 1, 1],
                    16 * 16 * 2,
                ),
            ],
        );
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        // Compiling under Q4 also exercises the explicit VAE dense TierFloor (Finding 3).
        let vae_compiled = compile_vae_weight_plan(
            &WeightsSource::File(vae_file),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut hooks,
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
            Some("z-image-vae-dense-floor")
        );
        let vae_tensors = &vae_compiled.component("vae").unwrap().tensors;
        let attn_q = vae_tensors
            .iter()
            .find(|t| t.logical_key == "decoder.mid_block.attentions.0.to_q.weight")
            .expect("mid.attn_1.q remapped to mid_block.attentions.0.to_q");
        assert_eq!(
            attn_q.layout_transform,
            LayoutTransform::ReshapeMatrixFromConv1x1
        );
        assert_eq!(attn_q.logical_shape, vec![16, 16]);
        let attn_out = vae_tensors
            .iter()
            .find(|t| t.logical_key == "decoder.mid_block.attentions.0.to_out.0.weight")
            .expect("mid.attn_1.proj_out remapped to mid_block.attentions.0.to_out.0");
        assert_eq!(
            attn_out.layout_transform,
            LayoutTransform::ReshapeMatrixFromConv1x1
        );
        assert_eq!(attn_out.logical_shape, vec![16, 16]);
        assert!(vae_tensors
            .iter()
            .any(|t| t.logical_key == "decoder.up_blocks.0.upsamplers.0.conv.weight"));
        assert!(vae_tensors
            .iter()
            .any(|t| t.logical_key == "encoder.down_blocks.2.resnets.1.conv_shortcut.weight"));
    }

    #[test]
    fn candle_z_image_real_loader_paths_refuse_before_payload_and_retain_receipts() {
        use candle_gen::candle_nn::{VarBuilder, VarMap};
        use candle_gen::gen_core::{LoadSpec, PinnedWeightsFile};
        use candle_transformers::models::z_image::transformer::Config as DitConfig;

        // 1. Real Candle Pipeline::load_transformer_with_cfg loads a tiny 1-layer CPU DiT fixture
        //    through all 10 lifecycle stages and RETAINS the typed WeightPlanReceipt on Pipeline!
        let tiny_root = tempfile::tempdir().unwrap();
        let tr_dir = tiny_root.path().join("transformer");
        std::fs::create_dir_all(&tr_dir).unwrap();
        let mut tiny_cfg = DitConfig::z_image_turbo();
        tiny_cfg.dim = 128;
        tiny_cfg.n_heads = 1;
        tiny_cfg.n_kv_heads = 1;
        tiny_cfg.n_layers = 1;
        tiny_cfg.n_refiner_layers = 1;
        tiny_cfg.cap_feat_dim = 64;
        tiny_cfg.use_accelerated_attn = false;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
        let _seed_model = crate::dit::ZImageTransformer2DModel::new(&tiny_cfg, vb).unwrap();
        vm.save(tr_dir.join("model.safetensors")).unwrap();

        let pipeline =
            crate::pipeline::Pipeline::load(tiny_root.path(), &Device::Cpu, DType::F32, &[], None);
        assert!(pipeline.weight_plan_receipts().is_empty());
        let cancel = CancelFlag::new();
        let _loaded_dit = pipeline
            .load_transformer_with_cfg(&tiny_cfg, false, &cancel)
            .expect("tiny valid 1-layer DiT loads through full 10-stage lifecycle");
        let receipts = pipeline.weight_plan_receipts();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].backend, WeightPlanBackend::Candle);
        assert_eq!(receipts[0].components[0].component_id, "transformer");
        assert_eq!(receipts[0].plan_digest_sha256.len(), 64);

        // 2. Caller's real selected_tier is enforced (Q4 request over a Q8 artifact refuses with
        //    TierIntegrityViolation rather than trusting the artifact's own config.json!).
        std::fs::write(
            tr_dir.join("config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let tier_pipe =
            crate::pipeline::Pipeline::load(tiny_root.path(), &Device::Cpu, DType::F32, &[], None)
                .with_selected_tier(Some(Quant::Q4));
        let err = tier_pipe
            .load_transformer_with_cfg(&tiny_cfg, false, &cancel)
            .err()
            .expect("Q4 selected_tier over Q8 artifact must fail closed");
        assert!(
            err.to_string().contains("tier-integrity violation"),
            "unexpected error: {err}"
        );

        // 3. Resident `load_components`, CPU-VAE `load_vae_cpu`, and VAE-encoder `load_vae_encoder`
        //    ALL refuse at Stage 3 (Plan) BEFORE mmap/GPU payload movement on missing required keys!
        let bad_root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(bad_root.path().join("text_encoder")).unwrap();
        std::fs::create_dir_all(bad_root.path().join("vae")).unwrap();
        write_safetensors(
            &bad_root
                .path()
                .join("text_encoder")
                .join("model.safetensors"),
            &[("other.weight", "BF16", vec![4, 4], 32)],
        );
        write_safetensors(
            &bad_root.path().join("vae").join("model.safetensors"),
            &[(
                "decoder.conv_in.weight",
                "BF16",
                vec![4, 4, 3, 3],
                4 * 4 * 9 * 2,
            )],
        );
        let bad_pipe =
            crate::pipeline::Pipeline::load(bad_root.path(), &Device::Cpu, DType::F32, &[], None);

        // Resident `load_components` refuses missing text_encoder required key before mmap/GPU.
        let err = bad_pipe
            .load_components(false)
            .err()
            .expect("resident load_components must fail closed at Plan stage");
        assert!(
            err.to_string().contains("model.embed_tokens.weight"),
            "unexpected resident error: {err}"
        );

        // `load_vae_cpu` refuses missing `decoder.conv_out.weight` before mmap/GPU.
        let err = bad_pipe
            .load_vae_cpu()
            .expect_err("load_vae_cpu must fail closed at Plan stage");
        assert!(
            err.to_string().contains("decoder.conv_out.weight"),
            "unexpected load_vae_cpu error: {err}"
        );

        // `load_vae_encoder` refuses missing `decoder.conv_out.weight` before mmap/GPU.
        let err = bad_pipe
            .load_vae_encoder()
            .expect_err("load_vae_encoder must fail closed at Plan stage");
        assert!(
            err.to_string().contains("decoder.conv_out.weight"),
            "unexpected load_vae_encoder error: {err}"
        );

        // 4. ComfyUI single-file path refuses missing keys BEFORE `ComfyuiSources::builder()`
        //    and enforces `PreparedFilePins`!
        let comfy_dir = tempfile::tempdir().unwrap();
        let dit_file = comfy_dir.path().join("dit.safetensors");
        let te_file = comfy_dir.path().join("te.safetensors");
        let vae_file = comfy_dir.path().join("vae.safetensors");
        write_safetensors(
            &dit_file,
            &[("layers.0.dummy.weight", "BF16", vec![4, 4], 32)],
        );
        write_safetensors(&te_file, &[("model.dummy.weight", "BF16", vec![4, 4], 32)]);
        write_safetensors(
            &vae_file,
            &[("decoder.dummy.weight", "BF16", vec![4, 4], 32)],
        );
        let tok_root = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_tokenizer_fixture(
            tok_root.path(),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        let tok_src = crate::ENCODER_CONTRACT
            .tokenizer_for_base(tok_root.path())
            .unwrap();
        let sources = std::sync::Arc::new(
            crate::comfyui::ComfyuiSources::separate(
                PinnedWeightsFile::pin(&dit_file).unwrap(),
                Some(PinnedWeightsFile::pin(&te_file).unwrap()),
                PinnedWeightsFile::pin(&vae_file).unwrap(),
                tok_root.path().to_path_buf(),
            )
            .unwrap(),
        );

        // With prepared pins missing `dit_file`, fails closed with ArtifactSealDrift at Stage 2.
        let mut wrong_pin_spec = LoadSpec::new(WeightsSource::File(vae_file.clone()));
        wrong_pin_spec.prepare_file_sources().unwrap();
        let comfy_pipe_unpinned = crate::pipeline::Pipeline::load_comfyui_with_text_encoder(
            sources.clone(),
            None,
            tok_src.clone(),
            &Device::Cpu,
            DType::F32,
            &[],
            None,
        )
        .with_prepared_pins(wrong_pin_spec.prepared_file_pins().clone());
        let err = comfy_pipe_unpinned
            .load_transformer(false, false)
            .err()
            .expect("unpinned ComfyUI file must fail closed at PinSeal stage");
        assert!(
            err.to_string().contains("artifact seal drift"),
            "unexpected unpinned ComfyUI error: {err}"
        );

        // With valid prepared pins, refuses missing required keys at Stage 3 (Plan) before decode.
        let mut valid_pin_spec = LoadSpec::new(WeightsSource::File(dit_file.clone()))
            .with_component(
                crate::COMFYUI_VAE_COMPONENT,
                WeightsSource::File(vae_file.clone()),
            );
        valid_pin_spec.prepare_file_sources().unwrap();
        let comfy_pipe = crate::pipeline::Pipeline::load_comfyui_with_text_encoder(
            sources,
            None,
            tok_src,
            &Device::Cpu,
            DType::F32,
            &[],
            None,
        )
        .with_prepared_pins(valid_pin_spec.prepared_file_pins().clone());
        let err = comfy_pipe
            .load_transformer(false, false)
            .err()
            .expect("ComfyUI single-file transformer must fail closed at Plan stage");
        assert!(
            err.to_string().contains("all_x_embedder.2-1.weight"),
            "unexpected ComfyUI transformer error: {err}"
        );
        let err = comfy_pipe
            .load_vae_cpu()
            .expect_err("ComfyUI single-file VAE CPU must fail closed at Plan stage");
        assert!(
            err.to_string().contains("decoder.conv_in.weight"),
            "unexpected ComfyUI VAE error: {err}"
        );
    }
}
