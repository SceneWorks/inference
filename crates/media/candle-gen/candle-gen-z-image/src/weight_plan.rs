//! Declarative [`WeightPlan`] for Z-Image (`candle-gen-z-image`, `SW-6992`, `WGT-1`, `WGT-2`,
//! `REG-1`).
//!
//! Compiles purely from safetensors headers before `mmap_var_builder` / `PackedWeightSidecars`
//! opens or moves any GPU payload, failing closed on missing required keys, missing transformer
//! blocks, dialect mismatches, unsupported codecs, or tier-integrity violations, and emitting a
//! deterministic typed [`WeightPlanReceipt`].

use std::path::Path;

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, NoopLifecycleHooks, PlannedDtype, QuantPredicate, RowSplitOutput,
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

/// Declarative VAE [`ComponentPlan`] for Candle Z-Image.
///
/// Conv2d stays OIHW (`Identity`) on Candle while MLX uses `OihwToOhwi`, and ComfyUI 1×1 conv
/// attention projections reshape to `[O, I]` matrices.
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
        key_rules: KeyRules::identity("z-image-vae-candle-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
            LayoutRule {
                rule_id: "vae-comfy-attn-1x1-matrix".into(),
                backend: Some(WeightPlanBackend::Candle),
                dialect: Some(SourceDialect::SingleFile),
                key_matcher: KeyMatcher::contains(".attentions."),
                rank: Some(4),
                transform: LayoutTransform::ReshapeMatrixFromConv1x1,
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

/// Single-component [`WeightPlan`] for Candle Z-Image VAE.
pub fn vae_plan() -> WeightPlan {
    WeightPlan::new("z_image_vae_candle", vec![z_image_vae_component_plan()])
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

/// Preflight check invoked inside `pipeline.rs` before opening mmap / GPU payloads.
pub(crate) fn preflight_transformer_dir(
    dir: &Path,
    n_layers: usize,
    selected_tier: Option<Quant>,
    cancel: &CancelFlag,
) -> Result<CompiledWeightPlan> {
    let mut hooks = NoopLifecycleHooks;
    compile_transformer_weight_plan(
        &WeightsSource::Dir(dir.to_path_buf()),
        n_layers,
        selected_tier,
        None,
        cancel,
        &mut hooks,
    )
}

/// Preflight check invoked inside `pipeline.rs` before opening VAE mmap / GPU payloads.
pub(crate) fn preflight_vae_dir(
    dir: &Path,
    selected_tier: Option<Quant>,
) -> Result<CompiledWeightPlan> {
    let cancel = CancelFlag::new();
    let mut hooks = NoopLifecycleHooks;
    compile_vae_weight_plan(
        &WeightsSource::Dir(dir.to_path_buf()),
        selected_tier,
        None,
        &cancel,
        &mut hooks,
    )
}

#[cfg(test)]
mod tests {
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
}
