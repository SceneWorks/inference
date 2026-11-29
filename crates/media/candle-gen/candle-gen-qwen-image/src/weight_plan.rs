//! Declarative [`WeightPlan`] for Qwen-Image (`candle-gen-qwen-image`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Covers Diffusers snapshots, pre-quantized MLX/stored-GGML `SplitTier` directories, and ComfyUI
//! single-file plain-FP8 DiT (`model.diffusion_model.` prefix strip) + native WAN-VAE checkpoints,
//! preserving:
//! - Qwen2.5-VL dense text-encoder [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor),
//! - Wan 16-ch causal-Conv3d VAE **F32** dtype policy + dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor) + Candle `OIDHW`,
//! - 60-block dual-stream MMDiT (`transformer_blocks.0..60`).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Production block count of the Qwen-Image dual-stream MMDiT.
pub const QWEN_IMAGE_BLOCKS: usize = 60;

/// Declarative Qwen-Image MMDiT [`ComponentPlan`].
pub fn qwen_image_transformer_component_plan(num_blocks: usize) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "qwen-image-comfyui-to-diffusers-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![
                    KeyRule::DropExact {
                        exact: "scaled_fp8".into(),
                    },
                    KeyRule::StripPrefix {
                        prefix: "model.diffusion_model.".into(),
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
                KeyMatcher::prefix("proj_out."),
                KeyMatcher::prefix("time_text_embed."),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: num_blocks.max(1),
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

/// Declarative Qwen-Image 16-channel causal-Conv3d VAE [`ComponentPlan`] (F32 dense floor, Candle
/// `OIDHW` preserved).
pub fn qwen_image_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("qwen-image-vae-candle-v1"),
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
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "qwen-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "qwen-image-vae-f32-dense-floor",
            "Qwen-Image 16-channel causal-Conv3d VAE executes dense in f32 across all DiT tiers",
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

/// Declarative Qwen2.5-VL text encoder [`ComponentPlan`] (dense across all DiT quant tiers).
pub fn qwen_image_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("qwen-image-qwen25-vl-te-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "qwen25-vl-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "qwen-image-te-dense-floor",
            "Qwen-Image fused Qwen2.5-VL encoder stays dense across all DiT quant tiers",
        ),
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

/// Declarative Qwen-Image Fun-ControlNet VACE branch [`ComponentPlan`].
pub fn qwen_image_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("qwen-image-control-fun-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "qwen-control-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "qwen-image-control-dense-floor",
            "Qwen-Image 2512-Fun VACE control branch executes dense bf16",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "control_blocks.".into(),
            count: 5,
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

/// Full declarative [`WeightPlan`] for Qwen-Image and Qwen-Image-Edit routes (`REG-1`).
pub fn qwen_image_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_candle",
        vec![
            qwen_image_transformer_component_plan(QWEN_IMAGE_BLOCKS),
            qwen_image_vae_component_plan(),
            qwen_image_text_encoder_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for `qwen_image_control` (`REG-1`).
pub fn qwen_image_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_control_candle",
        vec![
            qwen_image_transformer_component_plan(QWEN_IMAGE_BLOCKS),
            qwen_image_vae_component_plan(),
            qwen_image_text_encoder_component_plan(),
            qwen_image_control_component_plan(),
        ],
    )
}

/// Single-component ComfyUI SingleFile DiT plan for `comfyui::transformer_builder`.
pub fn comfyui_transformer_load_plan() -> WeightPlan {
    let mut comp = qwen_image_transformer_component_plan(QWEN_IMAGE_BLOCKS);
    comp.accepted_dialects = vec![SourceDialect::SingleFile];
    comp.tier = ComponentTier::with_floor(
        PlannedQuantTier::Dense,
        "qwen-comfyui-fp8-dequant-bf16",
        "ComfyUI plain-FP8 Qwen-Image DiT upcasts to dense bf16",
    );
    comp.quant_predicate = QuantPredicate::disabled();
    WeightPlan::new("qwen_image_comfyui_dit_candle", vec![comp])
}

pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_vae_candle",
        vec![qwen_image_vae_component_plan()],
    )
}

pub fn text_encoder_load_plan() -> WeightPlan {
    WeightPlan::new(
        "qwen_image_text_encoder_candle",
        vec![qwen_image_text_encoder_component_plan()],
    )
}

pub fn strict_transformer_plan(num_blocks: usize) -> WeightPlan {
    let mut comp = qwen_image_transformer_component_plan(num_blocks);
    comp.expectations = WeightExpectation {
        required_keys: vec![
            KeyExpectation::required("img_in.weight"),
            KeyExpectation::required("proj_out.weight"),
        ],
        required_prefixes: vec!["transformer_blocks.0.".into()],
        min_tensor_count: 3,
        allow_extra_keys: true,
        require_all_indexed_blocks: num_blocks > 0,
    };
    WeightPlan::new("qwen_image_transformer_strict_candle", vec![comp])
}

/// Compile one Qwen-Image component header-only (Stages 1–3) before payload movement.
pub fn compile_qwen_component(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    candle_gen::weight_plan::compile_candle_component_source(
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
    fn all_qwen_image_routes_carry_valid_declarative_weight_plans() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("route '{}' missing WeightPlan", route.route_id));
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
    }

    #[test]
    fn qwen_comfyui_fp8_single_file_stored_ggml_and_refusals() {
        // 1. ComfyUI single-file plain-FP8 with model.diffusion_model. prefix strip.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("qwen_image_fp8.safetensors");
        write_safetensors(
            &file,
            &[
                ("scaled_fp8", "BF16", vec![1], 2),
                (
                    "model.diffusion_model.img_in.weight",
                    "F8_E4M3",
                    vec![64, 64],
                    64 * 64,
                ),
                (
                    "model.diffusion_model.proj_out.weight",
                    "F8_E4M3",
                    vec![64, 64],
                    64 * 64,
                ),
                (
                    "model.diffusion_model.transformer_blocks.0.attn.to_q.weight",
                    "F8_E4M3",
                    vec![64, 64],
                    64 * 64,
                ),
            ],
        );
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_qwen_component(
            &strict_transformer_plan(1),
            "transformer",
            &WeightsSource::File(file),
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
        let comp = compiled.component("transformer").unwrap();
        assert_eq!(comp.dialect, SourceDialect::SingleFile);
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "img_in.weight"));
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.attn.to_q.weight"));
        assert!(comp.dropped_keys.contains(&"scaled_fp8".to_owned()));

        // 2. Stored-GGML Q4_1 SplitTier compiles header-only.
        let split_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &split_dir.path().join("model.safetensors"),
            &[
                ("img_in.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                ("proj_out.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                (
                    "transformer_blocks.0.attn.to_q.weight",
                    "U8",
                    vec![64, 2, 20],
                    64 * 2 * 20,
                ),
            ],
        );
        std::fs::write(
            split_dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();
        let mut split_hooks = RecordingLifecycleHooks::new();
        let split_compiled = compile_qwen_component(
            &strict_transformer_plan(1),
            "transformer",
            &WeightsSource::Dir(split_dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut split_hooks,
        )
        .unwrap();
        assert!(split_compiled.receipt.components[0]
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));

        // 3. Missing required key refuses closed BEFORE decode.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[("img_in.weight", "BF16", vec![64, 64], 64 * 64 * 2)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_qwen_component(
            &strict_transformer_plan(1),
            "transformer",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(err.to_string().contains("proj_out.weight"));
    }
}
