//! Declarative [`WeightPlan`] for MiniMax-H3 video and image routes (`candle-gen-minimax-h3`,
//! `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers Diffusers snapshots and pre-quantized MLX/stored-GGML `SplitTier` directories for the
//! base DiT (`transformer`), sibling reference partition (`transformer_ref`), Qwen3 text encoder
//! (with explicit dense floor for pre-sc-19120 mixed installs), video/image VAE (F32 dense floor,
//! Candle `OIDHW`/`OIHW` preserved), and audio VAE.

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks,
    WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Declarative MiniMax-H3 DiT partition [`ComponentPlan`] (`transformer` or `transformer_ref`).
pub fn h3_transformer_component_plan(
    component_id: &str,
    subdir: &str,
    required: bool,
) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required,
        subdir: Some(subdir.into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("minimax-h3-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "h3-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "h3-time-embed-f32".into(),
                    matcher: KeyMatcher::contains("time"),
                    dtype: PlannedDtype::F32,
                },
            ],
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
            prefix: "blocks.".into(),
            count: 40,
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

/// Declarative MiniMax-H3 text encoder [`ComponentPlan`] (supports independent tiering, including
/// dense text encoder paired with a packed Q4/Q8 DiT per sc-19120).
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
        key_rules: KeyRules::identity("minimax-h3-te-candle-v1"),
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
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "minimax-h3-te-independent-tier",
            "MiniMax-H3 text encoder is tiered independently from the DiT (sc-19120) and may stay dense under Q4/Q8",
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

/// Declarative MiniMax-H3 VAE [`ComponentPlan`] (video, image, or audio VAE in dense F32, Candle
/// `OIDHW`/`OIHW` preserved).
pub fn h3_vae_component_plan(component_id: &str, subdir: &str, required: bool) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required,
        subdir: Some(subdir.into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity(format!("minimax-h3-{component_id}-candle-v1")),
        layout_rules: vec![
            LayoutRule {
                rule_id: format!("h3-{component_id}-conv3d-mlx-odhwi"),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: format!("h3-{component_id}-conv2d-mlx-ohwi"),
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
                island_id: format!("h3-{component_id}-f32"),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            format!("minimax-h3-{component_id}-dense-floor"),
            "MiniMax-H3 VAEs stay dense in f32 across all DiT quant tiers",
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

/// Full declarative [`WeightPlan`] for Candle `minimax_h3` video (`REG-1`).
pub fn minimax_h3_video_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_candle",
        vec![
            h3_transformer_component_plan("transformer", "transformer", true),
            h3_transformer_component_plan("transformer_ref", "transformer_ref", false),
            h3_text_encoder_component_plan(),
            h3_vae_component_plan("vae", "vae", true),
            h3_vae_component_plan("audio_vae", "audio_vae", true),
        ],
    )
}

/// Full declarative [`WeightPlan`] for Candle `minimax_h3_image` (`REG-1`).
pub fn minimax_h3_image_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_image_candle",
        vec![
            h3_transformer_component_plan("transformer", "transformer", true),
            h3_text_encoder_component_plan(),
            h3_vae_component_plan("vae", "vae", true),
        ],
    )
}

pub fn transformer_load_plan() -> WeightPlan {
    WeightPlan::new(
        "minimax_h3_transformer_candle",
        vec![h3_transformer_component_plan(
            "transformer",
            "transformer",
            true,
        )],
    )
}

pub fn strict_transformer_plan() -> WeightPlan {
    let mut comp = h3_transformer_component_plan("transformer", "transformer", true);
    comp.expectations.required_keys = vec![KeyExpectation::required("blocks.0.attn.qkv.weight")];
    WeightPlan::new("minimax_h3_transformer_strict_candle", vec![comp])
}

/// Compile one MiniMax-H3 component header-only (Stages 1–3) before payload movement.
pub fn compile_h3_component(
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
    fn all_minimax_h3_routes_carry_valid_declarative_weight_plans() {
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
    fn h3_stored_ggml_split_tier_and_refusals() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[(
                "blocks.0.attn.qkv.weight",
                "U8",
                vec![64, 2, 20],
                64 * 2 * 20,
            )],
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_h3_component(
            &strict_transformer_plan(),
            "transformer",
            &WeightsSource::Dir(dir.path().to_path_buf()),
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
        assert!(compiled.receipt.components[0]
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));

        // Missing required key refuses closed BEFORE decode.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[("blocks.0.other.weight", "BF16", vec![64, 64], 64 * 64 * 2)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_h3_component(
            &strict_transformer_plan(),
            "transformer",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(err.to_string().contains("blocks.0.attn.qkv.weight"));
    }
}
