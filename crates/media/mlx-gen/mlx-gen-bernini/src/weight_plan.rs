//! Declarative [`WeightPlan`] for ByteDance Bernini (`bernini_renderer` and `bernini`;
//! `mlx-gen-bernini`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Captures:
//! - Dual-expert Wan 2.2 A14B renderer DiTs (`high_noise_model` + `low_noise_model`, 40 streamable
//!   `blocks.*` each, MLX `OidhwToOdhwi` Conv3d rule, BF16 default + F32 norm/modulation islands,
//!   group-64 affine quantization).
//! - UMT5-XXL text encoder (`t5_encoder.safetensors`, dense F32 floor) and Wan z16 VAE
//!   (`vae.safetensors`, dense F32 island + MLX Conv3d/Conv2d layout rules), reused directly from
//!   [`mlx_gen_wan::weight_plan`].
//! - Full-Bernini semantic planner components (`mllm` Qwen2.5-VL backbone + vision tower, dense
//!   `connector`, dense `vit_decoder` clip-diff flow head, and dense `mask_tokens`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks,
    WeightPlan, WeightPlanBackend,
};
use mlx_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use mlx_gen::Result;

const BERNINI_EXPERT_BLOCKS: usize = 40;
const BERNINI_MLLM_BLOCKS: usize = 28;

fn bernini_expert_component_plan(
    component_id: &str,
    blocks: usize,
    mapping_id: &str,
    strict_preflight: bool,
) -> ComponentPlan {
    let expectations = if strict_preflight {
        WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("patch_embedding_proj.weight"),
                KeyExpectation::required("head.head.weight"),
            ],
            required_prefixes: vec!["blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        }
    } else {
        WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        }
    };

    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: vec![LayoutRule {
            rule_id: format!("bernini-{component_id}-patch-conv3d-mlx-odhwi"),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "bernini-dit-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "bernini-dit-modulation-f32".into(),
                    matcher: KeyMatcher::contains("modulation"),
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
                KeyMatcher::contains("modulation"),
                KeyMatcher::prefix("patch_embedding"),
                KeyMatcher::prefix("head."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: blocks.max(1),
            streamable: true,
        },
        expectations,
    }
}

/// Declarative Qwen2.5-VL planner MLLM (`qwen2_5_vl.safetensors`: `model.*` LLM + `visual.*`
/// vision tower).
///
/// Mirrors sc-5146's conservative quant policy: the 7B LLM backbone quantizes at group 64 while
/// `visual.*` (misaligned widths 3420 / 1176), norms, and embeddings remain dense.
pub fn bernini_planner_mllm_component_plan(strict_preflight: bool) -> ComponentPlan {
    let expectations = if strict_preflight {
        WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["model.".into(), "visual.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        }
    } else {
        WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        }
    };

    ComponentPlan {
        component_id: "mllm".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("bernini-qwen25-vl-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "bernini-mllm-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::prefix("visual."),
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("embed_tokens"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: BERNINI_MLLM_BLOCKS,
            streamable: false,
        },
        expectations,
    }
}

/// Declarative planner MLP connector [`ComponentPlan`] (`connector.safetensors`, dense floor).
pub fn bernini_planner_connector_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "connector".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity("bernini-connector-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-connector-dense",
            "Bernini planner MLP connector stays dense across Q4/Q8 tiers (sc-5146)",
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

/// Declarative planner clip-diff ViT decoder [`ComponentPlan`] (`vit_decoder.safetensors`, dense
/// floor — runs ~75× inside the MAR loop with triple-CFG).
pub fn bernini_planner_vit_decoder_component_plan(strict_preflight: bool) -> ComponentPlan {
    ComponentPlan {
        component_id: "vit_decoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity("bernini-vit-decoder-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-vit-decoder-dense",
            "Bernini clip-diff MAR head stays dense across Q4/Q8 tiers (sc-5146)",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: if strict_preflight {
                vec!["net.".into()]
            } else {
                Vec::new()
            },
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative planner MAR mask tokens [`ComponentPlan`] (`mask_tokens.safetensors`, dense floor).
pub fn bernini_planner_mask_tokens_component_plan(strict_preflight: bool) -> ComponentPlan {
    ComponentPlan {
        component_id: "mask_tokens".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile],
        key_rules: KeyRules::identity("bernini-mask-tokens-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-mask-tokens-dense",
            "Bernini MAR mask tokens stay dense across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: if strict_preflight {
                vec![KeyExpectation::required("mask_tokens")]
            } else {
                Vec::new()
            },
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative `bernini_renderer` [`WeightPlan`] attached to `pipeline::route_renderer()`
/// (`REG-1`).
pub fn bernini_renderer_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "bernini_renderer_mlx",
        vec![
            bernini_expert_component_plan(
                "high_noise_model",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-high-dit-mlx-v1",
                false,
            ),
            bernini_expert_component_plan(
                "low_noise_model",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-low-dit-mlx-v1",
                false,
            ),
            mlx_gen_wan::weight_plan::wan_text_encoder_component_plan(),
            mlx_gen_wan::weight_plan::wan_vae_component_plan("bernini-wan-vae-z16-mlx-v1"),
        ],
    )
}

/// Full declarative `bernini` [`WeightPlan`] attached to `bernini::route_full()` (`REG-1`).
pub fn bernini_full_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "bernini_full_mlx",
        vec![
            bernini_planner_mllm_component_plan(false),
            bernini_planner_connector_component_plan(),
            bernini_planner_vit_decoder_component_plan(false),
            bernini_planner_mask_tokens_component_plan(false),
            bernini_expert_component_plan(
                "high_noise_model",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-high-dit-mlx-v1",
                false,
            ),
            bernini_expert_component_plan(
                "low_noise_model",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-low-dit-mlx-v1",
                false,
            ),
            mlx_gen_wan::weight_plan::wan_text_encoder_component_plan(),
            mlx_gen_wan::weight_plan::wan_vae_component_plan("bernini-wan-vae-z16-mlx-v1"),
        ],
    )
}

/// Single-component header preflight [`WeightPlan`] for one Bernini renderer MoE expert.
pub fn expert_preflight_plan(component_id: &str, num_blocks: usize) -> WeightPlan {
    let mapping_id = if component_id == "low_noise_model" {
        "bernini-14b-low-dit-mlx-v1"
    } else {
        "bernini-14b-high-dit-mlx-v1"
    };
    WeightPlan::new(
        format!("bernini_{component_id}_mlx"),
        vec![bernini_expert_component_plan(
            component_id,
            num_blocks,
            mapping_id,
            true,
        )],
    )
}

/// Single-component header preflight [`WeightPlan`] for one Bernini planner or shared component.
pub fn component_preflight_plan(component_id: &str) -> WeightPlan {
    let comp = match component_id {
        "mllm" => bernini_planner_mllm_component_plan(true),
        "connector" => bernini_planner_connector_component_plan(),
        "vit_decoder" => bernini_planner_vit_decoder_component_plan(true),
        "mask_tokens" => bernini_planner_mask_tokens_component_plan(true),
        "text_encoder" => mlx_gen_wan::weight_plan::wan_text_encoder_component_plan(),
        "vae" => mlx_gen_wan::weight_plan::wan_vae_component_plan("bernini-wan-vae-z16-mlx-v1"),
        other => bernini_expert_component_plan(
            other,
            BERNINI_EXPERT_BLOCKS,
            "bernini-14b-dit-mlx-v1",
            true,
        ),
    };
    WeightPlan::new(format!("bernini_{component_id}_mlx"), vec![comp])
}

/// Compile a Bernini component source purely from headers (Stages 1–3) before payload movement.
pub fn compile_component_weight_plan(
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
    fn both_bernini_routes_carry_valid_declarative_weight_plans() {
        let registry = crate::provider_registry().unwrap();
        for (id, expected_plan_id, expected_components) in [
            (
                crate::pipeline::MODEL_ID,
                "bernini_renderer_mlx",
                &["high_noise_model", "low_noise_model", "text_encoder", "vae"][..],
            ),
            (
                crate::bernini::MODEL_ID,
                "bernini_full_mlx",
                &[
                    "mllm",
                    "connector",
                    "vit_decoder",
                    "mask_tokens",
                    "high_noise_model",
                    "low_noise_model",
                    "text_encoder",
                    "vae",
                ][..],
            ),
        ] {
            let route = registry
                .route_record(id)
                .unwrap_or_else(|| panic!("missing Bernini route `{id}`"));
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("Bernini route `{id}` missing declarative WeightPlan"));
            assert_eq!(plan.plan_id, expected_plan_id);
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(route).unwrap();
            for comp in expected_components {
                assert!(
                    plan.component(comp).is_some(),
                    "Bernini route `{id}` WeightPlan missing component `{comp}`"
                );
            }
            // Wan z16 VAE stays dense f32 across quant tiers.
            let vae = plan.component("vae").unwrap();
            assert_eq!(vae.dtype_policy.default_dtype, PlannedDtype::F32);
            assert_eq!(
                vae.tier.floor.as_ref().map(|f| f.minimum_tier),
                Some(PlannedQuantTier::Dense)
            );
        }
    }

    #[test]
    fn expert_and_planner_preflight_compile_headers_refuse_bad_inputs_and_honor_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let good_expert = dir.path().join("low_noise_model.safetensors");
        write_safetensors(
            &good_expert,
            &[
                (
                    "patch_embedding_proj.weight",
                    "BF16",
                    vec![64, 64],
                    64 * 64 * 2,
                ),
                ("head.head.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                (
                    "blocks.0.self_attn.q.weight",
                    "BF16",
                    vec![64, 64],
                    64 * 64 * 2,
                ),
            ],
        );

        let plan = expert_preflight_plan("low_noise_model", 40);
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_component_weight_plan(
            &plan,
            "low_noise_model",
            &WeightsSource::File(good_expert.clone()),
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
            compiled
                .component("low_noise_model")
                .unwrap()
                .effective_tier,
            PlannedQuantTier::Q4
        );

        // Missing required key fails closed at Plan stage.
        let bad_expert = dir.path().join("bad_expert.safetensors");
        write_safetensors(&bad_expert, &[("dummy.weight", "BF16", vec![4, 4], 32)]);
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_component_weight_plan(
            &plan,
            "low_noise_model",
            &WeightsSource::File(bad_expert),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("patch_embedding_proj.weight"),
            "unexpected error: {err}"
        );

        // Dialect mismatch (.gguf) fails closed before any tensor payload decode.
        let wrong_dialect = dir.path().join("wrong.gguf");
        std::fs::write(&wrong_dialect, b"GGUF\x03\x00\x00\x00").unwrap();
        let mut dialect_hooks = RecordingLifecycleHooks::new();
        let err_dialect = compile_component_weight_plan(
            &plan,
            "low_noise_model",
            &WeightsSource::File(wrong_dialect),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut dialect_hooks,
        )
        .unwrap_err();
        assert!(
            err_dialect.to_string().contains("dialect") || err_dialect.to_string().contains("gguf"),
            "unexpected dialect error: {err_dialect}"
        );

        // Dense-floor planner mask_tokens passes under Q4 selected tier and enforces `mask_tokens`.
        let mask_file = dir.path().join("mask_tokens.safetensors");
        write_safetensors(&mask_file, &[("mask_tokens", "BF16", vec![1, 4, 64], 512)]);
        let mut mask_hooks = RecordingLifecycleHooks::new();
        let compiled_mask = compile_component_weight_plan(
            &component_preflight_plan("mask_tokens"),
            "mask_tokens",
            &WeightsSource::File(mask_file),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut mask_hooks,
        )
        .unwrap();
        assert_eq!(
            compiled_mask
                .component("mask_tokens")
                .unwrap()
                .tier_floor_exception
                .as_deref(),
            Some("bernini-mask-tokens-dense")
        );

        // Pre-set CancelFlag aborts immediately with Error::Canceled.
        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let mut cancel_hooks = RecordingLifecycleHooks::new();
        let err_cancel = compile_component_weight_plan(
            &plan,
            "low_noise_model",
            &WeightsSource::File(good_expert),
            Some(Quant::Q4),
            None,
            &cancelled,
            &mut cancel_hooks,
        )
        .unwrap_err();
        assert!(
            matches!(err_cancel, mlx_gen::Error::Canceled),
            "expected Canceled, got {err_cancel}"
        );

        // Single-file Q8 split-tier expert beside sibling `config.json` (`bits: 8, group_size: 64`)
        // must classify as Q8 / MlxAffine { bits: 8, group_size: 64 }, never 4-bit.
        let q8_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            q8_dir.path().join("config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let q8_expert = q8_dir.path().join("low_noise_model.safetensors");
        write_safetensors(
            &q8_expert,
            &[
                (
                    "patch_embedding_proj.weight",
                    "BF16",
                    vec![16, 16, 1, 2, 2],
                    16 * 16 * 4 * 2,
                ),
                ("head.head.weight", "BF16", vec![16, 16], 16 * 16 * 2),
                (
                    "blocks.0.attn1.to_q.weight",
                    "U32",
                    vec![16, 32],
                    16 * 32 * 4,
                ),
                (
                    "blocks.0.attn1.to_q.scales",
                    "BF16",
                    vec![16, 2],
                    16 * 2 * 2,
                ),
                (
                    "blocks.0.attn1.to_q.biases",
                    "BF16",
                    vec![16, 2],
                    16 * 2 * 2,
                ),
            ],
        );
        let mut q8_hooks = RecordingLifecycleHooks::new();
        let compiled_q8 = compile_component_weight_plan(
            &plan,
            "low_noise_model",
            &WeightsSource::File(q8_expert),
            None,
            None,
            &cancel,
            &mut q8_hooks,
        )
        .expect("Bernini Q8 single-file expert beside config.json must compile as Q8");
        let q8_comp = compiled_q8.component("low_noise_model").unwrap();
        assert_eq!(q8_comp.effective_tier, PlannedQuantTier::Q8);
        let q8_tensor = q8_comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "blocks.0.attn1.to_q.weight")
            .unwrap();
        assert_eq!(q8_tensor.logical_shape, vec![16, 128]);
        assert_eq!(
            q8_tensor.codec,
            mlx_gen::gen_core::weight_plan::PlannedTensorCodec::MlxAffine {
                bits: 8,
                group_size: 64,
                scales_key: "blocks.0.attn1.to_q.scales".into(),
                biases_key: "blocks.0.attn1.to_q.biases".into(),
            }
        );
    }
}
