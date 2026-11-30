//! Declarative [`WeightPlan`] for ByteDance Bernini (`bernini_renderer` and `bernini`;
//! `candle-gen-bernini`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Captures:
//! - Dual-expert Wan 2.2 A14B renderer DiTs (`transformer/` high-noise + `transformer_2/`
//!   low-noise, 40 streamable `blocks.*` each, BF16 / SplitTier packed, Candle `OIDHW` layout).
//! - UMT5-XXL text encoder (`text_encoder/`, dense F32 floor) and Wan z16 VAE (`vae/`, dense F32
//!   island, Candle `OIDHW`/`OIHW` layout).
//! - Full-Bernini semantic planner components (`mllm/` Qwen2.5-VL backbone + vision tower,
//!   `connector/`, `vit_decoder/`, and `mask_tokens.safetensors`, all dense BF16 floor).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks,
    WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

const BERNINI_EXPERT_BLOCKS: usize = 40;
const BERNINI_MLLM_BLOCKS: usize = 28;
const BERNINI_UMT5_BLOCKS: usize = 24;

fn bernini_expert_component_plan(
    component_id: &str,
    subdir: &str,
    blocks: usize,
    mapping_id: &str,
    strict_preflight: bool,
) -> ComponentPlan {
    let expectations = if strict_preflight {
        WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("patch_embedding.weight"),
                KeyExpectation::required("proj_out.weight"),
            ],
            required_prefixes: vec!["blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        }
    } else {
        WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("patch_embedding.weight"),
                KeyExpectation::required("proj_out.weight"),
            ],
            required_prefixes: vec!["blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: true,
        }
    };

    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: Some(subdir.into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: vec![LayoutRule {
            rule_id: format!("bernini-{component_id}-patch-conv3d-mlx-odhwi"),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::exact("patch_embedding.weight"),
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
                    island_id: "bernini-dit-time-embedder-f32".into(),
                    matcher: KeyMatcher::contains("time_embedder"),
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
                KeyMatcher::prefix("patch_embedding."),
                KeyMatcher::contains("scale_shift_table"),
            ],
            min_rank: 2,
            group_size: 32,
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

/// Declarative UMT5-XXL text encoder [`ComponentPlan`] for Candle Bernini (dense F32 floor).
pub fn bernini_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("bernini-umt5-te-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "bernini-umt5-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-umt5-f32-dense-floor",
            "Candle Bernini UMT5-XXL text encoder runs dense in f32 across DiT quant tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: BERNINI_UMT5_BLOCKS,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("shared.weight")],
            required_prefixes: vec!["encoder.block.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Wan z16 VAE [`ComponentPlan`] for Candle Bernini (**F32** dtype island + dense
/// floor, preserving Candle `OIDHW`/`OIHW` convolution layouts).
pub fn bernini_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("bernini-wan-vae-z16-candle-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "bernini-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "bernini-vae-conv2d-mlx-ohwi".into(),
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
                island_id: "bernini-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-vae-f32-dense-floor",
            "Candle Bernini Wan z16 causal-Conv3d VAE runs dense in f32",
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

/// Declarative Qwen2.5-VL planner MLLM [`ComponentPlan`] (`mllm/`, dense BF16 floor).
pub fn bernini_planner_mllm_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "mllm".into(),
        required: true,
        subdir: Some("mllm".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("bernini-qwen25-vl-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "bernini-mllm-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-planner-mllm-dense-floor",
            "Candle Bernini Qwen2.5-VL planner MLLM runs dense bf16 across renderer quant tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: BERNINI_MLLM_BLOCKS,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["model.".into(), "visual.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative planner MLP connector [`ComponentPlan`] (`connector/`, dense BF16 floor).
pub fn bernini_planner_connector_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "connector".into(),
        required: true,
        subdir: Some("connector".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("bernini-connector-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-planner-connector-dense-floor",
            "Candle Bernini planner MLP connector runs dense bf16 across renderer quant tiers",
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

/// Declarative planner clip-diff ViT decoder [`ComponentPlan`] (`vit_decoder/`, dense BF16 floor).
pub fn bernini_planner_vit_decoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vit_decoder".into(),
        required: true,
        subdir: Some("vit_decoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("bernini-vit-decoder-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-planner-vit-decoder-dense-floor",
            "Candle Bernini clip-diff MAR head runs dense bf16 across renderer quant tiers",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["net.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative planner MAR mask tokens [`ComponentPlan`] (`mask_tokens.safetensors`, dense floor).
pub fn bernini_planner_mask_tokens_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "mask_tokens".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile],
        key_rules: KeyRules::identity("bernini-mask-tokens-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "bernini-planner-mask-tokens-dense-floor",
            "Candle Bernini MAR mask tokens stay dense bf16 across renderer quant tiers",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("mask_tokens")],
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
        "bernini_renderer_candle",
        vec![
            bernini_expert_component_plan(
                "transformer",
                "transformer",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-high-dit-candle-v1",
                false,
            ),
            bernini_expert_component_plan(
                "transformer_2",
                "transformer_2",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-low-dit-candle-v1",
                false,
            ),
            bernini_text_encoder_component_plan(),
            bernini_vae_component_plan(),
        ],
    )
}

/// Full declarative `bernini` [`WeightPlan`] attached to `bernini::route_full()` (`REG-1`).
pub fn bernini_full_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "bernini_full_candle",
        vec![
            bernini_planner_mllm_component_plan(),
            bernini_planner_connector_component_plan(),
            bernini_planner_vit_decoder_component_plan(),
            bernini_planner_mask_tokens_component_plan(),
            bernini_expert_component_plan(
                "transformer",
                "transformer",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-high-dit-candle-v1",
                false,
            ),
            bernini_expert_component_plan(
                "transformer_2",
                "transformer_2",
                BERNINI_EXPERT_BLOCKS,
                "bernini-14b-low-dit-candle-v1",
                false,
            ),
            bernini_text_encoder_component_plan(),
            bernini_vae_component_plan(),
        ],
    )
}

/// Single-component header preflight [`WeightPlan`] for one Candle Bernini component.
pub fn component_load_plan(component_id: &str) -> WeightPlan {
    let comp = match component_id {
        "text_encoder" => bernini_text_encoder_component_plan(),
        "vae" => bernini_vae_component_plan(),
        "mllm" => bernini_planner_mllm_component_plan(),
        "connector" => bernini_planner_connector_component_plan(),
        "vit_decoder" => bernini_planner_vit_decoder_component_plan(),
        "mask_tokens" => bernini_planner_mask_tokens_component_plan(),
        "transformer_2" => bernini_expert_component_plan(
            "transformer_2",
            "transformer_2",
            BERNINI_EXPERT_BLOCKS,
            "bernini-14b-low-dit-candle-v1",
            true,
        ),
        _ => bernini_expert_component_plan(
            "transformer",
            "transformer",
            BERNINI_EXPERT_BLOCKS,
            "bernini-14b-high-dit-candle-v1",
            true,
        ),
    };
    WeightPlan::new(format!("bernini_{component_id}_candle"), vec![comp])
}

/// Compile a Candle Bernini component source purely from headers (Stages 1–3) before payload
/// movement.
pub fn compile_component_weight_plan(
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
    fn both_candle_bernini_routes_carry_valid_declarative_weight_plans() {
        let registry = crate::provider_registry().unwrap();
        for (id, expected_plan_id, expected_components) in [
            (
                crate::pipeline::MODEL_ID,
                "bernini_renderer_candle",
                &["transformer", "transformer_2", "text_encoder", "vae"][..],
            ),
            (
                crate::bernini::MODEL_ID,
                "bernini_full_candle",
                &[
                    "mllm",
                    "connector",
                    "vit_decoder",
                    "mask_tokens",
                    "transformer",
                    "transformer_2",
                    "text_encoder",
                    "vae",
                ][..],
            ),
        ] {
            let route = registry
                .route_record(id)
                .unwrap_or_else(|| panic!("missing Candle Bernini route `{id}`"));
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("Candle Bernini route `{id}` missing WeightPlan"));
            assert_eq!(plan.plan_id, expected_plan_id);
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
            for comp in expected_components {
                assert!(
                    plan.component(comp).is_some(),
                    "Candle Bernini route `{id}` WeightPlan missing component `{comp}`"
                );
            }
            let vae = plan.component("vae").unwrap();
            assert_eq!(vae.dtype_policy.default_dtype, PlannedDtype::F32);
            assert_eq!(
                vae.tier.floor.as_ref().map(|f| f.minimum_tier),
                Some(PlannedQuantTier::Dense)
            );
        }
    }

    #[test]
    fn candle_bernini_preflight_enforces_f32_vae_oidhw_refuses_bad_headers_and_honors_cancel() {
        let dir = tempfile::tempdir().unwrap();

        // 1. VAE compiles header-only in f32 with 0 layout transforms on Candle (keeps OIDHW).
        let vae_dir = dir.path().join("vae");
        std::fs::create_dir_all(&vae_dir).unwrap();
        write_safetensors(
            &vae_dir.join("diffusion_pytorch_model.safetensors"),
            &[(
                "decoder.conv_in.weight",
                "F32",
                vec![16, 16, 3, 3, 3],
                16 * 16 * 27 * 4,
            )],
        );
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let vae_compiled = compile_component_weight_plan(
            &component_load_plan("vae"),
            "vae",
            &WeightsSource::Dir(vae_dir),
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
            vae_compiled.receipt.components[0].dtype_counts.get("f32"),
            Some(&1)
        );
        assert_eq!(
            vae_compiled.receipt.components[0].layout_transforms_applied,
            0
        );
        assert_eq!(
            vae_compiled
                .component("vae")
                .unwrap()
                .tier_floor_exception
                .as_deref(),
            Some("bernini-vae-f32-dense-floor")
        );

        // 2. Expert preflight passes on valid headers and refuses missing required keys before mmap.
        let good_dit = dir.path().join("transformer");
        std::fs::create_dir_all(&good_dit).unwrap();
        write_safetensors(
            &good_dit.join("diffusion_pytorch_model.safetensors"),
            &[
                (
                    "patch_embedding.weight",
                    "BF16",
                    vec![16, 16, 1, 2, 2],
                    2048,
                ),
                ("proj_out.weight", "BF16", vec![64, 64], 8192),
                ("blocks.0.attn1.to_q.weight", "BF16", vec![64, 64], 8192),
            ],
        );
        let mut dit_hooks = RecordingLifecycleHooks::new();
        let dit_compiled = compile_component_weight_plan(
            &component_load_plan("transformer"),
            "transformer",
            &WeightsSource::Dir(good_dit.clone()),
            None,
            None,
            &cancel,
            &mut dit_hooks,
        )
        .unwrap();
        assert_eq!(
            dit_compiled.receipt.components[0].layout_transforms_applied,
            0
        );

        let bad_dit = dir.path().join("bad_transformer");
        std::fs::create_dir_all(&bad_dit).unwrap();
        write_safetensors(
            &bad_dit.join("diffusion_pytorch_model.safetensors"),
            &[("unrelated.weight", "BF16", vec![8, 8], 128)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_component_weight_plan(
            &component_load_plan("transformer"),
            "transformer",
            &WeightsSource::Dir(bad_dit),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("patch_embedding.weight"),
            "unexpected error: {err}"
        );

        // 3. Dialect mismatch (.gguf single file passed to Diffusers/SplitTier expert plan) refuses.
        let wrong_file = dir.path().join("expert.gguf");
        std::fs::write(&wrong_file, b"GGUF\x03\x00\x00\x00").unwrap();
        let mut dialect_hooks = RecordingLifecycleHooks::new();
        let err_dialect = compile_component_weight_plan(
            &component_load_plan("transformer"),
            "transformer",
            &WeightsSource::File(wrong_file),
            None,
            None,
            &cancel,
            &mut dialect_hooks,
        )
        .unwrap_err();
        assert!(
            err_dialect.to_string().contains("dialect") || err_dialect.to_string().contains("gguf"),
            "unexpected dialect error: {err_dialect}"
        );

        // 4. Pre-set CancelFlag aborts immediately with CandleError::Canceled.
        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let mut cancel_hooks = RecordingLifecycleHooks::new();
        let err_cancel = compile_component_weight_plan(
            &component_load_plan("transformer"),
            "transformer",
            &WeightsSource::Dir(good_dit),
            None,
            None,
            &cancelled,
            &mut cancel_hooks,
        )
        .unwrap_err();
        assert!(
            matches!(err_cancel, candle_gen::CandleError::Canceled),
            "expected Canceled, got {err_cancel}"
        );
    }
}
