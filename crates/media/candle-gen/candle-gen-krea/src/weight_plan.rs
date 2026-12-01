//! Declarative [`WeightPlan`] for Krea 2 (`candle-gen-krea`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers Diffusers snapshots, MLX/stored-GGML `SplitTier` directories, and native-mmdit
//! `SingleFile` imports (dense BF16, INT8-ConvRot, plain INT8 per-row, Kitchen NVFP4, W4A8),
//! preserving:
//! - Explicit **Krea control Q8 [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor) under Q4** (`krea-control-q8-floor`),
//! - Qwen3-VL-4B text encoder and Qwen-VAE dense floor (Candle `OIDHW`/`OIHW` preserved).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Declarative Krea 2 DiT [`ComponentPlan`].
pub fn krea_transformer_component_plan() -> ComponentPlan {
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
            mapping_id: "krea-native-to-diffusers-v1".into(),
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
                island_id: "krea-norm-f32".into(),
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
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: 38,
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

/// Declarative Krea 2 Qwen3-VL-4B text encoder [`ComponentPlan`].
pub fn krea_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("krea-qwen3-vl-te-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "krea-te-norm-f32".into(),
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
            prefix: "model.language_model.layers.".into(),
            count: 36,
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

/// Declarative Krea 2 Qwen-VAE [`ComponentPlan`] (F32 dense floor, Candle `OIDHW`/`OIHW`).
pub fn krea_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("krea-vae-candle-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "krea-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "krea-vae-conv2d-mlx-ohwi".into(),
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
                island_id: "krea-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "krea-vae-dense-floor",
            "Krea 2 shares Qwen-VAE executing dense in f32 across all DiT quant tiers",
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

/// Declarative Krea 2 pose control branch [`ComponentPlan`] with explicit **Q8 [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor) under
/// Q4** (`WGT-1`).
pub fn krea_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("krea-pose-control-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "krea-control-norm-f32".into(),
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
            PlannedQuantTier::Q8,
            "krea-control-q8-floor",
            "Krea 2 pose control branch holds a Q8 precision floor under Q4 base tiers",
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

/// Full declarative [`WeightPlan`] for Krea 2 base & edit routes (`REG-1`).
pub fn krea_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "krea_2_candle",
        vec![
            krea_transformer_component_plan(),
            krea_text_encoder_component_plan(),
            krea_vae_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for `krea_2_turbo_control` with explicit Q8 control floor.
pub fn krea_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "krea_2_turbo_control_candle",
        vec![
            krea_transformer_component_plan(),
            krea_text_encoder_component_plan(),
            krea_vae_component_plan(),
            krea_control_component_plan(),
        ],
    )
}

/// Generic single-component runtime load plan used by `loader::Weights::{from_dir_impl, from_file}`.
/// The Krea component load plan (the transformer component plan) under the id of the component actually being opened (`text_encoder`,
/// `vae`, …), so the lifecycle's load progress names that component rather than `transformer`.
pub fn component_load_plan_for(component_id: &str) -> WeightPlan {
    let mut component = krea_transformer_component_plan();
    component.component_id = component_id.into();
    WeightPlan::new("krea_component_candle", vec![component])
}

pub fn control_load_plan() -> WeightPlan {
    WeightPlan::new("krea_control_candle", vec![krea_control_component_plan()])
}

pub fn strict_transformer_plan() -> WeightPlan {
    let mut comp = krea_transformer_component_plan();
    comp.expectations.required_keys = vec![KeyExpectation::required(
        "transformer_blocks.0.attn.to_q.weight",
    )];
    WeightPlan::new("krea_transformer_strict_candle", vec![comp])
}

/// Compile one Krea component header-only (Stages 1–3) before payload movement.
pub fn compile_krea_component(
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
    fn all_krea_routes_carry_valid_declarative_weight_plans() {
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
        let ctrl = reg.route_record("krea_2_turbo_control").unwrap();
        let ctrl_plan = ctrl.structure.weight_plan.plan.as_ref().unwrap();
        let ctrl_comp = ctrl_plan.component("control").unwrap();
        assert_eq!(
            ctrl_comp.tier.floor.as_ref().map(|f| f.minimum_tier),
            Some(PlannedQuantTier::Q8)
        );
    }

    #[test]
    fn krea_control_q8_floor_under_q4_admits_q8_and_refuses_silent_dense() {
        // 1. Krea control stored-GGML Q8_0 under selected_tier Q4 passes with krea-control-q8-floor.
        let q8_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &q8_dir.path().join("model.safetensors"),
            &[(
                "control_blocks.0.attn.to_q.weight",
                "U8",
                vec![64, 2, 34],
                64 * 2 * 34,
            )],
        );
        std::fs::write(
            q8_dir.path().join("config.json"),
            r#"{"quantization":{"bits":8,"storage":"ggml"}}"#,
        )
        .unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_krea_component(
            &control_load_plan(),
            "control",
            &WeightsSource::Dir(q8_dir.path().to_path_buf()),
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
        let receipt = &compiled.receipt.components[0];
        assert_eq!(receipt.effective_tier, PlannedQuantTier::Q8);
        assert_eq!(
            receipt.tier_floor_exception.as_deref(),
            Some("krea-control-q8-floor")
        );
        assert!(receipt
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q8-0-v1"));

        // 2. Stored-GGML Q4_1 DiT compiles cleanly, and missing key fails closed before mmap.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[(
                "transformer_blocks.0.other.weight",
                "BF16",
                vec![64, 64],
                64 * 64 * 2,
            )],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_krea_component(
            &strict_transformer_plan(),
            "transformer",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(err
            .to_string()
            .contains("transformer_blocks.0.attn.to_q.weight"));
    }
}
