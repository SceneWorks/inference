//! Declarative [`WeightPlan`] for FLUX.1 (`candle-gen-flux`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers BFL single-file (`flux1-{dev,schnell}.safetensors`), Diffusers snapshots, and
//! pre-quantized MLX/stored-GGML `SplitTier` directories for DiT, CLIP-L, T5-XXL, AutoEncoder VAE,
//! Fun-ControlNet, and XLabs IP-Adapter.

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Production FLUX.1 double-stream block count.
pub const FLUX1_DOUBLE_BLOCKS: usize = 19;
/// Production FLUX.1 single-stream block count.
pub const FLUX1_SINGLE_BLOCKS: usize = 38;

/// Declarative FLUX.1 DiT [`ComponentPlan`].
pub fn flux1_transformer_component_plan() -> ComponentPlan {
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
            mapping_id: "flux1-dit-candle-v1".into(),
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
            islands: vec![
                DtypeIsland {
                    island_id: "flux1-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "flux1-time-in-f32".into(),
                    matcher: KeyMatcher::prefix("time_in."),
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
                KeyMatcher::prefix("img_in."),
                KeyMatcher::prefix("txt_in."),
                KeyMatcher::prefix("time_in."),
                KeyMatcher::prefix("vector_in."),
                KeyMatcher::prefix("guidance_in."),
                KeyMatcher::prefix("final_layer."),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "double_blocks.".into(),
            count: FLUX1_DOUBLE_BLOCKS,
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

/// Declarative FLUX.1 CLIP-L text encoder [`ComponentPlan`].
pub fn flux1_clip_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux1-clip-l-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "clip-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux1-clip-l-dense-floor",
            "FLUX.1 CLIP-L pooled encoder executes dense across all DiT tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "text_model.encoder.layers.".into(),
            count: 12,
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

/// Declarative FLUX.1 T5-XXL text encoder [`ComponentPlan`].
pub fn flux1_t5_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder_2".into(),
        required: true,
        subdir: Some("text_encoder_2".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("flux1-t5-xxl-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "t5-norm-f32".into(),
                matcher: KeyMatcher::contains("layer_norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("layer_norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::exact("shared.weight"),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: 24,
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

/// Declarative FLUX.1 AutoEncoder VAE [`ComponentPlan`] (dense floor, Candle `OIHW` preserved).
pub fn flux1_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux1-ae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "flux1-ae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux1-ae-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux1-ae-dense-floor",
            "FLUX.1 16-channel AutoEncoder executes dense across all DiT tiers",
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

/// Declarative FLUX.1 Fun-ControlNet [`ComponentPlan`].
pub fn flux1_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("flux1-control-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux1-control-dense-floor",
            "FLUX.1 ControlNet branch executes dense bf16",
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

/// Declarative FLUX.1 XLabs IP-Adapter [`ComponentPlan`].
pub fn flux1_ip_adapter_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "ip_adapter".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Pth,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("flux1-xlabs-ip-adapter-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux1-ip-adapter-dense-floor",
            "FLUX.1 XLabs IP-Adapter projections execute dense",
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

/// Full declarative [`WeightPlan`] for FLUX.1 base routes (`flux1_schnell`, `flux1_dev`, `REG-1`).
pub fn flux1_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            flux1_transformer_component_plan(),
            flux1_clip_component_plan(),
            flux1_t5_component_plan(),
            flux1_vae_component_plan(),
        ],
    )
}

pub fn flux1_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "flux1_dev_control_candle",
        vec![
            flux1_transformer_component_plan(),
            flux1_clip_component_plan(),
            flux1_t5_component_plan(),
            flux1_vae_component_plan(),
            flux1_control_component_plan(),
        ],
    )
}

pub fn flux1_ip_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            flux1_transformer_component_plan(),
            flux1_clip_component_plan(),
            flux1_t5_component_plan(),
            flux1_vae_component_plan(),
            flux1_ip_adapter_component_plan(),
        ],
    )
}

pub fn transformer_load_plan() -> WeightPlan {
    WeightPlan::new(
        "flux1_transformer_candle",
        vec![flux1_transformer_component_plan()],
    )
}

pub fn clip_load_plan() -> WeightPlan {
    WeightPlan::new("flux1_clip_candle", vec![flux1_clip_component_plan()])
}

pub fn t5_load_plan() -> WeightPlan {
    WeightPlan::new("flux1_t5_candle", vec![flux1_t5_component_plan()])
}

pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new("flux1_vae_candle", vec![flux1_vae_component_plan()])
}

/// Declarative Diffusers → BFL FLUX.1 DiT mapping plan verifying `HalfSwapLeadingAxis` on
/// `final_layer.adaLN_modulation.1.weight` (Diffusers `(scale, shift)` vs BFL `(shift, scale)`).
pub fn diffusers_to_bfl_head_plan() -> WeightPlan {
    let mut comp = flux1_transformer_component_plan();
    comp.key_rules = KeyRules {
        mapping_id: "flux1-diffusers-to-bfl-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: None,
            rules: vec![
                KeyRule::ReplacePrefix {
                    from: "x_embedder.".into(),
                    to: "img_in.".into(),
                },
                KeyRule::ReplacePrefix {
                    from: "context_embedder.".into(),
                    to: "txt_in.".into(),
                },
                KeyRule::ReplacePrefix {
                    from: "norm_out.linear.".into(),
                    to: "final_layer.adaLN_modulation.1.".into(),
                },
                KeyRule::ReplacePrefix {
                    from: "proj_out.".into(),
                    to: "final_layer.linear.".into(),
                },
            ],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
    comp.layout_rules.push(LayoutRule {
        rule_id: "flux1-adaln-half-swap".into(),
        backend: None,
        dialect: None,
        key_matcher: KeyMatcher::prefix("final_layer.adaLN_modulation.1."),
        rank: None,
        transform: LayoutTransform::HalfSwapLeadingAxis,
    });
    comp.expectations.required_keys = vec![
        KeyExpectation::required("img_in.weight"),
        KeyExpectation::required("final_layer.adaLN_modulation.1.weight"),
        KeyExpectation::required("final_layer.linear.weight"),
    ];
    WeightPlan::new("flux1_diffusers_to_bfl_candle", vec![comp])
}

/// Compile one FLUX.1 component header-only (Stages 1–3) before payload movement.
pub fn compile_flux_component(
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
    fn all_flux1_routes_carry_valid_declarative_weight_plans() {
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
    fn flux1_bfl_half_swap_stored_ggml_and_refusals() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                ("x_embedder.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                (
                    "norm_out.linear.weight",
                    "BF16",
                    vec![128, 64],
                    128 * 64 * 2,
                ),
                ("proj_out.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                (
                    "double_blocks.0.img_attn.qkv.weight",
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
        let compiled = compile_flux_component(
            &diffusers_to_bfl_head_plan(),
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
        let comp = compiled.component("transformer").unwrap();
        let adaln = comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "final_layer.adaLN_modulation.1.weight")
            .unwrap();
        assert_eq!(adaln.layout_transform, LayoutTransform::HalfSwapLeadingAxis);
        assert!(compiled.receipt.components[0]
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));

        // Missing required key refuses closed BEFORE decode/mmap.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[("x_embedder.weight", "BF16", vec![64, 64], 64 * 64 * 2)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_flux_component(
            &diffusers_to_bfl_head_plan(),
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
            .contains("final_layer.adaLN_modulation.1.weight"));
    }
}
