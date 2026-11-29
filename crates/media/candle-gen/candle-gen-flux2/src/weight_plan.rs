//! Declarative [`WeightPlan`] for FLUX.2 (`candle-gen-flux2`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers Diffusers snapshots, pre-quantized MLX/stored-GGML `SplitTier` directories, and BFL /
//! ComfyUI single-file checkpoints (dense BF16, FP8, MXFP8, Kitchen NVFP4) across Klein-9B and
//! Dev-32B, preserving Candle `OIHW` VAE layout and dense VAE [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

use crate::config::Flux2Variant;

/// Declarative FLUX.2 MMDiT [`ComponentPlan`].
pub fn flux2_transformer_component_plan(variant: Flux2Variant) -> ComponentPlan {
    let mapping_id = if variant.is_dev() {
        "flux2-dev-bfl-to-diffusers-v1"
    } else {
        "flux2-bfl-to-diffusers-v1"
    };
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
            mapping_id: mapping_id.into(),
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
                    island_id: "flux2-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "flux2-time-guidance-f32".into(),
                    matcher: KeyMatcher::prefix("time_guidance_embed."),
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
                KeyMatcher::prefix("x_embedder."),
                KeyMatcher::prefix("context_embedder."),
                KeyMatcher::prefix("time_guidance_embed."),
                KeyMatcher::prefix("proj_out."),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: 8,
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

/// Declarative FLUX.2 text encoder [`ComponentPlan`] (Qwen3 for Klein-9B, Mistral3 for Dev-32B).
pub fn flux2_text_encoder_component_plan(variant: Flux2Variant) -> ComponentPlan {
    let (mapping_id, layers) = if variant.is_dev() {
        ("flux2-mistral3-te-candle-v1", 40)
    } else {
        ("flux2-qwen3-te-candle-v1", 36)
    };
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
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux2-te-norm-f32".into(),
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
            count: layers,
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

/// Declarative FLUX.2 32-channel patchified VAE [`ComponentPlan`] (dense floor, Candle `OIHW`).
pub fn flux2_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux2-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "flux2-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux2-vae-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux2-vae-dense-floor",
            "FLUX.2 32-channel patchified AutoEncoder executes dense across all DiT tiers",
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

/// Declarative FLUX.2-dev Fun-ControlNet VACE branch [`ComponentPlan`].
pub fn flux2_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("flux2-control-fun-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux2-control-dense-floor",
            "FLUX.2-dev Fun-ControlNet VACE branch executes dense bf16",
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

/// Full declarative [`WeightPlan`] for a FLUX.2 route (`REG-1`).
pub fn flux2_weight_plan(variant: Flux2Variant) -> WeightPlan {
    let plan_id = if variant.is_dev() {
        "flux2_dev_candle"
    } else {
        "flux2_klein_9b_candle"
    };
    WeightPlan::new(
        plan_id,
        vec![
            flux2_transformer_component_plan(variant),
            flux2_text_encoder_component_plan(variant),
            flux2_vae_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for `flux2_dev_control` (`REG-1`).
pub fn flux2_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "flux2_dev_control_candle",
        vec![
            flux2_transformer_component_plan(Flux2Variant::Dev),
            flux2_text_encoder_component_plan(Flux2Variant::Dev),
            flux2_vae_component_plan(),
            flux2_control_component_plan(),
        ],
    )
}

/// Single-component runtime load plan for a FLUX.2 snapshot subdir (`transformer`/`vae`/`text_encoder`).
pub fn component_load_plan(variant: Flux2Variant, sub: &str) -> WeightPlan {
    let comp = match sub {
        "transformer" => flux2_transformer_component_plan(variant),
        "text_encoder" => flux2_text_encoder_component_plan(variant),
        "vae" => flux2_vae_component_plan(),
        other => {
            let mut c = flux2_transformer_component_plan(variant);
            c.component_id = other.into();
            c.subdir = Some(other.into());
            c
        }
    };
    WeightPlan::new(format!("flux2_{sub}_candle"), vec![comp])
}

/// Single-component runtime load plan for a BFL/ComfyUI single-file DiT (`load_planned_dit`).
pub fn single_file_dit_load_plan(variant: Flux2Variant) -> WeightPlan {
    let mut comp = flux2_transformer_component_plan(variant);
    comp.accepted_dialects = vec![SourceDialect::SingleFile];
    WeightPlan::new("flux2_single_file_dit_candle", vec![comp])
}

/// Strict transformer compilation plan used by Tier 0 tests to verify fail-closed key refusal.
pub fn strict_transformer_plan(variant: Flux2Variant) -> WeightPlan {
    let mut comp = flux2_transformer_component_plan(variant);
    comp.expectations = WeightExpectation {
        required_keys: vec![
            KeyExpectation::required("x_embedder.weight"),
            KeyExpectation::required("proj_out.weight"),
        ],
        required_prefixes: vec!["transformer_blocks.0.".into()],
        min_tensor_count: 3,
        allow_extra_keys: true,
        require_all_indexed_blocks: false,
    };
    WeightPlan::new("flux2_transformer_strict_candle", vec![comp])
}

/// Compile one FLUX.2 component purely from headers (Stages 1–3) before payload movement.
pub fn compile_flux2_component(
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
    fn all_flux2_routes_carry_valid_declarative_weight_plans() {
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
    fn flux2_stored_ggml_split_tier_single_file_and_refusals() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                ("x_embedder.weight", "BF16", vec![64, 64], 64 * 64 * 2),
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
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_flux2_component(
            &strict_transformer_plan(Flux2Variant::Klein9b),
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

        // Missing required key refuses closed BEFORE decode/mmap.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[("x_embedder.weight", "BF16", vec![64, 64], 64 * 64 * 2)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_flux2_component(
            &strict_transformer_plan(Flux2Variant::Dev),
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
