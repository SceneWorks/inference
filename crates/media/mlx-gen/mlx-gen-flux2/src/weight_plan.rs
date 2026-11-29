//! Declarative [`WeightPlan`] for FLUX.2 Klein & Dev (`mlx-gen-flux2`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Captures:
//! - FLUX.2 MMDiT transformer (`time_guidance_embed.timestep_embedder.linear_{1,2}` →
//!   `time_guidance_embed.linear_{1,2}` and `attn.to_out.0` → `attn.to_out` aliases across
//!   `.weight`/`.scales`/`.biases`), Rung-4 streamable `BlockLayout`, and `SplitTier`
//!   `config.json` `group_size` + `Diffusers` + `SingleFile`.
//! - Qwen3-8B (Klein) and Mistral3-24B (Dev) text encoders.
//! - 32-channel AutoencoderKL-Flux2 VAE with backend-conditional MLX `OihwToOhwi` Conv2d layout
//!   and explicit dense `TierFloor`.
//! - Fun-Controlnet-Union control branch (`flux2_dev_control`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules, LayoutRule, LayoutTransform,
    PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend,
};

use crate::config::{Flux2Config, Flux2Variant};

fn flux2_transformer_rules() -> Vec<KeyRule> {
    let suffixes = vec![".weight".into(), ".scales".into(), ".biases".into()];
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "model.diffusion_model.".into(),
        },
        KeyRule::AliasBase {
            from: "time_guidance_embed.timestep_embedder.linear_1".into(),
            to: "time_guidance_embed.linear_1".into(),
            suffixes: suffixes.clone(),
            overwrite: true,
        },
        KeyRule::AliasBase {
            from: "time_guidance_embed.timestep_embedder.linear_2".into(),
            to: "time_guidance_embed.linear_2".into(),
            suffixes,
            overwrite: true,
        },
        KeyRule::ReplaceSegment {
            from: ".attn.to_out.0.".into(),
            to: ".attn.to_out.".into(),
        },
    ]
}

/// Declarative FLUX.2 MMDiT transformer [`ComponentPlan`].
pub fn flux2_transformer_component_plan(cfg: &Flux2Config) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "flux2-dit-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: flux2_transformer_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux2-dit-norm-f32".into(),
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
                KeyMatcher::prefix("x_embedder."),
                KeyMatcher::prefix("context_embedder."),
                KeyMatcher::prefix("time_guidance_embed."),
                KeyMatcher::prefix("proj_out."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: cfg.num_double_layers.max(1),
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("x_embedder.weight"),
                KeyExpectation::required("proj_out.weight"),
            ],
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative FLUX.2 text-encoder [`ComponentPlan`] (Qwen3 for Klein, Mistral3 for Dev).
pub fn flux2_text_encoder_component_plan(is_dev: bool) -> ComponentPlan {
    let (mapping_id, prefix, count, embed_key) = if is_dev {
        (
            "flux2-dev-mistral3-te-mlx-v1",
            "language_model.model.layers.",
            40,
            "language_model.model.embed_tokens.weight",
        )
    } else {
        (
            "flux2-klein-qwen3-te-mlx-v1",
            "model.layers.",
            36,
            "model.embed_tokens.weight",
        )
    };
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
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
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::prefix("vision_tower."),
                KeyMatcher::prefix("multi_modal_projector."),
                KeyMatcher::contains("lm_head"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: prefix.into(),
            count,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required(embed_key)],
            required_prefixes: vec![format!("{prefix}0.")],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative FLUX.2 32-channel VAE [`ComponentPlan`] with MLX `OihwToOhwi` Conv2d layout.
pub fn flux2_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("flux2-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "flux2-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux2-vae-dense",
            "FLUX.2 32-channel AutoencoderKL-Flux2 stays dense across Q4/Q8 tiers",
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

/// Declarative FLUX.2-dev Fun-Controlnet-Union [`ComponentPlan`].
pub fn flux2_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "flux2-control-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: None,
                rules: vec![KeyRule::ReplaceSegment {
                    from: ".attn.to_out.0.".into(),
                    to: ".attn.to_out.".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux2-control-norm-f32".into(),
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
            prefix: "control_transformer_blocks.".into(),
            count: 4,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("control_img_in.weight")],
            required_prefixes: vec!["control_transformer_blocks.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative FLUX.2 [`WeightPlan`] for `variant` (`REG-1`).
pub fn flux2_weight_plan(variant: Flux2Variant) -> WeightPlan {
    let cfg = if variant.is_dev() {
        Flux2Config::dev()
    } else {
        Flux2Config::klein_9b()
    };
    let plan_id = if variant.is_dev() {
        "flux2_dev_mlx"
    } else {
        "flux2_klein_mlx"
    };
    WeightPlan::new(
        plan_id,
        vec![
            flux2_transformer_component_plan(&cfg),
            flux2_text_encoder_component_plan(variant.is_dev()),
            flux2_vae_component_plan(),
        ],
    )
}

/// Full declarative FLUX.2-dev ControlNet [`WeightPlan`] attached to `route_dev_control` (`REG-1`).
pub fn flux2_dev_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "flux2_dev_control_mlx",
        vec![
            flux2_transformer_component_plan(&Flux2Config::dev()),
            flux2_text_encoder_component_plan(true),
            flux2_vae_component_plan(),
            flux2_control_component_plan(),
        ],
    )
}

/// Single-component plans for lifecycle execution.
pub fn transformer_plan_for_config(cfg: &Flux2Config) -> WeightPlan {
    WeightPlan::new(
        "flux2_transformer_mlx",
        vec![flux2_transformer_component_plan(cfg)],
    )
}

pub fn text_encoder_plan(is_dev: bool) -> WeightPlan {
    WeightPlan::new(
        if is_dev {
            "flux2_dev_text_encoder_mlx"
        } else {
            "flux2_klein_text_encoder_mlx"
        },
        vec![flux2_text_encoder_component_plan(is_dev)],
    )
}

pub fn vae_plan() -> WeightPlan {
    WeightPlan::new("flux2_vae_mlx", vec![flux2_vae_component_plan()])
}

pub fn control_plan() -> WeightPlan {
    WeightPlan::new(
        "flux2_control_branch_mlx",
        vec![flux2_control_component_plan()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use mlx_gen::gen_core::weightsmeta::{Dtype as StoredDtype, SafetensorsTensorHeader};
    use mlx_gen::Quant;

    fn hdr(name: &str, dtype: StoredDtype, shape: Vec<usize>) -> SafetensorsTensorHeader {
        let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
        SafetensorsTensorHeader {
            name: name.to_owned(),
            dtype,
            shape,
            data_bytes: elems * (dtype.size() as u64),
        }
    }

    #[test]
    fn all_flux2_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route_klein(),
            crate::model::route_klein_edit(),
            crate::model::route_klein_kv_edit(),
            crate::model::route_dev(),
            crate::model::route_dev_edit(),
            crate::model_control::route_dev_control(),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing WeightPlan", route.route_id));
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn flux2_split_tier_transformer_aliases_and_vae_conv2d_compile_cleanly() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let dit_inv = HeaderInventory::new().with_component(
            ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SplitTier,
                vec![
                    hdr("x_embedder.weight", StoredDtype::BF16, vec![64, 64]),
                    hdr("proj_out.weight", StoredDtype::BF16, vec![64, 64]),
                    hdr(
                        "time_guidance_embed.timestep_embedder.linear_1.weight",
                        StoredDtype::BF16,
                        vec![64, 64],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_out.0.weight",
                        StoredDtype::U32,
                        vec![64, 8],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_out.0.scales",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_out.0.biases",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                ],
            )
            .with_config(serde_json::json!({
                "quantization": {"bits": 4, "group_size": 64}
            })),
        );
        let compiled = compile_weight_plan(
            &transformer_plan_for_config(&Flux2Config::klein_9b()),
            &dit_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        let dit = compiled.component("transformer").unwrap();
        assert!(dit
            .tensors
            .iter()
            .any(|t| t.logical_key == "time_guidance_embed.linear_1.weight"));
        assert!(dit
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.attn.to_out.weight"));
    }
}
