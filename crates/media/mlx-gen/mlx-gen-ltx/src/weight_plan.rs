//! Declarative [`WeightPlan`] for LTX-2.3 and LTX-2.5 AudioVideo (`mlx-gen-ltx`, `SW-6993`,
//! `WGT-1`, `REG-1`).
//!
//! Captures:
//! - LTX-2.3 all-in-one prefix-split (`model.diffusion_model.*` / `vae.*` / `audio_vae.*` /
//!   `vocoder.*`) and split-weight (`transformer.safetensors`, `connector.safetensors`,
//!   `vae_decoder.safetensors`, `audio_vae.safetensors`, `vocoder.safetensors`) layouts.
//! - LTX-2.5 split-component bundle (`gemma4_text_encoder`, Rung-4 streamable 48-block AvDiT,
//!   duration head, spatial/temporal upsamplers, video/audio VAE, vocoder).
//! - Gemma-3 / Gemma-4 `SplitTier` `config.json` affine quantization (`group_size` + `bits`).
//! - F32 post-sampling quality islands for video VAE, audio VAE, and vocoder (with explicit dense
//!   `TierFloor` exceptions) + MLX-only Conv3d (`OidhwToOdhwi`) / Conv2d (`OihwToOhwi`) layouts.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRule, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend,
};

const LTX_DIT_BLOCKS: usize = 48;

/// Declarative LTX AudioVideo DiT [`ComponentPlan`] (all-in-one prefix-split + split-file +
/// SplitTier).
pub fn ltx_transformer_component_plan(streamable: bool) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "ltx-av-dit-mlx-v1".into(),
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
                    island_id: "ltx-dit-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "ltx-dit-adaln-f32".into(),
                    matcher: KeyMatcher::contains("scale_shift_table"),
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
                KeyMatcher::contains("scale_shift_table"),
                KeyMatcher::prefix("patchify_proj."),
                KeyMatcher::prefix("proj_out."),
                KeyMatcher::prefix("audio_patchify_proj."),
                KeyMatcher::prefix("audio_proj_out."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: LTX_DIT_BLOCKS,
            streamable,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Gemma-3 / Gemma-4 text-encoder [`ComponentPlan`] for LTX (`config.json` affine
/// quant aware).
pub fn ltx_text_encoder_component_plan(is_25: bool) -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity(if is_25 {
            "ltx25-gemma4-te-mlx-v1"
        } else {
            "ltx23-gemma3-te-mlx-v1"
        }),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "ltx-gemma-norm-f32".into(),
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
            prefix: "language_model.model.layers.".into(),
            count: 48,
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

/// Declarative LTX Video VAE [`ComponentPlan`] (dense F32 post-sampling quality island, MLX
/// Conv3d `OidhwToOdhwi` layout).
pub fn ltx_video_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "ltx-video-vae-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![KeyRule::StripPrefix {
                    prefix: "vae.".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "ltx-vae-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ltx-video-vae-dense-f32",
            "LTX video VAE runs dense f32 as a post-sampling quality island across Q4/Q8 tiers",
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

/// Declarative LTX Audio VAE [`ComponentPlan`] (dense F32 quality island, MLX Conv2d `OihwToOhwi`).
pub fn ltx_audio_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "audio_vae".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "ltx-audio-vae-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![KeyRule::StripPrefix {
                    prefix: "audio_vae.".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "ltx-audio-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ltx-audio-vae-dense-f32",
            "LTX audio VAE runs dense f32 as a post-sampling quality island",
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

/// Declarative LTX Vocoder [`ComponentPlan`] (dense F32 quality island).
pub fn ltx_vocoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vocoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "ltx-vocoder-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![KeyRule::StripPrefix {
                    prefix: "vocoder.".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ltx-vocoder-dense-f32",
            "LTX vocoder runs dense f32 as a post-sampling quality island",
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

/// Full declarative LTX-2.3 [`WeightPlan`] attached to `route()` (`REG-1`).
pub fn ltx_2_3_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "ltx_2_3_mlx",
        vec![
            ltx_transformer_component_plan(false),
            ltx_text_encoder_component_plan(false),
            ltx_video_vae_component_plan(),
            ltx_audio_vae_component_plan(),
            ltx_vocoder_component_plan(),
        ],
    )
}

/// Full declarative LTX-2.5 [`WeightPlan`] attached to `route_25()` (`REG-1`).
pub fn ltx_2_5_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "ltx_2_5_mlx",
        vec![
            ltx_transformer_component_plan(true),
            ltx_text_encoder_component_plan(true),
            ltx_video_vae_component_plan(),
            ltx_audio_vae_component_plan(),
            ltx_vocoder_component_plan(),
        ],
    )
}

/// Fused all-in-one LTX single-file prefix-split plan (`model.diffusion_model.`, `vae.`,
/// `audio_vae.`, `vocoder.`).
pub fn ltx_all_in_one_prefix_split_plan() -> WeightPlan {
    let mut dit = ltx_transformer_component_plan(false);
    if let Some(sf) = dit
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["model.diffusion_model.".into()];
        sf.ignore_other_fused_components = true;
    }
    let mut vae = ltx_video_vae_component_plan();
    if let Some(sf) = vae
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["vae.".into()];
        sf.ignore_other_fused_components = true;
    }
    let mut audio = ltx_audio_vae_component_plan();
    if let Some(sf) = audio
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["audio_vae.".into()];
        sf.ignore_other_fused_components = true;
    }
    let mut vocoder = ltx_vocoder_component_plan();
    if let Some(sf) = vocoder
        .key_rules
        .dialect_rules
        .iter_mut()
        .find(|r| r.dialect == Some(SourceDialect::SingleFile))
    {
        sf.fused_component_prefixes = vec!["vocoder.".into()];
        sf.ignore_other_fused_components = true;
    }
    WeightPlan::new("ltx_all_in_one_mlx", vec![dit, vae, audio, vocoder])
}

/// Single-component plans for lifecycle execution.
pub fn transformer_plan(streamable: bool) -> WeightPlan {
    WeightPlan::new(
        "ltx_transformer_mlx",
        vec![ltx_transformer_component_plan(streamable)],
    )
}

pub fn video_vae_plan() -> WeightPlan {
    WeightPlan::new("ltx_video_vae_mlx", vec![ltx_video_vae_component_plan()])
}

pub fn audio_vae_plan() -> WeightPlan {
    WeightPlan::new("ltx_audio_vae_mlx", vec![ltx_audio_vae_component_plan()])
}

pub fn vocoder_plan() -> WeightPlan {
    WeightPlan::new("ltx_vocoder_mlx", vec![ltx_vocoder_component_plan()])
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
    fn both_ltx_routes_carry_valid_declarative_weight_plans() {
        for (route, expected_id) in [
            (crate::model::route(), "ltx_2_3_mlx"),
            (crate::model::route_25(), "ltx_2_5_mlx"),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing WeightPlan", route.route_id));
            assert_eq!(plan.plan_id, expected_id);
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn ltx_all_in_one_prefix_split_and_f32_quality_islands_compile_header_only() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let all = vec![
            hdr(
                "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
                StoredDtype::BF16,
                vec![64, 64],
            ),
            hdr(
                "vae.decoder.conv_in.weight",
                StoredDtype::BF16,
                vec![16, 16, 3, 3, 3],
            ),
            hdr(
                "audio_vae.decoder.conv_in.weight",
                StoredDtype::BF16,
                vec![16, 8, 3, 3],
            ),
            hdr("vocoder.conv_pre.weight", StoredDtype::F32, vec![16, 8, 7]),
        ];
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                all.clone(),
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::SingleFile,
                all.clone(),
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "audio_vae",
                SourceDialect::SingleFile,
                all.clone(),
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vocoder",
                SourceDialect::SingleFile,
                all,
            ));

        let compiled = compile_weight_plan(
            &ltx_all_in_one_prefix_split_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(compiled.components.len(), 4);
        assert_eq!(
            compiled.component("vae").unwrap().tensors[0].layout_transform,
            LayoutTransform::OidhwToOdhwi
        );
        assert_eq!(
            compiled.component("vae").unwrap().tensors[0].planned_dtype,
            "f32"
        );
        assert_eq!(
            compiled.component("audio_vae").unwrap().tensors[0].layout_transform,
            LayoutTransform::OihwToOhwi
        );
        assert_eq!(
            compiled
                .component("vocoder")
                .unwrap()
                .tier_floor_exception
                .as_deref(),
            Some("ltx-vocoder-dense-f32")
        );
    }
}
