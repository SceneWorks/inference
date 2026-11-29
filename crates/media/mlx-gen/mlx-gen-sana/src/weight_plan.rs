//! Declarative [`WeightPlan`] for SANA-1.6B & SANA-Sprint (`mlx-gen-sana`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Covers:
//! - 20-block Linear-DiT (`transformer/`, Rung-4 streamable `transformer_blocks.*`, Diffusers +
//!   SplitTier `config.json` `group_size`).
//! - Gemma-2-2B-it text encoder (`text_encoder/`, SingleFile + SplitTier + Diffusers).
//! - DC-AE f32c32 (`vae/`, MLX Conv2d `OihwToOhwi` layout rule, explicit dense `TierFloor`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

const SANA_DIT_BLOCKS: usize = 20;

/// Declarative SANA Linear-DiT [`ComponentPlan`].
pub fn sana_transformer_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("sana-linear-dit-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sana-dit-patch-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "sana-dit-norm-f32".into(),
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
                KeyMatcher::contains("conv"),
                KeyMatcher::contains("patch_embed"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: SANA_DIT_BLOCKS,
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

/// Declarative Gemma-2-2B-it text-encoder [`ComponentPlan`] for SANA.
pub fn sana_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("sana-gemma2-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "sana-te-norm-f32".into(),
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
            prefix: "model.layers.".into(),
            count: 26,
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

/// Declarative DC-AE f32c32 VAE [`ComponentPlan`] for SANA (MLX Conv2d `OihwToOhwi`, dense floor).
pub fn sana_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("sana-dcae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sana-dcae-conv2d-mlx-ohwi".into(),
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
            "sana-dcae-dense",
            "SANA DC-AE f32c32 stays dense across Q4/Q8 tiers",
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

/// Full declarative SANA [`WeightPlan`] attached to `route_base` & `route_sprint` (`REG-1`).
pub fn sana_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "sana_mlx",
        vec![
            sana_transformer_component_plan(),
            sana_text_encoder_component_plan(),
            sana_vae_component_plan(),
        ],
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
    fn both_sana_routes_carry_valid_declarative_weight_plans() {
        for route in [crate::model::route_base(), crate::model::route_sprint()] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing WeightPlan", route.route_id));
            assert_eq!(plan.plan_id, "sana_mlx");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn sana_dcae_conv2d_and_split_tier_dit_compile_header_only() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SplitTier,
                vec![
                    hdr(
                        "patch_embed.proj.weight",
                        StoredDtype::BF16,
                        vec![64, 32, 1, 1],
                    ),
                    hdr(
                        "transformer_blocks.0.attn1.to_q.weight",
                        StoredDtype::U32,
                        vec![64, 8],
                    ),
                    hdr(
                        "transformer_blocks.0.attn1.to_q.scales",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                    hdr(
                        "transformer_blocks.0.attn1.to_q.biases",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::SingleFile,
                vec![hdr(
                    "model.embed_tokens.weight",
                    StoredDtype::BF16,
                    vec![64, 64],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::BF16,
                    vec![64, 32, 3, 3],
                )],
            ));
        let compiled = compile_weight_plan(
            &sana_weight_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            compiled.component("vae").unwrap().tensors[0].layout_transform,
            LayoutTransform::OihwToOhwi
        );
        assert_eq!(
            compiled
                .component("vae")
                .unwrap()
                .tier_floor_exception
                .as_deref(),
            Some("sana-dcae-dense")
        );
    }
}
