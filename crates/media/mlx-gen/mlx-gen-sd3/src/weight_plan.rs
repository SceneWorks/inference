//! Declarative [`WeightPlan`] for MLX Stable Diffusion 3.5 (`sd3_5_large`, `sd3_5_large_turbo`,
//! `sd3_5_medium`; `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Five snapshot components:
//! - `text_encoder` (CLIP-L, F32), `text_encoder_2` (CLIP-G / OpenCLIP-bigG, F32),
//! - `text_encoder_3` (T5-XXL, indexed-sharded / SplitTier),
//! - `transformer` (MMDiT 38 blocks or MMDiT-X 24 blocks, Rung-4 streamable `transformer_blocks.*`,
//!   MLX `OIHW -> OHWI` patch conv),
//! - `vae` (16-channel AutoencoderKL, dense floor + MLX `OIHW -> OHWI`).

use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
use mlx_gen::gen_core::weight_plan::{
    compile_weight_plan, AlignmentFallback, BlockLayout, ComponentHeaderInventory, ComponentPlan,
    ComponentTier, DtypePolicy, HeaderInventory, KeyMatcher, KeyRules, LayoutRule, LayoutTransform,
    PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend, WeightPlanCompileTarget, WeightPlanReceipt,
};

fn clip_component(component_id: &str, mapping_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: Some(component_id.into()),
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("layer_norm"),
                KeyMatcher::contains("embeddings"),
                KeyMatcher::suffix(".bias"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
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

fn t5_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder_3".into(),
        required: true,
        subdir: Some("text_encoder_3".into()),
        accepted_dialects: vec![
            SourceDialect::ShardedSafetensors,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sd3-t5-xxl-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("layer_norm"),
                KeyMatcher::contains("shared"),
                KeyMatcher::contains("embed_tokens"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: 24,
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

fn transformer_component(blocks: usize) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sd3-mmdit-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sd3-dit-patch-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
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
            prefix: "transformer_blocks.".into(),
            count: blocks,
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

fn vae_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sd3-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sd3-vae-conv2d-mlx-ohwi".into(),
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
            "sd3-vae-dense-floor",
            "SD3.5 16-channel AutoencoderKL stays dense on MLX",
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

/// Complete multi-component declarative [`WeightPlan`] attached to SD3.5 [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn sd3_weight_plan(route_id: &'static str, blocks: usize) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![
            clip_component("text_encoder", "sd3-clip-l-mlx-v1"),
            clip_component("text_encoder_2", "sd3-clip-g-mlx-v1"),
            t5_component(),
            transformer_component(blocks),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for `text_encoder` (CLIP-L) or `text_encoder_2` (CLIP-G).
pub fn sd3_clip_plan(component_id: &str) -> WeightPlan {
    WeightPlan::new(
        format!("sd3_{component_id}_mlx"),
        vec![clip_component(
            component_id,
            if component_id == "text_encoder" {
                "sd3-clip-l-mlx-v1"
            } else {
                "sd3-clip-g-mlx-v1"
            },
        )],
    )
}

/// Single-component declarative plan for `text_encoder_3` (T5-XXL).
pub fn sd3_t5_plan() -> WeightPlan {
    WeightPlan::new("sd3_text_encoder_3_mlx", vec![t5_component()])
}

/// Single-component declarative plan for `transformer/`.
pub fn sd3_transformer_plan(blocks: usize) -> WeightPlan {
    WeightPlan::new("sd3_transformer_mlx", vec![transformer_component(blocks)])
}

/// Header-only preflight for SD3.5's indexed-sharded `text_encoder_3` (T5-XXL).
pub(crate) fn preflight_t5_shards(
    paths: &[std::path::PathBuf],
) -> mlx_gen::Result<WeightPlanReceipt> {
    let mut headers = Vec::new();
    for path in paths {
        for header in mlx_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(path)
            .map_err(|e| mlx_gen::Error::Msg(e.to_string()))?
        {
            headers.push(header);
        }
    }
    let has_packed = headers
        .iter()
        .any(|h| h.name.ends_with(".scales") || h.name.ends_with(".biases"));
    let dialect = if has_packed {
        SourceDialect::SplitTier
    } else if paths.len() > 1 {
        SourceDialect::ShardedSafetensors
    } else {
        SourceDialect::Diffusers
    };
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "text_encoder_3",
        dialect,
        headers,
    ));
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let compiled = compile_weight_plan(
        &sd3_t5_plan(),
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .map_err(|e| mlx_gen::Error::Msg(e.to_string()))?;
    Ok(compiled.receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn all_sd3_routes_carry_valid_declarative_weight_plans() {
        for variant in [
            crate::Sd3Variant::Large,
            crate::Sd3Variant::LargeTurbo,
            crate::Sd3Variant::Medium,
        ] {
            let route = variant.route_record();
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("sd3 route weight plan");
            plan.validate_definition().unwrap();
            assert_eq!(plan.components.len(), 5);
        }
    }

    #[test]
    fn compiles_mmdit_split_tier_and_conv2d_patch_embed() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::SplitTier,
            vec![
                hdr(
                    "pos_embed.proj.weight",
                    StoredDtype::BF16,
                    vec![2432, 16, 2, 2],
                ),
                hdr(
                    "transformer_blocks.0.attn.to_q.weight",
                    StoredDtype::U32,
                    vec![2432, 304],
                ),
                hdr(
                    "transformer_blocks.0.attn.to_q.scales",
                    StoredDtype::BF16,
                    vec![2432, 38],
                ),
                hdr(
                    "transformer_blocks.0.attn.to_q.biases",
                    StoredDtype::BF16,
                    vec![2432, 38],
                ),
            ],
        ));
        let compiled = compile_weight_plan(
            &sd3_transformer_plan(38),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("sd3 transformer compiles under Q4");
        let dit = compiled.component("transformer").unwrap();
        assert_eq!(dit.effective_tier, PlannedQuantTier::Q4);
        assert_eq!(
            dit.tensors
                .iter()
                .find(|t| t.logical_key == "pos_embed.proj.weight")
                .unwrap()
                .layout_transform,
            LayoutTransform::OihwToOhwi
        );
    }
}
