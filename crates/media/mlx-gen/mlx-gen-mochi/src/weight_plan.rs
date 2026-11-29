//! Declarative [`WeightPlan`] for MLX Mochi 1 (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Mochi 1 (`mochi_1`) uses three components:
//! - `text_encoder`: indexed-sharded T5-XXL (`text_encoder/`, dense BF16),
//! - `transformer`: 48-block AsymmDiT (`transformer/`, pre-quantized `SplitTier` via
//!   `split_model.json` or bf16 indexed-sharded `Diffusers`, MLX `OIHW -> OHWI` patch conv),
//! - `vae`: Mochi AsymmVAE 3-D causal decoder (`vae/`, dense FP32 floor + MLX `OIDHW -> ODHWI`).

use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
use mlx_gen::gen_core::weight_plan::{
    compile_weight_plan, AlignmentFallback, BlockLayout, ComponentHeaderInventory, ComponentPlan,
    ComponentTier, DtypePolicy, HeaderInventory, KeyMatcher, KeyRules, LayoutRule, LayoutTransform,
    PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend, WeightPlanCompileTarget, WeightPlanReceipt,
};

fn text_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("mochi-t5-xxl-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "mochi-t5-dense-floor",
            "Mochi 1 T5-XXL text encoder stays dense BF16",
        ),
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

fn transformer_component() -> ComponentPlan {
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
        key_rules: KeyRules::identity("mochi-asymmdit-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "mochi-dit-patch-conv2d-mlx-ohwi".into(),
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

fn vae_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("mochi-asymmvae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "mochi-vae-conv3d-mlx-odhwi".into(),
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
            "mochi-vae-f32-floor",
            "Mochi 1 AsymmVAE 3D causal decoder runs dense FP32",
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

/// Complete multi-component declarative [`WeightPlan`] attached to `mochi_1`.
pub fn mochi_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "mochi_1_mlx",
        vec![
            text_encoder_component(),
            transformer_component(),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for `text_encoder/`.
pub fn mochi_text_encoder_plan() -> WeightPlan {
    WeightPlan::new("mochi_text_encoder_mlx", vec![text_encoder_component()])
}

/// Single-component declarative plan for `transformer/`.
pub fn mochi_transformer_plan() -> WeightPlan {
    WeightPlan::new("mochi_transformer_mlx", vec![transformer_component()])
}

/// Single-component declarative plan for `vae/`.
pub fn mochi_vae_plan() -> WeightPlan {
    WeightPlan::new("mochi_vae_mlx", vec![vae_component()])
}

/// Header-only preflight for an indexed-sharded Mochi component (`text_encoder/` or
/// `transformer/`), reading only the resolved shard headers (avoiding duplicate-shard collisions
/// when a snapshot carries overlapping `*-of-00002` and `*-of-00004` shard sets).
pub(crate) fn preflight_mochi_shards(
    plan: &WeightPlan,
    component_id: &str,
    paths: &[std::path::PathBuf],
    _dir: &std::path::Path,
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
        component_id,
        dialect,
        headers,
    ));
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let compiled = compile_weight_plan(
        plan,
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
    fn route_carries_valid_declarative_weight_plan() {
        let route = crate::model::route_mochi();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("mochi route weight plan");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn compiles_mochi_split_tier_and_conv3d_vae_f32() {
        let plan = mochi_weight_plan();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::ShardedSafetensors,
                vec![hdr("shared.weight", StoredDtype::F32, vec![32128, 4096])],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SplitTier,
                vec![
                    hdr(
                        "patch_embed.proj.weight",
                        StoredDtype::BF16,
                        vec![3072, 12, 2, 2],
                    ),
                    hdr(
                        "transformer_blocks.0.attn1.to_q.weight",
                        StoredDtype::U32,
                        vec![3072, 384],
                    ),
                    hdr(
                        "transformer_blocks.0.attn1.to_q.scales",
                        StoredDtype::BF16,
                        vec![3072, 48],
                    ),
                    hdr(
                        "transformer_blocks.0.attn1.to_q.biases",
                        StoredDtype::BF16,
                        vec![3072, 48],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::F32,
                    vec![768, 12, 1, 1, 1],
                )],
            ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("mochi plan compiles");
        let dit = compiled.component("transformer").expect("dit");
        let vae = compiled.component("vae").expect("vae");
        assert_eq!(dit.effective_tier, PlannedQuantTier::Q4);
        assert_eq!(
            dit.tensors
                .iter()
                .find(|t| t.logical_key == "patch_embed.proj.weight")
                .unwrap()
                .layout_transform,
            LayoutTransform::OihwToOhwi
        );
        assert_eq!(vae.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(
            vae.tensors[0].layout_transform,
            LayoutTransform::OidhwToOdhwi
        );
    }
}
