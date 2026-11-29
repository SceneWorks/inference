//! Declarative [`WeightPlan`] for MLX Krea Realtime 14B (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Krea Realtime 14B is Wan 2.1 T2V 14B weight-for-weight under a causal AR inference regime:
//! - `text_encoder`: UMT5-XXL (`t5_encoder.safetensors`, Q8 floor under Q4 per Wan's policy),
//! - `transformer`: 40-block Wan 2.1 14B DiT (`dit.safetensors` single-file with optional
//!   `model.` prefix strip, or sharded/SplitTier `transformer/` directory; MLX `OIDHW -> ODHWI`
//!   for 3-D `patch_embedding`),
//! - `vae`: Wan z16 3-D causal VAE (`vae.safetensors`, dense F32 floor + MLX Conv3d/Conv2d).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypePolicy,
    KeyMatcher, KeyRule, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn text_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("krea-realtime-umt5-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::contains("token_embedding"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Q8,
            "krea-realtime-umt5-q8-floor",
            "Krea Realtime UMT5-XXL shares Wan's Q8 floor under Q4 quantization",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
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
    let key_rules = KeyRules {
        mapping_id: "krea-realtime-wan21-14b-mlx-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: None,
            rules: vec![KeyRule::StripPrefix {
                prefix: "model.".into(),
            }],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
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
        key_rules,
        layout_rules: vec![LayoutRule {
            rule_id: "krea-realtime-patch-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("modulation"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: 40,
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
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity("krea-realtime-wan-vae-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "krea-realtime-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "krea-realtime-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "krea-realtime-wan-vae-f32",
            "Wan z16 video VAE remains dense FP32",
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

/// Complete multi-component declarative [`WeightPlan`] attached to `krea_realtime_14b`.
pub fn krea_realtime_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "krea_realtime_14b_mlx",
        vec![
            text_encoder_component(),
            transformer_component(),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for `t5_encoder.safetensors`.
pub fn krea_realtime_text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "krea_realtime_text_encoder_mlx",
        vec![text_encoder_component()],
    )
}

/// Single-component declarative plan for `dit.safetensors` / `transformer/`.
pub fn krea_realtime_transformer_plan() -> WeightPlan {
    WeightPlan::new(
        "krea_realtime_transformer_mlx",
        vec![transformer_component()],
    )
}

/// Single-component declarative plan for `vae.safetensors`.
pub fn krea_realtime_vae_plan() -> WeightPlan {
    WeightPlan::new("krea_realtime_vae_mlx", vec![vae_component()])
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
    fn route_carries_valid_declarative_weight_plan() {
        let route = crate::pipeline::route();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("krea_realtime route weight plan");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn enforces_umt5_q8_floor_and_wan_vae_f32_under_q4() {
        let plan = krea_realtime_weight_plan();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::SingleFile,
                vec![hdr(
                    "blocks.0.attn.q.weight",
                    StoredDtype::BF16,
                    vec![4096, 4096],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![
                    hdr(
                        "model.patch_embedding.weight",
                        StoredDtype::F16,
                        vec![5120, 16, 1, 2, 2],
                    ),
                    hdr(
                        "model.blocks.0.self_attn.q.weight",
                        StoredDtype::U32,
                        vec![5120, 640],
                    ),
                    hdr(
                        "model.blocks.0.self_attn.q.scales",
                        StoredDtype::BF16,
                        vec![5120, 80],
                    ),
                    hdr(
                        "model.blocks.0.self_attn.q.biases",
                        StoredDtype::BF16,
                        vec![5120, 80],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::SingleFile,
                vec![hdr(
                    "decoder.conv1.weight",
                    StoredDtype::F32,
                    vec![384, 16, 3, 3, 3],
                )],
            ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("krea_realtime compiles under Q4");
        let te = compiled.component("text_encoder").expect("te");
        let dit = compiled.component("transformer").expect("dit");
        let vae = compiled.component("vae").expect("vae");
        assert_eq!(te.effective_tier, PlannedQuantTier::Q8);
        assert_eq!(dit.effective_tier, PlannedQuantTier::Q4);
        let patch = dit
            .tensors
            .iter()
            .find(|t| t.logical_key == "patch_embedding.weight")
            .expect("stripped model. prefix");
        assert_eq!(patch.layout_transform, LayoutTransform::OidhwToOdhwi);
        assert_eq!(vae.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(vae.tensors[0].planned_dtype, "f32");
    }
}
