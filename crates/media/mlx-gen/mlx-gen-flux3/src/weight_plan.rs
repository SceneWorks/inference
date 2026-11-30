//! Declarative [`WeightPlan`] for the MLX FLUX 3 Image Klein family (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers both `flux3_klein` (distilled) and `flux3_klein_base`:
//! - `text_encoder`: Qwen3-VL-4B dense text tower (`text_encoder/`, dense floor),
//! - `transformer`: FLUX 3 DiT (`model.safetensors`, supporting Dense BF16/F32, FP8-Rowwise, and
//!   MLX affine Q4/Q8 via package `config.json`),
//! - `autoencoder`: FLUX 3 16× AutoEncoder (`ae.safetensors`, dense F32 floor + MLX `OIHW -> OHWI`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn text_encoder_component() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux3-qwen3-vl-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux3-qwen3-vl-dense-floor",
            "FLUX 3 Qwen3-VL-4B text tower loads dense through mlx-llm",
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

fn transformer_component() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux3-dit-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux3-dit-norm-f32".into(),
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

fn autoencoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "autoencoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity("flux3-ae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "flux3-ae-conv2d-mlx-ohwi".into(),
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
            "flux3-ae-f32-floor",
            "FLUX 3 16x autoencoder runs dense FP32",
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

/// Complete multi-component declarative [`WeightPlan`] attached to FLUX 3 [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn flux3_weight_plan(route_id: &'static str) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![
            text_encoder_component(),
            transformer_component(),
            autoencoder_component(),
        ],
    )
}

/// Single-component declarative plan for the FLUX 3 DiT (`model.safetensors`).
pub fn flux3_dit_plan() -> WeightPlan {
    WeightPlan::new("flux3_transformer_mlx", vec![transformer_component()])
}

/// Single-component declarative plan for the FLUX 3 autoencoder (`ae.safetensors`).
pub fn flux3_autoencoder_plan() -> WeightPlan {
    WeightPlan::new("flux3_autoencoder_mlx", vec![autoencoder_component()])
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
    fn all_flux3_routes_carry_valid_declarative_weight_plans() {
        for route in [crate::model::route(), crate::model::route_base()] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("flux3 route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn compiles_dit_q4_and_ae_conv2d_f32_floor() {
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::Diffusers,
                vec![hdr(
                    "model.embed_tokens.weight",
                    StoredDtype::BF16,
                    vec![151936, 2560],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![
                    hdr(
                        "double_blocks.0.img_attn.qkv.weight",
                        StoredDtype::U32,
                        vec![3072, 128],
                    ),
                    hdr(
                        "double_blocks.0.img_attn.qkv.scales",
                        StoredDtype::BF16,
                        vec![3072, 16],
                    ),
                    hdr(
                        "double_blocks.0.img_attn.qkv.biases",
                        StoredDtype::BF16,
                        vec![3072, 16],
                    ),
                    hdr(
                        "double_blocks.0.img_attn.norm.query_norm.scale",
                        StoredDtype::F32,
                        vec![128],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "autoencoder",
                SourceDialect::SingleFile,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::F32,
                    vec![512, 32, 3, 3],
                )],
            ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &flux3_weight_plan(crate::MODEL_ID),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("flux3 compiles header-only");
        let dit = compiled.component("transformer").expect("dit");
        assert_eq!(dit.effective_tier, PlannedQuantTier::Q4);
        let ae = compiled.component("autoencoder").expect("ae");
        assert_eq!(ae.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(ae.tensors[0].layout_transform, LayoutTransform::OihwToOhwi);
    }
}
