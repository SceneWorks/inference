//! Declarative [`WeightPlan`] for MLX Supra2-IMG (`supra2_img`; `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Three dense FP32 components:
//! - `text_encoder`: `google/flan-t5-base` (`model.safetensors`, dense F32 floor),
//! - `transformer`: converted Supra2-IMG 104M rectified-flow DiT (`SingleFile`, dense F32 floor),
//! - `vae`: `stabilityai/sd-vae-ft-mse` (`diffusion_pytorch_model.safetensors`, dense F32 floor +
//!   declarative legacy attention renames `query/key/value/proj_attn -> to_q/to_k/to_v/to_out.0` +
//!   MLX `OIHW -> OHWI`).

use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypePolicy, KeyMatcher, KeyRule,
    KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate,
    SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn text_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("supra2-flan-t5-base-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "supra2-flan-t5-f32-floor",
            "Supra2-IMG Flan-T5-Base text encoder runs dense FP32",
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
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("supra2-dit-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "supra2-dit-f32-floor",
            "Supra2-IMG DiT runs dense FP32",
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

fn vae_component() -> ComponentPlan {
    let key_rules = KeyRules {
        mapping_id: "supra2-sd-vae-ft-mse-mlx-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: None,
            rules: vec![
                KeyRule::ReplaceSegment {
                    from: ".attentions.0.query.".into(),
                    to: ".attentions.0.to_q.".into(),
                },
                KeyRule::ReplaceSegment {
                    from: ".attentions.0.key.".into(),
                    to: ".attentions.0.to_k.".into(),
                },
                KeyRule::ReplaceSegment {
                    from: ".attentions.0.value.".into(),
                    to: ".attentions.0.to_v.".into(),
                },
                KeyRule::ReplaceSegment {
                    from: ".attentions.0.proj_attn.".into(),
                    to: ".attentions.0.to_out.0.".into(),
                },
            ],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules,
        layout_rules: vec![LayoutRule {
            rule_id: "supra2-vae-conv2d-mlx-ohwi".into(),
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
            "supra2-vae-f32-floor",
            "Supra2-IMG SD-VAE-ft-MSE runs dense FP32",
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

/// Complete multi-component declarative [`WeightPlan`] attached to `supra2_img`.
pub fn supra2_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "supra2_img_mlx",
        vec![
            text_encoder_component(),
            transformer_component(),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for Flan-T5-Base (`text_encoder`).
pub fn supra2_text_encoder_plan() -> WeightPlan {
    WeightPlan::new("supra2_text_encoder_mlx", vec![text_encoder_component()])
}

/// Single-component declarative plan for Supra2-IMG DiT (`transformer`).
pub fn supra2_transformer_plan() -> WeightPlan {
    WeightPlan::new("supra2_transformer_mlx", vec![transformer_component()])
}

/// Single-component declarative plan for SD-VAE-ft-MSE (`vae`).
pub fn supra2_vae_plan() -> WeightPlan {
    WeightPlan::new("supra2_vae_mlx", vec![vae_component()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use mlx_gen::gen_core::weightsmeta::{Dtype as StoredDtype, SafetensorsTensorHeader};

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
        let route = crate::model::route_supra2();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("supra2 route weight plan");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn vae_plan_renames_legacy_attention_and_applies_mlx_conv2d() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "vae",
            SourceDialect::SingleFile,
            vec![
                hdr(
                    "decoder.mid_block.attentions.0.query.weight",
                    StoredDtype::F32,
                    vec![512, 512],
                ),
                hdr(
                    "decoder.mid_block.attentions.0.proj_attn.weight",
                    StoredDtype::F32,
                    vec![512, 512],
                ),
                hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::F32,
                    vec![512, 4, 3, 3],
                ),
            ],
        ));
        let compiled = compile_weight_plan(
            &supra2_vae_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .expect("supra2 vae compiles");
        let vae = compiled.component("vae").unwrap();
        assert!(vae
            .tensors
            .iter()
            .any(|t| t.logical_key == "decoder.mid_block.attentions.0.to_q.weight"));
        assert!(vae
            .tensors
            .iter()
            .any(|t| t.logical_key == "decoder.mid_block.attentions.0.to_out.0.weight"));
        let conv = vae
            .tensors
            .iter()
            .find(|t| t.logical_key == "decoder.conv_in.weight")
            .unwrap();
        assert_eq!(conv.layout_transform, LayoutTransform::OihwToOhwi);
    }
}
