//! Declarative [`WeightPlan`] for the MLX Ideogram 4 family (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers both `ideogram_4` (conditional + unconditional DiTs for asymmetric CFG) and
//! `ideogram_4_turbo` (single conditional DiT):
//! - `text_encoder`: Qwen3-VL-8B (`language_model.*`, with FP32 norm island `ideogram-te-norm-f32`),
//! - `transformer`: conditional Ideogram 4 DiT (`transformer/`),
//! - `unconditional_transformer`: unconditional DiT for `ideogram_4` (`unconditional_transformer/`),
//! - `vae`: FLUX.2 AutoencoderKL (`vae/`, dense floor + MLX `OIHW -> OHWI`).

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
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("ideogram-qwen3-vl-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "ideogram-te-norm-f32".into(),
                matcher: KeyMatcher::suffix("norm.weight"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::contains("embed_tokens"),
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

fn dit_component(component_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: Some(component_id.into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity(format!("ideogram-{component_id}-mlx-v1")),
        layout_rules: Vec::new(),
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
            count: 34,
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
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("ideogram-flux2-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "ideogram-vae-conv2d-mlx-ohwi".into(),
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
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ideogram-vae-dense-floor",
            "FLUX.2 AutoencoderKL stays dense on MLX",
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

/// Complete multi-component declarative [`WeightPlan`] attached to Ideogram 4 [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn ideogram_weight_plan(route_id: &'static str, turbo: bool) -> WeightPlan {
    let mut components = vec![text_encoder_component(), dit_component("transformer")];
    if !turbo {
        components.push(dit_component("unconditional_transformer"));
    }
    components.push(vae_component());
    WeightPlan::new(format!("{route_id}_mlx"), components)
}

/// Single-component declarative plan for `text_encoder/`.
pub fn ideogram_text_encoder_plan() -> WeightPlan {
    WeightPlan::new("ideogram_text_encoder_mlx", vec![text_encoder_component()])
}

/// Single-component declarative plan for `transformer/` or `unconditional_transformer/`.
pub fn ideogram_transformer_plan(component_id: &str) -> WeightPlan {
    WeightPlan::new(
        format!("ideogram_{component_id}_mlx"),
        vec![dit_component(component_id)],
    )
}

/// Single-component declarative plan for `vae/`.
pub fn ideogram_vae_plan() -> WeightPlan {
    WeightPlan::new("ideogram_vae_mlx", vec![vae_component()])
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
    fn quality_and_turbo_routes_carry_valid_weight_plans() {
        for (route, expected_components) in [
            (crate::model::route_quality(), 4),
            (crate::model::route_turbo(), 3),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("ideogram route weight plan");
            plan.validate_definition().unwrap();
            assert_eq!(plan.components.len(), expected_components);
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn text_encoder_preserves_f32_norm_island_under_bf16_q4() {
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "text_encoder",
            SourceDialect::SplitTier,
            vec![
                hdr(
                    "language_model.layers.0.self_attn.q_proj.weight",
                    StoredDtype::U32,
                    vec![4096, 512],
                ),
                hdr(
                    "language_model.layers.0.self_attn.q_proj.scales",
                    StoredDtype::BF16,
                    vec![4096, 64],
                ),
                hdr(
                    "language_model.layers.0.self_attn.q_proj.biases",
                    StoredDtype::BF16,
                    vec![4096, 64],
                ),
                hdr(
                    "language_model.layers.0.input_layernorm.weight",
                    StoredDtype::BF16,
                    vec![4096],
                ),
            ],
        ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &ideogram_text_encoder_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("ideogram text_encoder compiles");
        let norm = compiled
            .component("text_encoder")
            .expect("text_encoder")
            .tensors
            .iter()
            .find(|t| t.logical_key.ends_with("norm.weight"))
            .expect("norm tensor");
        assert_eq!(norm.planned_dtype, "f32");
    }
}
