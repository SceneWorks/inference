//! Declarative [`WeightPlan`] for MLX SenseNova-U1 8B-MoT (`sensenova_u1_8b`,
//! `sensenova_u1_8b_fast`; `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Unified flat-sharded Mixture-of-Transformers (42 dual-path Qwen3 layers + vision patch convs
//! + pixel-space flow-matching head, no separate VAE or text encoder).

use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
use mlx_gen::gen_core::weight_plan::{
    compile_weight_plan, AlignmentFallback, BlockLayout, ComponentHeaderInventory, ComponentPlan,
    ComponentTier, DtypeIsland, DtypePolicy, HeaderInventory, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend, WeightPlanCompileTarget, WeightPlanReceipt,
};

fn mot_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "sensenova_mot".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::Diffusers,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sensenova-u1-8b-mot-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sensenova-vision-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "sensenova-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::contains("embed_tokens"),
                KeyMatcher::contains("vision_model"),
                KeyMatcher::suffix(".bias"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "language_model.model.layers.".into(),
            count: 42,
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

/// Complete declarative [`WeightPlan`] attached to SenseNova-U1 [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn sensenova_weight_plan(route_id: &'static str) -> WeightPlan {
    WeightPlan::new(format!("{route_id}_mlx"), vec![mot_component()])
}

/// Header-only preflight for an explicit list of SenseNova base shards (when a distill companion
/// file lives alongside base shards and must be excluded from the base inventory).
pub(crate) fn preflight_sensenova_shards(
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
        SourceDialect::SingleFile
    };
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "sensenova_mot",
        dialect,
        headers,
    ));
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let compiled = compile_weight_plan(
        &sensenova_weight_plan(crate::MODEL_ID),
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
    use mlx_gen::gen_core::weight_plan::PlannedQuantTier;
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
    fn quality_and_fast_routes_carry_valid_declarative_weight_plans() {
        for route in [crate::model::route_quality(), crate::model::route_fast()] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("sensenova route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn compiles_split_tier_dual_path_mot_with_vision_conv2d_and_f32_norms() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "sensenova_mot",
            SourceDialect::SplitTier,
            vec![
                hdr(
                    "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight",
                    StoredDtype::U32,
                    vec![4096, 512],
                ),
                hdr(
                    "language_model.model.layers.0.self_attn.q_proj_mot_gen.scales",
                    StoredDtype::BF16,
                    vec![4096, 64],
                ),
                hdr(
                    "language_model.model.layers.0.self_attn.q_proj_mot_gen.biases",
                    StoredDtype::BF16,
                    vec![4096, 64],
                ),
                hdr(
                    "language_model.model.layers.0.input_layernorm_mot_gen.weight",
                    StoredDtype::BF16,
                    vec![4096],
                ),
                hdr(
                    "vision_model.patch_embedding.weight",
                    StoredDtype::BF16,
                    vec![1024, 3, 16, 16],
                ),
            ],
        ));
        let compiled = compile_weight_plan(
            &sensenova_weight_plan(crate::MODEL_ID),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("sensenova compiles under Q4");
        let mot = compiled.component("sensenova_mot").unwrap();
        assert_eq!(mot.effective_tier, PlannedQuantTier::Q4);
        let norm = mot
            .tensors
            .iter()
            .find(|t| t.logical_key.ends_with("input_layernorm_mot_gen.weight"))
            .unwrap();
        assert_eq!(norm.planned_dtype, "f32");
        let vis = mot
            .tensors
            .iter()
            .find(|t| t.logical_key == "vision_model.patch_embedding.weight")
            .unwrap();
        assert_eq!(vis.layout_transform, LayoutTransform::OihwToOhwi);
    }
}
