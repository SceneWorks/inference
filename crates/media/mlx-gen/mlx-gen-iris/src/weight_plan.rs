//! Declarative [`WeightPlan`] for Iris-3B (`iris_3b`, `iris_3b_depth`, `iris_3b_restore`;
//! `mlx-gen-iris`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Pixel-space patch DiT + PiT pixel head (no VAE) with:
//! - Explicit **F32 norm dtype island** (`iris-norm-f32`) across RMSNorm/LayerNorm weights.
//! - Rung-4 streamable `BlockLayout::IndexedBlocks` (`blocks.*`).
//! - `SplitTier` (`config.json` `group_size`) + `Diffusers` + `SingleFile` + `ShardedSafetensors`.
//! - Dense-only plans for `iris_3b_depth` and `iris_3b_restore`.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan,
};

const IRIS_DIT_BLOCKS: usize = 28;

/// Declarative Iris-3B pixel-space DiT [`ComponentPlan`].
pub fn iris_dit_component_plan(quantizable: bool, mapping_id: &str) -> ComponentPlan {
    let quant_predicate = if quantizable {
        QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("patch_embed"),
                KeyMatcher::contains("final_layer"),
                KeyMatcher::contains("pixel_head"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        }
    } else {
        QuantPredicate::disabled()
    };
    let tier = if quantizable {
        ComponentTier::follow_selected()
    } else {
        ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "iris-aux-dense",
            "Iris depth/restoration routes run dense without load-time quantization",
        )
    };
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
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
                island_id: "iris-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate,
        tier,
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: IRIS_DIT_BLOCKS,
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Qwen3-VL-4B text-encoder [`ComponentPlan`] for `iris_3b`.
pub fn iris_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("iris-qwen3-vl-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "iris-te-norm-f32".into(),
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
                KeyMatcher::contains("embed_tokens"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "model.layers.".into(),
            count: 36,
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

/// Full declarative `iris_3b` [`WeightPlan`] (`REG-1`).
pub fn iris_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "iris_3b_mlx",
        vec![
            iris_dit_component_plan(true, "iris-3b-dit-mlx-v1"),
            iris_text_encoder_component_plan(),
        ],
    )
}

/// Full declarative `iris_3b_depth` [`WeightPlan`] (`REG-1`).
pub fn iris_depth_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "iris_3b_depth_mlx",
        vec![iris_dit_component_plan(false, "iris-3b-depth-dit-mlx-v1")],
    )
}

/// Full declarative `iris_3b_restore` [`WeightPlan`] (`REG-1`).
pub fn iris_restore_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "iris_3b_restore_mlx",
        vec![iris_dit_component_plan(false, "iris-3b-restore-dit-mlx-v1")],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanBackend,
        WeightPlanCompileTarget,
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
    fn all_iris_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route(),
            crate::model::route_depth(),
            crate::model::route_restore(),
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
    fn iris_preserves_f32_norm_island_under_q4_and_bf16() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::SingleFile,
            vec![
                hdr("blocks.0.attn.qkv.weight", StoredDtype::BF16, vec![192, 64]),
                hdr("blocks.0.norm1.weight", StoredDtype::BF16, vec![64]),
            ],
        ));
        let plan = WeightPlan::new(
            "iris_dit_only",
            vec![iris_dit_component_plan(true, "iris-3b-dit-mlx-v1")],
        );
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        let norm = compiled
            .component("transformer")
            .unwrap()
            .tensors
            .iter()
            .find(|t| t.logical_key == "blocks.0.norm1.weight")
            .unwrap();
        assert_eq!(norm.planned_dtype, "f32");
        assert_eq!(norm.dtype_island.as_deref(), Some("iris-norm-f32"));
    }
}
