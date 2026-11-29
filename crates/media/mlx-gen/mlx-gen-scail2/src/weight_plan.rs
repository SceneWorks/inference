//! Declarative [`WeightPlan`] for SCAIL-2 (`scail2_14b`, `mlx-gen-scail2`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Composes Wan 2.1 z16 VAE (dense `F32` island, MLX Conv3d/Conv2d), UMT5-XXL text encoder,
//! OpenCLIP vision encoder, and the 40-block SCAIL-2 I2V DiT across `.pth`, `SingleFile`,
//! `SplitTier`, and `Diffusers` dialects.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan,
};

/// Declarative SCAIL-2 40-block DiT [`ComponentPlan`].
pub fn scail2_dit_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::Pth,
        ],
        key_rules: KeyRules::identity("scail2-14b-dit-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "scail2-dit-norm-f32".into(),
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
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative SCAIL-2 OpenCLIP vision encoder [`ComponentPlan`] (dense floor).
pub fn scail2_clip_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "clip".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::Pth,
        ],
        key_rules: KeyRules::identity("scail2-clip-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "scail2-clip-dense",
            "SCAIL-2 OpenCLIP reference image encoder stays dense across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative SCAIL-2 [`WeightPlan`] attached to `pipeline::route_scail2()` (`REG-1`).
pub fn scail2_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "scail2_14b_mlx",
        vec![
            scail2_dit_component_plan(),
            mlx_gen_wan::weight_plan::wan_text_encoder_component_plan(),
            scail2_clip_component_plan(),
            mlx_gen_wan::weight_plan::wan_vae_component_plan("scail2-wan-vae-z16-mlx-v1"),
        ],
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn scail2_route_carries_valid_declarative_weight_plan() {
        let route = crate::pipeline::route_scail2();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("scail2 route carries WeightPlan");
        assert_eq!(plan.plan_id, "scail2_14b_mlx");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn scail2_route_alias_table_preserves_native_self_attn_q() {
        let route = crate::pipeline::route_scail2();
        let routing = route
            .structure
            .adapters
            .routing
            .as_ref()
            .expect("scail2 mlx route declares canonical adapter routing");
        let empty = std::collections::BTreeMap::new();
        assert_eq!(
            routing
                .alias_table
                .resolve_stem("diffusion_model.blocks.0.self_attn.q", &empty)
                .single_module(),
            Some("blocks.0.self_attn.q")
        );
        assert_eq!(
            routing
                .alias_table
                .resolve_stem("diffusion_model.blocks.0.ffn.0", &empty)
                .single_module(),
            Some("blocks.0.ffn.0")
        );
    }
}
