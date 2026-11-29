//! Declarative [`WeightPlan`] for MLX SeedVR2 (`seedvr2`, `seedvr2_3b`, `seedvr2_7b`; `SW-6993`,
//! `WGT-1`, `REG-1`).
//!
//! SeedVR2 has no runtime text encoder and loads two raw single-file checkpoints:
//! - `transformer`: SeedVR2 3B (32-layer) or 7B (36-layer) spatiotemporal DiT (`SingleFile`,
//!   quantizable Q4/Q8 linears),
//! - `vae`: 3-D causal video VAE (`ema_vae_fp16.safetensors`, dense floor + MLX Conv3d
//!   `OIDHW -> ODHWI` and Conv2d `OIHW -> OHWI`).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher,
    KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate,
    SourceDialect, WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn transformer_component(blocks: usize) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("seedvr2-dit-mlx-v1"),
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
            prefix: "blocks.".into(),
            count: blocks,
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
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("seedvr2-causal-vae-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "seedvr2-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "seedvr2-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "seedvr2-vae-dense-floor",
            "SeedVR2 3D causal video VAE stays dense across Q4/Q8 DiT tiers",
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

/// Complete multi-component declarative [`WeightPlan`] attached to SeedVR2 [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn seedvr2_weight_plan(route_id: &'static str, blocks: usize) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![transformer_component(blocks), vae_component()],
    )
}

/// Single-component declarative plan for SeedVR2 DiT (`SingleFile`).
pub fn seedvr2_transformer_plan(blocks: usize) -> WeightPlan {
    WeightPlan::new(
        "seedvr2_transformer_mlx",
        vec![transformer_component(blocks)],
    )
}

/// Single-component declarative plan for SeedVR2 3-D causal VAE (`ema_vae_fp16.safetensors`).
pub fn seedvr2_vae_plan() -> WeightPlan {
    WeightPlan::new("seedvr2_vae_mlx", vec![vae_component()])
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
    fn all_seedvr2_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::registry::route_base(),
            crate::registry::route_3b(),
            crate::registry::route_7b(),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("seedvr2 route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn seedvr2_vae_stays_dense_with_conv3d_under_q4() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![hdr(
                    "blocks.0.attn.proj_qkv.vid.weight",
                    StoredDtype::BF16,
                    vec![7680, 2560],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::SingleFile,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::F16,
                    vec![512, 16, 3, 3, 3],
                )],
            ));
        let compiled = compile_weight_plan(
            &seedvr2_weight_plan("seedvr2_3b", 32),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("seedvr2 compiles under Q4");
        let vae = compiled.component("vae").unwrap();
        assert_eq!(vae.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(
            vae.tensors[0].layout_transform,
            LayoutTransform::OidhwToOdhwi
        );
    }
}
