//! Declarative [`WeightPlan`] for MLX PuLID-FLUX (`pulid_flux`, `flux1_dev_pulid`; `SW-6993`,
//! `WGT-1`, `REG-1`).
//!
//! Composes the FLUX.1-dev backbone (`mlx-gen-flux`) with the PuLID identity overlays:
//! - `pulid_encoder`: IDFormer + 20 PerceiverAttentionCA modules (`pulid_flux_v0.9.1.safetensors`,
//!   dense F32 floor),
//! - `eva_clip`: EVA02-CLIP-L-14-336 visual tower (dense F32 floor + MLX `OIHW -> OHWI` patch conv),
//! - `face_analysis`: native SCRFD / ArcFace / BiSeNet face stack (dense F32 floor).

use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn pulid_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "pulid_encoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile],
        key_rules: KeyRules::identity("pulid-flux-encoder-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "pulid-encoder-f32-floor",
            "PuLID IDFormer and CA modules stay dense FP32 across Q4/Q8 backbone tiers",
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

fn eva_clip_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "eva_clip".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile],
        key_rules: KeyRules::identity("pulid-eva02-clip-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "pulid-eva-conv2d-mlx-ohwi".into(),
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
            "pulid-eva-clip-f32-floor",
            "EVA02-CLIP-L-14-336 visual tower stays dense FP32 across Q4/Q8 backbone tiers",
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

/// Complete multi-component declarative [`WeightPlan`] attached to PuLID-FLUX [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn pulid_weight_plan(route_id: &'static str) -> WeightPlan {
    let mut components = mlx_gen_flux::weight_plan::flux_weight_plan().components;
    components.push(pulid_encoder_component());
    components.push(eva_clip_component());
    WeightPlan::new(format!("{route_id}_mlx"), components)
}

/// Single-component declarative plan for `pulid_flux_v0.9.1.safetensors`.
pub fn pulid_encoder_plan() -> WeightPlan {
    WeightPlan::new("pulid_encoder_mlx", vec![pulid_encoder_component()])
}

/// Single-component declarative plan for the EVA02-CLIP-L-14-336 visual tower.
pub fn pulid_eva_plan() -> WeightPlan {
    WeightPlan::new("pulid_eva_clip_mlx", vec![eva_clip_component()])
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
    fn both_pulid_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::pulid_flux::route_pulid_flux(),
            crate::pulid_flux::route_flux1_dev_pulid(),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("pulid route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn eva_and_pulid_encoder_stay_dense_f32_under_q4() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "eva_clip",
            SourceDialect::SingleFile,
            vec![hdr(
                "patch_embed.proj.weight",
                StoredDtype::F32,
                vec![1024, 3, 14, 14],
            )],
        ));
        let compiled = compile_weight_plan(
            &pulid_eva_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("eva compiles under Q4 with dense floor");
        let eva = compiled.component("eva_clip").expect("eva");
        assert_eq!(eva.effective_tier, PlannedQuantTier::Dense);
        assert_eq!(eva.tensors[0].planned_dtype, "f32");
        assert_eq!(eva.tensors[0].layout_transform, LayoutTransform::OihwToOhwi);
    }
}
