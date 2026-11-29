//! Declarative [`WeightPlan`] for MLX InstantID (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Composes the SDXL base backbone (FP16 under BF16 request + dense F32 VAE floor) with the
//! InstantID overlays:
//! - `identitynet`: SDXL ControlNet (FP16 + MLX `OIHW -> OHWI`),
//! - `ip_adapter`: converted FaceID resampler + cross-attention K/V (`ip-adapter.safetensors`, FP16).

use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn ip_adapter_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "ip_adapter".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile],
        key_rules: KeyRules::identity("instantid-ip-adapter-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "instantid-ip-adapter-dense-floor",
            "InstantID FaceID resampler and K/V projections stay dense FP16",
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

fn identitynet_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "identitynet".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("instantid-identitynet-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "instantid-identitynet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "instantid-identitynet-dense-floor",
            "InstantID IdentityNet ControlNet loads dense FP16 on MLX",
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

/// Complete multi-component declarative [`WeightPlan`] attached to InstantID's [`RouteRecord`](mlx_gen::gen_core::RouteRecord).
pub fn instantid_weight_plan() -> WeightPlan {
    let mut components = mlx_gen_sdxl::weight_plan::sdxl_weight_plan().components;
    components.push(identitynet_component());
    components.push(ip_adapter_component());
    WeightPlan::new("instantid_mlx", components)
}

/// Single-component declarative plan for `ip-adapter.safetensors`.
pub fn instantid_ip_adapter_plan() -> WeightPlan {
    WeightPlan::new("instantid_ip_adapter_mlx", vec![ip_adapter_component()])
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
    fn route_carries_valid_declarative_weight_plan_composing_sdxl() {
        let route = crate::registry::route_instantid();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("instantid route weight plan");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        let ids: Vec<&str> = plan
            .components
            .iter()
            .map(|c| c.component_id.as_str())
            .collect();
        assert!(ids.contains(&"unet"));
        assert!(ids.contains(&"vae"));
        assert!(ids.contains(&"identitynet"));
        assert!(ids.contains(&"ip_adapter"));
    }

    #[test]
    fn ip_adapter_compiles_fp16_header_only() {
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "ip_adapter",
            SourceDialect::SingleFile,
            vec![
                hdr(
                    "image_proj.proj.0.weight",
                    StoredDtype::F16,
                    vec![2048, 512],
                ),
                hdr(
                    "ip_adapter.1.to_k_ip.weight",
                    StoredDtype::F16,
                    vec![640, 2048],
                ),
            ],
        ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &instantid_ip_adapter_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .expect("ip_adapter compiles");
        assert_eq!(
            compiled.component("ip_adapter").unwrap().tensors[0].planned_dtype,
            "f16"
        );
    }
}
