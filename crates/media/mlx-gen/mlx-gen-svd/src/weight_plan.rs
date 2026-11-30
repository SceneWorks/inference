//! Declarative [`WeightPlan`] for MLX Stable Video Diffusion (`svd_xt`; `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Three Diffusers components (preferring `.fp16.safetensors` under FP16/BF16 request):
//! - `image_encoder`: CLIP-ViT-H/14 (`image_encoder/model*.safetensors`, dense F16/F32 + MLX
//!   `OIHW -> OHWI`),
//! - `unet`: `UNetSpatioTemporalConditionModel` (`unet/diffusion_pytorch_model*.safetensors`,
//!   dense F16/F32 + MLX `OIHW -> OHWI` and `OIDHW -> ODHWI`),
//! - `vae`: `AutoencoderKLTemporalDecoder` (`vae/diffusion_pytorch_model*.safetensors`, dense F32
//!   floor + MLX `OIHW -> OHWI` and `OIDHW -> ODHWI`).

use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn image_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "image_encoder".into(),
        required: true,
        subdir: Some("image_encoder".into()),
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("svd-clip-vit-h14-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "svd-clip-patch-conv2d-mlx-ohwi".into(),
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
            "svd-image-encoder-dense-floor",
            "SVD-XT CLIP-ViT-H/14 image encoder runs dense",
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

fn unet_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "unet".into(),
        required: true,
        subdir: Some("unet".into()),
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("svd-unet-spatiotemporal-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "svd-unet-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "svd-unet-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "svd-unet-dense-floor",
            "SVD-XT spatiotemporal UNet runs dense",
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
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("svd-temporal-vae-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "svd-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "svd-vae-conv2d-mlx-ohwi".into(),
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
            "svd-vae-f32-floor",
            "SVD-XT temporal VAE stays dense FP32",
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

/// Complete multi-component declarative [`WeightPlan`] attached to `svd_xt`.
pub fn svd_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "svd_xt_mlx",
        vec![image_encoder_component(), unet_component(), vae_component()],
    )
}

/// Single-component declarative plan for `image_encoder`, `unet`, or `vae`.
pub fn svd_component_plan(component_id: &str) -> WeightPlan {
    let comp = match component_id {
        "image_encoder" => image_encoder_component(),
        "unet" => unet_component(),
        _ => vae_component(),
    };
    WeightPlan::new(format!("svd_{component_id}_mlx"), vec![comp])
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
        let route = crate::model::route_svd();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("svd route weight plan");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn compiles_svd_spatiotemporal_conv_layouts_and_f32_vae() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "image_encoder",
                SourceDialect::SingleFile,
                vec![hdr(
                    "vision_model.embeddings.patch_embedding.weight",
                    StoredDtype::F16,
                    vec![1280, 3, 14, 14],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "unet",
                SourceDialect::SingleFile,
                vec![
                    hdr("conv_in.weight", StoredDtype::F16, vec![320, 8, 3, 3]),
                    hdr(
                        "down_blocks.0.resnets.0.time_res_block.conv1.weight",
                        StoredDtype::F16,
                        vec![320, 320, 3, 1, 1],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::SingleFile,
                vec![hdr(
                    "decoder.conv_out.weight",
                    StoredDtype::F32,
                    vec![3, 128, 3, 3],
                )],
            ));
        let compiled = compile_weight_plan(
            &svd_weight_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .expect("svd plan compiles");
        let unet = compiled.component("unet").unwrap();
        assert_eq!(
            unet.tensors[0].layout_transform,
            LayoutTransform::OihwToOhwi
        );
        assert_eq!(
            unet.tensors[1].layout_transform,
            LayoutTransform::OidhwToOdhwi
        );
        let vae = compiled.component("vae").unwrap();
        assert_eq!(vae.tensors[0].planned_dtype, "f32");
    }
}
