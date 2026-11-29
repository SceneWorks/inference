//! Declarative [`WeightPlan`] for Stable Video Diffusion XT (`candle-gen-svd`, `SW-6993`, `WGT-1`,
//! `REG-1`).

use candle_gen::gen_core::weight_plan::{
    BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn svd_unet_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "unet".into(),
        required: true,
        subdir: Some("unet".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("svd-unet-3d-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "svd-unet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "svd-unet-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "svd-unet-dense-floor",
            "SVD-XT spatio-temporal UNet executes dense",
        ),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["down_blocks".into(), "mid_block".into(), "up_blocks".into()],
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

pub fn svd_image_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "image_encoder".into(),
        required: true,
        subdir: Some("image_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("svd-clip-image-encoder-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "svd-image-encoder-dense-floor",
            "SVD-XT CLIP vision encoder executes dense",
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

pub fn svd_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("svd-temporal-vae-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "svd-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "svd-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "svd-vae-f32-dense-floor",
            "SVD-XT temporal VAE executes dense in f32",
        ),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["encoder".into(), "decoder".into()],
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

pub fn svd_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "svd_xt_candle",
        vec![
            svd_unet_component_plan(),
            svd_image_encoder_component_plan(),
            svd_vae_component_plan(),
        ],
    )
}

pub fn component_load_plan(sub: &str) -> WeightPlan {
    let comp = match sub {
        "image_encoder" => svd_image_encoder_component_plan(),
        "vae" => svd_vae_component_plan(),
        _ => svd_unet_component_plan(),
    };
    WeightPlan::new(format!("svd_{sub}_candle"), vec![comp])
}

pub fn compile_svd_component(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    candle_gen::weight_plan::compile_candle_component_source(
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use candle_gen::gen_core::weight_plan::{
        KeyExpectation, RecordingLifecycleHooks, WeightLifecycleStage,
    };

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, usize)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in tensors {
            let end = offset + byte_len;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.resize(out.len() + offset, 0);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn svd_route_carries_valid_weight_plan_and_compiles_headers() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("diffusion_pytorch_model.fp16.safetensors");
        write_safetensors(
            &file,
            &[("conv_in.weight", "F16", vec![320, 8, 3, 3], 320 * 8 * 9 * 2)],
        );
        let mut unet = svd_unet_component_plan();
        unet.expectations.required_keys =
            vec![KeyExpectation::required("conv_in.weight").with_rank(4)];
        let plan = WeightPlan::new("svd_unet_strict", vec![unet]);
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_svd_component(
            &plan,
            "unet",
            &WeightsSource::File(file),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap();
        assert_eq!(
            hooks.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );
        assert_eq!(compiled.receipt.components[0].layout_transforms_applied, 0);
    }
}
