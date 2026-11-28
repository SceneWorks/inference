//! Declarative [`WeightPlan`] for Kolors (`mlx-gen-kolors`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Composes:
//! - Shared SDXL U-Net (`F16` under `Precision::Bf16`, MLX Conv2d `OihwToOhwi`) and dense `F32`
//!   SDXL VAE via `mlx_gen_sdxl::weight_plan`.
//! - ChatGLM3-6B text encoder (`text_encoder/`, 28 layers, `F16` under `Precision::Bf16`,
//!   Diffusers + SplitTier + ShardedSafetensors).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher,
    KeyRules, PlannedDtype, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
};

/// Declarative ChatGLM3-6B text-encoder [`ComponentPlan`] for Kolors (`F16` under
/// `Precision::Bf16`).
pub fn kolors_chatglm_component_plan(dtype: PlannedDtype) -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("kolors-chatglm3-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("embedding"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer.encoder.layers.".into(),
            count: 28,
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

/// Full declarative Kolors [`WeightPlan`] attached to `registry::route()` (`REG-1`).
pub fn kolors_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "kolors_mlx",
        vec![
            mlx_gen_sdxl::weight_plan::sdxl_unet_component_plan(PlannedDtype::F16),
            kolors_chatglm_component_plan(PlannedDtype::F16),
            mlx_gen_sdxl::weight_plan::sdxl_vae_component_plan(PlannedDtype::F32),
        ],
    )
}

/// Single-component ChatGLM3 plan for lifecycle execution.
pub fn chatglm_plan(dtype: PlannedDtype) -> WeightPlan {
    WeightPlan::new(
        "kolors_chatglm3_mlx",
        vec![kolors_chatglm_component_plan(dtype)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, LayoutTransform,
        WeightPlanBackend, WeightPlanCompileTarget,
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
    fn kolors_route_carries_valid_declarative_weight_plan() {
        let route = crate::registry::route();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("kolors route carries WeightPlan");
        assert_eq!(plan.plan_id, "kolors_mlx");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn kolors_compiles_f16_unet_and_chatglm_with_f32_vae_floor() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "unet",
                SourceDialect::Diffusers,
                vec![
                    hdr("conv_in.weight", StoredDtype::F16, vec![320, 4, 3, 3]),
                    hdr("conv_out.weight", StoredDtype::F16, vec![4, 320, 3, 3]),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::ShardedSafetensors,
                vec![hdr(
                    "transformer.encoder.layers.0.self_attention.query_key_value.weight",
                    StoredDtype::F16,
                    vec![192, 64],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![
                    hdr(
                        "decoder.conv_in.weight",
                        StoredDtype::F16,
                        vec![512, 4, 3, 3],
                    ),
                    hdr(
                        "decoder.conv_out.weight",
                        StoredDtype::F16,
                        vec![3, 128, 3, 3],
                    ),
                ],
            ));
        let compiled = compile_weight_plan(
            &kolors_weight_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            compiled.component("unet").unwrap().tensors[0].planned_dtype,
            "f16"
        );
        assert_eq!(
            compiled.component("unet").unwrap().tensors[0].layout_transform,
            LayoutTransform::OihwToOhwi
        );
        assert_eq!(
            compiled.component("text_encoder").unwrap().tensors[0].planned_dtype,
            "f16"
        );
        assert_eq!(
            compiled.component("vae").unwrap().tensors[0].planned_dtype,
            "f32"
        );
    }
}
