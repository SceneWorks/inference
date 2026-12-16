//! Declarative [`WeightPlan`] for Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`, SW-7278).
//!
//! Two dense BF16 components with explicit FP32 islands matching upstream
//! `KandinskyImageSRBakedTransformer3DModel._keep_in_fp32_modules`:
//! - `transformer`: baked 50-block 3D DiT (`time_embed_table`, `xattn_bias_table`,
//!   `out_layer.modulation`, and optional unbaked `visual_modulation` stay FP32; visual
//!   embeddings, self-attention, feed-forward, output projection, and `visual_modulation_table`
//!   stay BF16).
//! - `vae`: bundled 16-channel FLUX.1-schnell `AutoencoderKL` (`encoder.*` + `decoder.*`, dense
//!   BF16, `quant_conv` and `post_quant_conv` disabled).

use gen_core_kandinsky_imagesr::{NUM_VISUAL_BLOCKS, TRANSFORMER_SUBDIR, VAE_SUBDIR};
use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy, KeyExpectation,
    KeyMatcher, KeyRules, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan,
};

/// Declarative baked DiT transformer [`ComponentPlan`] for `kandinsky_imagesr_2`.
pub fn transformer_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: TRANSFORMER_SUBDIR.into(),
        required: true,
        subdir: Some(TRANSFORMER_SUBDIR.into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("kandinsky-imagesr-2-transformer-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "kandinsky-imagesr-time-embed-f32".into(),
                    matcher: KeyMatcher::exact("time_embed_table"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kandinsky-imagesr-xattn-bias-f32".into(),
                    matcher: KeyMatcher::contains("xattn_bias_table"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kandinsky-imagesr-out-modulation-f32".into(),
                    matcher: KeyMatcher::contains("out_layer.modulation"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kandinsky-imagesr-visual-modulation-f32".into(),
                    matcher: KeyMatcher::contains("visual_modulation.out_layer"),
                    dtype: PlannedDtype::F32,
                },
            ],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "kandinsky-imagesr-dense",
            "Kandinsky ImageSR 2.0 transformer runs dense without load-time quantization",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "visual_transformer_blocks.".into(),
            count: NUM_VISUAL_BLOCKS,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("time_embed_table"),
                KeyExpectation::required("visual_embeddings.in_layer.weight"),
                KeyExpectation::required("out_layer.out_layer.weight"),
            ],
            required_prefixes: vec!["visual_transformer_blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative FLUX 16-channel `AutoencoderKl2d` [`ComponentPlan`] for `kandinsky_imagesr_2`.
pub fn vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: VAE_SUBDIR.into(),
        required: true,
        subdir: Some(VAE_SUBDIR.into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("kandinsky-imagesr-2-vae-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "kandinsky-imagesr-vae-dense",
            "Kandinsky ImageSR 2.0 FLUX VAE runs dense without load-time quantization",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["encoder.".into(), "decoder.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Complete declarative [`WeightPlan`] for `kandinsky_imagesr_2` on MLX.
pub fn weight_plan() -> WeightPlan {
    WeightPlan::new(
        "kandinsky_imagesr_2_mlx",
        vec![transformer_component_plan(), vae_component_plan()],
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
        let route = crate::transform::route();
        let plan = route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("kandinsky_imagesr_2 route missing WeightPlan");
        plan.validate_definition().unwrap();
        mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
    }

    #[test]
    fn weight_plan_preserves_fp32_conditioning_and_modulation_islands() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::Diffusers,
                vec![
                    hdr("time_embed_table", StoredDtype::F32, vec![26, 512]),
                    hdr(
                        "visual_embeddings.in_layer.weight",
                        StoredDtype::BF16,
                        vec![2560, 64],
                    ),
                    hdr(
                        "visual_transformer_blocks.0.xattn_bias_table",
                        StoredDtype::F32,
                        vec![26, 2560],
                    ),
                    hdr(
                        "visual_transformer_blocks.0.visual_modulation_table",
                        StoredDtype::BF16,
                        vec![26, 15360],
                    ),
                    hdr(
                        "visual_transformer_blocks.0.self_attention.to_query.weight",
                        StoredDtype::BF16,
                        vec![2560, 2560],
                    ),
                    hdr(
                        "out_layer.modulation.out_layer.weight",
                        StoredDtype::F32,
                        vec![5120, 512],
                    ),
                    hdr(
                        "out_layer.out_layer.weight",
                        StoredDtype::BF16,
                        vec![64, 2560],
                    ),
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![
                    hdr(
                        "encoder.conv_in.weight",
                        StoredDtype::BF16,
                        vec![128, 3, 3, 3],
                    ),
                    hdr(
                        "decoder.conv_in.weight",
                        StoredDtype::BF16,
                        vec![512, 16, 3, 3],
                    ),
                ],
            ));

        let compiled = compile_weight_plan(
            &weight_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .unwrap();

        let tx = compiled.component("transformer").unwrap();
        let find_tx = |key: &str| tx.tensors.iter().find(|t| t.logical_key == key).unwrap();

        assert_eq!(find_tx("time_embed_table").planned_dtype, "f32");
        assert_eq!(
            find_tx("time_embed_table").dtype_island.as_deref(),
            Some("kandinsky-imagesr-time-embed-f32")
        );
        assert_eq!(
            find_tx("visual_transformer_blocks.0.xattn_bias_table").planned_dtype,
            "f32"
        );
        assert_eq!(
            find_tx("out_layer.modulation.out_layer.weight").planned_dtype,
            "f32"
        );
        assert_eq!(
            find_tx("visual_transformer_blocks.0.visual_modulation_table").planned_dtype,
            "bf16"
        );
        assert_eq!(
            find_tx("visual_transformer_blocks.0.self_attention.to_query.weight").planned_dtype,
            "bf16"
        );
        assert_eq!(compiled.component("vae").unwrap().tensors.len(), 2);
    }
}
