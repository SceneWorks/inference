//! Declarative [`WeightPlan`] for Kandinsky ImageSR 2.0 on Candle (`SW-7279`).
//!
//! Explicitly encodes the upstream `_keep_in_fp32_modules` dtype islands
//! (`time_embed_table`, `*.xattn_bias_table`, `out_layer.modulation.*`, and unbaked
//! `*.visual_modulation.*`) alongside the bundled FLUX.1 16-channel VAE component.

use candle_gen::gen_core::weight_plan::{
    BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, PlannedDtype, QuantPredicate, SourceDialect, WeightExpectation,
    WeightLifecycleHooks, WeightPlan,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Declarative [`ComponentPlan`] for `KandinskyImageSRBakedTransformer3DModel`.
pub fn kandinsky_transformer_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("kandinsky-imagesr-2-transformer-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "kandinsky-time-embed-f32".into(),
                    matcher: KeyMatcher::exact("time_embed_table"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kandinsky-xattn-bias-f32".into(),
                    matcher: KeyMatcher::suffix(".xattn_bias_table"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kandinsky-out-modulation-f32".into(),
                    matcher: KeyMatcher::prefix("out_layer.modulation."),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "kandinsky-visual-modulation-f32".into(),
                    matcher: KeyMatcher::contains(".visual_modulation."),
                    dtype: PlannedDtype::F32,
                },
            ],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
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

/// Declarative [`ComponentPlan`] for the bundled FLUX.1 16-channel `AutoencoderKL`.
pub fn kandinsky_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("kandinsky-imagesr-2-vae-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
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

/// Complete declarative [`WeightPlan`] for Candle Kandinsky ImageSR 2.0.
pub fn kandinsky_imagesr_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "kandinsky_imagesr_2_candle",
        vec![
            kandinsky_transformer_component_plan(),
            kandinsky_vae_component_plan(),
        ],
    )
}

/// Compile one component source against [`kandinsky_imagesr_weight_plan`].
pub fn compile_kandinsky_component(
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
    use super::*;
    use candle_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use candle_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanBackend,
        WeightPlanCompileTarget,
    };
    use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

    #[test]
    fn weight_plan_validates_and_enforces_fp32_islands() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }

        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::Diffusers,
                vec![
                    SafetensorsTensorHeader {
                        name: "time_embed_table".into(),
                        dtype: Dtype::F32,
                        shape: vec![26, 512],
                        data_bytes: 26 * 512 * 4,
                    },
                    SafetensorsTensorHeader {
                        name: "visual_transformer_blocks.0.xattn_bias_table".into(),
                        dtype: Dtype::F32,
                        shape: vec![26, 2560],
                        data_bytes: 26 * 2560 * 4,
                    },
                    SafetensorsTensorHeader {
                        name: "out_layer.modulation.out_layer.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![5120, 512],
                        data_bytes: 5120 * 512 * 4,
                    },
                    SafetensorsTensorHeader {
                        name: "visual_transformer_blocks.0.visual_modulation.out_layer.weight"
                            .into(),
                        dtype: Dtype::F32,
                        shape: vec![23040, 512],
                        data_bytes: 23040 * 512 * 4,
                    },
                    SafetensorsTensorHeader {
                        name: "visual_transformer_blocks.0.self_attention.to_query.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2560, 2560],
                        data_bytes: 2560 * 2560 * 2,
                    },
                ],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![SafetensorsTensorHeader {
                    name: "encoder.conv_in.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![128, 3, 3, 3],
                    data_bytes: 128 * 3 * 3 * 3 * 2,
                }],
            ));

        let compiled = compile_weight_plan(
            &kandinsky_imagesr_weight_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();

        let tf = compiled.component("transformer").unwrap();
        for (key, expected_dtype, expected_island) in [
            ("time_embed_table", "f32", Some("kandinsky-time-embed-f32")),
            (
                "visual_transformer_blocks.0.xattn_bias_table",
                "f32",
                Some("kandinsky-xattn-bias-f32"),
            ),
            (
                "out_layer.modulation.out_layer.weight",
                "f32",
                Some("kandinsky-out-modulation-f32"),
            ),
            (
                "visual_transformer_blocks.0.visual_modulation.out_layer.weight",
                "f32",
                Some("kandinsky-visual-modulation-f32"),
            ),
            (
                "visual_transformer_blocks.0.self_attention.to_query.weight",
                "bf16",
                None,
            ),
        ] {
            let tensor = tf
                .tensors
                .iter()
                .find(|t| t.logical_key == key)
                .unwrap_or_else(|| panic!("missing compiled tensor {key}"));
            assert_eq!(tensor.planned_dtype, expected_dtype, "{key}");
            assert_eq!(tensor.dtype_island.as_deref(), expected_island, "{key}");
        }
    }
}
