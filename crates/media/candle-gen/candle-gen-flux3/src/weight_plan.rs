//! Declarative [`WeightPlan`] for FLUX.3 (`candle-gen-flux3`, `SW-6993`, `WGT-1`, `REG-1`).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn flux3_dit_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("flux3-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux3-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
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

pub fn flux3_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux3-qwen3-vl-te-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux3-te-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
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

pub fn flux3_autoencoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "autoencoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity("flux3-autoencoder-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "flux3-ae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "flux3-ae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "flux3-ae-f32-dense-floor",
            "FLUX.3 autoencoder runs dense in f32 (NCHW on Candle)",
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

pub fn flux3_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            flux3_dit_component_plan(),
            flux3_text_encoder_component_plan(),
            flux3_autoencoder_component_plan(),
        ],
    )
}

pub fn dit_load_plan() -> WeightPlan {
    WeightPlan::new("flux3_dit_candle", vec![flux3_dit_component_plan()])
}

pub fn autoencoder_load_plan() -> WeightPlan {
    WeightPlan::new(
        "flux3_autoencoder_candle",
        vec![flux3_autoencoder_component_plan()],
    )
}

pub fn compile_flux3_component(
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
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

    #[test]
    fn all_flux3_routes_carry_valid_weight_plans_and_preserve_oihw() {
        for reg in [
            crate::provider_registry().unwrap(),
            crate::register_cuda_descriptor_providers(
                candle_gen::gen_core::ProviderRegistryBuilder::new(),
            )
            .build()
            .unwrap(),
        ] {
            for route in reg.route_records() {
                let plan = route.structure.weight_plan.plan.as_ref().unwrap();
                plan.validate_definition().unwrap();
                candle_gen::gen_core::verify_route_conformance(route).unwrap();
            }
        }
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "autoencoder",
            SourceDialect::SingleFile,
            vec![SafetensorsTensorHeader {
                name: "decoder.conv_in.weight".into(),
                dtype: Dtype::F32,
                shape: vec![16, 16, 3, 3],
                data_bytes: 16 * 16 * 9 * 4,
            }],
        ));
        let compiled = compile_weight_plan(
            &autoencoder_load_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(compiled.receipt.components[0].layout_transforms_applied, 0);
        assert_eq!(
            compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("flux3-ae-f32-dense-floor")
        );
    }

    #[test]
    fn real_flux3_publisher_nvfp4_and_fp8r_checkpoint_headers_compile_cleanly() {
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../../contracts/gen-core-flux3/tests/fixtures/flux3-real-checkpoints/headers.json",
        );
        let raw: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&fixture_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", fixture_path.display())),
        )
        .expect("parse flux3 real checkpoints headers.json");

        let parse_headers = |section: &str| -> Vec<SafetensorsTensorHeader> {
            raw["base"][section]
                .as_array()
                .unwrap_or_else(|| panic!("base.{section} array"))
                .iter()
                .map(|entry| {
                    let arr = entry.as_array().expect("header tuple [name, dtype, shape]");
                    let name = arr[0].as_str().expect("tensor name").to_owned();
                    let dtype_str = arr[1].as_str().expect("tensor dtype");
                    let dtype = match dtype_str {
                        "BF16" => Dtype::BF16,
                        "F32" => Dtype::F32,
                        "F16" => Dtype::F16,
                        "F8_E4M3" => Dtype::F8_E4M3,
                        "F8_E5M2" => Dtype::F8_E5M2,
                        "U8" => Dtype::U8,
                        other => panic!("unexpected dtype {other} in fixture"),
                    };
                    let shape: Vec<usize> = arr[2]
                        .as_array()
                        .expect("shape array")
                        .iter()
                        .map(|d| d.as_u64().expect("dim") as usize)
                        .collect();
                    let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
                    SafetensorsTensorHeader {
                        name,
                        dtype,
                        shape,
                        data_bytes: elems * (dtype.size() as u64),
                    }
                })
                .collect()
        };

        // 1. Official BFL publisher NVFP4 (`base.nvfp4`): 198 rank-2 U8 weights paired with
        //    F8_E4M3 `.weight_scale` + F32 `.weight_scale_2` + F32 `.input_scale`, zero
        //    `.comfy_quant` / `_quantization_metadata`.
        let nvfp4_headers = parse_headers("nvfp4");
        let expected_nvfp4_weights = nvfp4_headers
            .iter()
            .filter(|h| h.dtype == Dtype::U8)
            .count();
        assert_eq!(expected_nvfp4_weights, 198);

        let nvfp4_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                nvfp4_headers,
            ));
        let nvfp4_compiled = compile_weight_plan(
            &dit_load_plan(),
            &nvfp4_inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .expect("real BFL FLUX.3 base.nvfp4 checkpoint headers must compile cleanly");
        let dit = nvfp4_compiled.component("transformer").unwrap();
        let nvfp4_planned: Vec<_> = dit
            .tensors
            .iter()
            .filter(|t| t.codec_id == "nvfp4-v1")
            .collect();
        assert_eq!(nvfp4_planned.len(), expected_nvfp4_weights);
        let sample = nvfp4_planned
            .iter()
            .find(|t| t.logical_key == "content_mode_blocks.image.1.attn_out.weight")
            .expect("sample nvfp4 layer");
        assert_eq!(sample.logical_shape, vec![3072, 3072]);

        // 2. Official BFL publisher FP8 rowwise (`base.fp8r`) also compiles cleanly.
        let fp8r_headers = parse_headers("fp8r");
        let fp8r_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                fp8r_headers,
            ));
        let fp8r_compiled = compile_weight_plan(
            &dit_load_plan(),
            &fp8r_inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .expect("real BFL FLUX.3 base.fp8r checkpoint headers must compile cleanly");
        assert!(
            fp8r_compiled
                .component("transformer")
                .unwrap()
                .tensors
                .len()
                > 100
        );
    }
}
