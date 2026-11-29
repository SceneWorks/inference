//! Declarative [`WeightPlan`] for Candle Stable Diffusion 3.5 (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! SD3.5 (Large, Large Turbo, Medium) pairs a Diffusers/SplitTier MMDiT(-X) (`transformer/`),
//! CLIP-L (`text_encoder/`), OpenCLIP bigG (`text_encoder_2/`), T5-XXL (`text_encoder_3/`),
//! and a 16-channel VAE (`vae/`, dense in Candle OIHW layout).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn sd3_transformer_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sd3-mmdit-candle-v1"),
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
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: 38,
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

pub fn sd3_text_encoder_component_plan(component_id: &str, rule_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: Some(component_id.into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity(rule_id),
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

pub fn sd3_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sd3-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sd3-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "sd3-vae-dense-floor",
            "SD3.5 16-channel VAE runs dense across all MMDiT tiers",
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

pub fn sd3_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            sd3_transformer_component_plan(),
            sd3_text_encoder_component_plan("text_encoder", "sd3-clip-l-candle-v1"),
            sd3_text_encoder_component_plan("text_encoder_2", "sd3-clip-g-candle-v1"),
            sd3_text_encoder_component_plan("text_encoder_3", "sd3-t5-xxl-candle-v1"),
            sd3_vae_component_plan(),
        ],
    )
}

pub fn component_load_plan(sub: &str) -> WeightPlan {
    let comp = match sub {
        "transformer" => sd3_transformer_component_plan(),
        "vae" => sd3_vae_component_plan(),
        "text_encoder" => sd3_text_encoder_component_plan("text_encoder", "sd3-clip-l-candle-v1"),
        "text_encoder_2" => {
            sd3_text_encoder_component_plan("text_encoder_2", "sd3-clip-g-candle-v1")
        }
        "text_encoder_3" => {
            sd3_text_encoder_component_plan("text_encoder_3", "sd3-t5-xxl-candle-v1")
        }
        other => sd3_text_encoder_component_plan(other, "sd3-component-candle-v1"),
    };
    WeightPlan::new(format!("sd3_{sub}_candle"), vec![comp])
}

pub fn compile_sd3_component(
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
    fn all_sd3_routes_carry_valid_weight_plans_and_enforce_vae_dense_floor() {
        let reg = crate::register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new())
            .build()
            .unwrap();
        assert_eq!(reg.route_records().len(), 3);
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }

        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "vae",
            SourceDialect::Diffusers,
            vec![SafetensorsTensorHeader {
                name: "decoder.conv_in.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![512, 16, 3, 3],
                data_bytes: 512 * 16 * 3 * 3 * 2,
            }],
        ));
        let compiled = compile_weight_plan(
            &component_load_plan("vae"),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Dense
        );
        assert_eq!(compiled.receipt.components[0].layout_transforms_applied, 0);
        assert_eq!(
            compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("sd3-vae-dense-floor")
        );
    }
}
