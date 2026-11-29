//! Declarative [`WeightPlan`] for Candle Supra2-IMG (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Supra2-IMG loads a converted dense f32 denoiser bundle (`denoiser.safetensors`), a pinned
//! Flan-T5-Base text encoder (`text_encoder`), and SD VAE ft-MSE (`vae`, dense f32 in Candle OIHW).

use candle_gen::gen_core::weight_plan::{
    BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn supra2_denoiser_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "denoiser".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity("supra2-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "supra2-dit-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "supra2-dit-f32-dense-floor",
            "Supra2-IMG denoiser runs dense in f32",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: 12,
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

pub fn supra2_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("supra2-flan-t5-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "supra2-t5-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "supra2-t5-dense-floor",
            "Supra2-IMG Flan-T5-Base encoder runs dense in f32",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: 12,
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

pub fn supra2_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile, SourceDialect::Diffusers],
        key_rules: KeyRules::identity("supra2-sd-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "supra2-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "supra2-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "supra2-vae-dense-floor",
            "Supra2-IMG SD VAE ft-MSE runs dense in f32",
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

pub fn supra2_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "supra2_img_candle",
        vec![
            supra2_denoiser_component_plan(),
            supra2_text_encoder_component_plan(),
            supra2_vae_component_plan(),
        ],
    )
}

pub fn denoiser_load_plan() -> WeightPlan {
    WeightPlan::new(
        "supra2_denoiser_candle",
        vec![supra2_denoiser_component_plan()],
    )
}

pub fn text_encoder_load_plan() -> WeightPlan {
    WeightPlan::new(
        "supra2_text_encoder_candle",
        vec![supra2_text_encoder_component_plan()],
    )
}

pub fn compile_supra2_component(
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
    fn supra2_route_carries_valid_weight_plan_and_compiles_headers() {
        let reg = crate::provider_registry().unwrap();
        assert_eq!(reg.route_records().len(), 1);
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }

        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "denoiser",
            SourceDialect::SingleFile,
            vec![SafetensorsTensorHeader {
                name: "x_embed.weight".into(),
                dtype: Dtype::F32,
                shape: vec![768, 16],
                data_bytes: 768 * 16 * 4,
            }],
        ));
        let compiled = compile_weight_plan(
            &denoiser_load_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();
        assert_eq!(compiled.receipt.components[0].tensor_count, 1);
        assert_eq!(
            compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Dense
        );
    }
}
