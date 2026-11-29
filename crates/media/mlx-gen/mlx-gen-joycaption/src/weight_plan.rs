//! Declarative [`WeightPlan`] for MLX JoyCaption (`SW-6993`, `WGT-1`).
//!
//! JoyCaption delegates model execution to the `mlx-llm` `mlx-joycaption` vision provider; this
//! plan preflights the Hugging Face LLaVA snapshot headers before handing off to `mlx-llm` so
//! malformed or truncated snapshots fail closed before GPU payload movement.

use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyRules, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
};

fn vlm_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "joycaption_vlm".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("joycaption-llava-vlm-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "joycaption-vlm-dense-floor",
            "JoyCaption LLaVA vision-language model is validated dense BF16 only",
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

/// Declarative [`WeightPlan`] for JoyCaption's LLaVA HF snapshot directory.
pub fn joycaption_weight_plan() -> WeightPlan {
    WeightPlan::new("joycaption_mlx", vec![vlm_component()])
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

    #[test]
    fn plan_validates_and_compiles_sharded_vlm_headers() {
        let plan = joycaption_weight_plan();
        plan.validate_definition().expect("joycaption plan valid");
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "joycaption_vlm",
            SourceDialect::ShardedSafetensors,
            vec![SafetensorsTensorHeader {
                name: "language_model.model.embed_tokens.weight".into(),
                dtype: StoredDtype::BF16,
                shape: vec![128256, 4096],
                data_bytes: 128256 * 4096 * 2,
            }],
        ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .expect("joycaption headers compile");
        assert_eq!(
            compiled.component("joycaption_vlm").unwrap().effective_tier,
            PlannedQuantTier::Dense
        );
    }
}
