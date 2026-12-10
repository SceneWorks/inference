//! Declarative [`WeightPlan`] for Ideogram 4 (`candle-gen-ideogram`, `SW-6993`, `WGT-1`, `REG-1`).

use candle_gen::gen_core::checkpoint_codec::WeightOnlyDialect;
use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn ideogram_transformer_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("ideogram4-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "ideogram-norm-f32".into(),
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

pub fn ideogram_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("ideogram4-te-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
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

pub fn ideogram_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("ideogram4-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "ideogram-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ideogram4-vae-dense-floor",
            "Ideogram 4 FLUX.2 VAE executes dense across all DiT tiers",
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

pub fn ideogram_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "ideogram_4_candle",
        vec![
            ideogram_transformer_component_plan(),
            ideogram_text_encoder_component_plan(),
            ideogram_vae_component_plan(),
        ],
    )
}

pub fn ideogram_dev_weight_plan() -> WeightPlan {
    let mut transformer = ideogram_transformer_component_plan();
    transformer.key_rules = KeyRules::identity("ideogram46-dit-candle-v1");
    transformer.quant_predicate = QuantPredicate::disabled();
    transformer.expectations.required_keys = vec![
        KeyExpectation::required("ref_latent_proj.weight").with_shape(vec![4608, 512]),
        KeyExpectation::required("ref_latent_proj.bias").with_shape(vec![4608]),
        KeyExpectation::required("reference_latent_indicator.weight").with_shape(vec![2, 4608]),
    ];
    let mut text = ideogram_text_encoder_component_plan();
    text.quant_predicate = QuantPredicate::disabled();
    WeightPlan::new(
        "ideogram_4_6_dev_candle",
        vec![transformer, text, ideogram_vae_component_plan()],
    )
}

pub(crate) const DEV_TEXT_WEIGHT_ONLY_PREFIXES: &[&str] =
    &["language_model.", "model.layers.", "model.embed_tokens."];

pub(crate) fn dev_component_load_plan(
    component_id: &str,
    dialect: Option<WeightOnlyDialect>,
) -> WeightPlan {
    let mut plan = ideogram_dev_weight_plan();
    plan.plan_id = format!("ideogram_4_6_dev_{component_id}_candle");
    plan.components
        .retain(|component| component.component_id == component_id);
    if let Some(dialect) = dialect {
        plan.weight_only_components
            .insert(component_id.to_owned(), dialect);
        if component_id == "text_encoder" {
            // The packed text path reads the language tower. Magic Prompt opens the separate
            // publisher BF16 text and vision weights through the dense plan.
            plan.components[0].key_rules = KeyRules {
                mapping_id: "ideogram46-te-language-weight-only-candle-v1".into(),
                dialect_rules: vec![DialectKeyRules {
                    dialect: None,
                    rules: Vec::new(),
                    fused_component_prefixes: DEV_TEXT_WEIGHT_ONLY_PREFIXES
                        .iter()
                        .map(|prefix| (*prefix).to_owned())
                        .collect(),
                    ignore_other_fused_components: true,
                }],
            };
        }
    }
    plan
}

pub fn component_load_plan(sub: &str) -> WeightPlan {
    let comp = match sub {
        "text_encoder" => ideogram_text_encoder_component_plan(),
        "vae" => ideogram_vae_component_plan(),
        _ => ideogram_transformer_component_plan(),
    };
    WeightPlan::new(format!("ideogram_{sub}_candle"), vec![comp])
}

pub fn compile_ideogram_component(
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
    fn dev_nf4_plan_keeps_language_weights_and_ignores_the_unused_vision_tower() {
        use candle_gen::gen_core::checkpoint_codec::NF4_CODEBOOK_BITS;
        use std::collections::BTreeMap;

        let language = "language_model.layers.0.mlp.down_proj.weight";
        let vision = "visual.blocks.0.mlp.linear_fc2.weight";
        let mut headers = Vec::new();
        let mut payloads = BTreeMap::new();
        for (name, shape) in [(language, [2, 64]), (vision, [4, 80])] {
            let elements = shape[0] * shape[1];
            let state = format!("{name}.quant_state.bitsandbytes__nf4");
            let table = format!("{name}.quant_map");
            let descriptor = serde_json::to_vec(&serde_json::json!({
                "quant_type": "nf4", "blocksize": 64, "dtype": "bfloat16", "shape": shape,
            }))
            .unwrap();
            let insert = |name: String, dtype, shape: Vec<usize>| SafetensorsTensorHeader {
                name,
                dtype,
                data_bytes: shape.iter().product::<usize>() as u64 * dtype.size() as u64,
                shape,
            };
            headers.extend([
                insert(name.to_owned(), Dtype::U8, vec![elements / 2, 1]),
                insert(format!("{name}.absmax"), Dtype::F32, vec![elements / 64]),
                insert(table.clone(), Dtype::F32, vec![16]),
                insert(state.clone(), Dtype::U8, vec![descriptor.len()]),
            ]);
            payloads.insert(state, descriptor);
            payloads.insert(table, NF4_CODEBOOK_BITS.map(u32::to_le_bytes).concat());
        }
        let inventory = HeaderInventory::new().with_component(
            ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::Diffusers,
                headers,
            )
            .with_comfy_descriptors(payloads),
        );
        let plan =
            dev_component_load_plan("text_encoder", Some(WeightOnlyDialect::BitsAndBytesNf4));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let target = WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None);

        let mut unscoped = plan.clone();
        unscoped.components[0].key_rules = KeyRules::identity("test-unscoped");
        let error =
            compile_weight_plan(&unscoped, &inventory, &codecs, target.clone()).unwrap_err();
        assert!(error
            .to_string()
            .contains("expected row-aligned block-64 NF4"));

        let compiled = compile_weight_plan(&plan, &inventory, &codecs, target).unwrap();
        let tensors = &compiled.components[0].tensors;
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].physical_key, language);
        assert_eq!(tensors[0].logical_shape, [2, 64]);
    }

    #[test]
    fn all_ideogram_routes_carry_valid_weight_plans_and_compile_headers() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::Diffusers,
            vec![SafetensorsTensorHeader {
                name: "blocks.0.attn.qkv.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![64, 64],
                data_bytes: 64 * 64 * 2,
            }],
        ));
        let compiled = compile_weight_plan(
            &component_load_plan("transformer"),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap();
        assert_eq!(compiled.receipt.components[0].tensor_count, 1);
    }
}
