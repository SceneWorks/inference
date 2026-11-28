//! Declarative [`WeightPlan`] for Mochi 1 (`candle-gen-mochi`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers Diffusers snapshots and `SceneWorks/mochi-1-mlx` `SplitTier` directories (48-block
//! AsymmDiT, T5-XXL text encoder, and causal-Conv3d AsymmVAE in dense F32).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier,
    QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn mochi_transformer_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("mochi-dit-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "mochi-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::prefix("patch_embed."),
                KeyMatcher::prefix("proj_out."),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: 48,
            streamable: true,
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

pub fn mochi_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("mochi-t5-xxl-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "t5-norm-f32".into(),
                matcher: KeyMatcher::contains("layer_norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "mochi-t5-dense-floor",
            "Mochi 1 shares dense T5-XXL across all DiT quant tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: 24,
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

pub fn mochi_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("mochi-vae-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "mochi-vae-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "mochi-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "mochi-vae-f32-dense-floor",
            "Mochi 1 AsymmVAE executes dense in f32 across all DiT tiers",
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

pub fn mochi_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "mochi_1_candle",
        vec![
            mochi_transformer_component_plan(),
            mochi_text_encoder_component_plan(),
            mochi_vae_component_plan(),
        ],
    )
}

pub fn transformer_load_plan() -> WeightPlan {
    WeightPlan::new(
        "mochi_transformer_candle",
        vec![mochi_transformer_component_plan()],
    )
}

pub fn text_encoder_load_plan() -> WeightPlan {
    WeightPlan::new(
        "mochi_text_encoder_candle",
        vec![mochi_text_encoder_component_plan()],
    )
}

pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new("mochi_vae_candle", vec![mochi_vae_component_plan()])
}

pub fn compile_mochi_component(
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
    fn mochi_route_carries_valid_weight_plan_and_compiles_split_tier() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[(
                "transformer_blocks.0.attn1.to_q.weight",
                "U8",
                vec![64, 2, 20],
                64 * 2 * 20,
            )],
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();
        let mut strict = mochi_transformer_component_plan();
        strict.expectations.required_keys = vec![KeyExpectation::required(
            "transformer_blocks.0.attn1.to_q.weight",
        )];
        let plan = WeightPlan::new("mochi_strict", vec![strict]);
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_mochi_component(
            &plan,
            "transformer",
            &WeightsSource::Dir(dir.path().to_path_buf()),
            Some(Quant::Q4),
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
        assert!(compiled.receipt.components[0]
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));
    }
}
