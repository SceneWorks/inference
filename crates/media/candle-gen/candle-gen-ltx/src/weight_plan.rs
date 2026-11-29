//! Declarative [`WeightPlan`] for LTX-2.3 & LTX-2.5 (`candle-gen-ltx`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Covers Lightricks single-file unified bundles (`SingleFile`), LTX-2.3 MLX split-tier directories
//! (`SplitTier` with `to_out.0`/`net.0.proj`/`net.2`/`linear_1`/`linear_2` key remap and
//! channels-last → channels-first VAE conv layout rules), and LTX-2.5 split Gemma-4 bundles
//! (with explicit Gemma-4 `below-quality-bar` dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor) under Q4).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Production AV-DiT transformer block count for LTX-2.3 / LTX-2.5.
pub const LTX_TRANSFORMER_BLOCKS: usize = 48;

/// Declarative LTX-2.3 crate → MLX split-tier DiT key rules (`ltx-2-3-tier-dit-v1`).
pub fn ltx_tier_transformer_key_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::StripPrefix {
            prefix: "model.diffusion_model.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".to_out.0.".into(),
            to: ".to_out.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".net.0.proj.".into(),
            to: ".proj_in.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".net.2.".into(),
            to: ".proj_out.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".linear_1.".into(),
            to: ".linear1.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".linear_2.".into(),
            to: ".linear2.".into(),
        },
    ]
}

/// Apply [`ltx_tier_transformer_key_rules`] deterministically to one crate DiT key.
///
/// Single source of truth behind `tier::remap_transformer_key` so the declarative `WeightPlan`
/// and runtime `Rename` backend cannot drift.
pub(crate) fn apply_ltx_transformer_key_rules(key: &str) -> String {
    let mut cur = key.to_owned();
    for rule in ltx_tier_transformer_key_rules() {
        match rule {
            KeyRule::StripPrefix { prefix } => {
                if let Some(rest) = cur.strip_prefix(&prefix) {
                    cur = rest.to_owned();
                }
            }
            KeyRule::ReplaceSegment { from, to } => {
                if cur.contains(&from) {
                    cur = cur.replace(&from, &to);
                }
            }
            KeyRule::ReplaceExact { from, to } => {
                if cur == from {
                    cur = to;
                }
            }
            KeyRule::ReplacePrefix { from, to } => {
                if let Some(rest) = cur.strip_prefix(&from) {
                    cur = format!("{to}{rest}");
                }
            }
            KeyRule::DropExact { .. } | KeyRule::AliasBase { .. } | KeyRule::SplitRows { .. } => {}
        }
    }
    cur
}

/// Declarative LTX AV-DiT [`ComponentPlan`].
pub fn ltx_transformer_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules {
            mapping_id: "ltx-2-3-tier-dit-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: ltx_tier_transformer_key_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "ltx-norm-f32".into(),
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
                KeyMatcher::prefix("patchify_proj."),
                KeyMatcher::prefix("audio_patchify_proj."),
                KeyMatcher::prefix("proj_out."),
                KeyMatcher::prefix("audio_proj_out."),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: LTX_TRANSFORMER_BLOCKS,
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

/// Declarative LTX embeddings connector [`ComponentPlan`].
pub fn ltx_connector_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "connector".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "ltx-connector-candle-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![KeyRule::StripPrefix {
                    prefix: "model.diffusion_model.".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ltx-connector-dense-floor",
            "LTX-2.3 connector stays dense across packed DiT tiers",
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

/// Declarative LTX video VAE [`ComponentPlan`] with MLX channels-last → Candle `OIHW` layout rule
/// and explicit dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor).
pub fn ltx_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "ltx-vae-candle-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SplitTier),
                rules: vec![
                    KeyRule::StripPrefix {
                        prefix: "vae.decoder.".into(),
                    },
                    KeyRule::StripPrefix {
                        prefix: "vae.encoder.".into(),
                    },
                    KeyRule::StripPrefix {
                        prefix: "vae.".into(),
                    },
                    KeyRule::ReplaceSegment {
                        from: "per_channel_statistics.mean-of-means".into(),
                        to: "per_channel_statistics.mean".into(),
                    },
                    KeyRule::ReplaceSegment {
                        from: "per_channel_statistics.std-of-means".into(),
                        to: "per_channel_statistics.std".into(),
                    },
                ],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "ltx-tier-vae-conv2d-ohwi-to-oihw".into(),
            backend: Some(WeightPlanBackend::Candle),
            dialect: Some(SourceDialect::SplitTier),
            key_matcher: KeyMatcher::suffix(".conv.weight"),
            rank: Some(4),
            transform: LayoutTransform::OhwiToOihw,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "ltx-vae-stats-f32".into(),
                matcher: KeyMatcher::contains("per_channel_statistics"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ltx-vae-dense-floor",
            "LTX video VAE executes dense to avoid temporal artifacts",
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

/// Declarative Gemma-3 / Gemma-4 text encoder [`ComponentPlan`] for LTX.
///
/// LTX-2.3 ships Gemma-3 dense alongside packed DiT tiers, and LTX-2.5 Q4 keeps Gemma-4 dense
/// under `below-quality-bar` (`ltx-gemma-dense-floor`).
pub fn ltx_text_encoder_component_plan(is_ltx_2_5: bool) -> ComponentPlan {
    let (mapping_id, exception_id, rationale) = if is_ltx_2_5 {
        (
            "ltx-2-5-gemma4-te-candle-v1",
            "ltx-2-5-gemma4-below-quality-bar",
            "LTX-2.5 q4 tier keeps Gemma-4 dense per measured below-quality-bar floor",
        )
    } else {
        (
            "ltx-2-3-gemma3-te-candle-v1",
            "ltx-2-3-gemma3-dense-floor",
            "LTX-2.3 split tier pairs dense Gemma-3 shards with packed q4/q8 DiT",
        )
    };
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("gemma".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "gemma-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(PlannedQuantTier::Dense, exception_id, rationale),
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

/// Full declarative [`WeightPlan`] for `ltx_2_3_distilled` (`REG-1`).
pub fn ltx_2_3_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "ltx_2_3_distilled_candle",
        vec![
            ltx_transformer_component_plan(),
            ltx_connector_component_plan(),
            ltx_vae_component_plan(),
            ltx_text_encoder_component_plan(false),
        ],
    )
}

/// Full declarative [`WeightPlan`] for `ltx_2_5_distilled` (`REG-1`).
pub fn ltx_2_5_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "ltx_2_5_distilled_candle",
        vec![
            ltx_transformer_component_plan(),
            ltx_connector_component_plan(),
            ltx_vae_component_plan(),
            ltx_text_encoder_component_plan(true),
        ],
    )
}

pub fn transformer_load_plan() -> WeightPlan {
    WeightPlan::new(
        "ltx_transformer_candle",
        vec![ltx_transformer_component_plan()],
    )
}

pub fn connector_load_plan() -> WeightPlan {
    WeightPlan::new("ltx_connector_candle", vec![ltx_connector_component_plan()])
}

pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new("ltx_vae_candle", vec![ltx_vae_component_plan()])
}

pub fn text_encoder_load_plan(is_ltx_2_5: bool) -> WeightPlan {
    WeightPlan::new(
        "ltx_text_encoder_candle",
        vec![ltx_text_encoder_component_plan(is_ltx_2_5)],
    )
}

pub fn strict_transformer_plan() -> WeightPlan {
    let mut comp = ltx_transformer_component_plan();
    comp.expectations.required_keys = vec![
        KeyExpectation::required("transformer_blocks.0.attn1.to_out.weight"),
        KeyExpectation::required("transformer_blocks.0.ff.proj_in.weight"),
    ];
    WeightPlan::new("ltx_transformer_strict_candle", vec![comp])
}

/// Compile one LTX component header-only (Stages 1–3) before payload movement.
pub fn compile_ltx_component(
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
    use candle_gen::gen_core::weight_plan::{RecordingLifecycleHooks, WeightLifecycleStage};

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
    fn all_ltx_routes_carry_valid_declarative_weight_plans() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("route '{}' missing WeightPlan", route.route_id));
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
    }

    #[test]
    fn ltx_tier_remap_gemma_floor_and_refusals() {
        // 1. Single-file LTX DiT key rules rewrite Lightricks spelling -> tier spelling.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("transformer.safetensors");
        write_safetensors(
            &file,
            &[
                (
                    "model.diffusion_model.transformer_blocks.0.attn1.to_out.0.weight",
                    "BF16",
                    vec![64, 64],
                    64 * 64 * 2,
                ),
                (
                    "model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight",
                    "BF16",
                    vec![64, 64],
                    64 * 64 * 2,
                ),
            ],
        );
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_ltx_component(
            &strict_transformer_plan(),
            "transformer",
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
        let comp = compiled.component("transformer").unwrap();
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.attn1.to_out.weight"));
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.ff.proj_in.weight"));

        // 2. LTX-2.5 Gemma-4 dense TierFloor admits dense TE under Q4.
        let te_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &te_dir.path().join("model.safetensors"),
            &[(
                "language_model.model.embed_tokens.weight",
                "BF16",
                vec![64, 64],
                64 * 64 * 2,
            )],
        );
        let mut te_hooks = RecordingLifecycleHooks::new();
        let te_compiled = compile_ltx_component(
            &text_encoder_load_plan(true),
            "text_encoder",
            &WeightsSource::Dir(te_dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut te_hooks,
        )
        .unwrap();
        assert_eq!(
            te_compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("ltx-2-5-gemma4-below-quality-bar")
        );

        // 3. Missing required key refuses closed BEFORE decode.
        let bad_file = dir.path().join("broken.safetensors");
        write_safetensors(
            &bad_file,
            &[(
                "model.diffusion_model.transformer_blocks.0.attn1.to_out.0.weight",
                "BF16",
                vec![64, 64],
                64 * 64 * 2,
            )],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_ltx_component(
            &strict_transformer_plan(),
            "transformer",
            &WeightsSource::File(bad_file),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(err
            .to_string()
            .contains("transformer_blocks.0.ff.proj_in.weight"));

        // 4. Single-file Q8 LTX split-tier `transformer.safetensors` beside sibling
        //    `quantize_config.json` (`bits: 8, group_size: 64`) compiles as Q8, not 4-bit.
        let q8_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            q8_dir.path().join("quantize_config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let q8_dit = q8_dir.path().join("transformer.safetensors");
        write_safetensors(
            &q8_dit,
            &[
                (
                    "transformer_blocks.0.attn1.to_q.weight",
                    "U32",
                    vec![16, 32],
                    16 * 32 * 4,
                ),
                (
                    "transformer_blocks.0.attn1.to_q.scales",
                    "BF16",
                    vec![16, 2],
                    16 * 2 * 2,
                ),
                (
                    "transformer_blocks.0.attn1.to_q.biases",
                    "BF16",
                    vec![16, 2],
                    16 * 2 * 2,
                ),
            ],
        );
        let mut q8_hooks = RecordingLifecycleHooks::new();
        let q8_compiled = compile_ltx_component(
            &transformer_load_plan(),
            "transformer",
            &WeightsSource::File(q8_dit),
            None,
            None,
            &cancel,
            &mut q8_hooks,
        )
        .expect("LTX Q8 single-file transformer beside quantize_config.json must compile as Q8");
        let q8_comp = q8_compiled.component("transformer").unwrap();
        assert_eq!(q8_comp.effective_tier, PlannedQuantTier::Q8);
        assert_eq!(
            q8_comp.tensors[0].codec,
            candle_gen::gen_core::weight_plan::PlannedTensorCodec::MlxAffine {
                bits: 8,
                group_size: 64,
                scales_key: "transformer_blocks.0.attn1.to_q.scales".into(),
                biases_key: "transformer_blocks.0.attn1.to_q.biases".into(),
            }
        );
    }
}
