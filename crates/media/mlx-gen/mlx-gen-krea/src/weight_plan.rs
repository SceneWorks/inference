//! Declarative [`WeightPlan`] for Krea 2 (`mlx-gen-krea`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers:
//! - Diffusers multi-component snapshots (`transformer/`, `text_encoder/`, `vae/`).
//! - SceneWorks SplitTier (MLX affine `Q4`/`Q8` with `config.json` `group_size`).
//! - Community native-mmdit `SingleFile` DiT checkpoints (`model.diffusion_model.*` or bare
//!   `blocks.*`, `txtfusion.*`, `first.*`, `last.*`, `tmlp.*`, `tproj.*`, `txtmlp.*`) including
//!   dense BF16, scalar FP8, INT8-per-row, and MXFP8 codecs.
//! - Krea 2 Pose ControlNet (`krea_2_turbo_control`) with its measured [`PlannedQuantTier::Q8`]
//!   `TierIntegrity` precision floor under a `Q4` base (`sc-15799`).
//! - Qwen3-VL text encoder (`F32` norm islands) + vision tower (`F32` dense island) + Qwen-Image
//!   causal-Conv3d VAE (MLX `OidhwToOdhwi` / `OihwToOhwi` conv layouts, dense floor).

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use mlx_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use mlx_gen::Result;

use crate::config::Krea2Config;

const KREA_DEFAULT_BLOCKS: usize = 28;
const KREA_CONTROL_BLOCKS: usize = 7;

/// Declarative Krea 2 native-mmdit (`SingleFile`) → Diffusers key rewrite rules (`WGT-1`).
fn krea_native_single_file_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "model.diffusion_model.".into(),
        },
        KeyRule::ReplaceExact {
            from: "first.weight".into(),
            to: "img_in.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "first.bias".into(),
            to: "img_in.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "txtmlp.0.scale".into(),
            to: "txt_in.norm.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "txtmlp.1.weight".into(),
            to: "txt_in.linear_1.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "txtmlp.1.bias".into(),
            to: "txt_in.linear_1.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "txtmlp.3.weight".into(),
            to: "txt_in.linear_2.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "txtmlp.3.bias".into(),
            to: "txt_in.linear_2.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "tmlp.0.weight".into(),
            to: "time_embed.linear_1.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "tmlp.0.bias".into(),
            to: "time_embed.linear_1.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "tmlp.2.weight".into(),
            to: "time_embed.linear_2.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "tmlp.2.bias".into(),
            to: "time_embed.linear_2.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "tproj.1.weight".into(),
            to: "time_mod_proj.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "tproj.1.bias".into(),
            to: "time_mod_proj.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "txtfusion.projector.weight".into(),
            to: "text_fusion.projector.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "last.linear.weight".into(),
            to: "final_layer.linear.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "last.linear.bias".into(),
            to: "final_layer.linear.bias".into(),
        },
        KeyRule::ReplaceExact {
            from: "last.norm.scale".into(),
            to: "final_layer.norm.weight".into(),
        },
        KeyRule::ReplaceExact {
            from: "last.modulation.lin".into(),
            to: "final_layer.scale_shift_table".into(),
        },
        KeyRule::ReplacePrefix {
            from: "blocks.".into(),
            to: "transformer_blocks.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "txtfusion.".into(),
            to: "text_fusion.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.qknorm.qnorm.scale".into(),
            to: ".attn.norm_q.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.qknorm.knorm.scale".into(),
            to: ".attn.norm_k.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.wq.weight".into(),
            to: ".attn.to_q.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.wk.weight".into(),
            to: ".attn.to_k.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.wv.weight".into(),
            to: ".attn.to_v.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.wo.weight".into(),
            to: ".attn.to_out.0.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".attn.gate.weight".into(),
            to: ".attn.to_gate.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".mlp.gate.weight".into(),
            to: ".ff.gate.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".mlp.up.weight".into(),
            to: ".ff.up.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".mlp.down.weight".into(),
            to: ".ff.down.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".prenorm.scale".into(),
            to: ".norm1.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".postnorm.scale".into(),
            to: ".norm2.weight".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".mod.lin".into(),
            to: ".scale_shift_table".into(),
        },
    ]
}

/// Declarative Krea 2 DiT transformer [`ComponentPlan`].
pub fn krea_transformer_component_plan(num_layers: usize) -> ComponentPlan {
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules {
            mapping_id: "krea-native-to-diffusers-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: krea_native_single_file_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "krea-dit-norm-f32".into(),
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
                KeyMatcher::suffix("scale_shift_table"),
                KeyMatcher::prefix("img_in."),
                KeyMatcher::prefix("time_embed."),
                KeyMatcher::prefix("time_mod_proj."),
                KeyMatcher::prefix("final_layer."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: num_layers.max(1),
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("img_in.weight"),
                KeyExpectation::required("final_layer.linear.weight"),
            ],
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: num_layers > 0,
        },
    }
}

/// Declarative Qwen3-VL-4B text-encoder [`ComponentPlan`] for Krea 2 (BF16 projections, F32 norms).
pub fn krea_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("krea-qwen3-vl-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "krea-te-norm-f32".into(),
                    matcher: KeyMatcher::suffix("norm.weight"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "krea-vision-f32".into(),
                    matcher: KeyMatcher::prefix("visual."),
                    dtype: PlannedDtype::F32,
                },
            ],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::All {
                matchers: vec![
                    KeyMatcher::prefix("language_model."),
                    KeyMatcher::suffix(".weight"),
                ],
            },
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("embed_tokens"),
                KeyMatcher::prefix("visual."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "language_model.layers.".into(),
            count: 35,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required(
                "language_model.embed_tokens.weight",
            )],
            required_prefixes: vec!["language_model.layers.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Qwen3-VL vision tower [`ComponentPlan`] for Krea 2 Edit (stays dense F32).
pub fn krea_vision_tower_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vision_tower".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("krea-qwen3-vl-vision-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "krea-vision-tower-dense-f32",
            "Krea 2 edit vision tower stays dense f32 across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["visual.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Krea 2 VAE [`ComponentPlan`] (shared Qwen-Image causal-Conv3d VAE, dense floor).
pub fn krea_vae_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("krea-qwen-vae-mlx-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "krea-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "krea-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "krea-vae-dense",
            "Krea 2 Qwen-Image VAE stays dense across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["encoder".into(), "decoder".into()],
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["decoder.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Krea 2 pose ControlNet [`ComponentPlan`] enforcing the measured Q8 minimum floor
/// under Q4 base (`sc-15799`, `TierIntegrity`).
pub fn krea_control_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "control".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("krea-control-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "krea-control-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::All {
                matchers: vec![KeyMatcher::prefix("blocks."), KeyMatcher::suffix(".weight")],
            },
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::suffix("scale_shift_table"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Q8,
            "krea-control-q8-floor",
            "Krea 2 pose control branch enforces a measured Q8 minimum precision floor under Q4 base (sc-15799)",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: KREA_CONTROL_BLOCKS,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative Krea 2 base [`WeightPlan`] attached to `route_turbo` / `route_raw` /
/// `route_edit` / `route_turbo_edit` (`REG-1`).
pub fn krea_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "krea2_mlx",
        vec![
            krea_transformer_component_plan(KREA_DEFAULT_BLOCKS),
            krea_text_encoder_component_plan(),
            krea_vae_component_plan(),
        ],
    )
}

/// Full declarative Krea 2 pose-ControlNet [`WeightPlan`] attached to `route_control` (`REG-1`).
pub fn krea_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "krea2_control_mlx",
        vec![
            krea_transformer_component_plan(KREA_DEFAULT_BLOCKS),
            krea_text_encoder_component_plan(),
            krea_vae_component_plan(),
            krea_control_component_plan(),
        ],
    )
}

/// Single-component DiT plan parameterized by [`Krea2Config`].
pub fn transformer_plan_for_config(cfg: &Krea2Config) -> WeightPlan {
    WeightPlan::new(
        "krea2_transformer_mlx",
        vec![krea_transformer_component_plan(cfg.num_layers)],
    )
}

/// Single-component text-encoder plan.
pub fn text_encoder_plan() -> WeightPlan {
    WeightPlan::new(
        "krea2_text_encoder_mlx",
        vec![krea_text_encoder_component_plan()],
    )
}

/// Single-component vision-tower plan.
pub fn vision_tower_plan() -> WeightPlan {
    WeightPlan::new(
        "krea2_vision_tower_mlx",
        vec![krea_vision_tower_component_plan()],
    )
}

/// Single-component control-branch plan.
pub fn control_branch_plan() -> WeightPlan {
    WeightPlan::new(
        "krea2_control_branch_mlx",
        vec![krea_control_component_plan()],
    )
}

/// Compile one Krea 2 component source header-only before MLX reads payloads.
pub fn compile_krea_component_source(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    mlx_gen::weight_plan::compile_mlx_component_source(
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
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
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
    fn all_krea_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route_turbo(),
            crate::model::route_raw(),
            crate::model::route_edit(),
            crate::model::route_turbo_edit(),
            crate::model_control::route_control(),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing WeightPlan", route.route_id));
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
        let ctrl_plan = crate::model_control::route_control()
            .structure
            .weight_plan
            .plan
            .unwrap();
        assert_eq!(ctrl_plan.plan_id, "krea2_control_mlx");
        assert!(ctrl_plan.component("control").is_some());
    }

    #[test]
    fn krea_native_single_file_and_control_q8_floor_under_q4_compile_cleanly() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let mut cfg = Krea2Config::turbo();
        cfg.num_layers = 1;
        let native_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![
                    hdr(
                        "model.diffusion_model.first.weight",
                        StoredDtype::BF16,
                        vec![64, 16],
                    ),
                    hdr(
                        "model.diffusion_model.last.linear.weight",
                        StoredDtype::BF16,
                        vec![16, 64],
                    ),
                    hdr(
                        "model.diffusion_model.blocks.0.attn.wq.weight",
                        StoredDtype::BF16,
                        vec![64, 64],
                    ),
                    hdr(
                        "model.diffusion_model.blocks.0.prenorm.scale",
                        StoredDtype::BF16,
                        vec![64],
                    ),
                    hdr(
                        "model.diffusion_model.blocks.0.mod.lin",
                        StoredDtype::BF16,
                        vec![6, 64],
                    ),
                ],
            ));
        let compiled = compile_weight_plan(
            &transformer_plan_for_config(&cfg),
            &native_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        let dit = compiled.component("transformer").unwrap();
        assert!(dit.tensors.iter().any(|t| t.logical_key == "img_in.weight"
            && t.physical_key == "model.diffusion_model.first.weight"));
        assert!(dit
            .tensors
            .iter()
            .any(|t| t.logical_key == "transformer_blocks.0.attn.to_q.weight"));
        let norm = dit
            .tensors
            .iter()
            .find(|t| t.logical_key == "transformer_blocks.0.norm1.weight")
            .unwrap();
        assert_eq!(norm.planned_dtype, "f32");

        // Control branch under Q4 base enforces the Q8 TierIntegrity floor and records exception.
        let ctrl_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "control",
                SourceDialect::SingleFile,
                vec![
                    hdr("blocks.0.attn.to_q.weight", StoredDtype::BF16, vec![64, 64]),
                    hdr("blocks.0.proj_out.weight", StoredDtype::BF16, vec![64, 64]),
                ],
            ));
        let ctrl_compiled = compile_weight_plan(
            &control_branch_plan(),
            &ctrl_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            ctrl_compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Q8
        );
        assert_eq!(
            ctrl_compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("krea-control-q8-floor")
        );
    }

    #[test]
    fn krea_unfloored_q8_transformer_under_q4_refuses_tier_integrity() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let mut cfg = Krea2Config::turbo();
        cfg.num_layers = 1;
        let q8_inv = HeaderInventory::new().with_component(
            ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SplitTier,
                vec![
                    hdr("img_in.weight", StoredDtype::BF16, vec![64, 16]),
                    hdr("final_layer.linear.weight", StoredDtype::BF16, vec![16, 64]),
                    hdr(
                        "transformer_blocks.0.attn.to_q.weight",
                        StoredDtype::U32,
                        vec![64, 16],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_q.scales",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                    hdr(
                        "transformer_blocks.0.attn.to_q.biases",
                        StoredDtype::BF16,
                        vec![64, 1],
                    ),
                ],
            )
            .with_config(serde_json::json!({
                "quantization": {"bits": 8, "group_size": 64}
            })),
        );
        let err = compile_weight_plan(
            &transformer_plan_for_config(&cfg),
            &q8_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("tier-integrity violation"),
            "expected TierIntegrityViolation, got: {err}"
        );
    }
}
