//! Declarative [`WeightPlan`] for Wan 2.1 / Wan 2.2 (`wan2_2_ti2v_5b`, `wan2_2_t2v_14b`,
//! `wan2_2_i2v_14b`, `wan_vace`, `wan2_2_vace_fun_14b`; `mlx-gen-wan`, `SW-6993`, `WGT-1`,
//! `REG-1`).
//!
//! Captures:
//! - **Wan VAE F32 dtype island** (`PlannedDtype::F32` + explicit dense `TierFloor`) with MLX-only
//!   `OidhwToOdhwi` (Conv3d) and `OihwToOhwi` (Conv2d) layout transforms for both z48 (TI2V-5B)
//!   and z16 (A14B / VACE).
//! - `.pth` / `SingleFile` / `SplitTier` (`config.json` `group_size`) / `Diffusers` / sharded
//!   checkpoint dialects.
//! - Rung-4 streamable `BlockLayout::IndexedBlocks` (`blocks.*`).
//! - Dual-expert MoE (`high_noise_model` + `low_noise_model`) for A14B routes and VACE branch for
//!   `wan_vace` / `wan2_2_vace_fun_14b`.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightLifecycleHooks,
    WeightPlan, WeightPlanBackend,
};
use mlx_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use mlx_gen::Result;

fn wan_dit_component_plan(component_id: &str, blocks: usize, mapping_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::Pth,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: vec![LayoutRule {
            rule_id: format!("wan-{component_id}-patch-conv3d-mlx-odhwi"),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "wan-dit-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "wan-dit-modulation-f32".into(),
                    matcher: KeyMatcher::contains("modulation"),
                    dtype: PlannedDtype::F32,
                },
            ],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("modulation"),
                KeyMatcher::prefix("patch_embedding."),
                KeyMatcher::prefix("head."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: blocks,
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative UMT5-XXL text-encoder [`ComponentPlan`] for Wan (dense F32 floor).
pub fn wan_text_encoder_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::Pth,
        ],
        key_rules: KeyRules::identity("wan-umt5-xxl-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "wan-umt5-dense-f32",
            "Wan UMT5-XXL text encoder stays dense f32 across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: 24,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative Wan VAE [`ComponentPlan`] (**F32 dtype island**, dense floor, MLX Conv3d
/// `OidhwToOdhwi` and Conv2d `OihwToOhwi`).
pub fn wan_vae_component_plan(mapping_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::Pth,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: vec![
            LayoutRule {
                rule_id: "wan-vae-conv3d-mlx-odhwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(5),
                transform: LayoutTransform::OidhwToOdhwi,
            },
            LayoutRule {
                rule_id: "wan-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: vec![DtypeIsland {
                island_id: "wan-vae-f32".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "wan-vae-dense-f32",
            "Wan VAE (z16/z48) runs strictly dense f32 across Q4/Q8 tiers",
        ),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["encoder".into(), "decoder".into()],
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 0,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative `wan2_2_ti2v_5b` [`WeightPlan`] (`REG-1`).
pub fn wan_ti2v_5b_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "wan2_2_ti2v_5b_mlx",
        vec![
            wan_dit_component_plan("transformer", 30, "wan22-ti2v-5b-dit-mlx-v1"),
            wan_text_encoder_component_plan(),
            wan_vae_component_plan("wan22-vae-z48-mlx-v1"),
        ],
    )
}

/// Full declarative `wan2_2_t2v_14b` / `wan2_2_i2v_14b` dual-expert MoE [`WeightPlan`] (`REG-1`).
pub fn wan_14b_moe_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            wan_dit_component_plan("high_noise_model", 40, "wan22-14b-high-dit-mlx-v1"),
            wan_dit_component_plan("low_noise_model", 40, "wan22-14b-low-dit-mlx-v1"),
            wan_text_encoder_component_plan(),
            wan_vae_component_plan("wan21-vae-z16-mlx-v1"),
        ],
    )
}

/// Full declarative `wan_vace` / `wan2_2_vace_fun_14b` [`WeightPlan`] (`REG-1`).
pub fn wan_vace_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            wan_dit_component_plan("transformer", 40, "wan-vace-dit-mlx-v1"),
            wan_text_encoder_component_plan(),
            wan_vae_component_plan("wan21-vae-z16-mlx-v1"),
        ],
    )
}

/// Single-component header preflight [`WeightPlan`] for one MLX Wan 2.2 A14B MoE expert
/// (`high_noise_model` or `low_noise_model`). Fails closed on missing required root/block keys or
/// non-safetensors dialect mismatch before `Weights::from_file_cancelable` opens tensor payloads.
pub fn wan_a14b_expert_preflight_plan(component_id: &str, blocks: usize) -> WeightPlan {
    let mapping_id = if component_id == "low_noise_model" {
        "wan22-14b-low-dit-mlx-v1"
    } else {
        "wan22-14b-high-dit-mlx-v1"
    };
    let mut comp = wan_dit_component_plan(component_id, blocks.max(1), mapping_id);
    comp.accepted_dialects = vec![
        SourceDialect::SingleFile,
        SourceDialect::SplitTier,
        SourceDialect::Diffusers,
        SourceDialect::ShardedSafetensors,
    ];
    comp.expectations = WeightExpectation {
        required_keys: vec![
            KeyExpectation::required("patch_embedding_proj.weight"),
            KeyExpectation::required("head.head.weight"),
        ],
        required_prefixes: vec!["blocks.0.".into()],
        min_tensor_count: 3,
        allow_extra_keys: true,
        require_all_indexed_blocks: false,
    };
    WeightPlan::new(format!("wan_a14b_{component_id}_mlx"), vec![comp])
}

/// Single-component header preflight [`WeightPlan`] for one MLX Wan VACE / VACE-Fun expert
/// (`high_noise_model`, `low_noise_model`, or `transformer`). Fails closed on missing VACE
/// root/branch keys or dialect mismatch before tensor payloads are read.
pub fn wan_vace_expert_preflight_plan(component_id: &str, blocks: usize) -> WeightPlan {
    let mut comp = wan_dit_component_plan(component_id, blocks.max(1), "wan-vace-dit-mlx-v1");
    comp.accepted_dialects = vec![
        SourceDialect::SingleFile,
        SourceDialect::SplitTier,
        SourceDialect::Diffusers,
        SourceDialect::ShardedSafetensors,
    ];
    comp.expectations = WeightExpectation {
        required_keys: vec![
            KeyExpectation::required("patch_embedding.weight"),
            KeyExpectation::required("vace_patch_embedding.weight"),
            KeyExpectation::required("proj_out.weight"),
        ],
        required_prefixes: vec!["blocks.0.".into(), "vace_blocks.0.".into()],
        min_tensor_count: 5,
        allow_extra_keys: true,
        require_all_indexed_blocks: false,
    };
    WeightPlan::new(format!("wan_vace_{component_id}_mlx"), vec![comp])
}

/// Compile an MLX Wan component source purely from headers (Stages 1–3) before payload movement.
pub fn compile_component_weight_plan(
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
    use mlx_gen::Quant;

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
    fn all_five_wan_routes_in_registry_carry_valid_declarative_weight_plans() {
        let registry = crate::provider_registry().unwrap();
        for id in [
            crate::MODEL_ID,
            crate::MODEL_ID_T2V_14B,
            crate::MODEL_ID_I2V_14B,
            crate::MODEL_ID_VACE,
            crate::MODEL_ID_VACE_FUN,
        ] {
            let route = registry
                .route_record(id)
                .unwrap_or_else(|| panic!("missing Wan route {id}"));
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .unwrap_or_else(|| panic!("{id} missing WeightPlan"));
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(route).unwrap();
        }
    }

    #[test]
    fn wan_vae_enforces_f32_dtype_island_mlx_conv3d_and_accepts_pth_dialect() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "vae",
            SourceDialect::Pth,
            vec![
                hdr(
                    "decoder.conv1.weight",
                    StoredDtype::BF16,
                    vec![16, 16, 3, 3, 3],
                ),
                hdr(
                    "decoder.middle.1.to_qkv.weight",
                    StoredDtype::BF16,
                    vec![48, 16, 1, 1],
                ),
            ],
        ));
        let plan = WeightPlan::new(
            "wan_vae_only",
            vec![wan_vae_component_plan("wan21-vae-z16-mlx-v1")],
        );
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        let vae = compiled.component("vae").unwrap();
        assert_eq!(vae.dialect, SourceDialect::Pth);
        assert_eq!(
            vae.tier_floor_exception.as_deref(),
            Some("wan-vae-dense-f32")
        );
        assert!(vae.tensors.iter().all(|t| t.planned_dtype == "f32"));
        let conv3d = vae
            .tensors
            .iter()
            .find(|t| t.logical_key == "decoder.conv1.weight")
            .unwrap();
        assert_eq!(conv3d.layout_transform, LayoutTransform::OidhwToOdhwi);
    }

    #[test]
    fn a14b_q8_single_file_split_tier_expert_reads_sibling_config_as_q8_not_q4() {
        use mlx_gen::gen_core::weight_plan::{PlannedTensorCodec, RecordingLifecycleHooks};

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let file = dir.path().join("low_noise_model.safetensors");
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in [
            (
                "patch_embedding_proj.weight",
                "BF16",
                vec![16, 16, 1, 2, 2],
                16 * 16 * 4 * 2,
            ),
            ("head.head.weight", "BF16", vec![16, 16], 16 * 16 * 2),
            // Q8 MLX affine: logical [16, 128] -> packed U32 [16, 32], scales/biases [16, 2]
            (
                "blocks.0.attn1.to_q.weight",
                "U32",
                vec![16, 32],
                16 * 32 * 4,
            ),
            (
                "blocks.0.attn1.to_q.scales",
                "BF16",
                vec![16, 2],
                16 * 2 * 2,
            ),
            (
                "blocks.0.attn1.to_q.biases",
                "BF16",
                vec![16, 2],
                16 * 2 * 2,
            ),
        ] {
            let end = offset + byte_len;
            header.insert(
                name.to_owned(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header_bytes);
        bytes.resize(bytes.len() + offset, 0);
        std::fs::write(&file, bytes).unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_component_weight_plan(
            &wan_a14b_expert_preflight_plan("low_noise_model", 1),
            "low_noise_model",
            &WeightsSource::File(file),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .expect("Q8 A14B single-file split-tier expert must compile as Q8");
        let comp = compiled.component("low_noise_model").unwrap();
        assert_eq!(comp.effective_tier, PlannedQuantTier::Q8);
        let q = comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "blocks.0.attn1.to_q.weight")
            .unwrap();
        assert_eq!(q.logical_shape, vec![16, 128]);
        assert_eq!(
            q.codec,
            PlannedTensorCodec::MlxAffine {
                bits: 8,
                group_size: 64,
                scales_key: "blocks.0.attn1.to_q.scales".into(),
                biases_key: "blocks.0.attn1.to_q.biases".into(),
            }
        );
    }
}
