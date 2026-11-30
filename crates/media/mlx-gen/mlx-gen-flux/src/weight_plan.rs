//! Declarative [`WeightPlan`] for FLUX.1 (`mlx-gen-flux`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers FLUX.1-schnell, FLUX.1-dev, FLUX.1-dev-control, and FLUX.1 IP-Adapter routes across
//! Diffusers, SplitTier (MLX affine `Q4`/`Q8` + `config.json` `group_size`), Sharded safetensors,
//! and BFL/ComfyUI `SingleFile` checkpoints:
//! - 19 double + 38 single MMDiT blocks with Rung-4 streamable `BlockLayout`.
//! - CLIP-L + T5-XXL (24-block streamable) text encoders.
//! - Shared FLUX.1 / Z-Image autoencoder reusing `mlx_gen_z_image::weight_plan::z_image_vae_component_plan`
//!   with backend-conditional MLX `OihwToOhwi` Conv2d layout.
//! - Optional Shakker Union Pro 2.0 ControlNet overlay.

use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules, PlannedDtype, QuantPredicate,
    SourceDialect, WeightExpectation, WeightPlan,
};

const FLUX1_DOUBLE_BLOCKS: usize = 19;
const FLUX1_T5_BLOCKS: usize = 24;

/// BFL/ComfyUI single-file → Diffusers FLUX.1 DiT key rewrite rules (`WGT-1`).
fn flux1_bfl_single_file_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::StripPrefix {
            prefix: "model.diffusion_model.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "double_blocks.".into(),
            to: "transformer_blocks.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "single_blocks.".into(),
            to: "single_transformer_blocks.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "img_in.".into(),
            to: "x_embedder.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "txt_in.".into(),
            to: "context_embedder.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "final_layer.linear.".into(),
            to: "proj_out.".into(),
        },
    ]
}

/// Declarative FLUX.1 MMDiT transformer [`ComponentPlan`].
pub fn flux_transformer_component_plan(num_double_blocks: usize) -> ComponentPlan {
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
            mapping_id: "flux1-dit-mlx-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: flux1_bfl_single_file_rules(),
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux1-dit-norm-f32".into(),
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
                KeyMatcher::prefix("x_embedder."),
                KeyMatcher::prefix("context_embedder."),
                KeyMatcher::prefix("time_text_embed."),
                KeyMatcher::prefix("proj_out."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: num_double_blocks.max(1),
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("x_embedder.weight"),
                KeyExpectation::required("proj_out.weight"),
            ],
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative CLIP-L (`text_encoder`) [`ComponentPlan`] for FLUX.1.
pub fn flux_clip_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux1-clip-l-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("position_embedding"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "text_model.encoder.layers.".into(),
            count: 12,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required(
                "text_model.embeddings.token_embedding.weight",
            )],
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative T5-XXL (`text_encoder_2`) [`ComponentPlan`] for FLUX.1.
pub fn flux_t5_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder_2".into(),
        required: true,
        subdir: Some("text_encoder_2".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
            SourceDialect::ShardedSafetensors,
        ],
        key_rules: KeyRules::identity("flux1-t5-xxl-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux1-t5-norm-f32".into(),
                matcher: KeyMatcher::contains("layer_norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::contains("relative_attention_bias"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: FLUX1_T5_BLOCKS,
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("shared.weight")],
            required_prefixes: vec!["encoder.block.0.".into()],
            min_tensor_count: 2,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Declarative FLUX.1 VAE [`ComponentPlan`] reusing the shared Z-Image/FLUX.1 VAE plan.
pub fn flux_vae_component_plan() -> ComponentPlan {
    let mut comp = mlx_gen_z_image::weight_plan::z_image_vae_component_plan();
    comp.accepted_dialects
        .push(SourceDialect::ShardedSafetensors);
    comp
}

/// Declarative Shakker FLUX.1 ControlNet-Union-Pro-2.0 [`ComponentPlan`].
pub fn flux_control_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("flux1-controlnet-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "flux1-control-norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: 5,
            streamable: false,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Full declarative FLUX.1 [`WeightPlan`] attached to `FluxVariant::route_record` (`REG-1`).
pub fn flux_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "flux1_mlx",
        vec![
            flux_transformer_component_plan(FLUX1_DOUBLE_BLOCKS),
            flux_clip_component_plan(),
            flux_t5_component_plan(),
            flux_vae_component_plan(),
        ],
    )
}

/// Full declarative FLUX.1 ControlNet [`WeightPlan`] attached to `route_dev_control` (`REG-1`).
pub fn flux_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "flux1_control_mlx",
        vec![
            flux_transformer_component_plan(FLUX1_DOUBLE_BLOCKS),
            flux_clip_component_plan(),
            flux_t5_component_plan(),
            flux_vae_component_plan(),
            flux_control_component_plan(),
        ],
    )
}

/// Single-component plans for lifecycle execution.
pub fn transformer_plan() -> WeightPlan {
    WeightPlan::new(
        "flux1_transformer_mlx",
        vec![flux_transformer_component_plan(FLUX1_DOUBLE_BLOCKS)],
    )
}

pub fn clip_plan() -> WeightPlan {
    WeightPlan::new("flux1_clip_mlx", vec![flux_clip_component_plan()])
}

pub fn t5_plan() -> WeightPlan {
    WeightPlan::new("flux1_t5_mlx", vec![flux_t5_component_plan()])
}

pub fn vae_plan() -> WeightPlan {
    WeightPlan::new("flux1_vae_mlx", vec![flux_vae_component_plan()])
}

pub fn control_plan() -> WeightPlan {
    WeightPlan::new(
        "flux1_control_branch_mlx",
        vec![flux_control_component_plan()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, LayoutTransform,
        WeightPlanBackend, WeightPlanCompileTarget,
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
    fn all_flux1_routes_carry_valid_declarative_weight_plans() {
        for route in [
            crate::model::route_schnell(),
            crate::model::route_dev(),
            crate::model_control::route_dev_control(),
            crate::model::route_schnell_ip_adapter(),
            crate::model::route_dev_ip_adapter(),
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
    }

    #[test]
    fn flux1_bfl_single_file_and_vae_conv2d_compile_cleanly() {
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let dit_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![
                    hdr(
                        "model.diffusion_model.img_in.weight",
                        StoredDtype::BF16,
                        vec![64, 64],
                    ),
                    hdr(
                        "model.diffusion_model.final_layer.linear.weight",
                        StoredDtype::BF16,
                        vec![64, 64],
                    ),
                    hdr(
                        "model.diffusion_model.double_blocks.0.img_attn.qkv.weight",
                        StoredDtype::BF16,
                        vec![192, 64],
                    ),
                ],
            ));
        let compiled = compile_weight_plan(
            &transformer_plan(),
            &dit_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .unwrap();
        assert!(compiled
            .component("transformer")
            .unwrap()
            .tensors
            .iter()
            .any(|t| t.logical_key == "x_embedder.weight"));

        let vae_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![
                    hdr(
                        "decoder.conv_in.weight",
                        StoredDtype::BF16,
                        vec![16, 16, 3, 3],
                    ),
                    hdr(
                        "decoder.conv_out.weight",
                        StoredDtype::BF16,
                        vec![3, 16, 3, 3],
                    ),
                ],
            ));
        let vae_compiled = compile_weight_plan(
            &vae_plan(),
            &vae_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .unwrap();
        assert_eq!(
            vae_compiled.component("vae").unwrap().tensors[0].layout_transform,
            LayoutTransform::OihwToOhwi
        );
    }
}
