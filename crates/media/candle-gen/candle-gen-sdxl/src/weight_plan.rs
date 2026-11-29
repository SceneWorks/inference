//! Declarative [`WeightPlan`] for SDXL (`candle-gen-sdxl`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers Diffusers snapshots, pre-quantized MLX/stored-GGML `SplitTier` directories, fused
//! LDM/A1111 `SingleFile` checkpoints, ControlNet, and IP-Adapter (`.safetensors` / `.bin` `Pth`),
//! preserving:
//! - SDXL **fp16 under bf16** dtype policy (`sdxl-fp16-under-bf16` island),
//! - Candle `OIHW` Conv2d layout (`Identity` on Candle; `OihwToOhwi` on MLX only),
//! - LDM `Transpose2d` (`text_projection`) and `ReshapeMatrixFromConv1x1` (VAE mid-block attn),
//! - Explicit dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor) on VAE and CLIP text encoders.

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier,
    DialectKeyRules, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules,
    LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

/// Declarative SDXL UNet [`ComponentPlan`].
pub fn sdxl_unet_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "unet".into(),
        required: true,
        subdir: Some("unet".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "sdxl-unet-candle-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![
                    KeyRule::DropExact {
                        exact: "scaled_fp8".into(),
                    },
                    KeyRule::StripPrefix {
                        prefix: "model.diffusion_model.".into(),
                    },
                ],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "sdxl-unet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![
                DtypeIsland {
                    island_id: "sdxl-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "sdxl-fp16-under-bf16".into(),
                    matcher: KeyMatcher::Any,
                    dtype: PlannedDtype::F16,
                },
            ],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::prefix("conv_in."),
                KeyMatcher::prefix("conv_out."),
                KeyMatcher::prefix("time_embedding."),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::NamedGroups {
            groups: vec!["down_blocks".into(), "mid_block".into(), "up_blocks".into()],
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

/// Declarative SDXL CLIP-L text encoder [`ComponentPlan`].
pub fn sdxl_clip_l_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("sdxl-clip-l-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "sdxl-fp16-under-bf16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "sdxl-clip-l-dense-floor",
            "SDXL CLIP-L text encoder executes dense in f16 across all UNet quant tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "text_model.encoder.layers.".into(),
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

/// Declarative SDXL OpenCLIP-bigG text encoder [`ComponentPlan`].
pub fn sdxl_clip_bigg_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder_2".into(),
        required: true,
        subdir: Some("text_encoder_2".into()),
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules {
            mapping_id: "sdxl-clip-bigg-candle-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![KeyRule::ReplaceExact {
                    from: "conditioner.embedders.1.model.text_projection".into(),
                    to: "text_projection.weight".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: vec![LayoutRule {
            rule_id: "sdxl-ldm-text-projection-transpose".into(),
            backend: None,
            dialect: Some(SourceDialect::SingleFile),
            key_matcher: KeyMatcher::exact("text_projection.weight"),
            rank: Some(2),
            transform: LayoutTransform::Transpose2d,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "sdxl-fp16-under-bf16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "sdxl-clip-bigg-dense-floor",
            "SDXL OpenCLIP-bigG text encoder executes dense in f16 across all UNet quant tiers",
        ),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "text_model.encoder.layers.".into(),
            count: 32,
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

/// Declarative SDXL VAE (`sdxl-vae-fp16-fix`) [`ComponentPlan`].
pub fn sdxl_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("sdxl-vae-candle-v1"),
        layout_rules: vec![
            LayoutRule {
                rule_id: "sdxl-ldm-vae-attn-1x1-matrix".into(),
                backend: None,
                dialect: Some(SourceDialect::SingleFile),
                key_matcher: KeyMatcher::All {
                    matchers: vec![
                        KeyMatcher::contains(".attentions."),
                        KeyMatcher::suffix(".weight"),
                    ],
                },
                rank: Some(4),
                transform: LayoutTransform::ReshapeMatrixFromConv1x1,
            },
            LayoutRule {
                rule_id: "sdxl-vae-conv2d-mlx-ohwi".into(),
                backend: Some(WeightPlanBackend::Mlx),
                dialect: None,
                key_matcher: KeyMatcher::suffix(".weight"),
                rank: Some(4),
                transform: LayoutTransform::OihwToOhwi,
            },
        ],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![
                DtypeIsland {
                    island_id: "sdxl-vae-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "sdxl-fp16-under-bf16".into(),
                    matcher: KeyMatcher::Any,
                    dtype: PlannedDtype::F16,
                },
            ],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "sdxl-vae-fp16-dense-floor",
            "SDXL fp16-fix VAE executes dense in f16 across all UNet quant tiers",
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

/// Declarative SDXL ControlNet [`ComponentPlan`].
pub fn sdxl_controlnet_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "controlnet".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::Diffusers,
            SourceDialect::SplitTier,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("sdxl-controlnet-candle-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "sdxl-controlnet-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "sdxl-fp16-under-bf16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "sdxl-controlnet-dense-floor",
            "SDXL ControlNet executes dense in f16 to preserve structural conditioning fidelity",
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

/// Declarative SDXL IP-Adapter [`ComponentPlan`] accepting both `.safetensors` (`SingleFile`) and
/// PyTorch `.bin`/`.pth` (`Pth`).
pub fn sdxl_ip_adapter_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "ip_adapter".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Pth,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("sdxl-ip-adapter-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "sdxl-fp16-under-bf16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "sdxl-ip-adapter-dense-floor",
            "SDXL IP-Adapter K/V projections stay dense in f16",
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

/// Full declarative [`WeightPlan`] for Candle SDXL (`sdxl`, `sdxl_edit`, `sdxl_detail`, `REG-1`).
pub fn sdxl_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "sdxl_candle",
        vec![
            sdxl_unet_component_plan(),
            sdxl_clip_l_component_plan(),
            sdxl_clip_bigg_component_plan(),
            sdxl_vae_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for Candle SDXL Control (`sdxl_control`, `REG-1`).
pub fn sdxl_control_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "sdxl_control_candle",
        vec![
            sdxl_unet_component_plan(),
            sdxl_clip_l_component_plan(),
            sdxl_clip_bigg_component_plan(),
            sdxl_vae_component_plan(),
            sdxl_controlnet_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for Candle SDXL IP-Adapter (`sdxl_ip_adapter`, `REG-1`).
pub fn sdxl_ip_adapter_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "sdxl_ip_adapter_candle",
        vec![
            sdxl_unet_component_plan(),
            sdxl_clip_l_component_plan(),
            sdxl_clip_bigg_component_plan(),
            sdxl_vae_component_plan(),
            sdxl_ip_adapter_component_plan(),
        ],
    )
}

/// Single-component [`WeightPlan`] for fused LDM/A1111 single-file checkpoint admission (`ldm.rs`).
pub fn ldm_single_file_plan() -> WeightPlan {
    WeightPlan::new(
        "sdxl_ldm_single_file_candle",
        vec![ComponentPlan {
            component_id: "ldm_checkpoint".into(),
            required: true,
            subdir: None,
            accepted_dialects: vec![SourceDialect::SingleFile],
            key_rules: KeyRules::identity("sdxl-ldm-fused-v1"),
            layout_rules: Vec::new(),
            dtype_policy: DtypePolicy {
                default_dtype: PlannedDtype::F16,
                islands: vec![DtypeIsland {
                    island_id: "sdxl-fp16-under-bf16".into(),
                    matcher: KeyMatcher::Any,
                    dtype: PlannedDtype::F16,
                }],
            },
            quant_predicate: QuantPredicate::disabled(),
            tier: ComponentTier::with_floor(
                PlannedQuantTier::Dense,
                "sdxl-ldm-single-file-dense",
                "Fused LDM/A1111 checkpoints dequantize per-tensor scales into f16/f32 component views",
            ),
            block_layout: BlockLayout::NamedGroups {
                groups: vec![
                    "model.diffusion_model".into(),
                    "conditioner.embedders.0".into(),
                    "conditioner.embedders.1".into(),
                    "first_stage_model".into(),
                ],
            },
            expectations: WeightExpectation {
                required_keys: Vec::new(),
                required_prefixes: vec![
                    "model.diffusion_model.".into(),
                    "conditioner.embedders.0.".into(),
                    "conditioner.embedders.1.".into(),
                    "first_stage_model.".into(),
                ],
                min_tensor_count: 4,
                allow_extra_keys: true,
                require_all_indexed_blocks: false,
            },
        }],
    )
}

/// Header-only preflight for a fused SDXL LDM/A1111 `.safetensors` checkpoint (`ldm.rs`).
///
/// Inspects headers without hashing the full file on the hot path (`acquire_seals = false`) and
/// normalizes OpenCLIP `...in_proj_weight` -> `...in_proj.weight` whenever any dotted
/// `.in_proj.{comfy_quant,weight_scale,scale_weight,input_scale,scale_input}` companion exists.
pub fn compile_sdxl_fused_ldm_preflight(
    path: &std::path::Path,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
) -> Result<CompiledWeightPlan> {
    use candle_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use candle_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };

    let mut inv = ComponentHeaderInventory::inspect_single_file_cancelable(
        "ldm_checkpoint",
        path,
        prepared_pins,
        false,
        cancel,
        |_| Ok(()),
    )
    .map_err(candle_gen::gen_core::Error::from)?;
    gen_core_family::sdxl_ldm::normalize_openclip_in_proj_weight_headers(&mut inv.headers);

    let inventory = HeaderInventory::new().with_component(inv);
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let target =
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, selected_tier).with_cancel(cancel);
    compile_weight_plan(&ldm_single_file_plan(), &inventory, &codecs, target)
        .map_err(|err| candle_gen::CandleError::from(candle_gen::gen_core::Error::from(err)))
}

/// Single-component plans for individual SDXL loaders (`loaders.rs`).
pub fn unet_load_plan() -> WeightPlan {
    WeightPlan::new("sdxl_unet_candle", vec![sdxl_unet_component_plan()])
}

pub fn clip_l_load_plan() -> WeightPlan {
    WeightPlan::new("sdxl_clip_l_candle", vec![sdxl_clip_l_component_plan()])
}

pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new("sdxl_vae_candle", vec![sdxl_vae_component_plan()])
}

pub fn controlnet_load_plan() -> WeightPlan {
    WeightPlan::new(
        "sdxl_controlnet_candle",
        vec![sdxl_controlnet_component_plan()],
    )
}

/// Strict header-only UNet compilation plan used by Tier 0 tests to verify fail-closed key refusal.
pub fn strict_unet_plan() -> WeightPlan {
    let mut comp = sdxl_unet_component_plan();
    comp.expectations.required_keys = vec![
        KeyExpectation::required("conv_in.weight").with_rank(4),
        KeyExpectation::required("conv_out.weight").with_rank(4),
    ];
    WeightPlan::new("sdxl_unet_strict_candle", vec![comp])
}

/// Compile one SDXL component purely from file headers (Stages 1–3) before payload movement.
pub fn compile_sdxl_component(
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
    fn all_sdxl_routes_carry_valid_declarative_weight_plans() {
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
            let unet = plan.component("unet").expect("sdxl route has unet");
            assert_eq!(unet.dtype_policy.default_dtype, PlannedDtype::F16);
        }
    }

    #[test]
    fn sdxl_fp16_island_oihw_layout_stored_ggml_and_ldm_refusals() {
        // 1. Stored-GGML Q4_1 SplitTier UNet + fp16 island + Candle OIHW preserved.
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("diffusion_pytorch_model.safetensors"),
            &[
                ("conv_in.weight", "F16", vec![320, 4, 3, 3], 320 * 4 * 9 * 2),
                (
                    "conv_out.weight",
                    "F16",
                    vec![4, 320, 3, 3],
                    4 * 320 * 9 * 2,
                ),
                (
                    "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight",
                    "U8",
                    vec![64, 2, 20],
                    64 * 2 * 20,
                ),
            ],
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_sdxl_component(
            &strict_unet_plan(),
            "unet",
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
        let receipt = &compiled.receipt.components[0];
        assert_eq!(receipt.dialect, SourceDialect::SplitTier);
        assert_eq!(receipt.layout_transforms_applied, 0);
        assert!(receipt.dtype_counts.get("f16").copied().unwrap_or(0) >= 2);
        assert!(receipt
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));

        // 2. Missing required UNet key refuses BEFORE mmap/GPU.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("diffusion_pytorch_model.safetensors"),
            &[("conv_in.weight", "F16", vec![320, 4, 3, 3], 320 * 4 * 9 * 2)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_sdxl_component(
            &strict_unet_plan(),
            "unet",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(err.to_string().contains("conv_out.weight"));

        // 3. Fused LDM checkpoint missing VAE prefix refuses closed in header-only Stage 3.
        let ldm_dir = tempfile::tempdir().unwrap();
        let ldm_path = ldm_dir.path().join("broken.safetensors");
        write_safetensors(
            &ldm_path,
            &[
                (
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "F16",
                    vec![4, 4, 3, 3],
                    4 * 4 * 9 * 2,
                ),
                (
                    "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
                    "F16",
                    vec![4],
                    4 * 2,
                ),
                (
                    "conditioner.embedders.1.model.text_projection",
                    "F16",
                    vec![4, 4],
                    4 * 4 * 2,
                ),
            ],
        );
        let err = crate::ldm::split_ldm_checkpoint(&ldm_path, &candle_core::Device::Cpu)
            .err()
            .expect("missing VAE prefix must fail closed before decode");
        assert!(err.to_string().contains("first_stage_model."));
    }

    #[test]
    fn fused_ldm_preflight_accepts_metadata_scoped_and_bare_weight_scale_openclip_in_proj_fp8() {
        fn write_st(
            path: &std::path::Path,
            metadata: Option<&str>,
            tensors: &[(&str, &str, Vec<usize>, usize)],
        ) {
            let mut header = serde_json::Map::new();
            if let Some(meta) = metadata {
                header.insert(
                    "__metadata__".into(),
                    serde_json::json!({ "_quantization_metadata": meta }),
                );
            }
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

        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancelFlag::new();

        // 1. Metadata-scoped UNet-only FP8 + dense VAE + OpenCLIP `in_proj_weight` with bare
        //    `.in_proj.weight_scale`.
        let meta_path = tmp.path().join("meta_fp8.safetensors");
        let meta =
            r#"{"format_version":"1.0","layers":{"input_blocks.0.0":{"format":"float8_e4m3fn"}}}"#;
        write_st(
            &meta_path,
            Some(meta),
            &[
                (
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "F8_E4M3",
                    vec![16, 16],
                    16 * 16,
                ),
                (
                    "model.diffusion_model.input_blocks.0.0.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
                    "F16",
                    vec![16],
                    32,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
                    "F8_E4M3",
                    vec![48, 16],
                    48 * 16,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "first_stage_model.decoder.conv_in.weight",
                    "F16",
                    vec![16, 4, 3, 3],
                    16 * 4 * 9 * 2,
                ),
            ],
        );
        let compiled = compile_sdxl_fused_ldm_preflight(&meta_path, None, None, &cancel)
            .expect("Candle fused LDM preflight must accept UNet-scoped FP8 metadata + in_proj.weight_scale");
        assert!(compiled.receipt.components[0].artifact_seals.is_empty());

        // 2. Pure bare-`.weight_scale` FP8 fused checkpoint through full `split_ldm_checkpoint`.
        let bare_path = tmp.path().join("bare_fp8.safetensors");
        write_st(
            &bare_path,
            None,
            &[
                (
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "F8_E4M3",
                    vec![2, 2],
                    4,
                ),
                (
                    "model.diffusion_model.input_blocks.0.0.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
                    "F32",
                    vec![2],
                    8,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
                    "F8_E4M3",
                    vec![3, 2],
                    6,
                ),
                (
                    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj.weight_scale",
                    "F32",
                    vec![],
                    4,
                ),
                (
                    "first_stage_model.decoder.mid.attn_1.q.weight",
                    "F8_E4M3",
                    vec![2, 2, 1, 1],
                    4,
                ),
            ],
        );
        let components = crate::ldm::split_ldm_checkpoint(&bare_path, &candle_core::Device::Cpu)
            .expect("split_ldm_checkpoint must accept bare-weight_scale OpenCLIP in_proj_weight");
        assert!(components.weight_plan_receipt().components[0]
            .artifact_seals
            .is_empty());
    }

    #[test]
    fn clip_l_preflight_admits_i64_position_ids_and_rejects_undescribed_u8() {
        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancelFlag::new();

        // Standard CLIP-L safetensors file containing `text_model.embeddings.position_ids` (I64 [1, 77]).
        let clip_path = tmp.path().join("model.safetensors");
        write_safetensors(
            &clip_path,
            &[
                (
                    "text_model.embeddings.token_embedding.weight",
                    "F16",
                    vec![16, 8],
                    16 * 8 * 2,
                ),
                (
                    "text_model.embeddings.position_ids",
                    "I64",
                    vec![1, 77],
                    77 * 8,
                ),
            ],
        );
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_sdxl_component(
            &clip_l_load_plan(),
            "text_encoder",
            &WeightsSource::File(clip_path),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .expect("CLIP-L checkpoint with I64 position_ids must pass weight preflight");
        let te = compiled.component("text_encoder").unwrap();
        assert!(te.tensors.iter().any(|t| {
            t.physical_key == "text_model.embeddings.position_ids" && t.planned_dtype == "i64"
        }));

        // Undescribed U8 weight matrix in a CLIP file MUST still fail closed with UnsupportedCodec.
        let bad_clip = tmp.path().join("bad_u8_clip.safetensors");
        write_safetensors(
            &bad_clip,
            &[("text_model.bad.weight", "U8", vec![16, 16], 16 * 16)],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_sdxl_component(
            &clip_l_load_plan(),
            "text_encoder",
            &WeightsSource::File(bad_clip),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("unsupported") || err.to_string().contains("uint8"),
            "undescribed U8 must fail closed with UnsupportedCodec, got: {err}"
        );
    }
}
