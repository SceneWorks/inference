//! Declarative [`WeightPlan`] for Wan2.2 (`candle-gen-wan`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Compiles purely from safetensors / GGUF headers before `mmap_var_builder` / `GgufDit` opens or
//! moves any GPU payload, preserving:
//! - GGUF k-quant resident `QTensor` (`gguf-container-v1` / `gguf-k-quant-v1`),
//! - Stored-GGML (`Q4_0`/`Q4_1`/`Q8_0`/`Q4K`) and MLX-packed (`SplitTier`) tiers,
//! - ComfyUI scaled-FP8 single-file native-Wan → diffusers key remap,
//! - Wan VAE **F32** dtype island + explicit dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor) + Candle `OIDHW`/`OIHW` layout.

use std::path::Path;

use candle_gen::candle_core::quantized::{gguf_file, GgmlDType};
use candle_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
use candle_gen::gen_core::weight_plan::{
    compile_weight_plan, AlignmentFallback, BlockLayout, CompiledWeightPlan,
    ComponentHeaderInventory, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, GgufQuantType, GgufTensorHeader, HeaderInventory, KeyExpectation, KeyMatcher,
    KeyRule, KeyRules, LayoutRule, LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate,
    SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan, WeightPlanBackend,
    WeightPlanCompileTarget,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::{CandleError, Result};

/// Production transformer block count for Wan2.2 TI2V-5B.
pub const WAN_5B_BLOCKS: usize = 30;
/// Production transformer block count for Wan2.2 A14B experts.
pub const WAN_14B_BLOCKS: usize = 40;
/// Production UMT5-XXL encoder layer count.
pub const WAN_UMT5_BLOCKS: usize = 24;

/// Declarative native-Wan → diffusers key-remap rules shared by the GGUF and ComfyUI SingleFile
/// dialects (`wan-comfyui-to-diffusers-v1`).
pub fn wan_native_to_diffusers_rules() -> Vec<KeyRule> {
    vec![
        KeyRule::DropExact {
            exact: "scaled_fp8".into(),
        },
        KeyRule::DropExact {
            exact: "freqs".into(),
        },
        KeyRule::ReplaceExact {
            from: "head.modulation".into(),
            to: "scale_shift_table".into(),
        },
        KeyRule::ReplacePrefix {
            from: "head.head.".into(),
            to: "proj_out.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "text_embedding.0.".into(),
            to: "condition_embedder.text_embedder.linear_1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "text_embedding.2.".into(),
            to: "condition_embedder.text_embedder.linear_2.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "time_embedding.0.".into(),
            to: "condition_embedder.time_embedder.linear_1.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "time_embedding.2.".into(),
            to: "condition_embedder.time_embedder.linear_2.".into(),
        },
        KeyRule::ReplacePrefix {
            from: "time_projection.1.".into(),
            to: "condition_embedder.time_proj.".into(),
        },
        // Block modulation (`blocks.N.modulation` → `blocks.N.scale_shift_table`).
        // `head.modulation` was already rewritten above so this matches only per-block keys.
        KeyRule::ReplaceSegment {
            from: ".modulation".into(),
            to: ".scale_shift_table".into(),
        },
        // Attention norm_q/norm_k precede q/k so shorter segments cannot shadow them.
        KeyRule::ReplaceSegment {
            from: ".self_attn.norm_q.".into(),
            to: ".attn1.norm_q.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".self_attn.norm_k.".into(),
            to: ".attn1.norm_k.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".self_attn.q.".into(),
            to: ".attn1.to_q.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".self_attn.k.".into(),
            to: ".attn1.to_k.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".self_attn.v.".into(),
            to: ".attn1.to_v.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".self_attn.o.".into(),
            to: ".attn1.to_out.0.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".cross_attn.norm_q.".into(),
            to: ".attn2.norm_q.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".cross_attn.norm_k.".into(),
            to: ".attn2.norm_k.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".cross_attn.q.".into(),
            to: ".attn2.to_q.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".cross_attn.k.".into(),
            to: ".attn2.to_k.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".cross_attn.v.".into(),
            to: ".attn2.to_v.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".cross_attn.o.".into(),
            to: ".attn2.to_out.0.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".ffn.0.".into(),
            to: ".ffn.net.0.proj.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".ffn.2.".into(),
            to: ".ffn.net.2.".into(),
        },
        KeyRule::ReplaceSegment {
            from: ".norm3.".into(),
            to: ".norm2.".into(),
        },
    ]
}

/// Apply [`wan_native_to_diffusers_rules`] deterministically to one physical native-Wan key.
///
/// Single source of truth behind `comfyui::remap_wan_key` and `WanNativeToDiffusersMapping` so the
/// declarative `WeightPlan` rules and runtime key lookup can never drift.
pub(crate) fn apply_wan_native_key_rules(key: &str) -> String {
    let mut cur = key.to_owned();
    for rule in wan_native_to_diffusers_rules() {
        match rule {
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
            KeyRule::ReplaceSegment { from, to } => {
                if cur.contains(&from) {
                    cur = cur.replace(&from, &to);
                }
            }
            KeyRule::StripPrefix { prefix } => {
                if let Some(rest) = cur.strip_prefix(&prefix) {
                    cur = rest.to_owned();
                }
            }
            KeyRule::DropExact { .. } | KeyRule::AliasBase { .. } | KeyRule::SplitRows { .. } => {}
        }
    }
    cur
}

/// Declarative Wan DiT [`ComponentPlan`].
pub fn wan_transformer_component_plan(
    component_id: &str,
    subdir: Option<&str>,
    num_blocks: usize,
    allow_gguf: bool,
    require_all_blocks: bool,
) -> ComponentPlan {
    let mut accepted_dialects = vec![
        SourceDialect::Diffusers,
        SourceDialect::SplitTier,
        SourceDialect::ShardedSafetensors,
        SourceDialect::SingleFile,
    ];
    if allow_gguf {
        accepted_dialects.push(SourceDialect::Gguf);
    }

    let native_rules = wan_native_to_diffusers_rules();
    let mut dialect_rules = vec![DialectKeyRules {
        dialect: Some(SourceDialect::SingleFile),
        rules: native_rules.clone(),
        fused_component_prefixes: Vec::new(),
        ignore_other_fused_components: false,
    }];
    if allow_gguf {
        dialect_rules.push(DialectKeyRules {
            dialect: Some(SourceDialect::Gguf),
            rules: native_rules,
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        });
    }

    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: subdir.map(ToOwned::to_owned),
        accepted_dialects,
        key_rules: KeyRules {
            mapping_id: "wan-comfyui-to-diffusers-v1".into(),
            dialect_rules,
        },
        layout_rules: vec![LayoutRule {
            rule_id: "wan-patch-embed-conv3d-mlx-odhwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::exact("patch_embedding.weight"),
            rank: Some(5),
            transform: LayoutTransform::OidhwToOdhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![
                DtypeIsland {
                    island_id: "wan-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                },
                DtypeIsland {
                    island_id: "wan-time-embedder-f32".into(),
                    matcher: KeyMatcher::contains("time_embedder"),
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
                KeyMatcher::prefix("patch_embedding."),
                KeyMatcher::contains("scale_shift_table"),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "blocks.".into(),
            count: num_blocks.max(1),
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("patch_embedding.weight"),
                KeyExpectation::required("proj_out.weight"),
            ],
            required_prefixes: vec!["blocks.0.".into()],
            min_tensor_count: 3,
            allow_extra_keys: true,
            require_all_indexed_blocks: require_all_blocks && num_blocks > 0,
        },
    }
}

/// Declarative Wan temporal VAE [`ComponentPlan`].
///
/// Explicitly declares the **Wan VAE F32** dtype island and dense [`TierFloor`](candle_gen::gen_core::weight_plan::TierFloor), while preserving
/// Candle `OIDHW`/`OIHW` convolution layouts (`Identity` on Candle; `OidhwToOdhwi` on MLX only).
pub fn wan_vae_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules::identity("wan-vae-candle-v1"),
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
            "wan-vae-f32-dense-floor",
            "Wan causal-Conv3d VAE runs dense in f32 to prevent temporal accumulation drift",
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

/// Declarative UMT5-XXL text encoder [`ComponentPlan`] for Wan2.2.
pub fn wan_text_encoder_component_plan() -> ComponentPlan {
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
        key_rules: KeyRules {
            mapping_id: "wan-umt5-te-candle-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::SingleFile),
                rules: vec![KeyRule::DropExact {
                    exact: "scaled_fp8".into(),
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "umt5-norm-f32".into(),
                matcher: KeyMatcher::contains("layer_norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("layer_norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::exact("shared.weight"),
            ],
            min_rank: 2,
            group_size: 32,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "encoder.block.".into(),
            count: WAN_UMT5_BLOCKS,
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

/// Full declarative [`WeightPlan`] for Candle Wan2.2 TI2V-5B (`REG-1`).
pub fn wan_ti2v_5b_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "wan2_2_ti2v_5b_candle",
        vec![
            wan_transformer_component_plan(
                "transformer",
                Some("transformer"),
                WAN_5B_BLOCKS,
                true,
                true,
            ),
            wan_vae_component_plan(),
            wan_text_encoder_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for Candle Wan2.2 A14B dual-expert MoE (T2V & I2V, `REG-1`).
pub fn wan_14b_moe_weight_plan(plan_id: &str) -> WeightPlan {
    WeightPlan::new(
        plan_id,
        vec![
            wan_transformer_component_plan(
                "transformer",
                Some("transformer"),
                WAN_14B_BLOCKS,
                true,
                true,
            ),
            wan_transformer_component_plan(
                "transformer_2",
                Some("transformer_2"),
                WAN_14B_BLOCKS,
                true,
                true,
            ),
            wan_vae_component_plan(),
            wan_text_encoder_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for Candle Wan VACE (`REG-1`).
pub fn wan_vace_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "wan_vace_candle",
        vec![
            wan_transformer_component_plan(
                "transformer",
                Some("transformer"),
                WAN_14B_BLOCKS,
                false,
                true,
            ),
            wan_vae_component_plan(),
            wan_text_encoder_component_plan(),
        ],
    )
}

/// Full declarative [`WeightPlan`] for Candle Wan2.2 VACE-Fun 14B (`REG-1`).
pub fn wan_vace_fun_weight_plan() -> WeightPlan {
    wan_14b_moe_weight_plan("wan2_2_vace_fun_14b_candle")
}

/// Single-component [`WeightPlan`] for loading a Wan snapshot transformer directory.
pub fn transformer_load_plan(num_blocks: usize) -> WeightPlan {
    WeightPlan::new(
        "wan_transformer_candle",
        vec![wan_transformer_component_plan(
            "transformer",
            Some("transformer"),
            num_blocks,
            true,
            num_blocks > 0,
        )],
    )
}

/// Single-component header preflight [`WeightPlan`] for one Candle Wan 2.2 A14B MoE expert
/// (`transformer` or `transformer_2`). Fails closed on missing required keys or dialect mismatch
/// before `component_vb` mmaps any tensor payload.
pub fn wan_14b_expert_load_plan(component_id: &str, num_blocks: usize) -> WeightPlan {
    let mut comp =
        wan_transformer_component_plan(component_id, Some(component_id), num_blocks, false, false);
    comp.accepted_dialects = vec![
        SourceDialect::Diffusers,
        SourceDialect::SplitTier,
        SourceDialect::ShardedSafetensors,
    ];
    WeightPlan::new(format!("wan_14b_{component_id}_candle"), vec![comp])
}

/// Single-component header preflight [`WeightPlan`] for one Candle Wan 2.2 VACE-Fun 14B expert
/// (`transformer` or `transformer_2`, diffusers shard directory or hosted split-tier single file).
pub fn wan_vace_fun_expert_load_plan(component_id: &str, num_blocks: usize) -> WeightPlan {
    let mut comp =
        wan_transformer_component_plan(component_id, Some(component_id), num_blocks, false, false);
    comp.accepted_dialects = vec![
        SourceDialect::Diffusers,
        SourceDialect::SplitTier,
        SourceDialect::ShardedSafetensors,
        SourceDialect::SingleFile,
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
    WeightPlan::new(format!("wan_vace_fun_{component_id}_candle"), vec![comp])
}

/// Single-component [`WeightPlan`] for loading the Wan F32 VAE.
pub fn vae_load_plan() -> WeightPlan {
    WeightPlan::new("wan_vae_candle", vec![wan_vae_component_plan()])
}

/// Single-component [`WeightPlan`] for loading the Wan UMT5 text encoder.
pub fn text_encoder_load_plan() -> WeightPlan {
    WeightPlan::new(
        "wan_text_encoder_candle",
        vec![wan_text_encoder_component_plan()],
    )
}

/// Single-component [`WeightPlan`] for a ComfyUI scaled-FP8 single-file Wan expert or UMT5 file.
pub fn comfyui_single_file_plan(component_id: &str, remap_native_wan: bool) -> WeightPlan {
    let rules = if remap_native_wan {
        wan_native_to_diffusers_rules()
    } else {
        vec![
            KeyRule::DropExact {
                exact: "scaled_fp8".into(),
            },
            KeyRule::DropExact {
                exact: "freqs".into(),
            },
        ]
    };
    let mapping_id = if remap_native_wan {
        "wan-comfyui-to-diffusers-v1"
    } else {
        "wan-comfyui-identity-v1"
    };
    WeightPlan::new(
        format!("wan_comfyui_{component_id}_candle"),
        vec![ComponentPlan {
            component_id: component_id.into(),
            required: true,
            subdir: None,
            accepted_dialects: vec![SourceDialect::SingleFile],
            key_rules: KeyRules {
                mapping_id: mapping_id.into(),
                dialect_rules: vec![DialectKeyRules {
                    dialect: Some(SourceDialect::SingleFile),
                    rules,
                    fused_component_prefixes: Vec::new(),
                    ignore_other_fused_components: false,
                }],
            },
            layout_rules: Vec::new(),
            dtype_policy: DtypePolicy {
                default_dtype: PlannedDtype::Bf16,
                islands: vec![DtypeIsland {
                    island_id: "wan-norm-f32".into(),
                    matcher: KeyMatcher::contains("norm"),
                    dtype: PlannedDtype::F32,
                }],
            },
            quant_predicate: QuantPredicate::disabled(),
            tier: ComponentTier::with_floor(
                PlannedQuantTier::Dense,
                "wan-comfyui-fp8-dequant-bf16",
                "ComfyUI scaled-FP8 single-file Wan components dequantize through the checkpoint codec to bf16",
            ),
            block_layout: BlockLayout::Monolithic,
            expectations: WeightExpectation {
                required_keys: Vec::new(),
                required_prefixes: Vec::new(),
                min_tensor_count: 1,
                allow_extra_keys: true,
                require_all_indexed_blocks: false,
            },
        }],
    )
}

/// Single-component [`WeightPlan`] for a native-Wan `.gguf` container (`Q4_K_M` resident `QTensor`).
pub fn gguf_transformer_load_plan() -> WeightPlan {
    let mut comp = wan_transformer_component_plan("transformer", None, WAN_5B_BLOCKS, true, false);
    comp.accepted_dialects = vec![SourceDialect::Gguf];
    comp.expectations = WeightExpectation {
        required_keys: Vec::new(),
        required_prefixes: Vec::new(),
        min_tensor_count: 1,
        allow_extra_keys: true,
        require_all_indexed_blocks: false,
    };
    WeightPlan::new("wan_gguf_transformer_candle", vec![comp])
}

/// Map Candle's [`GgmlDType`] to the portable [`GgufQuantType`] used by [`WeightPlan`] compilation.
pub const fn gguf_quant_type_from_ggml(dtype: GgmlDType) -> GgufQuantType {
    match dtype {
        GgmlDType::F32 => GgufQuantType::F32,
        GgmlDType::F16 => GgufQuantType::F16,
        GgmlDType::BF16 => GgufQuantType::Bf16,
        GgmlDType::Q4_0 => GgufQuantType::Q4_0,
        GgmlDType::Q4_1 => GgufQuantType::Q4_1,
        GgmlDType::Q5_0 => GgufQuantType::Q5_0,
        GgmlDType::Q5_1 => GgufQuantType::Q5_1,
        GgmlDType::Q8_0 => GgufQuantType::Q8_0,
        GgmlDType::Q8_1 => GgufQuantType::Q8_1,
        GgmlDType::Q2K => GgufQuantType::Q2K,
        GgmlDType::Q3K => GgufQuantType::Q3K,
        GgmlDType::Q4K => GgufQuantType::Q4K,
        GgmlDType::Q5K => GgufQuantType::Q5K,
        GgmlDType::Q6K => GgufQuantType::Q6K,
        GgmlDType::Q8K => GgufQuantType::Q8K,
    }
}

/// Build a header-only [`ComponentHeaderInventory`] from a parsed GGUF header without touching
/// tensor payloads (`WGT-1`, `M1`).
pub fn gguf_header_inventory(
    component_id: &str,
    path: &Path,
    content: &gguf_file::Content,
    prepared_pins: Option<&PreparedFilePins>,
) -> Result<ComponentHeaderInventory> {
    let mut base =
        ComponentHeaderInventory::inspect_single_file(component_id, path, prepared_pins, false)
            .map_err(|err| CandleError::from(candle_gen::gen_core::Error::from(err)))?;
    let mut names: Vec<&String> = content.tensor_infos.keys().collect();
    names.sort();
    let mut gguf_tensors = Vec::with_capacity(names.len());
    for name in names {
        if name == "freqs" || name.ends_with(".freqs") {
            continue;
        }
        let info = &content.tensor_infos[name];
        let quant_type = gguf_quant_type_from_ggml(info.ggml_dtype);
        let elements = info.shape.elem_count();
        let block_size = info.ggml_dtype.block_size();
        let data_bytes = elements
            .checked_div(block_size)
            .map_or(0, |blocks| (blocks * info.ggml_dtype.type_size()) as u64);
        gguf_tensors.push(GgufTensorHeader {
            name: name.clone(),
            quant_type,
            shape: info.shape.dims().to_vec(),
            data_bytes,
        });
    }
    base.gguf_tensors = gguf_tensors;
    Ok(base)
}

/// Compile a parsed `.gguf` header against [`gguf_transformer_load_plan`] purely from headers
/// before moving any `QTensor` payload to device.
pub fn compile_gguf_weight_plan(
    path: &Path,
    content: &gguf_file::Content,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
) -> Result<CompiledWeightPlan> {
    let inv = gguf_header_inventory("transformer", path, content, prepared_pins)?;
    let inventory = HeaderInventory::new().with_component(inv);
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let target =
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, selected_tier).with_cancel(cancel);
    compile_weight_plan(&gguf_transformer_load_plan(), &inventory, &codecs, target)
        .map_err(|err| CandleError::from(candle_gen::gen_core::Error::from(err)))
}

/// Compile a Wan component source purely from headers (Stages 1–3) before payload movement.
pub fn compile_component_weight_plan(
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
    use candle_gen::gen_core::weight_plan::{
        RecordingLifecycleHooks, WeightLifecycleStage, WeightPlanError,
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
    fn all_wan_routes_carry_valid_declarative_weight_plans() {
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
            // Every Wan route preserves the Wan VAE f32 dtype island + dense floor.
            let vae = plan.component("vae").expect("wan route has vae");
            assert_eq!(vae.dtype_policy.default_dtype, PlannedDtype::F32);
            assert_eq!(
                vae.tier.floor.as_ref().map(|f| f.minimum_tier),
                Some(PlannedQuantTier::Dense)
            );
        }
    }

    #[test]
    fn wan_gguf_k_quant_compiles_header_only_and_emits_deterministic_receipt() {
        let inv = ComponentHeaderInventory::from_gguf_headers(
            "transformer",
            vec![
                GgufTensorHeader {
                    name: "blocks.0.self_attn.q.weight".into(),
                    quant_type: GgufQuantType::Q4K,
                    shape: vec![512, 512],
                    data_bytes: (512 * 512 / 256) * 144,
                },
                GgufTensorHeader {
                    name: "blocks.0.modulation".into(),
                    quant_type: GgufQuantType::F32,
                    shape: vec![1, 6, 512],
                    data_bytes: 6 * 512 * 4,
                },
                GgufTensorHeader {
                    name: "head.head.weight".into(),
                    quant_type: GgufQuantType::Q6K,
                    shape: vec![64, 512],
                    data_bytes: (64 * 512 / 256) * 210,
                },
                GgufTensorHeader {
                    name: "head.modulation".into(),
                    quant_type: GgufQuantType::F32,
                    shape: vec![1, 2, 512],
                    data_bytes: 2 * 512 * 4,
                },
                GgufTensorHeader {
                    name: "patch_embedding.weight".into(),
                    quant_type: GgufQuantType::F32,
                    shape: vec![512, 48, 1, 2, 2],
                    data_bytes: 512 * 48 * 4 * 4,
                },
            ],
        );
        let plan = gguf_transformer_load_plan();
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let target = WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4));
        let compiled_a = compile_weight_plan(
            &plan,
            &HeaderInventory::new().with_component(inv.clone()),
            &codecs,
            target.clone(),
        )
        .unwrap();
        let compiled_b = compile_weight_plan(
            &plan,
            &HeaderInventory::new().with_component(inv),
            &codecs,
            target,
        )
        .unwrap();
        assert_eq!(
            compiled_a.receipt.plan_digest_sha256,
            compiled_b.receipt.plan_digest_sha256
        );
        let comp = compiled_a.component("transformer").unwrap();
        assert_eq!(comp.dialect, SourceDialect::Gguf);
        assert_eq!(comp.effective_tier, PlannedQuantTier::Q4);
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "blocks.0.attn1.to_q.weight"));
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "blocks.0.scale_shift_table"));
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "proj_out.weight"));
        assert!(comp
            .tensors
            .iter()
            .any(|t| t.logical_key == "scale_shift_table"));
        // Candle Conv3d stays OIDHW (Identity).
        let patch = comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "patch_embedding.weight")
            .unwrap();
        assert_eq!(patch.layout_transform, LayoutTransform::Identity);
        assert_eq!(patch.logical_shape, vec![512, 48, 1, 2, 2]);
    }

    #[test]
    fn wan_stored_ggml_split_tier_and_f32_vae_floor_and_refusals() {
        // 1. Stored-GGML Q4_1 SplitTier compiles header-only.
        let dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "patch_embedding.weight",
                    "BF16",
                    vec![64, 48, 1, 2, 2],
                    64 * 48 * 4 * 2,
                ),
                ("proj_out.weight", "BF16", vec![64, 64], 64 * 64 * 2),
                (
                    "blocks.0.attn1.to_q.weight",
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
        let compiled = compile_component_weight_plan(
            &transformer_load_plan(1),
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
        assert_eq!(
            compiled.receipt.components[0].dialect,
            SourceDialect::SplitTier
        );
        assert!(compiled.receipt.components[0]
            .codecs
            .iter()
            .any(|c| c.codec_id == "stored-ggml-q4-1-v1"));

        // 2. Wan VAE runs F32 dense under Q4 via declared TierFloor, preserving Candle OIDHW.
        let vae_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &vae_dir.path().join("diffusion_pytorch_model.safetensors"),
            &[(
                "decoder.conv_in.weight",
                "F32",
                vec![16, 16, 3, 3, 3],
                16 * 16 * 27 * 4,
            )],
        );
        let mut vae_hooks = RecordingLifecycleHooks::new();
        let vae_compiled = compile_component_weight_plan(
            &vae_load_plan(),
            "vae",
            &WeightsSource::Dir(vae_dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut vae_hooks,
        )
        .unwrap();
        let vae_receipt = &vae_compiled.receipt.components[0];
        assert_eq!(
            vae_receipt.tier_floor_exception.as_deref(),
            Some("wan-vae-f32-dense-floor")
        );
        assert_eq!(vae_receipt.dtype_counts.get("f32"), Some(&1));
        assert_eq!(vae_receipt.layout_transforms_applied, 0);

        // 3. Missing required key refuses BEFORE decode/mmap.
        let bad_dir = tempfile::tempdir().unwrap();
        write_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[(
                "blocks.0.attn1.to_q.weight",
                "BF16",
                vec![64, 64],
                64 * 64 * 2,
            )],
        );
        let mut bad_hooks = RecordingLifecycleHooks::new();
        let err = compile_component_weight_plan(
            &transformer_load_plan(1),
            "transformer",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut bad_hooks,
        )
        .unwrap_err();
        assert!(err.to_string().contains("patch_embedding.weight"));

        // 4. Dialect mismatch: .pth file against Wan plan refuses closed.
        let pth_dir = tempfile::tempdir().unwrap();
        let pth_file = pth_dir.path().join("wan.pth");
        std::fs::write(&pth_file, b"PK").unwrap();
        let mut pth_hooks = RecordingLifecycleHooks::new();
        let err = compile_component_weight_plan(
            &transformer_load_plan(1),
            "transformer",
            &WeightsSource::File(pth_file),
            None,
            None,
            &cancel,
            &mut pth_hooks,
        )
        .unwrap_err();
        assert!(err.to_string().contains("dialect mismatch"));

        // 5. Missing indexed block refuses closed.
        let missing_block_inv = ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::Diffusers,
            vec![
                candle_gen::gen_core::weightsmeta::SafetensorsTensorHeader {
                    name: "patch_embedding.weight".into(),
                    dtype: candle_gen::gen_core::weightsmeta::Dtype::BF16,
                    shape: vec![64, 48, 1, 2, 2],
                    data_bytes: 64 * 48 * 4 * 2,
                },
                candle_gen::gen_core::weightsmeta::SafetensorsTensorHeader {
                    name: "proj_out.weight".into(),
                    dtype: candle_gen::gen_core::weightsmeta::Dtype::BF16,
                    shape: vec![64, 64],
                    data_bytes: 64 * 64 * 2,
                },
                candle_gen::gen_core::weightsmeta::SafetensorsTensorHeader {
                    name: "blocks.0.attn1.to_q.weight".into(),
                    dtype: candle_gen::gen_core::weightsmeta::Dtype::BF16,
                    shape: vec![64, 64],
                    data_bytes: 64 * 64 * 2,
                },
            ],
        );
        let err = compile_weight_plan(
            &transformer_load_plan(2),
            &HeaderInventory::new().with_component(missing_block_inv),
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            WeightPlanError::MissingIndexedBlock { block_index: 1, .. }
        ));
    }

    #[test]
    fn vace_fun_q8_single_file_split_tier_expert_reads_sibling_quantize_config_as_q8() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("quantize_config.json"),
            r#"{"bits":8,"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let file = dir.path().join("high_noise_model.safetensors");
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in [
            (
                "patch_embedding.weight",
                "BF16",
                vec![16, 16, 1, 2, 2],
                16 * 16 * 4 * 2,
            ),
            (
                "vace_patch_embedding.weight",
                "BF16",
                vec![16, 16, 1, 2, 2],
                16 * 16 * 4 * 2,
            ),
            ("proj_out.weight", "BF16", vec![16, 16], 16 * 16 * 2),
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
            (
                "vace_blocks.0.attn1.to_q.weight",
                "U32",
                vec![16, 32],
                16 * 32 * 4,
            ),
            (
                "vace_blocks.0.attn1.to_q.scales",
                "BF16",
                vec![16, 2],
                16 * 2 * 2,
            ),
            (
                "vace_blocks.0.attn1.to_q.biases",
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
            &wan_vace_fun_expert_load_plan("transformer", 1),
            "transformer",
            &WeightsSource::File(file),
            Some(Quant::Q8),
            None,
            &cancel,
            &mut hooks,
        )
        .expect("VACE-Fun Q8 single-file expert beside quantize_config.json must compile as Q8");
        let comp = compiled.component("transformer").unwrap();
        assert_eq!(comp.effective_tier, PlannedQuantTier::Q8);
        let q = comp
            .tensors
            .iter()
            .find(|t| t.logical_key == "blocks.0.attn1.to_q.weight")
            .unwrap();
        assert_eq!(q.logical_shape, vec![16, 128]);
        assert_eq!(
            q.codec,
            candle_gen::gen_core::weight_plan::PlannedTensorCodec::MlxAffine {
                bits: 8,
                group_size: 64,
                scales_key: "blocks.0.attn1.to_q.scales".into(),
                biases_key: "blocks.0.attn1.to_q.biases".into(),
            }
        );
    }
}
