//! Tier 0 header-only compilation, canonical JSON receipt snapshot, refusal, symlink-pin, and
//! 10-stage lifecycle tests (`SW-6992`, `WGT-1`, `WGT-2`, `REG-1`, `M1`, `AP13`).

use std::path::Path;

use serde_json::json;

use crate::checkpoint_codec::{
    CheckpointCodecRegistry, WeightEncoding, BASELINE_CHECKPOINT_CODECS, GGUF_K_QUANT_CODEC,
    MLX_AFFINE_CODEC, STORED_GGML_Q4K_CODEC, STORED_GGML_Q4_0_CODEC, STORED_GGML_Q4_1_CODEC,
    STORED_GGML_Q8_0_CODEC,
};
use crate::load_activity::{LoadActivityContext, LoadActivityObserver};
use crate::runtime::{CancelFlag, LoadSpec, Quant, WeightsSource};
use crate::weightsmeta::{Dtype, SafetensorsTensorHeader};

use super::*;

fn hdr(name: &str, dtype: Dtype, shape: Vec<usize>) -> SafetensorsTensorHeader {
    let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
    SafetensorsTensorHeader {
        name: name.to_owned(),
        dtype,
        shape,
        data_bytes: elems * (dtype.size() as u64),
    }
}

fn write_safetensors_fixture(
    path: &Path,
    tensors: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)],
) {
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                (*name).to_owned(),
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    safetensors::tensor::serialize_to_file(views, &None, path).unwrap();
}

fn minimal_component(id: &str, dialects: Vec<SourceDialect>) -> ComponentPlan {
    ComponentPlan {
        component_id: id.to_owned(),
        required: true,
        subdir: Some(id.to_owned()),
        accepted_dialects: dialects,
        key_rules: KeyRules::identity(format!("{id}-map-v1")),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation::default(),
    }
}

#[test]
fn codec_registry_registers_mlx_affine_stored_ggml_and_gguf_k_quants() {
    let registry = CheckpointCodecRegistry::weight_plan_default();
    assert_eq!(
        registry
            .for_encoding(WeightEncoding::MlxAffine)
            .map(|c| c.codec_id),
        Some(MLX_AFFINE_CODEC.codec_id)
    );
    assert_eq!(
        registry
            .for_stored_ggml(crate::stored_ggml::StoredGgmlBlock::Q4_0)
            .map(|c| c.codec_id),
        Some(STORED_GGML_Q4_0_CODEC.codec_id)
    );
    assert_eq!(
        registry
            .for_stored_ggml(crate::stored_ggml::StoredGgmlBlock::Q4_1)
            .map(|c| c.codec_id),
        Some(STORED_GGML_Q4_1_CODEC.codec_id)
    );
    assert_eq!(
        registry
            .for_stored_ggml(crate::stored_ggml::StoredGgmlBlock::Q8_0)
            .map(|c| c.codec_id),
        Some(STORED_GGML_Q8_0_CODEC.codec_id)
    );
    assert_eq!(
        registry
            .for_stored_ggml(crate::stored_ggml::StoredGgmlBlock::Q4K)
            .map(|c| c.codec_id),
        Some(STORED_GGML_Q4K_CODEC.codec_id)
    );
    assert_eq!(
        registry
            .for_encoding(WeightEncoding::GgufKQuant)
            .map(|c| c.codec_id),
        Some(GGUF_K_QUANT_CODEC.codec_id)
    );
    // Plain U32 and U8 still never route to packed codecs via from_dtype.
    assert_eq!(
        WeightEncoding::from_dtype(Dtype::U32),
        Some(WeightEncoding::UInt32)
    );
    assert_eq!(
        WeightEncoding::from_dtype(Dtype::U8),
        Some(WeightEncoding::UInt8)
    );
}

#[test]
fn snapshot_mlx_affine_split_tier_and_backend_conditional_conv_layout() {
    // 1. Transformer (SplitTier MLX affine Q4 with configurable group_size=32)
    let mut transformer = minimal_component("transformer", vec![SourceDialect::SplitTier]);
    transformer.key_rules = KeyRules {
        mapping_id: "demo-dit-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: Some(SourceDialect::SplitTier),
            rules: vec![KeyRule::AliasBase {
                from: "t_embedder.mlp.0".into(),
                to: "t_embedder.linear1".into(),
                suffixes: vec![
                    ".weight".into(),
                    ".bias".into(),
                    ".scales".into(),
                    ".biases".into(),
                ],
                overwrite: false,
            }],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
    transformer.dtype_policy = DtypePolicy {
        default_dtype: PlannedDtype::Bf16,
        islands: vec![DtypeIsland {
            island_id: "norm-f32".into(),
            matcher: KeyMatcher::contains("norm"),
            dtype: PlannedDtype::F32,
        }],
    };
    transformer.block_layout = BlockLayout::IndexedBlocks {
        prefix: "layers.".into(),
        count: 1,
        streamable: true,
    };
    transformer.expectations = WeightExpectation {
        required_keys: vec![
            KeyExpectation::required("t_embedder.linear1.weight").with_shape(vec![64, 64]),
            KeyExpectation::required("layers.0.attn.to_q.weight")
                .with_shape(vec![128, 128])
                .with_encodings(vec![WeightEncoding::MlxAffine]),
        ],
        required_prefixes: vec!["layers.0.".into()],
        min_tensor_count: 3,
        allow_extra_keys: false,
        require_all_indexed_blocks: true,
    };

    // 2. VAE (Diffusers, backend-conditional Conv2d OIHW->OHWI on MLX vs Identity on Candle,
    //    with a declared TierFloor exception keeping VAE dense under a Q4 selection)
    let mut vae = minimal_component("vae", vec![SourceDialect::Diffusers]);
    vae.layout_rules = vec![LayoutRule {
        rule_id: "conv2d-mlx-ohwi".into(),
        backend: Some(WeightPlanBackend::Mlx),
        dialect: None,
        key_matcher: KeyMatcher::suffix(".weight"),
        rank: Some(4),
        transform: LayoutTransform::OihwToOhwi,
    }];
    vae.tier = ComponentTier::with_floor(
        PlannedQuantTier::Dense,
        "vae-dense-floor",
        "VAE spatial convs stay dense under Q4 base tier",
    );
    vae.expectations = WeightExpectation {
        required_keys: vec![KeyExpectation::required("decoder.conv_in.weight").with_rank(4)],
        ..Default::default()
    };

    let plan = WeightPlan::new("demo_split_tier", vec![transformer, vae]);

    // Build header inventory: Q4 group_size=32 => [128, 128] -> U32 [128, 16], scales/biases [128, 4]
    let tr_inv = ComponentHeaderInventory::from_headers(
        "transformer",
        SourceDialect::SplitTier,
        vec![
            hdr("t_embedder.mlp.0.weight", Dtype::BF16, vec![64, 64]),
            hdr("layers.0.norm.weight", Dtype::BF16, vec![128]),
            hdr("layers.0.attn.to_q.weight", Dtype::U32, vec![128, 16]),
            hdr("layers.0.attn.to_q.scales", Dtype::BF16, vec![128, 4]),
            hdr("layers.0.attn.to_q.biases", Dtype::BF16, vec![128, 4]),
        ],
    )
    .with_config(json!({ "quantization": { "bits": 4, "group_size": 32 } }));

    let vae_inv = ComponentHeaderInventory::from_headers(
        "vae",
        SourceDialect::Diffusers,
        vec![hdr(
            "decoder.conv_in.weight",
            Dtype::BF16,
            vec![32, 16, 3, 3],
        )],
    );

    let inv = HeaderInventory::new()
        .with_component(tr_inv)
        .with_component(vae_inv);
    let codecs = CheckpointCodecRegistry::weight_plan_default();

    let mlx = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
    )
    .unwrap();
    let candle = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap();

    // Backend-conditional layout check: MLX transposes [32,16,3,3] -> [32,3,3,16], Candle keeps OIHW.
    let mlx_conv = &mlx.component("vae").unwrap().tensors[0];
    let candle_conv = &candle.component("vae").unwrap().tensors[0];
    assert_eq!(mlx_conv.layout_transform, LayoutTransform::OihwToOhwi);
    assert_eq!(mlx_conv.logical_shape, vec![32, 3, 3, 16]);
    assert_eq!(candle_conv.layout_transform, LayoutTransform::Identity);
    assert_eq!(candle_conv.logical_shape, vec![32, 16, 3, 3]);

    // Check MLX affine configurable group_size=32 decoded accurately.
    let mlx_q = mlx
        .component("transformer")
        .unwrap()
        .tensors
        .iter()
        .find(|t| t.logical_key == "layers.0.attn.to_q.weight")
        .unwrap();
    assert_eq!(mlx_q.codec_id, "mlx-affine-v1");
    assert_eq!(
        mlx_q.codec,
        PlannedTensorCodec::MlxAffine {
            bits: 4,
            group_size: 32,
            scales_key: "layers.0.attn.to_q.scales".into(),
            biases_key: "layers.0.attn.to_q.biases".into(),
        }
    );

    // Check dtype island applied to norm.
    let norm = mlx
        .component("transformer")
        .unwrap()
        .tensors
        .iter()
        .find(|t| t.logical_key == "layers.0.norm.weight")
        .unwrap();
    assert_eq!(norm.planned_dtype, "f32");
    assert_eq!(norm.dtype_island.as_deref(), Some("norm-f32"));

    // Tier 0 deterministic canonical JSON snapshot test (AP13 bit-identical across runs).
    let mlx_again = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
    )
    .unwrap();
    assert_eq!(
        mlx.receipt.canonical_json().unwrap(),
        mlx_again.receipt.canonical_json().unwrap()
    );
    assert_eq!(
        mlx.receipt.plan_digest_sha256,
        mlx_again.receipt.plan_digest_sha256
    );
    const EXPECTED_PLAN_DIGEST_SHA256: &str =
        "a846a82d1116019186b4c95e370b3eccb38e9d494bb62d728ed3e1f3a70f804f";
    const EXPECTED_CANONICAL_JSON: &str = r#"{
  "schema_version": 1,
  "plan_id": "demo_split_tier",
  "backend": "mlx",
  "selected_tier": "q4",
  "total_source_bytes": 27904,
  "total_planned_resident_bytes": 28160,
  "components": [
    {
      "component_id": "transformer",
      "dialect": "split_tier",
      "mapping_id": "demo-dit-v1",
      "effective_tier": "q4",
      "tier_floor_exception": null,
      "tensor_count": 3,
      "companion_count": 2,
      "source_bytes": 18688,
      "planned_resident_bytes": 18944,
      "layout_transforms_applied": 0,
      "quantized_tensor_count": 1,
      "alignment_fallback_count": 0,
      "codecs": [
        {
          "codec_id": "dense-bf16-v1",
          "tensor_count": 2,
          "source_bytes": 8448,
          "planned_resident_bytes": 8704
        },
        {
          "codec_id": "mlx-affine-v1",
          "tensor_count": 1,
          "source_bytes": 10240,
          "planned_resident_bytes": 10240
        }
      ],
      "dtype_counts": {
        "bf16": 2,
        "f32": 1
      },
      "artifact_seals": []
    },
    {
      "component_id": "vae",
      "dialect": "diffusers",
      "mapping_id": "vae-map-v1",
      "effective_tier": "dense",
      "tier_floor_exception": "vae-dense-floor",
      "tensor_count": 1,
      "companion_count": 0,
      "source_bytes": 9216,
      "planned_resident_bytes": 9216,
      "layout_transforms_applied": 1,
      "quantized_tensor_count": 0,
      "alignment_fallback_count": 0,
      "codecs": [
        {
          "codec_id": "dense-bf16-v1",
          "tensor_count": 1,
          "source_bytes": 9216,
          "planned_resident_bytes": 9216
        }
      ],
      "dtype_counts": {
        "bf16": 1
      },
      "artifact_seals": []
    }
  ],
  "plan_digest_sha256": "a846a82d1116019186b4c95e370b3eccb38e9d494bb62d728ed3e1f3a70f804f"
}"#;
    assert_eq!(mlx.receipt.plan_digest_sha256, EXPECTED_PLAN_DIGEST_SHA256);
    assert_eq!(
        mlx.receipt.canonical_json().unwrap(),
        EXPECTED_CANONICAL_JSON
    );
}

#[test]
fn compiles_stored_ggml_all_four_blocks_and_gguf_k_quants_and_single_file_and_pth() {
    let codecs = CheckpointCodecRegistry::weight_plan_default();

    // 1. Stored GGML Q4_0, Q4_1, Q8_0 (with --keep-q8 override), Q4K
    let ggml_comp = minimal_component("dit", vec![SourceDialect::SplitTier]);
    let ggml_plan = WeightPlan::new("stored_ggml_demo", vec![ggml_comp]);
    let ggml_inv = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SplitTier,
            vec![
                hdr("a.q4_0.weight", Dtype::U8, vec![64, 4, 18]),
                hdr("b.q4_1.weight", Dtype::U8, vec![64, 4, 20]),
                hdr("c.q4k.weight", Dtype::U8, vec![64, 1, 144]),
                hdr("d.keep8.weight", Dtype::U8, vec![64, 4, 34]),
            ],
        )
        .with_config(json!({
            "quantization": {
                "bits": 4,
                "storage": "ggml",
                "overrides": [{ "pattern": "keep8", "bits": 8, "count": 1 }]
            }
        })),
    );
    let ggml_compiled = compile_weight_plan(
        &ggml_plan,
        &ggml_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap();
    let codec_ids: Vec<&str> = ggml_compiled.receipt.components[0]
        .codecs
        .iter()
        .map(|c| c.codec_id.as_str())
        .collect();
    assert_eq!(
        codec_ids,
        vec![
            "stored-ggml-q4-0-v1",
            "stored-ggml-q4-1-v1",
            "stored-ggml-q4k-v1",
            "stored-ggml-q8-0-v1"
        ]
    );

    // 2. GGUF container + GGUF K-quants
    let gguf_comp = minimal_component("dit", vec![SourceDialect::Gguf]);
    let gguf_plan = WeightPlan::new("gguf_demo", vec![gguf_comp]);
    let gguf_inv =
        HeaderInventory::new().with_component(ComponentHeaderInventory::from_gguf_headers(
            "dit",
            vec![
                GgufTensorHeader {
                    name: "layers.0.attn.q.weight".into(),
                    quant_type: GgufQuantType::Q4K,
                    shape: vec![256, 256],
                    data_bytes: 36_864,
                },
                GgufTensorHeader {
                    name: "layers.0.attn.k.weight".into(),
                    quant_type: GgufQuantType::Q6K,
                    shape: vec![256, 256],
                    data_bytes: 53_760,
                },
                GgufTensorHeader {
                    name: "layers.0.norm.weight".into(),
                    quant_type: GgufQuantType::F16,
                    shape: vec![256],
                    data_bytes: 512,
                },
            ],
        ));
    let gguf_compiled = compile_weight_plan(
        &gguf_plan,
        &gguf_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap();
    let gguf_codecs: Vec<&str> = gguf_compiled.receipt.components[0]
        .codecs
        .iter()
        .map(|c| c.codec_id.as_str())
        .collect();
    assert_eq!(gguf_codecs, vec!["gguf-container-v1", "gguf-k-quant-v1"]);

    // 3. SingleFile ComfyUI fused checkpoint with SplitRows + DropExact
    let mut sf_comp = minimal_component("dit", vec![SourceDialect::SingleFile]);
    sf_comp.key_rules = KeyRules {
        mapping_id: "comfy-fused-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: Some(SourceDialect::SingleFile),
            rules: vec![
                KeyRule::DropExact {
                    exact: "scaled_fp8".into(),
                },
                KeyRule::SplitRows {
                    suffix: ".attention.qkv.weight".into(),
                    outputs: vec![
                        RowSplitOutput {
                            output_suffix: ".attention.to_q.weight".into(),
                            row_start: 0,
                            row_len: 64,
                            half_swap: false,
                        },
                        RowSplitOutput {
                            output_suffix: ".attention.to_k.weight".into(),
                            row_start: 64,
                            row_len: 64,
                            half_swap: false,
                        },
                        RowSplitOutput {
                            output_suffix: ".attention.to_v.weight".into(),
                            row_start: 128,
                            row_len: 64,
                            half_swap: false,
                        },
                    ],
                },
            ],
            fused_component_prefixes: vec!["model.diffusion_model.".into()],
            ignore_other_fused_components: true,
        }],
    };
    let sf_plan = WeightPlan::new("single_file_demo", vec![sf_comp]);
    let sf_inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "dit",
        SourceDialect::SingleFile,
        vec![
            hdr("scaled_fp8", Dtype::BF16, vec![1]),
            hdr(
                "model.diffusion_model.layers.0.attention.qkv.weight",
                Dtype::BF16,
                vec![192, 64],
            ),
            hdr(
                "first_stage_model.conv_in.weight",
                Dtype::BF16,
                vec![16, 16, 3, 3],
            ),
        ],
    ));
    let sf_compiled = compile_weight_plan(
        &sf_plan,
        &sf_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap();
    let logical_keys: Vec<&str> = sf_compiled
        .component("dit")
        .unwrap()
        .tensors
        .iter()
        .map(|t| t.logical_key.as_str())
        .collect();
    assert_eq!(
        logical_keys,
        vec![
            "layers.0.attention.to_k.weight",
            "layers.0.attention.to_q.weight",
            "layers.0.attention.to_v.weight",
        ]
    );
    assert_eq!(
        sf_compiled.component("dit").unwrap().dropped_keys,
        vec!["scaled_fp8"]
    );

    // 4. .pth and ShardedSafetensors dialects
    for dialect in [SourceDialect::Pth, SourceDialect::ShardedSafetensors] {
        let comp = minimal_component("weights", vec![dialect]);
        let plan = WeightPlan::new("dialect_check", vec![comp]);
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "weights",
            dialect,
            vec![hdr("proj.weight", Dtype::F16, vec![32, 32])],
        ));
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .unwrap();
        assert_eq!(compiled.receipt.components[0].dialect, dialect);
    }
}

#[test]
fn fail_closed_refusals_before_payload_movement() {
    let full_codecs = CheckpointCodecRegistry::weight_plan_default();

    // 1. Missing required key
    let mut comp = minimal_component("dit", vec![SourceDialect::Diffusers]);
    comp.expectations.required_keys = vec![KeyExpectation::required("missing.weight")];
    let plan = WeightPlan::new("refuse_missing", vec![comp]);
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "dit",
        SourceDialect::Diffusers,
        vec![hdr("present.weight", Dtype::BF16, vec![16, 16])],
    ));
    let err = compile_weight_plan(
        &plan,
        &inv,
        &full_codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        WeightPlanError::MissingRequiredKey { ref logical_key, .. } if logical_key == "missing.weight"
    ));

    // 2. Dialect mismatch
    let plan = WeightPlan::new(
        "refuse_dialect",
        vec![minimal_component("dit", vec![SourceDialect::Diffusers])],
    );
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "dit",
        SourceDialect::Gguf,
        Vec::new(),
    ));
    let err = compile_weight_plan(
        &plan,
        &inv,
        &full_codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        WeightPlanError::DialectMismatch {
            detected: SourceDialect::Gguf,
            ..
        }
    ));

    // 3. Unsupported codec (baseline registry without MLX affine or stored GGML)
    let baseline_only =
        CheckpointCodecRegistry::new(BASELINE_CHECKPOINT_CODECS.iter().copied()).unwrap();
    let plan = WeightPlan::new(
        "refuse_codec",
        vec![minimal_component("dit", vec![SourceDialect::SplitTier])],
    );
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "dit",
        SourceDialect::SplitTier,
        vec![hdr("proj.weight", Dtype::U8, vec![64, 2, 20])],
    ));
    let err = compile_weight_plan(
        &plan,
        &inv,
        &baseline_only,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap_err();
    assert!(matches!(err, WeightPlanError::UnsupportedCodec { .. }));

    // 4. Tier-floor violation (component overrides to Dense under Q4 selection with NO TierFloor)
    let mut comp = minimal_component("control", vec![SourceDialect::Diffusers]);
    comp.tier.override_tier = Some(PlannedQuantTier::Dense);
    let plan = WeightPlan::new("refuse_tier", vec![comp]);
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "control",
        SourceDialect::Diffusers,
        vec![hdr("proj.weight", Dtype::BF16, vec![32, 32])],
    ));
    let err = compile_weight_plan(
        &plan,
        &inv,
        &full_codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        WeightPlanError::TierIntegrityViolation {
            effective_tier: PlannedQuantTier::Dense,
            selected_tier: PlannedQuantTier::Q4,
            ..
        }
    ));

    // 5. Duplicate/ambiguous logical key mapping
    let mut comp = minimal_component("dit", vec![SourceDialect::Diffusers]);
    comp.key_rules = KeyRules {
        mapping_id: "dup-test".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: None,
            rules: vec![KeyRule::ReplaceExact {
                from: "b.weight".into(),
                to: "a.weight".into(),
            }],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
    let plan = WeightPlan::new("refuse_dup", vec![comp]);
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "dit",
        SourceDialect::Diffusers,
        vec![
            hdr("a.weight", Dtype::BF16, vec![16, 16]),
            hdr("b.weight", Dtype::BF16, vec![16, 16]),
        ],
    ));
    let err = compile_weight_plan(
        &plan,
        &inv,
        &full_codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        WeightPlanError::DuplicateLogicalKey { ref logical_key, .. } if logical_key == "a.weight"
    ));

    // 6. Quantization alignment refusal (AlignmentFallback::Refuse)
    let mut comp = minimal_component("dit", vec![SourceDialect::Diffusers]);
    comp.quant_predicate = QuantPredicate {
        enabled: true,
        quantizable: KeyMatcher::suffix(".weight"),
        excluded: Vec::new(),
        min_rank: 2,
        group_size: 64,
        alignment_fallback: AlignmentFallback::Refuse,
    };
    let plan = WeightPlan::new("refuse_align", vec![comp]);
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "dit",
        SourceDialect::Diffusers,
        vec![hdr("proj.weight", Dtype::BF16, vec![64, 50])],
    ));
    let err = compile_weight_plan(
        &plan,
        &inv,
        &full_codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        WeightPlanError::QuantAlignmentRefused {
            in_features: 50,
            group_size: 64,
            ..
        }
    ));
}

#[cfg(unix)]
#[test]
fn symlink_extension_dispatch_and_prepared_file_pins_preserve_portable_identity() {
    let dir = tempfile::tempdir().unwrap();
    let blobs = dir.path().join("blobs");
    let snap = dir.path().join("snapshots").join("rev1");
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::create_dir_all(&snap).unwrap();

    // Extensionless canonical blob (Hugging Face hub cache layout), reached via .safetensors symlink.
    let blob_path = blobs.join("deadbeef0123456789");
    let zeros = vec![0u8; 16 * 16 * 2];
    write_safetensors_fixture(
        &blob_path,
        &[("proj.weight", safetensors::Dtype::BF16, vec![16, 16], zeros)],
    );
    let link_path = snap.join("model.safetensors");
    std::os::unix::fs::symlink(&blob_path, &link_path).unwrap();

    // Prepare file pins on LoadSpec using the lexical symlink path.
    let mut spec = LoadSpec::new(WeightsSource::File(link_path.clone()));
    spec.prepare_file_sources().unwrap();

    // Inspect header-only: must dispatch SingleFile from lexical `.safetensors` extension
    // (NOT canonicalize to extensionless `deadbeef0123456789`!).
    let comp_inv = ComponentHeaderInventory::inspect_single_file(
        "dit",
        &link_path,
        Some(spec.prepared_file_pins()),
        false,
    )
    .unwrap();
    assert_eq!(comp_inv.dialect, SourceDialect::SingleFile);
    assert_eq!(comp_inv.artifact_seals.len(), 1);
    assert_eq!(comp_inv.artifact_seals[0].len(), 64);

    let plan = WeightPlan::new(
        "symlink_demo",
        vec![minimal_component("dit", vec![SourceDialect::SingleFile])],
    );
    let compiled = compile_weight_plan(
        &plan,
        &HeaderInventory::new().with_component(comp_inv),
        &CheckpointCodecRegistry::weight_plan_default(),
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .unwrap();

    // Receipt must carry portable SHA-256 seal and zero worker-local paths (M1).
    let json = compiled.receipt.canonical_json().unwrap();
    assert!(!json.contains("deadbeef0123456789"));
    assert!(!json.contains(&dir.path().display().to_string()));
    assert_eq!(compiled.receipt.components[0].artifact_seals.len(), 1);

    // Mutate blob after pin -> must fail closed with ArtifactSealDrift before header read.
    let mutated = vec![1u8; 16 * 16 * 2];
    write_safetensors_fixture(
        &blob_path,
        &[(
            "proj.weight",
            safetensors::Dtype::BF16,
            vec![16, 16],
            mutated,
        )],
    );
    let err = ComponentHeaderInventory::inspect_single_file(
        "dit",
        &link_path,
        Some(spec.prepared_file_pins()),
        false,
    )
    .unwrap_err();
    assert!(matches!(err, WeightPlanError::ArtifactSealDrift { .. }));
}

#[test]
fn ten_stage_lifecycle_hook_ordering_activity_and_cancel_checkpoints() {
    use std::sync::{Arc, Mutex};

    let activities = Arc::new(Mutex::new(Vec::new()));
    let sink = activities.clone();
    let _observer = LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));
    let ctx = LoadActivityContext::capture();
    let cancel = CancelFlag::new();
    let mut hooks = RecordingLifecycleHooks::new();
    let mut driver = WeightLifecycleDriver::new(
        "transformer",
        "transformer/model.safetensors",
        &cancel,
        ctx,
        &mut hooks,
    );

    for stage in WeightLifecycleStage::ALL {
        driver
            .run_stage(stage, Some(stage.as_str()), || Ok::<_, String>(()))
            .unwrap();
    }
    assert!(driver.is_complete());
    assert_eq!(driver.completed_stages(), &WeightLifecycleStage::ALL);
    assert_eq!(hooks.entered_stages(), WeightLifecycleStage::ALL.to_vec());
    assert_eq!(hooks.exited_stages(), WeightLifecycleStage::ALL.to_vec());

    // Activity observer saw all three LoadActivityPhases without breaking consumer enums
    // and without fabricating synthetic stage-ordinal `/10` file counts when inventory is unknown.
    let observed = activities.lock().unwrap();
    assert!(observed
        .iter()
        .flatten()
        .any(|a| a.phase == crate::load_activity::LoadActivityPhase::Checking));
    assert!(observed
        .iter()
        .flatten()
        .any(|a| a.phase == crate::load_activity::LoadActivityPhase::Verifying));
    assert!(observed
        .iter()
        .flatten()
        .any(|a| a.phase == crate::load_activity::LoadActivityPhase::Loading));
    assert!(
        observed.iter().flatten().all(|a| a.total_files.is_none()),
        "unknown inventory must leave total_files = None instead of fabricating stage counts"
    );

    // Out-of-order stage is refused immediately.
    let mut hooks2 = RecordingLifecycleHooks::new();
    let mut driver2 = WeightLifecycleDriver::new(
        "vae",
        "vae/model.safetensors",
        &cancel,
        LoadActivityContext::default(),
        &mut hooks2,
    );
    let err = driver2
        .run_stage(WeightLifecycleStage::Plan, None, || Ok::<_, String>(()))
        .unwrap_err();
    assert!(matches!(
        err,
        WeightLifecycleError::OutOfOrder {
            expected: WeightLifecycleStage::Stage,
            actual: WeightLifecycleStage::Plan,
            ..
        }
    ));

    // CancelFlag trips cleanly before entering stage 3 (Plan).
    let cancel3 = CancelFlag::new();
    let mut hooks3 = RecordingLifecycleHooks::new();
    let mut driver3 = WeightLifecycleDriver::new(
        "transformer",
        "transformer/model.safetensors",
        &cancel3,
        LoadActivityContext::default(),
        &mut hooks3,
    );
    driver3
        .run_stage(WeightLifecycleStage::Stage, None, || Ok::<_, String>(()))
        .unwrap();
    driver3
        .run_stage(WeightLifecycleStage::PinSeal, None, || {
            cancel3.cancel();
            Ok::<_, String>(())
        })
        .unwrap_err();
    assert_eq!(
        hooks3.entered_stages(),
        vec![WeightLifecycleStage::Stage, WeightLifecycleStage::PinSeal]
    );
}

#[test]
fn tier_integrity_refuses_dense_source_when_quant_predicate_disabled() {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "vae",
        SourceDialect::Diffusers,
        vec![hdr(
            "decoder.conv_in.weight",
            Dtype::BF16,
            vec![16, 16, 3, 3],
        )],
    ));

    // Dense source + quant_predicate.enabled == false + no TierFloor under Q4 MUST refuse closed
    // instead of silently bypassing TierIntegrityPolicy or falsely reporting effective_tier="q4".
    let strict_plan = WeightPlan::new(
        "dense_no_floor",
        vec![minimal_component("vae", vec![SourceDialect::Diffusers])],
    );
    let err = compile_weight_plan(
        &strict_plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            WeightPlanError::TierIntegrityViolation {
                effective_tier: PlannedQuantTier::Dense,
                selected_tier: PlannedQuantTier::Q4,
                ..
            }
        ),
        "expected TierIntegrityViolation(Dense vs Q4), got: {err:?}"
    );

    // When TierIntegrityPolicy::enforce_strict is false, receipt must still truthfully report Dense.
    let mut relaxed_plan = strict_plan.clone();
    relaxed_plan.tier_integrity.enforce_strict = false;
    let relaxed = compile_weight_plan(
        &relaxed_plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap();
    assert_eq!(
        relaxed.receipt.components[0].effective_tier,
        PlannedQuantTier::Dense
    );

    // Declaring an explicit TierFloor admits Dense under Q4 and records the exception id.
    let mut floored_comp = minimal_component("vae", vec![SourceDialect::Diffusers]);
    floored_comp.tier = ComponentTier::with_floor(
        PlannedQuantTier::Dense,
        "vae-dense-floor",
        "VAE spatial convolutions stay dense",
    );
    let floored_plan = WeightPlan::new("dense_with_floor", vec![floored_comp]);
    let floored = compile_weight_plan(
        &floored_plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap();
    assert_eq!(
        floored.receipt.components[0].effective_tier,
        PlannedQuantTier::Dense
    );
    assert_eq!(
        floored.receipt.components[0]
            .tier_floor_exception
            .as_deref(),
        Some("vae-dense-floor")
    );
}

#[test]
fn gguf_tier_inference_is_permutation_invariant_and_excludes_dense_from_quantized_count() {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let plan = WeightPlan::new(
        "gguf_mixed_perm",
        vec![minimal_component("dit", vec![SourceDialect::Gguf])],
    );

    // Mixed-quant GGUF: dominant Q4K (36_864 B) + Q6K (53_760 B) vs small Q8_0 (4_096 B), plus
    // two unquantized dense norms (F16 + F32).
    let base_headers = vec![
        GgufTensorHeader {
            name: "layers.0.attn.q.weight".into(),
            quant_type: GgufQuantType::Q4K,
            shape: vec![256, 256],
            data_bytes: 36_864,
        },
        GgufTensorHeader {
            name: "layers.0.attn.k.weight".into(),
            quant_type: GgufQuantType::Q6K,
            shape: vec![256, 256],
            data_bytes: 53_760,
        },
        GgufTensorHeader {
            name: "layers.0.attn.out.weight".into(),
            quant_type: GgufQuantType::Q8_0,
            shape: vec![64, 64],
            data_bytes: 4_096,
        },
        GgufTensorHeader {
            name: "layers.0.norm1.weight".into(),
            quant_type: GgufQuantType::F16,
            shape: vec![256],
            data_bytes: 512,
        },
        GgufTensorHeader {
            name: "layers.0.norm2.weight".into(),
            quant_type: GgufQuantType::F32,
            shape: vec![256],
            data_bytes: 1_024,
        },
    ];

    let mut reversed_headers = base_headers.clone();
    reversed_headers.reverse();
    let mut rotated_headers = base_headers.clone();
    rotated_headers.rotate_left(2);

    let mut receipts = Vec::new();
    for headers in [base_headers, reversed_headers, rotated_headers] {
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_gguf_headers("dit", headers));
        let compiled = compile_weight_plan(
            &plan,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        // Only the 3 actually quantized tensors (Q4K, Q6K, Q8_0) count as quantized; F16/F32 do NOT!
        assert_eq!(compiled.receipt.components[0].tensor_count, 5);
        assert_eq!(compiled.receipt.components[0].quantized_tensor_count, 3);
        assert_eq!(
            compiled.receipt.components[0].effective_tier,
            PlannedQuantTier::Q4
        );
        receipts.push(compiled.receipt);
    }

    // All permutations must yield bit-identical receipts and plan digests.
    assert_eq!(receipts[0], receipts[1]);
    assert_eq!(receipts[0], receipts[2]);
    assert_eq!(
        receipts[0].plan_digest_sha256,
        receipts[1].plan_digest_sha256
    );
    assert_eq!(
        receipts[0].plan_digest_sha256,
        receipts[2].plan_digest_sha256
    );
}

#[test]
fn fused_single_file_scopes_companions_and_reconciles_codec_source_bytes() {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let mut dit_comp = minimal_component("dit", vec![SourceDialect::SingleFile]);
    dit_comp.key_rules = KeyRules {
        mapping_id: "fused-dit-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: Some(SourceDialect::SingleFile),
            rules: vec![KeyRule::DropExact {
                exact: "scaled_fp8".into(),
            }],
            fused_component_prefixes: vec!["model.diffusion_model.".into()],
            ignore_other_fused_components: true,
        }],
    };
    let plan = WeightPlan::new("fused_companion_scope", vec![dit_comp]);

    let dit_desc = br#"{"format":"float8_e4m3fn"}"#.to_vec();
    let te_desc = br#"{"format":"float8_e4m3fn"}"#.to_vec();
    let mut descriptors = std::collections::BTreeMap::new();
    descriptors.insert(
        "model.diffusion_model.layers.0.proj.comfy_quant".into(),
        dit_desc.clone(),
    );
    descriptors.insert(
        "text_encoder.model.layers.0.q_proj.comfy_quant".into(),
        te_desc.clone(),
    );

    let inv = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SingleFile,
            vec![
                hdr("scaled_fp8", Dtype::BF16, vec![1]),
                // Active component (DiT): FP8 weight + weight_scale + comfy_quant descriptor
                hdr(
                    "model.diffusion_model.layers.0.proj.weight",
                    Dtype::F8_E4M3,
                    vec![64, 64],
                ),
                hdr(
                    "model.diffusion_model.layers.0.proj.weight_scale",
                    Dtype::F32,
                    vec![1],
                ),
                hdr(
                    "model.diffusion_model.layers.0.proj.comfy_quant",
                    Dtype::U8,
                    vec![dit_desc.len()],
                ),
                // Sibling fused component (text_encoder): FP8 weight + weight_scale + comfy_quant
                // MUST NOT leak into `dit` companions or byte totals!
                hdr(
                    "text_encoder.model.layers.0.q_proj.weight",
                    Dtype::F8_E4M3,
                    vec![64, 64],
                ),
                hdr(
                    "text_encoder.model.layers.0.q_proj.weight_scale",
                    Dtype::F32,
                    vec![1],
                ),
                hdr(
                    "text_encoder.model.layers.0.q_proj.comfy_quant",
                    Dtype::U8,
                    vec![te_desc.len()],
                ),
                // Sibling fused component (VAE) with MLX affine companions: MUST NOT leak either!
                hdr("first_stage_model.mid.q.weight", Dtype::U32, vec![64, 8]),
                hdr("first_stage_model.mid.q.scales", Dtype::BF16, vec![64, 1]),
                hdr("first_stage_model.mid.q.biases", Dtype::BF16, vec![64, 1]),
            ],
        )
        .with_comfy_descriptors(descriptors),
    );

    let compiled = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap();
    let comp = compiled.component("dit").unwrap();
    let receipt = &compiled.receipt.components[0];

    // Zero companion leakage from `text_encoder.*` or `first_stage_model.*`.
    assert_eq!(
        comp.companions,
        vec![
            "model.diffusion_model.layers.0.proj.comfy_quant".to_owned(),
            "model.diffusion_model.layers.0.proj.weight_scale".to_owned(),
        ]
    );
    assert_eq!(receipt.companion_count, 2);

    // Exact source & resident byte accounting:
    // source_bytes = weight (4096) + weight_scale (4) + comfy_quant (26)
    // planned_resident_bytes = weight (4096) + retained weight_scale (4) (descriptor JSON is 0 resident)
    let expected_source = 64 * 64 + 4 + dit_desc.len() as u64;
    let expected_resident = 64 * 64 + 4;
    assert_eq!(receipt.source_bytes, expected_source);
    assert_eq!(receipt.planned_resident_bytes, expected_resident);

    // sum(codecs[].source_bytes) == component.source_bytes and same for planned_resident_bytes.
    let codec_source_sum: u64 = receipt.codecs.iter().map(|c| c.source_bytes).sum();
    let codec_resident_sum: u64 = receipt
        .codecs
        .iter()
        .map(|c| c.planned_resident_bytes)
        .sum();
    assert_eq!(codec_source_sum, receipt.source_bytes);
    assert_eq!(codec_resident_sum, receipt.planned_resident_bytes);
}

#[test]
fn comfy_quantization_metadata_validates_int8_per_row_conflicts_relative_prefixes_and_unpadded_shapes(
) {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let mut comp = minimal_component("dit", vec![SourceDialect::SingleFile]);
    comp.key_rules = KeyRules {
        mapping_id: "comfy-meta-v1".into(),
        dialect_rules: vec![DialectKeyRules {
            dialect: Some(SourceDialect::SingleFile),
            rules: vec![KeyRule::StripPrefix {
                prefix: "model.diffusion_model.".into(),
            }],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
    let plan = WeightPlan::new("comfy_meta_validation", vec![comp]);

    // 1. Standalone `_quantization_metadata` int8 without `per_row: true` MUST fail (`Int8NotPerRow`).
    let int8_meta =
        r#"{"format_version":"1.0","layers":{"layers.0.proj":{"format":"int8_tensorwise"}}}"#;
    let inv_int8 = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SingleFile,
            vec![
                hdr(
                    "model.diffusion_model.layers.0.proj.weight",
                    Dtype::I8,
                    vec![64, 64],
                ),
                hdr(
                    "model.diffusion_model.layers.0.proj.weight_scale",
                    Dtype::F32,
                    vec![64],
                ),
            ],
        )
        .with_quantization_metadata(int8_meta),
    );
    let err = compile_weight_plan(
        &plan,
        &inv_int8,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { ref detail, .. } if detail.contains("per_row")),
        "expected Int8NotPerRow refusal, got: {err:?}"
    );

    // 2. Conflicting `.comfy_quant` blob vs `_quantization_metadata` MUST fail closed.
    let blob = br#"{"format":"float8_e4m3fn"}"#.to_vec();
    let conflict_meta =
        r#"{"format_version":"1.0","layers":{"layers.0.proj":{"format":"float8_e5m2"}}}"#;
    let mut desc_map = std::collections::BTreeMap::new();
    desc_map.insert(
        "model.diffusion_model.layers.0.proj.comfy_quant".into(),
        blob.clone(),
    );
    let inv_conflict = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SingleFile,
            vec![
                hdr(
                    "model.diffusion_model.layers.0.proj.weight",
                    Dtype::F8_E4M3,
                    vec![64, 64],
                ),
                hdr(
                    "model.diffusion_model.layers.0.proj.weight_scale",
                    Dtype::F32,
                    vec![1],
                ),
                hdr(
                    "model.diffusion_model.layers.0.proj.comfy_quant",
                    Dtype::U8,
                    vec![blob.len()],
                ),
            ],
        )
        .with_comfy_descriptors(desc_map)
        .with_quantization_metadata(conflict_meta),
    );
    let err = compile_weight_plan(
        &plan,
        &inv_conflict,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { ref detail, .. } if detail.contains("conflict") || detail.contains("disagree") || detail.contains("float8_e5m2")),
        "expected descriptor conflict refusal, got: {err:?}"
    );

    // 3. Relative prefix resolution (`layers.0.*` -> `model.diffusion_model.layers.0.*`) AND
    //    logical unpadded shapes for both NVFP4 (`U8 [64, 32]` + `orig_shape: [50, 64]` -> `[50, 64]`)
    //    and MXFP8 (`F8_E4M3 [64, 64]` + `orig_shape: [50, 64]` -> `[50, 64]`).
    let nvfp4_scale_shape = crate::comfy_quant::nvfp4_scale_shape([64, 64]).to_vec();
    let mxfp8_scale_shape = crate::comfy_quant::mxfp8_scale_shape([64, 64]).to_vec();
    let mixed_meta = r#"{
        "format_version": "1.0",
        "layers": {
            "layers.0.nv": { "format": "nvfp4", "orig_shape": [50, 64] },
            "layers.0.mx": { "format": "mxfp8", "orig_shape": [50, 64] }
        }
    }"#;
    let inv_valid = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SingleFile,
            vec![
                hdr(
                    "model.diffusion_model.layers.0.nv.weight",
                    Dtype::U8,
                    vec![64, 32],
                ),
                hdr(
                    "model.diffusion_model.layers.0.nv.weight_scale",
                    Dtype::F8_E4M3,
                    nvfp4_scale_shape,
                ),
                hdr(
                    "model.diffusion_model.layers.0.nv.weight_scale_2",
                    Dtype::F32,
                    vec![1],
                ),
                hdr(
                    "model.diffusion_model.layers.0.mx.weight",
                    Dtype::F8_E4M3,
                    vec![64, 64],
                ),
                hdr(
                    "model.diffusion_model.layers.0.mx.weight_scale",
                    Dtype::U8,
                    mxfp8_scale_shape,
                ),
            ],
        )
        .with_quantization_metadata(mixed_meta),
    );
    let compiled = compile_weight_plan(
        &plan,
        &inv_valid,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap();
    let dit = compiled.component("dit").unwrap();
    let nv = dit
        .tensors
        .iter()
        .find(|t| t.logical_key == "layers.0.nv.weight")
        .unwrap();
    let mx = dit
        .tensors
        .iter()
        .find(|t| t.logical_key == "layers.0.mx.weight")
        .unwrap();
    assert_eq!(nv.codec_id, "nvfp4-v1");
    assert_eq!(nv.logical_shape, vec![50, 64]);
    assert_eq!(mx.codec_id, "mxfp8-v1");
    assert_eq!(mx.logical_shape, vec![50, 64]);
}

#[test]
fn mlx_affine_3bit_and_6bit_refuse_unaligned_packed_width() {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let plan = WeightPlan::new(
        "mlx_affine_alignment",
        vec![minimal_component("dit", vec![SourceDialect::SplitTier])],
    );

    // bits=3, shape=[32, 5]: 5 * 32 = 160 is NOT divisible by 3 -> must refuse!
    let inv_3bit_bad = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SplitTier,
            vec![
                hdr("proj.weight", Dtype::U32, vec![32, 5]),
                hdr("proj.scales", Dtype::BF16, vec![32, 1]),
                hdr("proj.biases", Dtype::BF16, vec![32, 1]),
            ],
        )
        .with_config(json!({ "quantization": { "bits": 3, "group_size": 32 } })),
    );
    let err = compile_weight_plan(
        &plan,
        &inv_3bit_bad,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { ref detail, .. } if detail.contains("not divisible by bits=3")),
        "expected MalformedPackedSurface for unaligned 3-bit width, got: {err:?}"
    );

    // bits=6, shape=[32, 5]: 5 * 32 = 160 is NOT divisible by 6 -> must refuse!
    let inv_6bit_bad = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SplitTier,
            vec![
                hdr("proj.weight", Dtype::U32, vec![32, 5]),
                hdr("proj.scales", Dtype::BF16, vec![32, 1]),
                hdr("proj.biases", Dtype::BF16, vec![32, 1]),
            ],
        )
        .with_config(json!({ "quantization": { "bits": 6, "group_size": 32 } })),
    );
    let err = compile_weight_plan(
        &plan,
        &inv_6bit_bad,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { ref detail, .. } if detail.contains("not divisible by bits=6")),
        "expected MalformedPackedSurface for unaligned 6-bit width, got: {err:?}"
    );

    // bits=3, shape=[32, 6]: 6 * 32 = 192 / 3 = 64 logical cols (group_size=32 -> 2 scale cols) succeeds!
    let inv_3bit_ok = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "dit",
            SourceDialect::SplitTier,
            vec![
                hdr("proj.weight", Dtype::U32, vec![32, 6]),
                hdr("proj.scales", Dtype::BF16, vec![32, 2]),
                hdr("proj.biases", Dtype::BF16, vec![32, 2]),
            ],
        )
        .with_config(json!({ "quantization": { "bits": 3, "group_size": 32 } })),
    );
    let ok = compile_weight_plan(
        &plan,
        &inv_3bit_ok,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
    )
    .unwrap();
    assert_eq!(
        ok.component("dit").unwrap().tensors[0].logical_shape,
        vec![32, 64]
    );
}

#[test]
fn prepared_file_pins_fail_closed_when_inspected_path_is_absent() {
    let dir = tempfile::tempdir().unwrap();
    let pinned_file = dir.path().join("pinned.safetensors");
    let unpinned_file = dir.path().join("unpinned.safetensors");
    let zeros = vec![0u8; 8 * 8 * 2];
    write_safetensors_fixture(
        &pinned_file,
        &[(
            "a.weight",
            safetensors::Dtype::BF16,
            vec![8, 8],
            zeros.clone(),
        )],
    );
    write_safetensors_fixture(
        &unpinned_file,
        &[("b.weight", safetensors::Dtype::BF16, vec![8, 8], zeros)],
    );

    let mut spec = LoadSpec::new(WeightsSource::File(pinned_file.clone()));
    spec.prepare_file_sources().unwrap();
    assert!(spec.prepared_file_pins().is_prepared());

    // Inspecting the pinned file succeeds.
    ComponentHeaderInventory::inspect_single_file(
        "dit",
        &pinned_file,
        Some(spec.prepared_file_pins()),
        false,
    )
    .unwrap();

    // Inspecting a different file absent from the prepared pin map MUST fail closed.
    let err = ComponentHeaderInventory::inspect_single_file(
        "dit",
        &unpinned_file,
        Some(spec.prepared_file_pins()),
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::ArtifactSealDrift { .. }),
        "expected ArtifactSealDrift when path is absent from prepared pins, got: {err:?}"
    );
}

#[test]
fn publisher_nvfp4_compiles_without_comfy_quant_and_validates_geometry_fail_closed() {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let comp = minimal_component("transformer", vec![SourceDialect::SingleFile]);
    let plan = WeightPlan::new("publisher_nvfp4_test", vec![comp]);

    // 1. Real publisher NVFP4 layout (BFL FLUX.3 `base.nvfp4`): rank-2 U8 `[3072, 1536]` +
    //    F8_E4M3 `.weight_scale` `[3072, 192]` + F32 `.weight_scale_2` `[]` + F32 `.input_scale` `[]`
    //    with NO `.comfy_quant` and NO `_quantization_metadata`.
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "transformer",
        SourceDialect::SingleFile,
        vec![
            hdr(
                "content_mode_blocks.image.1.attn_out.weight",
                Dtype::U8,
                vec![3072, 1536],
            ),
            hdr(
                "content_mode_blocks.image.1.attn_out.weight_scale",
                Dtype::F8_E4M3,
                vec![3072, 192],
            ),
            hdr(
                "content_mode_blocks.image.1.attn_out.weight_scale_2",
                Dtype::F32,
                vec![],
            ),
            hdr(
                "content_mode_blocks.image.1.attn_out.input_scale",
                Dtype::F32,
                vec![],
            ),
        ],
    ));
    let compiled = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .expect("publisher NVFP4 must compile cleanly without .comfy_quant");
    let c = compiled.component("transformer").unwrap();
    assert_eq!(c.tensors.len(), 1);
    let t = &c.tensors[0];
    assert_eq!(t.codec_id, "nvfp4-v1");
    assert_eq!(t.logical_shape, vec![3072, 3072]);
    assert_eq!(
        t.codec,
        PlannedTensorCodec::ComfyQuant {
            format: "nvfp4".into(),
            companions: vec![
                "content_mode_blocks.image.1.attn_out.weight_scale".into(),
                "content_mode_blocks.image.1.attn_out.weight_scale_2".into(),
                "content_mode_blocks.image.1.attn_out.input_scale".into(),
            ],
        }
    );

    // 2. Bad NVFP4 block-scale geometry MUST fail closed with `MalformedPackedSurface`.
    let bad_scale_inv =
        HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::SingleFile,
            vec![
                hdr("proj.weight", Dtype::U8, vec![128, 64]),
                hdr("proj.weight_scale", Dtype::F8_E4M3, vec![128, 4]), // expected [128, 8]
                hdr("proj.weight_scale_2", Dtype::F32, vec![]),
            ],
        ));
    let err = compile_weight_plan(
        &plan,
        &bad_scale_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { .. }),
        "malformed publisher NVFP4 scale shape must fail closed, got: {err:?}"
    );

    // 3. Undescribed plain U8 without NVFP4 scales MUST still fail closed with `UnsupportedCodec`.
    let plain_u8_inv =
        HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::SingleFile,
            vec![hdr("raw.weight", Dtype::U8, vec![128, 64])],
        ));
    let err_u8 = compile_weight_plan(
        &plan,
        &plain_u8_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap_err();
    assert!(
        matches!(err_u8, WeightPlanError::UnsupportedCodec { .. }),
        "plain undescribed U8 must still fail closed with UnsupportedCodec, got: {err_u8:?}"
    );
}

#[test]
fn single_file_q8_split_tier_expert_reads_sibling_config_and_avoids_q4_misclassification() {
    let cancel = CancelFlag::new();
    let comp = minimal_component(
        "low_noise_model",
        vec![SourceDialect::SingleFile, SourceDialect::SplitTier],
    );
    let plan = WeightPlan::new("q8_split_expert_test", vec![comp]);

    for (config_filename, config_body) in [
        (
            "config.json",
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        ),
        (
            "quantize_config.json",
            r#"{"bits":8,"quantization":{"bits":8,"group_size":64}}"#,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(config_filename), config_body).unwrap();
        let expert = dir.path().join("low_noise_model.safetensors");
        // Q8 MLX-affine matrix: logical [16, 128] -> packed U32 [16, 128*8/32 = 32],
        // scales/biases [16, 128/64 = 2]. If misclassified as 4-bit, logical cols would be 256
        // and group_size=64 would fail with scales_cols=2 != 4 (or infer group_size=128 & bits=4)!
        write_safetensors_fixture(
            &expert,
            &[
                (
                    "blocks.0.attn.to_q.weight",
                    safetensors::Dtype::U32,
                    vec![16, 32],
                    vec![0u8; 16 * 32 * 4],
                ),
                (
                    "blocks.0.attn.to_q.scales",
                    safetensors::Dtype::BF16,
                    vec![16, 2],
                    vec![0u8; 16 * 2 * 2],
                ),
                (
                    "blocks.0.attn.to_q.biases",
                    safetensors::Dtype::BF16,
                    vec![16, 2],
                    vec![0u8; 16 * 2 * 2],
                ),
            ],
        );

        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_component_source(
            WeightPlanBackend::Mlx,
            &plan,
            "low_noise_model",
            &WeightsSource::File(expert),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap_or_else(|e| panic!("Q8 expert with sibling {config_filename} must compile: {e}"));
        let c = compiled.component("low_noise_model").unwrap();
        assert_eq!(c.effective_tier, PlannedQuantTier::Q8);
        assert_eq!(c.tensors.len(), 1);
        assert_eq!(c.tensors[0].logical_shape, vec![16, 128]);
        assert_eq!(
            c.tensors[0].codec,
            PlannedTensorCodec::MlxAffine {
                bits: 8,
                group_size: 64,
                scales_key: "blocks.0.attn.to_q.scales".into(),
                biases_key: "blocks.0.attn.to_q.biases".into(),
            }
        );
    }
}

#[test]
fn execute_weight_lifecycle_for_paths_ignores_colocated_duplicate_shards_and_reads_config() {
    let dir = tempfile::tempdir().unwrap();
    let active = dir.path().join("model-00001-of-00001.safetensors");
    let duplicate = dir.path().join("model.fp16.safetensors");
    let data = vec![0u8; 8 * 8 * 2];
    write_safetensors_fixture(
        &active,
        &[(
            "proj.weight",
            safetensors::Dtype::BF16,
            vec![8, 8],
            data.clone(),
        )],
    );
    write_safetensors_fixture(
        &duplicate,
        &[("proj.weight", safetensors::Dtype::F16, vec![8, 8], data)],
    );
    std::fs::write(dir.path().join("config.json"), r#"{"model_type":"demo"}"#).unwrap();

    let comp = minimal_component(
        "transformer",
        vec![SourceDialect::Diffusers, SourceDialect::ShardedSafetensors],
    );
    let plan = WeightPlan::new("explicit_paths_test", vec![comp]);
    let cancel = CancelFlag::new();

    // Globbing the whole directory fails closed on duplicate tensor `proj.weight`.
    let mut bad_hooks = RecordingLifecycleHooks::new();
    let err = compile_component_source(
        WeightPlanBackend::Candle,
        &plan,
        "transformer",
        &WeightsSource::Dir(dir.path().to_path_buf()),
        None,
        None,
        &cancel,
        &mut bad_hooks,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("duplicate physical tensor"),
        "expected duplicate physical tensor when globbing dir, got: {err}"
    );

    // Inspecting ONLY the resolved path succeeds cleanly and reads sibling `config.json`.
    let mut ok_hooks = RecordingLifecycleHooks::new();
    let receipt: WeightPlanReceipt = execute_weight_lifecycle_for_paths(
        WeightPlanBackend::Candle,
        &plan,
        "transformer",
        dir.path(),
        &[active],
        None,
        None,
        &cancel,
        &mut ok_hooks,
        |compiled| {
            assert_eq!(compiled.component("transformer").unwrap().tensors.len(), 1);
            Ok::<_, crate::Error>(())
        },
        |_, v| Ok(v),
        |_, v| Ok(v),
        |_, v| Ok(v),
        |_, v| Ok(v),
        |_, v| Ok(v),
        |_, receipt| Ok(receipt),
    )
    .expect("explicit resolved paths must ignore co-located duplicate shards");
    assert_eq!(receipt.components[0].tensor_count, 1);
    assert_eq!(
        ok_hooks.entered_stages(),
        WeightLifecycleStage::ALL.to_vec()
    );
}

#[test]
fn multi_shard_quantization_metadata_merges_disjoint_int8_shards_and_refuses_conflicts() {
    fn write_st_with_meta(
        path: &std::path::Path,
        meta: Option<&str>,
        tensors: &[(&str, &str, Vec<usize>, usize)],
    ) {
        let mut header = serde_json::Map::new();
        if let Some(m) = meta {
            header.insert(
                "__metadata__".into(),
                serde_json::json!({ "_quantization_metadata": m }),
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

    let cancel = CancelFlag::new();
    let comp = minimal_component(
        "transformer",
        vec![SourceDialect::Diffusers, SourceDialect::ShardedSafetensors],
    );
    let plan = WeightPlan::new("sharded_int8_meta_test", vec![comp]);

    // 1. Two shards with distinct metadata-only per-row INT8 declarations on shard 0 and shard 1
    //    (using relative layer names under a shared wrapper prefix).
    let dir = tempfile::tempdir().unwrap();
    let shard0 = dir.path().join("model-00001-of-00002.safetensors");
    let shard1 = dir.path().join("model-00002-of-00002.safetensors");
    write_st_with_meta(
        &shard0,
        Some(
            r#"{"format_version":"1.0","layers":{"blocks.0.attn":{"format":"int8_tensorwise","per_row":true}}}"#,
        ),
        &[
            (
                "model.diffusion_model.blocks.0.attn.weight",
                "I8",
                vec![8, 16],
                8 * 16,
            ),
            (
                "model.diffusion_model.blocks.0.attn.weight_scale",
                "F32",
                vec![8, 1],
                8 * 4,
            ),
        ],
    );
    write_st_with_meta(
        &shard1,
        Some(
            r#"{"format_version":"1.0","layers":{"blocks.1.attn":{"format":"int8_tensorwise","per_row":true}}}"#,
        ),
        &[
            (
                "model.diffusion_model.blocks.1.attn.weight",
                "I8",
                vec![8, 16],
                8 * 16,
            ),
            (
                "model.diffusion_model.blocks.1.attn.weight_scale",
                "F32",
                vec![8, 1],
                8 * 4,
            ),
        ],
    );

    let mut hooks = RecordingLifecycleHooks::new();
    let compiled = compile_component_source(
        WeightPlanBackend::Candle,
        &plan,
        "transformer",
        &WeightsSource::Dir(dir.path().to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
    )
    .expect("two-shard checkpoint with per-shard INT8 _quantization_metadata must compile");
    let c = compiled.component("transformer").unwrap();
    assert_eq!(c.tensors.len(), 2);
    for t in &c.tensors {
        assert_eq!(t.codec_id, "int8-per-row-v1");
        assert_eq!(t.encoding, WeightEncoding::Int8);
    }

    // 2. Two shards declaring conflicting metadata for the SAME layer MUST fail closed.
    let conflict_dir = tempfile::tempdir().unwrap();
    let c0 = conflict_dir.path().join("model-00001-of-00002.safetensors");
    let c1 = conflict_dir.path().join("model-00002-of-00002.safetensors");
    write_st_with_meta(
        &c0,
        Some(
            r#"{"format_version":"1.0","layers":{"blocks.0.attn":{"format":"int8_tensorwise","per_row":true}}}"#,
        ),
        &[
            ("blocks.0.attn.weight", "I8", vec![8, 16], 8 * 16),
            ("blocks.0.attn.weight_scale", "F32", vec![8, 1], 8 * 4),
        ],
    );
    write_st_with_meta(
        &c1,
        Some(
            r#"{"format_version":"1.0","layers":{"blocks.0.attn":{"format":"float8_e4m3fn"},"blocks.1.attn":{"format":"int8_tensorwise","per_row":true}}}"#,
        ),
        &[
            ("blocks.1.attn.weight", "I8", vec![8, 16], 8 * 16),
            ("blocks.1.attn.weight_scale", "F32", vec![8, 1], 8 * 4),
        ],
    );
    let inv_err = ComponentHeaderInventory::inspect_safetensors_dir(
        "transformer",
        conflict_dir.path(),
        None,
        false,
    )
    .expect_err("conflicting _quantization_metadata declarations across shards must fail closed");
    assert!(
        matches!(inv_err, WeightPlanError::MalformedPackedSurface { .. })
            && inv_err
                .to_string()
                .contains("conflicting _quantization_metadata"),
        "expected conflict MalformedPackedSurface, got: {inv_err:?}"
    );
    let mut conflict_hooks = RecordingLifecycleHooks::new();
    let err = compile_component_source(
        WeightPlanBackend::Candle,
        &plan,
        "transformer",
        &WeightsSource::Dir(conflict_dir.path().to_path_buf()),
        None,
        None,
        &cancel,
        &mut conflict_hooks,
    )
    .expect_err("conflicting _quantization_metadata declarations across shards must fail closed");
    assert!(
        err.to_string()
            .contains("conflicting _quantization_metadata"),
        "expected conflict error, got: {err}"
    );
}

#[test]
fn ordinary_integer_buffers_pass_preflight_while_undescribed_u8_i8_and_2d_u32_weights_fail_closed()
{
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let mut comp = minimal_component("text_encoder", vec![SourceDialect::Diffusers]);
    comp.dtype_policy = DtypePolicy {
        default_dtype: PlannedDtype::F16,
        islands: Vec::new(),
    };
    comp.quant_predicate = QuantPredicate {
        enabled: true,
        quantizable: KeyMatcher::Any,
        excluded: Vec::new(),
        min_rank: 2,
        group_size: 8,
        alignment_fallback: AlignmentFallback::KeepDense,
    };
    let plan = WeightPlan::new("clip_integer_buffer_test", vec![comp]);

    // 1. CLIP checkpoint containing `text_model.embeddings.position_ids` (I64) plus I32/I16/1-D U32
    //    control buffers passes preflight, preserving integer dtype & KeepDense (never quantized).
    let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
        "text_encoder",
        SourceDialect::Diffusers,
        vec![
            hdr(
                "text_model.embeddings.token_embedding.weight",
                Dtype::F16,
                vec![16, 8],
            ),
            hdr(
                "text_model.embeddings.position_ids",
                Dtype::I64,
                vec![1, 77],
            ),
            hdr("text_model.aux.indices", Dtype::I32, vec![77]),
            hdr("text_model.aux.short_ids", Dtype::I16, vec![16]),
            hdr("text_model.aux.offsets", Dtype::U32, vec![8]),
        ],
    ));
    let compiled = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .expect("CLIP checkpoint with ordinary integer buffers must compile cleanly");
    let c = compiled.component("text_encoder").unwrap();
    let pos = c
        .tensors
        .iter()
        .find(|t| t.physical_key == "text_model.embeddings.position_ids")
        .expect("position_ids must be present in compiled plan");
    assert_eq!(pos.codec_id, "passthrough-int64-v1");
    assert_eq!(pos.encoding, WeightEncoding::Int64);
    assert_eq!(pos.planned_dtype, "i64");
    assert_eq!(pos.planned_resident_bytes, 77 * 8);
    assert_eq!(
        pos.quant_decision,
        QuantDecision::KeepDense {
            reason: "integer_buffer".into()
        }
    );

    // 2. Undescribed U8, undescribed I8, and undescribed 2-D `.weight` U32 MUST STILL fail closed!
    for (name, dtype, shape) in [
        ("text_model.bad_u8.weight", Dtype::U8, vec![16, 16]),
        ("text_model.bad_i8.weight", Dtype::I8, vec![16, 16]),
        ("text_model.orphan_packed.weight", Dtype::U32, vec![16, 4]),
    ] {
        let bad_inv =
            HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::Diffusers,
                vec![hdr(name, dtype, shape)],
            ));
        let err = compile_weight_plan(
            &plan,
            &bad_inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
        )
        .unwrap_err();
        assert!(
            matches!(err, WeightPlanError::UnsupportedCodec { .. }),
            "undescribed {name} ({dtype:?}) must fail closed with UnsupportedCodec, got: {err:?}"
        );
    }
}

#[test]
fn native_w4a8_projections_delegate_cleanly_and_refuse_conflicts_or_malformed_operands() {
    use std::collections::BTreeMap;

    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let desc = crate::w4a8_int8::pack::DESCRIPTOR_PAYLOAD.to_vec();
    let out = 32usize;
    let inp = 256usize;
    let base = "transformer_blocks.0.attn.to_q";
    let expected_geom =
        crate::w4a8_int8::W4A8Int8::parse(&desc, &[out, inp / 2], &[out, inp / 16], &[out], &[16])
            .unwrap();

    let comp = ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer_diffusers".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SplitTier],
        key_rules: KeyRules::identity("h3-w4a8-test"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: vec!["transformer_blocks.0.".into()],
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    };
    let plan = WeightPlan::new("h3-w4a8-test", vec![comp]);

    let w4a8_headers = vec![
        hdr(&format!("{base}.comfy_quant"), Dtype::U8, vec![desc.len()]),
        hdr(&format!("{base}.weight"), Dtype::I8, vec![out, inp / 2]),
        hdr(&format!("{base}.weight_codebook"), Dtype::F32, vec![16]),
        hdr(&format!("{base}.weight_s_channel"), Dtype::F32, vec![out]),
        hdr(
            &format!("{base}.weight_s_rel"),
            Dtype::F8_E4M3,
            vec![out, inp / 16],
        ),
        // Ordinary dense bias beside the delegated W4A8 projection remains dense.
        hdr(&format!("{base}.bias"), Dtype::BF16, vec![out]),
    ];
    let w4a8_descs = BTreeMap::from([(format!("{base}.comfy_quant"), desc.clone())]);

    // 1. Valid native W4A8 checkpoint compiles cleanly (even under Q4 with no config.json),
    //    records exact logical shape, codec_id, companions, and resident bytes.
    let inv = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::Diffusers,
            w4a8_headers.clone(),
        )
        .with_comfy_descriptors(w4a8_descs.clone()),
    );
    let compiled = compile_weight_plan(
        &plan,
        &inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .expect("native W4A8 checkpoint must pass weight-plan preflight");
    let c = compiled.component("transformer").unwrap();
    assert_eq!(c.effective_tier, PlannedQuantTier::Q4);
    assert_eq!(c.companions.len(), 4);
    let w = c
        .tensors
        .iter()
        .find(|t| t.physical_key == format!("{base}.weight"))
        .expect("delegated W4A8 weight must be accounted for in compiled plan");
    assert_eq!(w.codec_id, crate::w4a8_int8::CODEC_ID);
    assert_eq!(w.logical_shape, vec![out, inp]);
    assert_eq!(
        w.planned_resident_bytes,
        expected_geom.resident_bytes() as u64
    );
    assert_eq!(
        w.source_bytes,
        expected_geom.resident_bytes() as u64 + desc.len() as u64
    );
    assert!(c
        .tensors
        .iter()
        .any(|t| t.physical_key == format!("{base}.bias")));

    // 2. Dual-declaring the delegated W4A8 layer in `_quantization_metadata` MUST fail closed.
    let conflict_inv = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::Diffusers,
            w4a8_headers.clone(),
        )
        .with_comfy_descriptors(w4a8_descs)
        .with_quantization_metadata(
            serde_json::json!({
                "format_version": "1.0",
                "layers": {
                    base: {"format": "int8_tensorwise", "per_row": true}
                }
            })
            .to_string(),
        ),
    );
    let err = compile_weight_plan(
        &plan,
        &conflict_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { .. }),
        "dual-declared W4A8 layer must fail closed, got {err:?}"
    );

    // 3. Malformed W4A8 descriptor (wrong group_size) MUST fail closed.
    let bad_desc =
        br#"{"format":"asym_w4a8_int8","group_size":8,"convrot_groupsize":256}"#.to_vec();
    let mut bad_headers = w4a8_headers;
    bad_headers[0] = hdr(
        &format!("{base}.comfy_quant"),
        Dtype::U8,
        vec![bad_desc.len()],
    );
    let bad_inv = HeaderInventory::new().with_component(
        ComponentHeaderInventory::from_headers(
            "transformer",
            SourceDialect::Diffusers,
            bad_headers,
        )
        .with_comfy_descriptors(BTreeMap::from([(format!("{base}.comfy_quant"), bad_desc)])),
    );
    let err = compile_weight_plan(
        &plan,
        &bad_inv,
        &codecs,
        WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightPlanError::MalformedPackedSurface { .. }),
        "malformed W4A8 descriptor must fail closed, got {err:?}"
    );
}

#[test]
fn selected_checkpoint_configuration_never_discovers_unsealed_siblings() {
    let temp = tempfile::tempdir().unwrap();
    let weights = temp.path().join("weights.safetensors");
    write_safetensors_fixture(
        &weights,
        &[("w", safetensors::Dtype::BF16, vec![1], vec![0, 0])],
    );
    std::fs::write(
        temp.path().join("quantize_config.json"),
        b"unrelated invalid config",
    )
    .unwrap();
    let paths = [weights];
    let cancel = CancelFlag::default();
    let selected = serde_json::json!({"quantization": {"bits": 4, "group_size": 64}});
    let inventory = ComponentHeaderInventory::inspect_selected_safetensors_paths(
        "test",
        &paths,
        Some(&selected),
        None,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(inventory.component_config, Some(selected));
    assert_eq!(inventory.dialect, SourceDialect::SplitTier);
    let absent = ComponentHeaderInventory::inspect_selected_safetensors_paths(
        "test",
        &paths,
        None,
        None,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(absent.component_config, None);
    assert!(
        ComponentHeaderInventory::inspect_safetensors_dir_paths_cancelable(
            "test",
            temp.path(),
            &paths,
            None,
            false,
            &cancel,
            |_| Ok(()),
        )
        .is_err()
    );
}
