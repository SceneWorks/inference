use super::*;

/// `tencent/Qwen3.8-27B-DSpine-b16`'s published `config.json` (Apache-2.0), verbatim but for the
/// training-only teacher keys, which the inference contract ignores.
fn dspine_b16() -> Value {
    serde_json::json!({
        "architectures": ["DSpineDraftModel"],
        "attention_bias": false,
        "block_size": 16,
        "code_bridge_second_pass": {"first_exact": 4, "head_topk": 16, "mode": "serial_table"},
        "dflash_config": {
            "draft_block_causal": true,
            "mask_token_id": 248070,
            "selected_prefix_code_bridge": {"code_size": 1024, "eps": 1e-06, "kappa": 10.0, "rank": 512},
            "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": true,
            "selected_prefix_last_write_refine": {"head_topk": 16, "kind": "exact_sender", "version": 1, "weight": 1.0},
            "selected_prefix_terminal": false,
            "target_layer_ids": [1, 16, 31, 46, 61]
        },
        "draft_vocab_size": 248320,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "max_position_embeddings": 262144,
        "max_window_layers": 5,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 64,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "rope_scaling": null,
        "rope_theta": 10000000,
        "sliding_window": 8192,
        "tie_word_embeddings": false,
        "use_sliding_window": true,
        "vocab_size": 248320
    })
}

/// The Qwen3.8-27B target the draft was trained for.
fn qwen38_27b() -> BlockDraftTarget {
    BlockDraftTarget {
        family: BlockDraftFamily::Qwen35,
        hidden_size: 5120,
        num_layers: 64,
        vocab_size: 248320,
        tokenizer_vocab: 248077,
    }
}

#[test]
fn the_published_dspine_config_parses_to_its_inference_contract() {
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    assert_eq!(cfg.format, BlockDraftFormat::DSpine);
    assert_eq!(cfg.target_layer_ids, [1, 16, 31, 46, 61]);
    assert_eq!(cfg.mask_token_id, 248070);
    assert_eq!(cfg.sliding_window, Some(8192));
    assert_eq!(
        cfg.context_rows(),
        Some(8191),
        "a query sees the 8191 rows before it"
    );
    assert_eq!(cfg.head_topk, 16);
    assert_eq!(cfg.max_depth(), 15, "block 16 = anchor + 15 drafts");
    assert_eq!(cfg.tap_width(), 5 * 5120);
    assert!(matches!(
        cfg.head,
        BlockDraftHead::DSpine {
            code_size: 1024,
            bridge_rank: 512,
            ..
        }
    ));
    assert!(cfg.mismatches(&qwen38_27b()).is_empty());
}

#[test]
fn architectures_select_the_format_and_an_ordinary_decoder_is_not_a_block_draft() {
    assert_eq!(
        BlockDraftFormat::from_config(&dspine_b16()),
        Some(BlockDraftFormat::DSpine)
    );
    let ordinary = serde_json::json!({"architectures": ["Qwen3ForCausalLM"]});
    assert_eq!(BlockDraftFormat::from_config(&ordinary), None);
    assert_eq!(BlockDraftFormat::from_config(&serde_json::json!({})), None);
    let err = BlockDraftConfig::from_json(&ordinary).unwrap_err();
    assert_eq!(err.kind(), "format");
}

#[test]
fn every_target_mismatch_is_refused_with_its_typed_reason() {
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    let kinds = |t: BlockDraftTarget| -> Vec<&'static str> {
        cfg.mismatches(&t)
            .iter()
            .map(BlockDraftRefusal::kind)
            .collect()
    };
    let base = qwen38_27b();
    assert_eq!(
        kinds(BlockDraftTarget {
            hidden_size: 4096,
            ..base
        }),
        ["hidden_size"]
    );
    assert_eq!(
        kinds(BlockDraftTarget {
            vocab_size: 151_936,
            tokenizer_vocab: 151_669,
            ..base
        }),
        ["vocabulary", "mask_token"],
        "a smaller vocabulary also drops the mask token"
    );
    assert_eq!(
        kinds(BlockDraftTarget {
            tokenizer_vocab: 248_000,
            ..base
        }),
        ["mask_token"]
    );
    assert_eq!(
        kinds(BlockDraftTarget {
            num_layers: 48,
            ..base
        }),
        ["target_layers"]
    );
    let mut odd = cfg.clone();
    odd.num_attention_heads = 30;
    assert_eq!(
        odd.mismatches(&base)
            .iter()
            .map(BlockDraftRefusal::kind)
            .collect::<Vec<_>>(),
        ["attention_geometry"]
    );
    let mut repeated = cfg.clone();
    repeated.target_layer_ids = vec![1, 1, 31];
    assert_eq!(
        repeated.mismatches(&base)[0].to_string(),
        "block draft: target_layers: target_layer_ids [1, 1, 31] (built for 64 target layers) \
         do not fit a 64-layer target"
    );
    let reason = block_draft_refusal_reason(&cfg.mismatches(&BlockDraftTarget {
        hidden_size: 4096,
        ..base
    }));
    assert_eq!(
        reason,
        "block draft: hidden_size: hidden_size 5120 != target 4096"
    );
}

#[test]
fn a_config_outside_the_dspine_contract_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut raw = dspine_b16();
        edit(&mut raw);
        BlockDraftConfig::from_json(&raw).unwrap_err().to_string()
    };
    assert!(
        refused(&|v| v["dflash_config"]["conv_kernel_size"] = 4.into())
            .contains("`conv_kernel_size`")
    );
    assert!(refused(
        &|v| v["dflash_config"]["selected_prefix_feature_layers"] = serde_json::json!([1, 2, 3, 4])
    )
    .contains("every draft layer must carry a bridge write"));
    assert!(
        refused(&|v| v["layer_types"][0] = "full_attention".into()).contains("one sliding window")
    );
    assert!(
        refused(&|v| v["code_bridge_second_pass"]["head_topk"] = 8.into())
            .contains("refinement widths disagree")
    );
    assert!(
        refused(&|v| v["dflash_config"]["selected_prefix_decode_mode"] = "parallel".into())
            .contains("selected_prefix_decode_mode")
    );
    assert!(
        refused(&|v| v["rope_parameters"]["rope_type"] = "yarn".into()).contains("default RoPE")
    );
    let full = {
        let mut raw = dspine_b16();
        raw["use_sliding_window"] = false.into();
        raw["layer_types"] = serde_json::json!(vec!["full_attention"; 5]);
        raw.as_object_mut().unwrap().remove("sliding_window");
        BlockDraftConfig::from_json(&raw).unwrap()
    };
    assert_eq!(full.sliding_window, None);
    assert_eq!(full.context_rows(), None);
}

#[test]
fn stored_tensors_are_checked_by_name_and_shape_and_none_go_unused() {
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    let tensors = cfg.tensors();
    // The published checkpoint's 64 tensors: 5 top-level, 11 per layer × 5, 11 bridge.
    assert_eq!(tensors.len(), 5 + 11 * 5 + 11);
    let names: Vec<&str> = tensors.iter().map(|(n, _)| n.as_str()).collect();
    let shape_of = |n: &str| tensors.iter().find(|(m, _)| m == n).map(|(_, s)| s.clone());
    cfg.check_tensors(shape_of, names.iter().copied()).unwrap();
    assert_eq!(shape_of("fc.weight"), Some(vec![5120, 25600]));
    assert_eq!(
        shape_of("selected_prefix_bridge.codebook"),
        Some(vec![248320, 1024])
    );
    let err = cfg
        .check_tensors(
            |n| match n {
                "fc.weight" => Some(vec![5120, 20480]),
                "norm.weight" => None,
                other => shape_of(other),
            },
            names.iter().copied().chain(["lm_head.weight"]),
        )
        .unwrap_err();
    assert_eq!(err.kind(), "tensors");
    let text = err.to_string();
    assert!(text.contains("`fc.weight` is [5120, 20480], expected [5120, 25600]"));
    assert!(text.contains("`norm.weight` is missing"));
    assert!(text.contains("unused tensors lm_head.weight"));
}

#[test]
fn precision_defaults_to_eight_bit_and_prices_below_the_bf16_payload() {
    assert_eq!(
        BlockDraftPrecision::from_request(None),
        Ok(BlockDraftPrecision::Q8)
    );
    assert_eq!(
        BlockDraftPrecision::from_request(Some(crate::Quantize::Q4)),
        Ok(BlockDraftPrecision::Q4)
    );
    assert_eq!(
        BlockDraftPrecision::from_request(Some(crate::Quantize::Nvfp4))
            .unwrap_err()
            .kind(),
        "precision"
    );
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    let bf16: u64 = cfg
        .tensors()
        .iter()
        .map(|(_, s)| s.iter().map(|&d| d as u64).product::<u64>() * 2)
        .sum();
    // The published BF16 checkpoint is 4.05 GB of tensor payload.
    assert!((4_000_000_000..4_100_000_000).contains(&bf16), "{bf16}");
    let (q8, q4) = (
        cfg.load_bytes(BlockDraftPrecision::Q8),
        cfg.load_bytes(BlockDraftPrecision::Q4),
    );
    assert!(q4 < q8 && q8 < bf16, "q4 {q4} < q8 {q8} < bf16 {bf16}");
    // 8-bit: ~1.73 G quantized weights at 1 byte + 1/16 byte of scales/biases, ~0.6 GB of BF16
    // bridge and norms, plus a layer's 640 MB of BF16 projections converting and the previous
    // layer's still on their way back from the driver.
    assert!((3_600_000_000..3_800_000_000).contains(&q8), "{q8}");
}

/// The load is priced by the groups it materializes: every stored tensor read by exactly one
/// group (the checks, each layer, the head), and the peak is the resident draft plus two of the
/// largest group's windows (one converting, one released and outstanding) — for the published
/// draft a layer's seven BF16 projections, not the whole 3.46 GB of them.
#[test]
fn the_load_is_priced_by_the_groups_it_materializes() {
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    let groups = cfg.load_groups();
    assert_eq!(groups.len(), cfg.num_hidden_layers + 2);
    let mut read: Vec<&str> = groups
        .iter()
        .flat_map(|g| g.tensors.iter().map(String::as_str))
        .collect();
    read.sort_unstable();
    let mut stored: Vec<String> = cfg.tensors().into_iter().map(|(n, _)| n).collect();
    stored.sort_unstable();
    assert_eq!(read, stored, "every tensor in exactly one group");
    assert!(groups[0].tensors.iter().any(|t| t.ends_with("out.weight")));
    assert!(groups[1..=cfg.num_hidden_layers]
        .iter()
        .enumerate()
        .all(|(i, g)| g
            .tensors
            .iter()
            .all(|t| t.starts_with(&format!("layers.{i}.")))));
    let layer_projections: u64 = cfg
        .tensors()
        .iter()
        .filter(|(n, _)| n.starts_with("layers.0.") && cfg.quantized_matrices().contains(n))
        .map(|(_, s)| s.iter().map(|&d| d as u64).product::<u64>() * 2)
        .sum();
    let largest = groups.iter().map(|g| g.window).max().unwrap();
    assert_eq!(largest, layer_projections);
    assert!((630_000_000..650_000_000).contains(&largest), "{largest}");
    for precision in [BlockDraftPrecision::Q8, BlockDraftPrecision::Q4] {
        assert_eq!(
            cfg.load_bytes(precision),
            cfg.resident_bytes(precision) + 2 * largest
        );
    }
}

/// The tapped rows, the context cache and the context projection are priced at the backend's
/// compute element: an f32 request holds exactly twice a bf16 one's activations (taps among them),
/// while the f32 logits and candidate table are the same at either.
#[test]
fn request_activations_are_priced_at_the_compute_element() {
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    let at = |element: u64| cfg.request_bytes(100, 256, 4, element).unwrap();
    let fixed = at(0);
    assert!(fixed > 0, "the f32 transients");
    assert_eq!(at(4) - fixed, 2 * (at(2) - fixed));
    let window = cfg.context_rows().map_or(100, |c| c.min(100)) as u64;
    let taps = (window + 5) * cfg.tap_width() as u64;
    assert!(at(2) - fixed >= taps * 2, "a bf16 request's taps");
}

#[test]
fn request_bytes_stop_growing_past_the_draft_window() {
    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    let at = |prompt: usize| cfg.request_bytes(prompt, 256, 4, 2).unwrap();
    assert!(at(100) < at(4_000));
    assert_eq!(at(20_000), at(200_000), "E5: the window caps every term");
    let width_cost = cfg.request_bytes(100, 256, 15, 2).unwrap() - at(100);
    assert!(width_cost > 0);
}

#[test]
fn the_advertisement_is_bounded_by_the_verify_depth_and_the_trained_block() {
    let depths = crate::DecodeBackend::Mlx.defaults().recommended_depths;
    let cap = block_draft_capabilities(8, 15, &depths);
    assert_eq!(cap.proposer, crate::SpeculativeProposer::BlockDraft);
    assert_eq!((cap.max_depth, cap.recommended_depth), (8, 4));
    let shallow = block_draft_capabilities(8, 2, &depths);
    assert_eq!((shallow.max_depth, shallow.recommended_depth), (2, 2));

    // Per-tier recommended depths: dense BF16 recommends deeper linear blocks (4..=12, default 8)
    // than quantized tiers (4), configurable via `with_block_draft_bf16`.
    assert_eq!(
        depths.block_draft_for_tier(crate::ResidentQuantization::Dense),
        crate::BLOCK_DRAFT_BF16_RECOMMENDED_DEPTH
    );
    assert_eq!(
        depths.block_draft_for_tier(crate::ResidentQuantization::Bits(4)),
        4
    );
    assert_eq!(
        depths.block_draft_for_tier(crate::ResidentQuantization::Bits(8)),
        4
    );
    let bf16_dspine =
        block_draft_capabilities_for_tier(15, 15, &depths, crate::ResidentQuantization::Dense);
    assert_eq!(
        (bf16_dspine.max_depth, bf16_dspine.recommended_depth),
        (15, 8)
    );
    let bf16_dflash2 =
        block_draft_capabilities_for_tier(12, 7, &depths, crate::ResidentQuantization::Dense);
    assert_eq!(
        (bf16_dflash2.max_depth, bf16_dflash2.recommended_depth),
        (7, 7)
    );
    let configured = depths.with_block_draft_bf16(20);
    assert_eq!(configured.block_draft_bf16, 12);
    assert_eq!(depths.with_block_draft_bf16(1).block_draft_bf16, 4);
    let bf16_configured =
        block_draft_capabilities_for_tier(15, 15, &configured, crate::ResidentQuantization::Dense);
    // A depth measured faster for one backend, target family and draft format replaces the bf16
    // default there only.
    use crate::{
        measured_block_draft_capabilities as measured, BlockDraftFamily as Family,
        BlockDraftFormat as Format, DecodeBackend as Backend, ResidentQuantization as R,
    };
    let qwen4_mac = |format, resident| {
        let cap = measured(
            12,
            7,
            &depths,
            Backend::Mlx,
            Family::Qwen4,
            format,
            resident,
        );
        (cap.max_depth, cap.recommended_depth)
    };
    // Six drafts are Glimmer's default in BF16 on MLX, three in Q8 and one in INT4, and any depth up
    // to the bound can be asked for.
    for (resident, default) in [
        (R::Dense, 6),
        (R::Bits(4), 1),
        (R::Bits(8), 3),
        (R::Unknown, 3),
    ] {
        let cap = measured(
            12,
            15,
            &depths,
            Backend::Mlx,
            Family::Glimmer,
            Format::DFlash2,
            resident,
        );
        assert_eq!((cap.max_depth, cap.recommended_depth), (12, default));
    }
    assert_eq!(qwen4_mac(Format::DFlash2, R::Dense), (7, 2));
    assert_eq!(qwen4_mac(Format::DFlash2, R::Bits(4)), (7, 4));
    assert_eq!(qwen4_mac(Format::DSpine, R::Dense), (7, 7));
    let cuda = measured(
        12,
        7,
        &depths,
        Backend::CandleCuda,
        Family::Qwen4,
        Format::DFlash2,
        R::Dense,
    );
    assert_eq!((cuda.max_depth, cuda.recommended_depth), (7, 6));
    for (backend, family) in [
        (Backend::CandleCpu, Family::Qwen4),
        (Backend::Mlx, Family::Qwen35),
        (Backend::CandleCuda, Family::Qwen35),
    ] {
        let cap = measured(12, 7, &depths, backend, family, Format::DFlash2, R::Dense);
        assert_eq!(
            (cap.max_depth, cap.recommended_depth),
            (7, 7),
            "{backend:?} {family:?}"
        );
    }
    assert_eq!(
        (bf16_configured.max_depth, bf16_configured.recommended_depth),
        (15, 12)
    );
}

#[test]
fn shadow_lm_head_precision_and_admission_pricing_work() {
    assert_eq!(
        BlockDraftPrecision::from_shadow_head_request(None).unwrap(),
        None
    );
    assert_eq!(
        BlockDraftPrecision::from_shadow_head_request(Some(crate::Quantize::Q8)).unwrap(),
        Some(BlockDraftPrecision::Q8)
    );
    assert_eq!(
        BlockDraftPrecision::from_shadow_head_request(Some(crate::Quantize::Q4)).unwrap(),
        Some(BlockDraftPrecision::Q4)
    );
    let err = BlockDraftPrecision::from_shadow_head_request(Some(crate::Quantize::Nvfp4))
        .unwrap_err()
        .to_string();
    assert!(err.starts_with("block draft: precision:"), "{err}");
    assert!(err.contains("Nvfp4"), "{err}");

    let cfg = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    assert_eq!(
        cfg.load_bytes_with_shadow_head(BlockDraftPrecision::Q8, None),
        cfg.load_bytes(BlockDraftPrecision::Q8)
    );
    let q8_shadow = cfg.shadow_lm_head_resident_bytes(Some(BlockDraftPrecision::Q8));
    let q4_shadow = cfg.shadow_lm_head_resident_bytes(Some(BlockDraftPrecision::Q4));
    assert!(q4_shadow > 0 && q4_shadow < q8_shadow);
    assert_eq!(
        q8_shadow,
        248_320 * 5120 + (248_320 * (5120 / BLOCK_DRAFT_GROUP_SIZE as u64)) * 4
    );
    let total_q4 =
        cfg.load_bytes_with_shadow_head(BlockDraftPrecision::Q8, Some(BlockDraftPrecision::Q4));
    let expected_staging = (cfg.vocab_size as u64).min(BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS as u64)
        * cfg.hidden_size as u64
        * 4;
    assert_eq!(
        total_q4,
        cfg.load_bytes(BlockDraftPrecision::Q8) + q4_shadow + expected_staging
    );
}

// ---- DFlash2 (SW-7194). ----

/// `incoai/Qwen3.8-27B-DFlash2`'s published `config.json` (Apache-2.0; the SceneWorks re-host
/// `SceneWorks/qwen3.8-27b-dflash2` @ `9030fabf` carries the same bytes), verbatim.
fn dflash2_27b() -> Value {
    serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": null,
        "is_causal": false,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 248070,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [5, 19, 33, 47, 61]
        },
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 17408,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "max_position_embeddings": 262144,
        "max_window_layers": 5,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 64,
        "pad_token_id": 248044,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 2048,
        "tie_word_embeddings": false,
        "transformers_version": "5.15.0",
        "use_cache": true,
        "use_sliding_window": true,
        "vocab_size": 248320
    })
}

#[test]
fn the_published_dflash2_config_parses_to_its_inference_contract() {
    let cfg = BlockDraftConfig::from_json(&dflash2_27b()).unwrap();
    assert_eq!(cfg.format, BlockDraftFormat::DFlash2);
    assert_eq!(cfg.format.label(), "dflash2");
    assert_eq!(cfg.target_layer_ids, [5, 19, 33, 47, 61]);
    assert_eq!(cfg.mask_token_id, 248070);
    assert_eq!(cfg.sliding_window, Some(2048));
    assert_eq!(cfg.context_rows(), Some(2047), "E5: the 2,048-token window");
    assert_eq!(cfg.max_depth(), 7, "block 8 = anchor + 7 drafts");
    assert_eq!(cfg.head_topk, 16, "selector_top_k");
    assert_eq!(cfg.rope_theta, 1e7);
    assert_eq!(
        cfg.head,
        BlockDraftHead::DFlash2 {
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            causal: false,
            input_embedding_scale: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: None,
        }
    );
    assert!(cfg.mismatches(&qwen38_27b()).is_empty());
}

/// AC2: the format is the checkpoint's `architectures`, and a DFlash2 draft trained for another
/// target is refused with every typed reason.
#[test]
fn architectures_select_dflash2_and_a_draft_for_another_target_is_refused_by_type() {
    assert_eq!(
        BlockDraftFormat::from_config(&dflash2_27b()),
        Some(BlockDraftFormat::DFlash2)
    );
    assert_eq!(
        BlockDraftFormat::from_config(&dspine_b16()),
        Some(BlockDraftFormat::DSpine)
    );
    let cfg = BlockDraftConfig::from_json(&dflash2_27b()).unwrap();
    // Qwen3.6-35B-A3B: 2048 wide, 40 layers, the same vocabulary.
    let other = BlockDraftTarget {
        hidden_size: 2048,
        num_layers: 40,
        ..qwen38_27b()
    };
    let refusals = cfg.mismatches(&other);
    assert_eq!(
        refusals
            .iter()
            .map(BlockDraftRefusal::kind)
            .collect::<Vec<_>>(),
        ["hidden_size", "target_layers"]
    );
    assert_eq!(
        block_draft_refusal_reason(&refusals),
        "block draft: hidden_size: hidden_size 5120 != target 2048; block draft: target_layers: \
         target_layer_ids [5, 19, 33, 47, 61] (built for 64 target layers) do not fit a 40-layer \
         target"
    );
    // A Qwen3 (151k vocabulary) target: the head and the mask token do not fit either.
    let qwen3 = BlockDraftTarget {
        vocab_size: 151_936,
        tokenizer_vocab: 151_669,
        ..qwen38_27b()
    };
    assert_eq!(
        cfg.mismatches(&qwen3)
            .iter()
            .map(BlockDraftRefusal::kind)
            .collect::<Vec<_>>(),
        ["vocabulary", "mask_token"]
    );
}

#[test]
fn a_config_outside_the_dflash2_contract_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut raw = dflash2_27b();
        edit(&mut raw);
        let err = BlockDraftConfig::from_json(&raw).unwrap_err();
        assert_eq!(err.kind(), "format");
        err.to_string()
    };
    assert!(
        refused(&|v| v["dflash_config"]["selected_prefix_code_bridge"] =
            serde_json::json!({"code_size": 8}))
        .contains("a head a DFlash2 draft does not have")
    );
    assert!(
        refused(&|v| v["dflash_config"]["conv_group_size"] = 48.into())
            .contains("convolution groups")
    );
    assert!(refused(&|v| {
        v["dflash_config"]
            .as_object_mut()
            .unwrap()
            .remove("selector_rank");
    })
    .contains("`selector_rank`"));
    assert!(refused(&|v| v["is_causal"] = "no".into()).contains("`is_causal`"));
    assert!(
        refused(&|v| v["layer_types"][2] = "full_attention".into()).contains("one sliding window")
    );
    assert!(
        refused(&|v| v["rope_parameters"]["rope_type"] = "yarn".into()).contains("default RoPE")
    );
    assert!(
        refused(&|v| v["dflash_config"]["selector_top_k"] = 300_000.into())
            .contains("exceeds the 248320-token vocabulary")
    );
    // `is_causal` unset follows the layer type (sliding layers are causal), as the reference.
    let mut raw = dflash2_27b();
    raw.as_object_mut().unwrap().remove("is_causal");
    let cfg = BlockDraftConfig::from_json(&raw).unwrap();
    assert!(matches!(
        cfg.head,
        BlockDraftHead::DFlash2 { causal: true, .. }
    ));
    // A DSpine config naming DFlash2's heads stays refused under its own contract.
    let mut dspine = dspine_b16();
    dspine["dflash_config"]["selector_rank"] = 256.into();
    assert!(BlockDraftConfig::from_json(&dspine)
        .unwrap_err()
        .to_string()
        .contains("a head a DSpine draft does not have"));
}

/// The published checkpoint's 81 tensors: 6 top-level, 15 per layer × 5, at the shapes its
/// header declares.
#[test]
fn the_dflash2_tensor_list_is_the_published_checkpoints() {
    let cfg = BlockDraftConfig::from_json(&dflash2_27b()).unwrap();
    let tensors = cfg.tensors();
    assert_eq!(tensors.len(), 6 + 15 * 5);
    let shape_of = |n: &str| tensors.iter().find(|(m, _)| m == n).map(|(_, s)| s.clone());
    for (name, shape) in [
        ("fc.weight", vec![5120, 25600]),
        (
            "candidate_selector.hidden_projection.weight",
            vec![256, 5120],
        ),
        ("candidate_selector.predecessor_codebook", vec![248320, 256]),
        ("candidate_selector.successor_codebook", vec![248320, 256]),
        ("layers.4.attention_conv.base_kernel", vec![2, 2, 5120]),
        (
            "layers.4.attention_conv.kernel_projection.weight",
            vec![1280, 5120],
        ),
        ("layers.0.mlp_conv.base_kernel", vec![2, 2, 5120]),
        (
            "layers.0.mlp_conv.kernel_projection.weight",
            vec![1280, 5120],
        ),
        ("layers.2.self_attn.o_proj.weight", vec![5120, 4096]),
    ] {
        assert_eq!(shape_of(name), Some(shape), "{name}");
    }
    let names: Vec<&str> = tensors.iter().map(|(n, _)| n.as_str()).collect();
    cfg.check_tensors(shape_of, names.iter().copied()).unwrap();
    // A DSpine marker in a DFlash2 checkpoint is an unused tensor.
    let err = cfg
        .check_tensors(shape_of, names.iter().copied().chain(["mask_embedding"]))
        .unwrap_err();
    assert!(err.to_string().contains("unused tensors mask_embedding"));
    let bf16: u64 = tensors
        .iter()
        .map(|(_, s)| s.iter().map(|&d| d as u64).product::<u64>() * 2)
        .sum();
    // The published `model.safetensors` is 3,848,817,896 bytes: this payload plus its header.
    assert_eq!(bf16, 3_848_808_960);
}

/// E8: DFlash2 quantizes `fc`, every layer projection, both convolutions' kernel projections and
/// the selector's hidden projection; it loads layer by layer (no checks group), and is priced as
/// its resident arrays plus two of the largest group's windows (a layer's nine BF16 matrices).
#[test]
fn the_dflash2_load_is_priced_by_the_groups_it_materializes() {
    let cfg = BlockDraftConfig::from_json(&dflash2_27b()).unwrap();
    let quantized = cfg.quantized_matrices();
    assert_eq!(quantized.len(), 1 + 9 * 5 + 1);
    assert!(quantized.contains(&"layers.3.mlp_conv.kernel_projection.weight".to_string()));
    assert!(quantized.contains(&"candidate_selector.hidden_projection.weight".to_string()));
    assert!(!quantized
        .iter()
        .any(|q| q.contains("codebook") || q.contains("base_kernel")));
    let groups = cfg.load_groups();
    assert_eq!(groups.len(), cfg.num_hidden_layers + 1);
    let mut read: Vec<&str> = groups
        .iter()
        .flat_map(|g| g.tensors.iter().map(String::as_str))
        .collect();
    read.sort_unstable();
    let mut stored: Vec<String> = cfg.tensors().into_iter().map(|(n, _)| n).collect();
    stored.sort_unstable();
    assert_eq!(read, stored, "every tensor in exactly one group");
    assert!(groups[..cfg.num_hidden_layers]
        .iter()
        .enumerate()
        .all(|(i, g)| g.tensors.len() == 15
            && g.tensors
                .iter()
                .all(|t| t.starts_with(&format!("layers.{i}.")))));
    let largest = groups.iter().map(|g| g.window).max().unwrap();
    assert_eq!(largest, 665_845_760, "a layer's nine BF16 matrices");
    assert_eq!(cfg.resident_bytes(BlockDraftPrecision::Q8), 2_164_124_160);
    assert_eq!(cfg.resident_bytes(BlockDraftPrecision::Q4), 1_265_625_600);
    for precision in [BlockDraftPrecision::Q8, BlockDraftPrecision::Q4] {
        assert_eq!(
            cfg.load_bytes(precision),
            cfg.resident_bytes(precision) + 2 * largest
        );
    }
    let at = |prompt: usize| cfg.request_bytes(prompt, 256, 7, 2).unwrap();
    assert!(at(100) < at(1_500));
    assert_eq!(
        at(5_000),
        at(50_000),
        "E5: the 2,048-token window caps every term"
    );
}

// ---- DFlash2 for Qwen4 (SW-7381). ----

/// The values with which `RadixArk/Qwen4-35B-A3B-Dflash2` @ cb9d9b21 differs from the draft above.
/// Its repository declares no licence, so the file itself is not here.
fn dflash2_qwen4() -> Value {
    let rope = serde_json::json!({
        "rope_theta": 10000000, "rope_type": "default",
        "partial_rotary_factor": 1.0, "use_fope": false
    });
    let mut raw = dflash2_27b();
    for (key, value) in [
        ("hidden_size", 2048.into()),
        ("intermediate_size", 6144.into()),
        ("num_attention_heads", 16.into()),
        ("num_key_value_heads", 2.into()),
        ("is_causal", true.into()),
        ("num_target_layers", Value::Null),
        ("attention_sink_bias", false.into()),
        ("use_gemma_norm", false.into()),
        ("rope_scaling", rope.clone()),
        ("rope_parameters", rope),
    ] {
        raw[key] = value;
    }
    for (key, value) in [
        ("target_layer_ids", serde_json::json!([19, 23, 27, 31, 35])),
        ("mask_token_id", 248077.into()),
        ("num_target_layers", Value::Null),
        ("attention_mode", "gqa".into()),
        ("attention_sink_bias", false.into()),
        ("attention_value_scale", Value::Null),
        ("final_logit_softcapping", Value::Null),
        ("projector_type", Value::Null),
        ("output_multiplier", 1.0.into()),
    ] {
        raw["dflash_config"][key] = value;
    }
    raw
}

/// `Qwen/Qwen4-35B-A3B`: its tokenizer defines the ids below 248077.
fn qwen4_35b() -> BlockDraftTarget {
    BlockDraftTarget {
        family: BlockDraftFamily::Qwen4,
        hidden_size: 2048,
        num_layers: 40,
        ..qwen38_27b()
    }
}

#[test]
fn the_qwen4_dflash2_config_parses_and_fits_its_target() {
    let cfg = BlockDraftConfig::from_json(&dflash2_qwen4()).unwrap();
    assert_eq!(cfg.target_layer_ids, [19, 23, 27, 31, 35]);
    assert_eq!((cfg.num_target_layers, cfg.mask_token_id), (None, 248077));
    assert_eq!((cfg.max_depth(), cfg.context_rows()), (7, Some(2047)));
    assert!(matches!(
        cfg.head,
        BlockDraftHead::DFlash2 { causal: true, .. }
    ));
    assert_eq!(cfg.mismatches(&qwen4_35b()), []);
    // The published `model.safetensors` is 790,326,352 bytes: these 81 tensors and its header.
    let elements = |(_, shape): (String, Vec<usize>)| shape.iter().product::<usize>();
    assert_eq!(cfg.tensors().len(), 81);
    assert_eq!(
        cfg.tensors().into_iter().map(elements).sum::<usize>(),
        395_158_784
    );
}

#[test]
fn a_dflash2_draft_is_refused_on_a_qwen4_target_it_does_not_fit() {
    let refusal = |edit: &dyn Fn(&mut BlockDraftConfig), target: &BlockDraftTarget| {
        let mut cfg = BlockDraftConfig::from_json(&dflash2_qwen4()).unwrap();
        edit(&mut cfg);
        block_draft_refusal_reason(&cfg.mismatches(target))
    };
    let qwen4 = qwen4_35b();
    // The rows of the last layer would be what a 41st layer reads.
    assert_eq!(
        refusal(&|cfg| cfg.target_layer_ids[4] = 39, &qwen4),
        "block draft: target_layers: target_layer_ids [19, 23, 27, 31, 39] do not fit a 40-layer \
         target"
    );
    assert_eq!(refusal(&|cfg| cfg.target_layer_ids[4] = 38, &qwen4), "");
    assert!(refusal(&|cfg| cfg.num_target_layers = Some(64), &qwen4)
        .starts_with("block draft: target_layers: "));
    assert!(
        refusal(&|cfg| cfg.mask_token_id = 248320, &qwen4).starts_with("block draft: mask_token: ")
    );
    // Qwen3.6-35B-A3B has the same width, depth and vocabulary. There the mask token must be one the
    // tokenizer defines.
    let qwen36 = BlockDraftTarget {
        family: BlockDraftFamily::Qwen35,
        ..qwen4
    };
    assert!(refusal(&|_| (), &qwen36).starts_with("block draft: mask_token: "));
    let qwen38 = BlockDraftConfig::from_json(&dflash2_27b()).unwrap();
    let kinds = |t| {
        qwen38
            .mismatches(t)
            .iter()
            .map(|r| r.kind())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        kinds(&qwen4),
        ["target_family", "hidden_size", "target_layers"]
    );
}

/// The values with which `incoai/Qwen3.6-35B-A3B-DFlash2` @ 51ef7b69 (Apache-2.0) differs from the
/// draft for Qwen3.8-27B.
fn dflash2_qwen36() -> Value {
    let mut raw = dflash2_27b();
    for (key, value) in [
        ("hidden_size", 2048.into()),
        ("intermediate_size", 6144.into()),
        ("num_hidden_layers", 6.into()),
        ("max_window_layers", 6.into()),
        ("num_target_layers", 40.into()),
        ("layer_types", vec!["sliding_attention"; 6].into()),
        ("transformers_version", "5.7.0".into()),
    ] {
        raw[key] = value;
    }
    raw["dflash_config"]["mask_token_id"] = 248077.into();
    raw["dflash_config"]["target_layer_ids"] = serde_json::json!([1, 6, 11, 16, 22, 27, 32, 37]);
    raw
}

/// Its width, vocabulary, depth, layers and mask token fit Qwen4 too.
#[test]
fn a_qwen36_dflash2_draft_is_refused_on_a_qwen4_target() {
    let cfg = BlockDraftConfig::from_json(&dflash2_qwen36()).unwrap();
    assert_eq!(
        block_draft_refusal_reason(&cfg.mismatches(&qwen4_35b())),
        "block draft: target_family: this DFlash2 draft is not causal (`is_causal` is false), so it \
         was not trained for Qwen4; use one that was, such as RadixArk/Qwen4-35B-A3B-Dflash2"
    );
}

#[test]
fn a_switched_on_feature_of_the_qwen4_dflash2_config_is_refused_by_name() {
    for (object, key, value) in [
        ("", "attention_sink_bias", Value::Bool(true)),
        ("", "use_gemma_norm", true.into()),
        ("dflash_config", "attention_sink_bias", true.into()),
        ("dflash_config", "attention_value_scale", 0.5.into()),
        ("dflash_config", "attention_mode", "mla".into()),
        ("rope_scaling", "use_fope", true.into()),
        ("rope_scaling", "rope_type", "yarn".into()),
        ("rope_parameters", "partial_rotary_factor", 0.5.into()),
    ] {
        let mut raw = dflash2_qwen4();
        let at = if object.is_empty() {
            &mut raw
        } else {
            &mut raw[object]
        };
        at[key] = value;
        let refused = BlockDraftConfig::from_json(&raw).unwrap_err();
        assert_eq!(refused.kind(), "format");
        assert!(refused.to_string().contains(key), "{refused}");
    }
}

fn gemma4_testdata_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../llm/testdata/gemma4")
}

fn read_gemma4_json(rel: &str) -> Value {
    let path = gemma4_testdata_dir().join(rel);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn gemma4_target_from_config(raw: &Value) -> BlockDraftTarget {
    let desc = crate::Gemma4Descriptor::from_json(raw)
        .expect("parse Gemma4Descriptor")
        .expect("is Gemma4");
    BlockDraftTarget {
        family: BlockDraftFamily::Gemma4,
        hidden_size: desc.decoder.hidden_size as usize,
        num_layers: desc.decoder.num_hidden_layers,
        vocab_size: desc.decoder.vocab_size as usize,
        tokenizer_vocab: desc.decoder.vocab_size as usize,
    }
}

#[test]
fn redhat_gemma4_31b_dflash2_speculators_config_parses_and_matches_google_and_huihui() {
    let real_raw = read_gemma4_json("redhat_31b_dflash2_config.json");
    assert_eq!(
        BlockDraftFormat::from_config(&real_raw),
        Some(BlockDraftFormat::DFlash2)
    );
    let real_cfg = BlockDraftConfig::from_json(&real_raw).unwrap();
    assert_eq!(real_cfg.format, BlockDraftFormat::DFlash2);
    assert_eq!(real_cfg.verifier_family, Some(BlockDraftFamily::Gemma4));
    assert_eq!(real_cfg.hidden_size, 5376);
    assert_eq!(real_cfg.num_hidden_layers, 5);
    assert_eq!(real_cfg.intermediate_size, 21504);
    assert_eq!(real_cfg.num_attention_heads, 32);
    assert_eq!(real_cfg.num_key_value_heads, 16);
    assert_eq!(real_cfg.head_dim, 256);
    assert_eq!(real_cfg.vocab_size, 262_144);
    assert_eq!(real_cfg.rope_theta, 10_000.0);
    assert_eq!(real_cfg.block_size, 8);
    assert_eq!(real_cfg.max_depth(), 7);
    assert_eq!(real_cfg.mask_token_id, 4);
    // 1-based [1, 17, 29, 47, 59] maps via idx - 1 to 0-based decoder layer outputs.
    assert_eq!(real_cfg.target_layer_ids, [0, 16, 28, 46, 58]);
    assert_eq!(real_cfg.sliding_window, Some(2048));
    assert_eq!(real_cfg.context_rows(), Some(2047));
    assert_eq!(real_cfg.head_topk, 16);
    assert_eq!(
        real_cfg.head,
        BlockDraftHead::DFlash2 {
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            causal: false,
            input_embedding_scale: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: None,
        }
    );

    // E9: Google's 31B and huihui-ai's 31B use the exact same compatibility contract.
    let google_31b = gemma4_target_from_config(&read_gemma4_json("google_31b_config.json"));
    let huihui_31b = gemma4_target_from_config(&read_gemma4_json("huihui_31b_config.json"));
    assert_eq!(google_31b, huihui_31b);
    assert_eq!(real_cfg.mismatches(&google_31b), []);
    assert_eq!(real_cfg.mismatches(&huihui_31b), []);

    // Rejects 26B-A4B (both Google and huihui-ai) on hidden_size + target_layers.
    for cfg_name in ["google_26b_config.json", "huihui_26b_config.json"] {
        let target_26b = gemma4_target_from_config(&read_gemma4_json(cfg_name));
        let kinds: Vec<&str> = real_cfg
            .mismatches(&target_26b)
            .iter()
            .map(BlockDraftRefusal::kind)
            .collect();
        assert_eq!(kinds, ["hidden_size", "target_layers"], "{cfg_name}");
    }

    // Rejects mismatched vocab, mismatched hidden size, and non-Gemma4 target families.
    let wrong_vocab = BlockDraftTarget {
        vocab_size: 128_000,
        ..google_31b
    };
    assert!(real_cfg
        .mismatches(&wrong_vocab)
        .iter()
        .any(|r| r.kind() == "vocabulary"));
    let wrong_hidden = BlockDraftTarget {
        hidden_size: 4096,
        ..google_31b
    };
    assert!(real_cfg
        .mismatches(&wrong_hidden)
        .iter()
        .any(|r| r.kind() == "hidden_size"));
    for other_family in [BlockDraftFamily::Qwen35, BlockDraftFamily::Qwen4] {
        let wrong_family = BlockDraftTarget {
            family: other_family,
            ..google_31b
        };
        assert!(real_cfg
            .mismatches(&wrong_family)
            .iter()
            .any(|r| r.kind() == "target_family"));
    }

    // Conversely, non-Gemma4 Qwen DFlash2/DSpine drafts are refused on Gemma 4 targets.
    let qwen_dflash2 = BlockDraftConfig::from_json(&dflash2_27b()).unwrap();
    assert!(qwen_dflash2
        .mismatches(&google_31b)
        .iter()
        .any(|r| r.kind() == "target_family"));
    let qwen_dspine = BlockDraftConfig::from_json(&dspine_b16()).unwrap();
    assert!(qwen_dspine
        .mismatches(&google_31b)
        .iter()
        .any(|r| r.kind() == "target_family"));
}

#[test]
fn tiny_gemma4_31b_dflash2_config_parses_and_rejects_invalid_speculators_fields() {
    let tiny_raw = read_gemma4_json("tiny_31b_dflash2/config.json");
    let tiny_cfg = BlockDraftConfig::from_json(&tiny_raw).unwrap();
    assert_eq!(tiny_cfg.format, BlockDraftFormat::DFlash2);
    assert_eq!(tiny_cfg.verifier_family, Some(BlockDraftFamily::Gemma4));
    assert_eq!(tiny_cfg.target_layer_ids, [0, 2, 4]);
    assert_eq!(tiny_cfg.sliding_window, Some(64));
    assert_eq!(tiny_cfg.context_rows(), Some(63));
    assert_eq!(tiny_cfg.mask_token_id, 4);
    assert_eq!(tiny_cfg.block_size, 8);
    assert_eq!(tiny_cfg.head_topk, 4);
    assert_eq!(
        tiny_cfg.head,
        BlockDraftHead::DFlash2 {
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 8,
            causal: false,
            input_embedding_scale: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: None,
        }
    );

    let tiny_target = gemma4_target_from_config(&read_gemma4_json("tiny_31b/config.json"));
    assert_eq!(tiny_cfg.mismatches(&tiny_target), []);

    // 0-based aux_hidden_state_layer_ids must be rejected.
    let mut bad_aux = tiny_raw.clone();
    bad_aux["aux_hidden_state_layer_ids"] = serde_json::json!([0, 3, 5]);
    let err = BlockDraftConfig::from_json(&bad_aux).unwrap_err();
    assert_eq!(err.kind(), "format");
    assert!(err.to_string().contains("aux_hidden_state_layer_ids"));

    // sample_from_anchor = true must be rejected.
    let mut bad_anchor = tiny_raw.clone();
    bad_anchor["sample_from_anchor"] = Value::Bool(true);
    assert_eq!(
        BlockDraftConfig::from_json(&bad_anchor).unwrap_err().kind(),
        "format"
    );

    // Mismatched target_hidden_size must be rejected.
    let mut bad_th = tiny_raw.clone();
    bad_th["target_hidden_size"] = serde_json::json!(128);
    assert_eq!(
        BlockDraftConfig::from_json(&bad_th).unwrap_err().kind(),
        "format"
    );

    // Missing transformer_layer_config must be rejected.
    let mut no_tl = tiny_raw;
    no_tl
        .as_object_mut()
        .unwrap()
        .remove("transformer_layer_config");
    assert_eq!(
        BlockDraftConfig::from_json(&no_tl).unwrap_err().kind(),
        "format"
    );
}

// ---- SW-7361: Domain-adapted DFlash2 LoRA merge & Q8/Q4 compatibility contract ----

#[test]
fn distilled_dflash2_rejects_unmerged_lora_tensors_and_fits_q8_and_q4_alignment() {
    for (label, raw, target) in [
        ("qwen38_27b", dflash2_27b(), qwen38_27b()),
        ("qwen4_35b_from_scratch", dflash2_qwen4(), qwen4_35b()),
    ] {
        let cfg = BlockDraftConfig::from_json(&raw).unwrap();
        assert_eq!(cfg.mismatches(&target), [], "{label}");
        let tensors = cfg.tensors();
        assert_eq!(tensors.len(), 81, "{label}: exact 81 BF16 tensors");
        let names: Vec<&str> = tensors.iter().map(|(n, _)| n.as_str()).collect();
        let shape_of = |n: &str| tensors.iter().find(|(m, _)| m == n).map(|(_, s)| s.clone());

        // Merged checkpoint (zero LoRA tensors) passes strict validation.
        cfg.check_tensors(shape_of, names.iter().copied()).unwrap();

        // Any leaked LoRA adapter tensor must be refused as an unused tensor.
        for leaked in [
            "fc.lora_A.weight",
            "fc.lora_B.weight",
            "layers.0.self_attn.q_proj.lora_A.weight",
            "layers.0.attention_conv.kernel_projection.lora_B.weight",
            "candidate_selector.hidden_projection.lora_A.weight",
        ] {
            let err = cfg
                .check_tensors(shape_of, names.iter().copied().chain([leaked]))
                .unwrap_err();
            assert_eq!(err.kind(), "tensors", "{label} {leaked}");
            assert!(
                err.to_string().contains(leaked),
                "{label}: expected `{leaked}` in {err}"
            );
        }

        // Every quantized matrix satisfies both MLX (group_size = 64) and Candle/CUDA (Q8_0 = 32,
        // Q4_K = 256) load-time quantization input-dimension alignment.
        let quantized = cfg.quantized_matrices();
        assert_eq!(
            quantized.len(),
            47,
            "{label}: fc + 9*5 layer projs + selector"
        );
        for q_name in &quantized {
            let shape = shape_of(q_name).expect("quantized matrix in tensors");
            assert_eq!(shape.len(), 2, "{label} {q_name}");
            let in_dim = shape[1];
            assert_eq!(
                in_dim % BLOCK_DRAFT_GROUP_SIZE,
                0,
                "{label} {q_name}: in_dim {in_dim} must divide MLX group_size {BLOCK_DRAFT_GROUP_SIZE}"
            );
            assert_eq!(
                in_dim % 256,
                0,
                "{label} {q_name}: in_dim {in_dim} must align with Candle Q4_K/Q8_0 blocks"
            );
        }

        // Both Q8 and Q4 precision requests resolve cleanly and price strictly below BF16.
        assert_eq!(
            BlockDraftPrecision::from_request(Some(crate::Quantize::Q8)),
            Ok(BlockDraftPrecision::Q8)
        );
        assert_eq!(
            BlockDraftPrecision::from_request(Some(crate::Quantize::Q4)),
            Ok(BlockDraftPrecision::Q4)
        );
        let bf16_bytes: u64 = tensors
            .iter()
            .map(|(_, s)| s.iter().map(|&d| d as u64).product::<u64>() * 2)
            .sum();
        let q8_res = cfg.resident_bytes(BlockDraftPrecision::Q8);
        let q4_res = cfg.resident_bytes(BlockDraftPrecision::Q4);
        assert!(
            q4_res < q8_res && q8_res < bf16_bytes,
            "{label}: q4 {q4_res} < q8 {q8_res} < bf16 {bf16_bytes}"
        );
    }
}
