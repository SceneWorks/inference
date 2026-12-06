//! Parity and quantized-expert residency tests for Gemma 4 26B-A4B
//! (`enable_moe_block: true`, `SW-7409` / `SW-F397`) against the shared
//! `crates/llm/testdata/gemma4/tiny_26b_moe/` checkpoint and `tiny_26b_moe_reference.safetensors`.
//!
//! Pure weightless/config/admission checks run in normal `cargo test`; tests that load weights or
//! execute model forwards carry `#[ignore = "model inference; explicit model-proof workflow"]` and
//! emit `MODEL_INFERENCE_BODY_COMPLETED` under `model-inference-proof`.

use candle_core::{DType, Device, Tensor};
use core_llm::{
    Content, ImageRef, ImageSoftTokenBudget, Message, PrepareSpec, Quantize, ResidentQuantization,
    Role, Sampling, Speculative, TextLlm, TextLlmRequest, ThinkingMode,
};
use std::collections::{BTreeSet, HashMap};

use super::super::*;
use super::spec_at;
use crate::config::ModelConfig;
use crate::decode::step::{StepModel, StepRequest};
use crate::models::gemma4_vision;
use crate::models::llama::{gemma4_vision_block_ids, quantizes_layer_tensor};
use crate::primitives::host_sync::host_sync_count;
use crate::primitives::moe::{
    moe_device_dispatch_count, moe_expert_gather_count, with_device_dispatch, ExpertPart,
};
use crate::primitives::nn::input_ids;
use crate::primitives::projection::{ProjectionKind, QuantSpec};

fn gemma4_testdata(name: &str) -> std::path::PathBuf {
    std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/gemma4")).join(name)
}

fn load_tiny_26b() -> LlamaProvider {
    LlamaProvider::load(&spec_at(&gemma4_testdata("tiny_26b_moe"), None)).unwrap()
}

fn load_reference_tensors(device: &Device) -> HashMap<String, Tensor> {
    candle_core::safetensors::load(
        gemma4_testdata("tiny_26b_moe_reference.safetensors"),
        device,
    )
    .unwrap()
}

fn load_moe_meta() -> serde_json::Value {
    let raw = std::fs::read_to_string(gemma4_testdata("moe_meta.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn tensor_to_i32_vec(t: &Tensor) -> Vec<i32> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<i64>()
        .unwrap()
        .into_iter()
        .map(|v| v as i32)
        .collect()
}

fn tensor_to_image_ref(t: &Tensor) -> ImageRef {
    let (h, w, c) = t.dims3().unwrap();
    assert_eq!(c, 3);
    let pixels = t
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::U8)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<u8>()
        .unwrap();
    ImageRef::new(w as u32, h as u32, pixels).unwrap()
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    let b = b
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    assert_eq!(
        a.dims(),
        b.dims(),
        "shape mismatch {:?} vs {:?}",
        a.dims(),
        b.dims()
    );
    a.sub(&b)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

fn argmax_last(logits: &Tensor) -> i32 {
    let v = logits
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as i32
}

fn greedy_request(content: Vec<Content>, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message {
            role: Role::User,
            content,
            thinking: None,
            tool_calls: Vec::new(),
        }],
        sampling: Sampling::greedy(),
        max_new_tokens,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
}

fn splice_embeddings(
    model: &CausalLm,
    prompt_ids: &[i32],
    features: &Tensor,
    placeholder_id: i32,
) -> Tensor {
    let ids = input_ids(prompt_ids, model.device()).unwrap();
    let base = model.embed_input_ids(&ids).unwrap();
    model
        .splice_vision_features(&base, prompt_ids, features, &[placeholder_id])
        .unwrap()
}

fn run_dual_prefill_and_decode(
    model: &CausalLm,
    embeds: &Tensor,
    block_ids: &[i32],
    steps: usize,
) -> (Tensor, Vec<i32>, Vec<i32>, Tensor, Tensor) {
    let seq_len = block_ids.len();
    let sliding_mask = model
        .gemma4_sliding_mask(&[block_ids], &[0], seq_len)
        .unwrap();

    // 1. All-position reference prefill check.
    let mut oracle_all_cache = model.new_cache();
    let all_logits = model
        .decode_logits_all_from_embeds_vision(embeds, &mut oracle_all_cache, sliding_mask.as_ref())
        .unwrap()
        .squeeze(0)
        .unwrap();

    // 2. Reference growing-cache path (prefill -> `steps` one-token-at-a-time decode steps).
    let mut ref_cache = model.new_cache();
    let mut ref_logits = model
        .decode_logits_from_embeds_vision_seq(embeds, &mut ref_cache, 0, sliding_mask.as_ref())
        .unwrap();
    let mut ref_ids = Vec::with_capacity(steps);
    let mut ref_dec_logits = Vec::with_capacity(steps);
    for step_idx in 0..steps {
        let next = argmax_last(&ref_logits);
        ref_ids.push(next);
        let step_t = input_ids(&[next], model.device()).unwrap();
        ref_logits = model
            .decode_logits(&step_t, &mut ref_cache, (seq_len + step_idx) as i32)
            .unwrap();
        ref_dec_logits.push(ref_logits.clone());
    }
    let ref_dec_stack = Tensor::cat(&ref_dec_logits.iter().collect::<Vec<_>>(), 0).unwrap();

    // 3. StepModel static-cache path (prefill -> `steps` one-token-at-a-time StepRequest::last).
    let mut step_cache = model.new_cache_for(seq_len + steps + 1, 0).unwrap();
    let mut step_logits = model
        .step_prefill_from_embeds_vision(embeds, &mut step_cache, sliding_mask.as_ref())
        .unwrap();
    let mut step_ids = Vec::with_capacity(steps);
    let mut step_dec_logits = Vec::with_capacity(steps);
    for _step_idx in 0..steps {
        let next = argmax_last(&step_logits);
        step_ids.push(next);
        let out =
            StepModel::forward_step(model, &mut step_cache, StepRequest::last(&[next])).unwrap();
        step_logits = out.logits;
        step_dec_logits.push(step_logits.clone());
    }
    let step_dec_stack = Tensor::cat(&step_dec_logits.iter().collect::<Vec<_>>(), 0).unwrap();

    (all_logits, step_ids, ref_ids, step_dec_stack, ref_dec_stack)
}

/// Pure non-inference tests covering Gemma 4 26B config, key quantization rules, prepare probe,
/// indexed-table sizing, and stacked/stored/MLX-affine expert admission pricing.
#[test]
fn gemma4_26b_config_probes_and_quantized_pricing_work() {
    let tiny_dir = gemma4_testdata("tiny_26b_moe");
    let tiny_spec = LoadSpec::dense(tiny_dir.to_string_lossy());
    assert!(can_load(&tiny_spec));
    assert!(can_load_vision(&tiny_spec));
    assert!(!can_load_audio(&tiny_spec));
    assert!(crate::prepare::can_prepare(&PrepareSpec::quantized(
        &tiny_dir,
        tiny_dir.join("unused_out"),
        Quantize::Q8
    )));

    let tiny_cfg_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tiny_dir.join("config.json")).unwrap())
            .unwrap();
    let tiny_cfg = ModelConfig::from_json(&tiny_cfg_val).unwrap();
    let tiny_moe = tiny_cfg
        .gemma4_moe()
        .expect("tiny_26b_moe must parse gemma4_moe");
    assert_eq!(tiny_moe.num_experts, 16);
    assert_eq!(tiny_moe.top_k_experts, 8);
    assert_eq!(tiny_moe.moe_intermediate_size, 16);
    assert!(kv_attention_geometry(&tiny_cfg).mixture_of_experts);
    assert!(kv_attention_geometry(&tiny_cfg).latent_or_shared_kv);

    let g26_cfg_val: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../testdata/gemma4/google_26b_config.json"
    ))
    .unwrap();
    let g26_cfg = ModelConfig::from_json(&g26_cfg_val).unwrap();
    let g26_moe = g26_cfg
        .gemma4_moe()
        .expect("google_26b_config must parse gemma4_moe");
    assert_eq!(g26_moe.num_experts, 128);
    assert_eq!(g26_moe.top_k_experts, 8);
    assert_eq!(g26_moe.moe_intermediate_size, 704);
    assert!(kv_attention_geometry(&g26_cfg).mixture_of_experts);

    let per = 3 * candle_quant_kernels::MAX_TABLE_BYTES_PER_EXPERT as u64;
    assert_eq!(
        PricedDecoder::from_config(Some(&tiny_cfg_val)).moe_indexed_table_bytes(),
        6 * 16 * per
    );
    assert_eq!(
        PricedDecoder::from_config(Some(&g26_cfg_val)).moe_indexed_table_bytes(),
        30 * 128 * per
    );

    // Key quantization contract: experts quantize, routers/norms/scalars stay dense.
    for key in [
        "experts.gate_up_proj",
        "experts.down_proj",
        "experts.0.gate_proj.weight",
        "experts.127.up_proj.weight",
        "experts.127.down_proj.weight",
        "mlp.gate_proj.weight",
    ] {
        assert!(quantizes_layer_tensor(key), "{key} must quantize");
    }
    for key in [
        "router.proj.weight",
        "router.scale",
        "router.per_expert_scale",
        "post_feedforward_layernorm_1.weight",
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
        "layer_scalar",
    ] {
        assert!(!quantizes_layer_tensor(key), "{key} must stay dense");
    }

    // Admission quantized-copy pricing covers dense 3D stacks, stored GGML rank-4 stacks, and
    // MLX-affine 3D triples.
    let priced = PricedDecoder::Causal(tiny_cfg);
    let q8 = CopyFormat::Ggml(QuantSpec::q8());
    let root = "model.language_model";
    let hdr = |dtype: &str, shape: Vec<usize>| TensorHeader {
        dtype: dtype.to_string(),
        shape,
    };

    let dense_headers = HashMap::from([
        (
            format!("{root}.layers.0.experts.gate_up_proj"),
            hdr("BF16", vec![16, 32, 64]),
        ),
        (
            format!("{root}.layers.0.experts.down_proj"),
            hdr("BF16", vec![16, 64, 32]),
        ),
    ]);
    let (dense_bytes, dense_consumed) =
        snapshot_quantized_copy_bytes(&priced, Some(root), q8, &dense_headers).unwrap();
    let expected_gu_q8 = 32
        * crate::primitives::projection::ggml_device_bytes(
            16 * 64,
            candle_core::quantized::GgmlDType::Q8_0,
        )
        .unwrap();
    let expected_down_q8 = 16
        * crate::primitives::projection::ggml_device_bytes(
            64 * 32,
            candle_core::quantized::GgmlDType::Q8_0,
        )
        .unwrap();
    assert_eq!(dense_bytes, expected_gu_q8 + expected_down_q8);
    assert_eq!(dense_consumed.len(), 2);

    let stored_headers = HashMap::from([
        (
            format!("{root}.layers.0.experts.gate_up_proj"),
            hdr("U8", vec![16, 32, 2, 34]),
        ),
        (
            format!("{root}.layers.0.experts.down_proj"),
            hdr("U8", vec![16, 64, 1, 34]),
        ),
    ]);
    let (stored_bytes, _) =
        snapshot_quantized_copy_bytes(&priced, Some(root), q8, &stored_headers).unwrap();
    let expected_stored_q8 = crate::primitives::projection::ggml_device_bytes(
        16 * 32 * 64,
        candle_core::quantized::GgmlDType::Q8_0,
    )
    .unwrap()
        + crate::primitives::projection::ggml_device_bytes(
            16 * 64 * 32,
            candle_core::quantized::GgmlDType::Q8_0,
        )
        .unwrap();
    assert_eq!(stored_bytes, expected_stored_q8);

    let affine_headers = HashMap::from([
        (
            format!("{root}.layers.0.experts.gate_up_proj"),
            hdr("U32", vec![16, 32, 16]),
        ),
        (
            format!("{root}.layers.0.experts.gate_up_proj.scales"),
            hdr("BF16", vec![16, 32, 1]),
        ),
        (
            format!("{root}.layers.0.experts.gate_up_proj.biases"),
            hdr("BF16", vec![16, 32, 1]),
        ),
    ]);
    let (affine_bytes, _) =
        snapshot_quantized_copy_bytes(&priced, Some(root), q8, &affine_headers).unwrap();
    let expected_affine_q8 = crate::primitives::projection::ggml_device_bytes(
        16 * 32 * 64,
        candle_core::quantized::GgmlDType::Q8_0,
    )
    .unwrap();
    assert_eq!(affine_bytes, expected_affine_q8);

    // Dense BF16 26B-A4B consumes `experts.gate_up_proj` per layer on load, so CUDA admission
    // prices the peak 1-layer split copy (`2 * E * 2 * mi * hidden`), never all L layers at once.
    let tiny_dense_est =
        super::super::LlamaProvider::load_memory_estimate(&tiny_spec, true).unwrap();
    let expected_tiny_split_window = 16u64 * 32 * 64 * 2;
    assert_eq!(tiny_dense_est.cast_copy_bytes, expected_tiny_split_window);
    let expected_tiny_moe_tables =
        PricedDecoder::from_config(Some(&tiny_cfg_val)).moe_indexed_table_bytes();
    assert_eq!(
        tiny_dense_est.device_required_bytes,
        Some(
            tiny_dense_est.source_bytes
                + tiny_dense_est.source_bytes / 4
                + expected_tiny_split_window
                + expected_tiny_moe_tables
                + tiny_dense_est.graph_param_cache_bytes
        )
    );
    assert_eq!(
        super::super::LlamaProvider::load_memory_estimate(&tiny_spec, false)
            .unwrap()
            .cast_copy_bytes,
        0
    );

    let g26_priced = PricedDecoder::Causal(g26_cfg);
    let mut g26_headers = HashMap::new();
    for layer in 0..30 {
        g26_headers.insert(
            format!("{root}.layers.{layer}.experts.gate_up_proj"),
            hdr("BF16", vec![128, 1408, 2816]),
        );
        g26_headers.insert(
            format!("{root}.layers.{layer}.experts.down_proj"),
            hdr("BF16", vec![128, 2816, 704]),
        );
    }
    let expected_g26_layer_split = 128u64 * 1408 * 2816 * 2; // 1_014_972_416 B (~1.015 GB)
    assert_eq!(
        super::super::admission::dense_consuming_window_bytes(
            &g26_priced,
            Some(root),
            None,
            &g26_headers
        ),
        Some(expected_g26_layer_split)
    );
    assert_eq!(
        super::super::admission::dense_consuming_window_bytes(
            &g26_priced,
            Some(root),
            Some(q8),
            &g26_headers
        ),
        Some(0)
    );
}

/// Non-inference check: stacked MLX-affine rank-3 expert triples (`U32` codes + `.scales` +
/// `.biases`) load into per-expert GGML quantized projections without dequantizing to dense floats.
#[test]
fn stacked_mlx_affine_experts_load_quantized_without_dequantizing() {
    let dir = tempfile::tempdir().unwrap();
    let dev = Device::Cpu;
    let key = "model.language_model.layers.0.experts.gate_up_proj";
    // 2 experts, 2 * 2 rows (gate=2, up=2), in_dim=64 -> 16 U32 words/row.
    let spec = QuantSpec::q8();
    let groups = 64 / spec.group_size();
    let w = Tensor::zeros((2, 4, 16), DType::U32, &dev).unwrap();
    let s = Tensor::ones((2, 4, groups), DType::BF16, &dev).unwrap();
    let b = Tensor::zeros((2, 4, groups), DType::BF16, &dev).unwrap();
    candle_core::safetensors::save(
        &HashMap::from([
            (key.to_string(), w),
            (format!("{key}.scales"), s),
            (format!("{key}.biases"), b),
        ]),
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    let weights = crate::primitives::Weights::from_dir(dir.path(), &dev).unwrap();
    let fmt = crate::primitives::projection::ProjectionFormat::Ggml(spec);
    let projs = crate::models::qwen35::stacked_expert_projections(
        &weights,
        key,
        DType::F32,
        &dev,
        Some(&fmt),
        crate::primitives::projection::QuantizedMode::Matmul,
        [2, 4, 64],
        2,
    )
    .unwrap();
    assert_eq!(projs.len(), 4);
    for p in projs {
        assert_eq!(p.kind(), ProjectionKind::Ggml);
        assert_eq!(p.dims(), (2, 64));
    }
}

/// AC1 + E1/E3/E4: Gemma 4 26B-A4B image prompt (`80x120` @ budget `70` -> `60` soft tokens,
/// `seq_len = 97`) matches `tiny_26b_moe_reference.safetensors` across prefill logits and 4 greedy
/// one-token-at-a-time decode steps on both `StepModel` and `Reference`, and via `TextLlm::generate`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moe_image_matches_transformers_and_decodes() {
    let provider = load_tiny_26b();
    let is_cuda = provider.model.device().is_cuda();
    let vis = provider
        .gemma4_vision
        .as_ref()
        .expect("Gemma 4 26B vision tower must load");
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    assert_eq!(provider.descriptor().family, "gemma4");
    assert!(!provider.is_quantized());
    assert!(provider.descriptor().capabilities.supports_vision);
    assert!(provider.descriptor().capabilities.supports_video);

    let refs = load_reference_tensors(model.device());
    let meta = load_moe_meta();
    let expected_greedy: Vec<i32> = meta["cases"]["moe_image"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    let img = tensor_to_image_ref(&refs["moe_image.raw_rgb"]);
    let proc = gemma4_vision::preprocess_gemma4_image(&img, vis.config(), 70).unwrap();
    assert_eq!(proc.num_soft_tokens, 60);
    let (_vis_out, proj) = vis.encode_preprocessed_pair(&proc).unwrap();

    let prompt_ids = tensor_to_i32_vec(&refs["moe_image.input_ids"]);
    assert_eq!(prompt_ids.len(), 97);
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let embeds = splice_embeddings(model, &prompt_ids, &proj, img_id);
    let block_ids = gemma4_vision_block_ids(&prompt_ids, img_id, tokens.video_token_id);

    let (all_logits, step_ids, ref_ids, step_dec, ref_dec) =
        run_dual_prefill_and_decode(model, &embeds, &block_ids, 4);

    // Pre-image text prefix has identical inputs to HF and matches to machine/bf16 precision.
    let prefix_diff = max_abs_diff(
        &all_logits.narrow(0, 0, 16).unwrap(),
        &refs["moe_image.logits"].narrow(0, 0, 16).unwrap(),
    );
    assert!(
        prefix_diff < if is_cuda { 0.8 } else { 1e-4 },
        "moe_image pre-image text prefix diff={prefix_diff}"
    );
    // StepModel (static cache) and Reference (growing cache) agree on all 4 decode steps.
    let step_vs_ref = max_abs_diff(&step_dec, &ref_dec);
    assert!(
        step_vs_ref < if is_cuda { 0.2 } else { 1e-4 },
        "moe_image StepModel vs Reference decode logits diff={step_vs_ref}"
    );
    // E2E Rust `resize_bicubic_u8` differs slightly from PIL BICUBIC, shifting a borderline top-k
    // expert on image tokens (~1.3 max logit delta) while keeping the exact greedy trajectory.
    let logits_diff = max_abs_diff(&all_logits, &refs["moe_image.logits"]);
    let step_dec_diff = max_abs_diff(&step_dec, &refs["moe_image.decode_logits"]);
    let ref_dec_diff = max_abs_diff(&ref_dec, &refs["moe_image.decode_logits"]);
    assert!(
        logits_diff < if is_cuda { 2.2 } else { 1.6 },
        "moe_image logits diff={logits_diff}"
    );
    assert!(
        step_dec_diff < if is_cuda { 1.6 } else { 1.1 },
        "moe_image step_dec diff={step_dec_diff}"
    );
    assert!(
        ref_dec_diff < if is_cuda { 1.6 } else { 1.1 },
        "moe_image ref_dec diff={ref_dec_diff}"
    );
    assert_eq!(step_ids, expected_greedy, "StepModel greedy ids mismatch");
    assert_eq!(ref_ids, expected_greedy, "Reference greedy ids mismatch");

    // Verify end-to-end provider generation as well (`"Describe " + img + " in two words."`).
    let mut req = greedy_request(
        vec![
            Content::text("Describe "),
            Content::Image(img),
            Content::text(" in two words."),
        ],
        4,
    );
    req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let mut gen_count = 0usize;
    let out = provider
        .generate(&req, &mut |ev| {
            if let core_llm::StreamEvent::Token { .. } = ev {
                gen_count += 1;
            }
        })
        .unwrap();
    assert!(out.usage.prompt_tokens >= 60);
    assert_eq!(out.usage.generated_tokens, 4);
    assert_eq!(gen_count, 4);

    let census = model.weight_census();
    assert_eq!(census.projections.ggml.count, 0);
    assert!(census.projections.dense.count > 0);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_26b::moe_image_matches_transformers_and_decodes"
    );
}

/// AC1 + E3: Gemma 4 26B-A4B `[2, 8]` routing batch matches transformers on EVERY layer-0
/// intermediate (`layer0_input`, `layer0_residual_before_ffn`, `layer0_router_logits`,
/// `layer0_router_probs`, exact top-8 `layer0_topk_indices` across 15 distinct routing patterns,
/// `layer0_topk_weights`, `layer0_mlp_branch_out`, `layer0_moe_branch_out`, `layer0_output`)
/// and final `logits`, plus device-dispatch (zero host syncs) equivalence.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn moe_routing_batch_matches_transformers_intermediates_and_logits() {
    let provider = load_tiny_26b();
    let is_cuda = provider.model.device().is_cuda();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let batch_ids = refs["moe_routing_batch.input_ids"]
        .to_dtype(DType::U32)
        .unwrap();

    let trace = model.debug_gemma4_layer0_batch_trace(&batch_ids).unwrap();
    let tol = if is_cuda { 0.8 } else { 1e-4 };
    let logit_tol = if is_cuda { 1.2 } else { 5e-4 };

    assert!(
        max_abs_diff(&trace.input, &refs["moe_routing_batch.layer0_input"]) < tol,
        "layer0_input diff={}",
        max_abs_diff(&trace.input, &refs["moe_routing_batch.layer0_input"])
    );
    assert!(
        max_abs_diff(
            &trace.residual_before_ffn,
            &refs["moe_routing_batch.layer0_residual_before_ffn"]
        ) < tol,
        "residual_before_ffn diff={}",
        max_abs_diff(
            &trace.residual_before_ffn,
            &refs["moe_routing_batch.layer0_residual_before_ffn"]
        )
    );
    assert!(
        max_abs_diff(
            &trace.router_logits,
            &refs["moe_routing_batch.layer0_router_logits"]
        ) < tol,
        "router_logits diff={}",
        max_abs_diff(
            &trace.router_logits,
            &refs["moe_routing_batch.layer0_router_logits"]
        )
    );
    assert!(
        max_abs_diff(
            &trace.router_probs,
            &refs["moe_routing_batch.layer0_router_probs"]
        ) < tol,
        "router_probs diff={}",
        max_abs_diff(
            &trace.router_probs,
            &refs["moe_routing_batch.layer0_router_probs"]
        )
    );

    // Exact integer match for all [16, 8] top-8 expert indices + verify 15 distinct sets.
    let got_idx = trace
        .topk_indices
        .to_device(&Device::Cpu)
        .unwrap()
        .to_vec2::<u32>()
        .unwrap();
    let want_idx = refs["moe_routing_batch.layer0_topk_indices"]
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec2::<i64>()
        .unwrap();
    let want_idx_u32: Vec<Vec<u32>> = want_idx
        .into_iter()
        .map(|row| row.into_iter().map(|v| v as u32).collect())
        .collect();
    assert_eq!(got_idx, want_idx_u32, "layer0_topk_indices mismatch");
    let unique_sets: BTreeSet<BTreeSet<u32>> = got_idx
        .iter()
        .map(|row| row.iter().copied().collect())
        .collect();
    assert_eq!(unique_sets.len(), 15);

    assert!(
        max_abs_diff(
            &trace.topk_weights,
            &refs["moe_routing_batch.layer0_topk_weights"]
        ) < tol,
        "topk_weights diff={}",
        max_abs_diff(
            &trace.topk_weights,
            &refs["moe_routing_batch.layer0_topk_weights"]
        )
    );
    assert!(
        max_abs_diff(
            &trace.mlp_branch_out,
            &refs["moe_routing_batch.layer0_mlp_branch_out"]
        ) < tol,
        "mlp_branch_out diff={}",
        max_abs_diff(
            &trace.mlp_branch_out,
            &refs["moe_routing_batch.layer0_mlp_branch_out"]
        )
    );
    assert!(
        max_abs_diff(
            &trace.moe_branch_out,
            &refs["moe_routing_batch.layer0_moe_branch_out"]
        ) < tol,
        "moe_branch_out diff={}",
        max_abs_diff(
            &trace.moe_branch_out,
            &refs["moe_routing_batch.layer0_moe_branch_out"]
        )
    );
    assert!(
        max_abs_diff(&trace.output, &refs["moe_routing_batch.layer0_output"]) < tol,
        "layer0_output diff={}",
        max_abs_diff(&trace.output, &refs["moe_routing_batch.layer0_output"])
    );
    assert!(
        max_abs_diff(&trace.all_logits, &refs["moe_routing_batch.logits"]) < logit_tol,
        "final logits diff={}",
        max_abs_diff(&trace.all_logits, &refs["moe_routing_batch.logits"])
    );

    // Production decode_logits_all matches trace.all_logits cleanly.
    let mut cache = model.new_cache();
    let prod_logits = model.decode_logits_all(&batch_ids, &mut cache, 0).unwrap();
    assert!(
        max_abs_diff(&prod_logits, &trace.all_logits) < 1e-5,
        "decode_logits_all drifted from trace"
    );

    // Exercise the device-only dispatch (Gathered on CPU / Indexed or Gathered on CUDA) on <= 8 rows
    // against explicit grouped dispatch.
    let row0_ids = batch_ids.narrow(0, 0, 1).unwrap();
    let mut cache_grouped = model.new_cache();
    let grouped_row0 = crate::primitives::moe::with_grouped_dispatch(|| {
        model
            .decode_logits_all(&row0_ids, &mut cache_grouped, 0)
            .unwrap()
    });
    let before_sync = host_sync_count();
    let before_disp = moe_device_dispatch_count();
    let _before_gather = moe_expert_gather_count();
    let mut cache_dev = model.new_cache();
    let dev_row0 =
        with_device_dispatch(|| model.decode_logits_all(&row0_ids, &mut cache_dev, 0)).unwrap();
    assert_eq!(
        host_sync_count(),
        before_sync,
        "device dispatch must not read routes back to host"
    );
    assert!(
        moe_device_dispatch_count() >= before_disp + 6,
        "all 6 MoE layers must run through device dispatch"
    );
    assert!(
        max_abs_diff(&dev_row0, &grouped_row0) < if is_cuda { 0.05 } else { 1e-5 },
        "device dispatch vs grouped mismatch: {}",
        max_abs_diff(&dev_row0, &grouped_row0)
    );

    // Verify consuming load releases stacked expert source tensors layer-by-layer without
    // disturbing vision tensors or decoder outputs.
    let tiny_dir = gemma4_testdata("tiny_26b_moe");
    let cfg = ModelConfig::from_dir(&tiny_dir).unwrap();
    let mut consumed_w = crate::primitives::Weights::from_dir(&tiny_dir, model.device()).unwrap();
    let consumed_m =
        CausalLm::from_weights_format_consuming(&mut consumed_w, "", cfg, None).unwrap();
    for layer in 0..6 {
        assert!(!consumed_w.contains(&format!(
            "model.language_model.layers.{layer}.experts.gate_up_proj"
        )));
        assert!(!consumed_w.contains(&format!(
            "model.language_model.layers.{layer}.experts.down_proj"
        )));
    }
    assert!(consumed_w.contains("model.vision_tower.patch_embedder.input_proj.weight"));
    let mut cache_consumed = consumed_m.new_cache();
    let consumed_logits = consumed_m
        .decode_logits_all(&batch_ids, &mut cache_consumed, 0)
        .unwrap();
    assert!(max_abs_diff(&consumed_logits, &prod_logits) < 1e-5);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_26b::moe_routing_batch_matches_transformers_intermediates_and_logits"
    );
}

/// Clone `tiny_26b_moe` to a tempdir with `moe_intermediate_size` doubled `16 -> 32` (GGML
/// block-size aligned), preserving exact dense network function (`[gate, gate; up, up]` +
/// `[0.5 * down, 0.5 * down]`). Optionally emit HF per-expert weights (`experts.{e}.*`).
pub(super) fn build_mi32_tiny_26b_snapshot(per_expert: bool) -> tempfile::TempDir {
    let src = gemma4_testdata("tiny_26b_moe");
    let dst = tempfile::tempdir().unwrap();
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    cfg["text_config"]["moe_intermediate_size"] = serde_json::json!(32);
    std::fs::write(dst.path().join("config.json"), cfg.to_string()).unwrap();
    for file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        let p = src.join(file);
        if p.exists() {
            std::fs::copy(p, dst.path().join(file)).unwrap();
        }
    }

    let raw = candle_core::safetensors::load(src.join("model.safetensors"), &Device::Cpu).unwrap();
    let mut out = HashMap::new();
    for (name, tensor) in raw {
        if let Some((prefix, _)) = name.rsplit_once(".experts.gate_up_proj") {
            let mi = tensor.dim(1).unwrap() / 2;
            let gate = tensor.narrow(1, 0, mi).unwrap();
            let up = tensor.narrow(1, mi, mi).unwrap();
            let gate_wide = Tensor::cat(&[&gate, &gate], 1).unwrap();
            let up_wide = Tensor::cat(&[&up, &up], 1).unwrap();
            if per_expert {
                for e in 0..tensor.dim(0).unwrap() {
                    out.insert(
                        format!("{prefix}.experts.{e}.gate_proj.weight"),
                        gate_wide.get(e).unwrap().force_contiguous().unwrap(),
                    );
                    out.insert(
                        format!("{prefix}.experts.{e}.up_proj.weight"),
                        up_wide.get(e).unwrap().force_contiguous().unwrap(),
                    );
                }
            } else {
                out.insert(name, Tensor::cat(&[&gate_wide, &up_wide], 1).unwrap());
            }
        } else if let Some((prefix, _)) = name.rsplit_once(".experts.down_proj") {
            let scaled = (tensor.to_dtype(DType::F32).unwrap() * 0.5)
                .unwrap()
                .to_dtype(tensor.dtype())
                .unwrap();
            let wide = Tensor::cat(&[&scaled, &scaled], 2).unwrap();
            if per_expert {
                for e in 0..wide.dim(0).unwrap() {
                    out.insert(
                        format!("{prefix}.experts.{e}.down_proj.weight"),
                        wide.get(e).unwrap().force_contiguous().unwrap(),
                    );
                }
            } else {
                out.insert(name, wide);
            }
        } else {
            out.insert(name, tensor);
        }
    }
    candle_core::safetensors::save(&out, dst.path().join("model.safetensors")).unwrap();
    dst
}

fn assert_all_experts_quantized(model: &CausalLm, expected_bits: u32, prepared_tier: bool) {
    assert!(
        model.is_quantized(),
        "quantized model must report quantized"
    );
    for layer in 0..model.loaded_layers() {
        let ne = model
            .gemma4_moe_num_experts(layer)
            .expect("all layers in 26B are MoE");
        for expert in 0..ne {
            for part in [ExpertPart::Gate, ExpertPart::Up, ExpertPart::Down] {
                assert_eq!(
                    model.gemma4_moe_expert_kind(layer, expert, part),
                    Some(ProjectionKind::Ggml),
                    "layer {layer} expert {expert} {part:?} must stay GGML-quantized in memory"
                );
            }
        }
    }
    let census = model.weight_census();
    assert_eq!(
        model.resident_quantization(),
        ResidentQuantization::Bits(expected_bits)
    );
    // 5 sliding layers * (q,k,v,o (4) + dense mlp (3) + 16 experts * 3 (48))
    // + 1 full k_eq_v layer * (q,k,o (3) + dense mlp (3) + 48) = 5*55 + 54 = 329 body/expert
    // projections. Prepared tiers store `embed_tokens` (and its tied `lm_head`) as 8-bit GGML
    // blocks (`330` total GGML, `0` dense); load-time quantization keeps `embed_tokens`/head dense.
    if prepared_tier {
        assert_eq!(census.projections.ggml.count, 330);
        assert_eq!(census.projections.dense.count, 0);
        assert_eq!(
            census.projections.ggml_8bit,
            if expected_bits == 4 { 1 } else { 330 }
        );
        assert_eq!(
            census.projections.ggml_4bit,
            if expected_bits == 4 { 329 } else { 0 }
        );
    } else {
        assert_eq!(
            census.projections.resident_quantization(),
            ResidentQuantization::Bits(expected_bits)
        );
        assert_eq!(census.projections.ggml.count, 329);
        assert_eq!(census.projections.dense.count, 1);
    }
}

/// AC2 + E3: Quantized Gemma 4 26B snapshots (load-time quantization, prepared stored-GGML stacked
/// snapshot, per-expert stored-GGML snapshot, and Q4 tier) keep all expert weights quantized in
/// memory (never dequantized on load) and match reference routing, logits, and greedy decode.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn quantized_experts_stay_quantized_in_memory_and_match_dense_outputs() {
    let refs = load_reference_tensors(&Device::Cpu);
    let meta = load_moe_meta();
    let expected_greedy: Vec<i32> = meta["cases"]["moe_image"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    let mi32_stacked = build_mi32_tiny_26b_snapshot(false);
    let mi32_per_expert = build_mi32_tiny_26b_snapshot(true);

    // 1. Load-time Q8 quantization on stacked HF experts.
    let q8_load_spec = spec_at(mi32_stacked.path(), Some(Quantize::Q8));
    let q8_loaded = LlamaProvider::load(&q8_load_spec).unwrap();
    let is_cuda = q8_loaded.model.device().is_cuda();
    let refs_dev = load_reference_tensors(q8_loaded.model.device());
    let batch_ids = refs_dev["moe_routing_batch.input_ids"]
        .to_dtype(DType::U32)
        .unwrap();
    let Decoder::Causal(m_q8_load) = &q8_loaded.model else {
        panic!("expected CausalLm");
    };
    assert_all_experts_quantized(m_q8_load, 8, false);
    let mut c_load = m_q8_load.new_cache();
    let logits_q8_load = m_q8_load
        .decode_logits_all(&batch_ids, &mut c_load, 0)
        .unwrap();
    let q8_diff = max_abs_diff(&logits_q8_load, &refs_dev["moe_routing_batch.logits"]);
    assert!(
        q8_diff < if is_cuda { 1.5 } else { 0.5 },
        "load-time Q8 batch logits diff={q8_diff}"
    );

    // 2. Prepared stored-GGML Q8 stacked snapshot loaded without explicit LoadSpec::quantize.
    let q8_prepared_dir = tempfile::tempdir().unwrap();
    let prep_q8 = PrepareSpec::quantized(
        mi32_stacked.path(),
        q8_prepared_dir.path().join("tier"),
        Quantize::Q8,
    );
    crate::prepare::prepare(&prep_q8).unwrap();
    let q8_stored = LlamaProvider::load(&spec_at(prep_q8.out_dir.as_path(), None)).unwrap();
    let Decoder::Causal(m_q8_stored) = &q8_stored.model else {
        panic!("expected CausalLm");
    };
    assert_all_experts_quantized(m_q8_stored, 8, true);
    let stored_trace = m_q8_stored
        .debug_gemma4_layer0_batch_trace(&batch_ids)
        .unwrap();
    // Same Q8_0 blocks as load-time Q8 -> matches load-time Q8 closely and matches reference!
    let stored_vs_load_diff = max_abs_diff(&stored_trace.all_logits, &logits_q8_load);
    assert!(
        stored_vs_load_diff < if is_cuda { 0.2 } else { 1e-4 },
        "stored Q8 vs load-time Q8 diff={stored_vs_load_diff}"
    );
    assert!(
        max_abs_diff(
            &stored_trace.moe_branch_out,
            &refs_dev["moe_routing_batch.layer0_moe_branch_out"]
        ) < if is_cuda { 0.8 } else { 0.1 },
        "stored Q8 layer0 moe_branch_out diff={}",
        max_abs_diff(
            &stored_trace.moe_branch_out,
            &refs_dev["moe_routing_batch.layer0_moe_branch_out"]
        )
    );

    // Stored Q8 image + dual StepModel/Reference decode matches dense Candle E2E & greedy tokens.
    let dense_ref_provider = load_tiny_26b();
    let Decoder::Causal(m_dense_ref) = &dense_ref_provider.model else {
        panic!("expected CausalLm");
    };
    let dense_vis = dense_ref_provider.gemma4_vision.as_ref().unwrap();
    let img = tensor_to_image_ref(&refs["moe_image.raw_rgb"]);
    let dense_proc = gemma4_vision::preprocess_gemma4_image(&img, dense_vis.config(), 70).unwrap();
    let (_d_vis_out, dense_proj) = dense_vis.encode_preprocessed_pair(&dense_proc).unwrap();
    let prompt_ids = tensor_to_i32_vec(&refs["moe_image.input_ids"]);
    let dense_tokens = dense_vis.tokens();
    let d_img_id = dense_tokens.image_token_id.unwrap();
    let dense_embeds = splice_embeddings(m_dense_ref, &prompt_ids, &dense_proj, d_img_id);
    let dense_block_ids =
        gemma4_vision_block_ids(&prompt_ids, d_img_id, dense_tokens.video_token_id);
    let (dense_e2e_logits, _, _, _, _) =
        run_dual_prefill_and_decode(m_dense_ref, &dense_embeds, &dense_block_ids, 4);

    let vis = q8_stored.gemma4_vision.as_ref().unwrap();
    let proc = gemma4_vision::preprocess_gemma4_image(&img, vis.config(), 70).unwrap();
    let (_vis_out, proj) = vis.encode_preprocessed_pair(&proc).unwrap();
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let embeds = splice_embeddings(m_q8_stored, &prompt_ids, &proj, img_id);
    let block_ids = gemma4_vision_block_ids(&prompt_ids, img_id, tokens.video_token_id);
    let (all_logits, step_ids, ref_ids, step_dec, ref_dec) =
        run_dual_prefill_and_decode(m_q8_stored, &embeds, &block_ids, 4);
    assert_eq!(step_ids, ref_ids, "Q8 StepModel vs Reference greedy ids");
    assert!(
        max_abs_diff(&step_dec, &ref_dec) < if is_cuda { 0.2 } else { 1e-4 },
        "stored Q8 StepModel vs Reference decode diff={}",
        max_abs_diff(&step_dec, &ref_dec)
    );
    let q8_img_diff = max_abs_diff(&all_logits, &dense_e2e_logits);
    assert!(
        q8_img_diff < if is_cuda { 2.5 } else { 2.0 },
        "stored Q8 vs dense E2E image logits diff={q8_img_diff}"
    );
    // Teacher-forced 4 decode steps on identical tokens (`moe_image.greedy_ids`): verify Q8
    // decode logits stay consistent with dense decode logits step-for-step, and measure dense mi32
    // exact equivalence against dense mi16.
    let m_dense_mi32_p = LlamaProvider::load(&spec_at(mi32_stacked.path(), None)).unwrap();
    let Decoder::Causal(m_dense_mi32) = &m_dense_mi32_p.model else {
        panic!("expected CausalLm");
    };
    let mut c_d32 = m_dense_mi32.new_cache();
    let logits_d32 = m_dense_mi32
        .decode_logits_all(&batch_ids, &mut c_d32, 0)
        .unwrap();
    assert!(
        max_abs_diff(&logits_d32, &refs_dev["moe_routing_batch.logits"])
            < if is_cuda { 1.2 } else { 5e-4 },
        "mi32 widened snapshot dense parity diff={}",
        max_abs_diff(&logits_d32, &refs_dev["moe_routing_batch.logits"])
    );
    // Check Q8 vs dense decode diff (may exceed 0.5 on image sequences when Q8 noise flips a
    // borderline router tie on tiny random weights).
    let seq_len = block_ids.len();
    let sliding = m_q8_stored
        .gemma4_sliding_mask(&[&block_ids], &[0], seq_len)
        .unwrap();
    let dense_sliding = m_dense_ref
        .gemma4_sliding_mask(&[&dense_block_ids], &[0], seq_len)
        .unwrap();
    let mut c_q8_tf = m_q8_stored.new_cache();
    let mut c_dense_tf = m_dense_ref.new_cache();
    let _ = m_q8_stored
        .decode_logits_from_embeds_vision_seq(&embeds, &mut c_q8_tf, 0, sliding.as_ref())
        .unwrap();
    let _ = m_dense_ref
        .decode_logits_from_embeds_vision_seq(
            &dense_embeds,
            &mut c_dense_tf,
            0,
            dense_sliding.as_ref(),
        )
        .unwrap();
    for (idx, &tok) in expected_greedy.iter().enumerate() {
        let t_q8 = input_ids(&[tok], m_q8_stored.device()).unwrap();
        let t_de = input_ids(&[tok], m_dense_ref.device()).unwrap();
        let l_q8 = m_q8_stored
            .decode_logits(&t_q8, &mut c_q8_tf, (seq_len + idx) as i32)
            .unwrap();
        let l_de = m_dense_ref
            .decode_logits(&t_de, &mut c_dense_tf, (seq_len + idx) as i32)
            .unwrap();
        let step_diff = max_abs_diff(&l_q8, &l_de);
        assert!(
            step_diff < if is_cuda { 2.5 } else { 2.0 },
            "stored Q8 vs dense teacher-forced step {idx} diff={step_diff}"
        );
    }

    // 3. Per-expert stored-GGML Q8 snapshot also keeps every expert quantized and matches stacked Q8.
    let q8_pe_dir = tempfile::tempdir().unwrap();
    let prep_pe = PrepareSpec::quantized(
        mi32_per_expert.path(),
        q8_pe_dir.path().join("tier"),
        Quantize::Q8,
    );
    crate::prepare::prepare(&prep_pe).unwrap();
    let q8_pe = LlamaProvider::load(&spec_at(prep_pe.out_dir.as_path(), None)).unwrap();
    let Decoder::Causal(m_q8_pe) = &q8_pe.model else {
        panic!("expected CausalLm");
    };
    assert_all_experts_quantized(m_q8_pe, 8, true);
    let mut c_pe = m_q8_pe.new_cache();
    let logits_q8_pe = m_q8_pe.decode_logits_all(&batch_ids, &mut c_pe, 0).unwrap();
    assert!(
        max_abs_diff(&logits_q8_pe, &stored_trace.all_logits) < if is_cuda { 0.2 } else { 1e-4 },
        "per-expert Q8 vs stacked Q8 diff={}",
        max_abs_diff(&logits_q8_pe, &stored_trace.all_logits)
    );

    // 4. Prepared Q4 tier (Q4_0 at width 32/64) keeps all 330 projections 4-bit quantized.
    let q4_dir = tempfile::tempdir().unwrap();
    let prep_q4 = PrepareSpec::quantized(
        mi32_stacked.path(),
        q4_dir.path().join("tier"),
        Quantize::Q4,
    );
    crate::prepare::prepare(&prep_q4).unwrap();
    let q4 = LlamaProvider::load(&spec_at(prep_q4.out_dir.as_path(), None)).unwrap();
    let Decoder::Causal(m_q4) = &q4.model else {
        panic!("expected CausalLm");
    };
    assert_all_experts_quantized(m_q4, 4, true);
    let q4_trace = m_q4.debug_gemma4_layer0_batch_trace(&batch_ids).unwrap();
    assert!(
        max_abs_diff(
            &q4_trace.router_logits,
            &refs_dev["moe_routing_batch.layer0_router_logits"]
        ) < if is_cuda { 1.5 } else { 1.0 },
        "Q4 layer0 router_logits diff={}",
        max_abs_diff(
            &q4_trace.router_logits,
            &refs_dev["moe_routing_batch.layer0_router_logits"]
        )
    );
    assert!(
        max_abs_diff(
            &q4_trace.moe_branch_out,
            &refs_dev["moe_routing_batch.layer0_moe_branch_out"]
        ) < if is_cuda { 3.0 } else { 2.5 },
        "Q4 layer0 moe_branch_out diff={}",
        max_abs_diff(
            &q4_trace.moe_branch_out,
            &refs_dev["moe_routing_batch.layer0_moe_branch_out"]
        )
    );
    let q4_logits_diff = max_abs_diff(&q4_trace.all_logits, &refs_dev["moe_routing_batch.logits"]);
    assert!(
        q4_logits_diff < if is_cuda { 4.5 } else { 3.5 },
        "Q4 batch logits diff={q4_logits_diff}"
    );
    let q4_vals = q4_trace
        .all_logits
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(q4_vals.iter().all(|v| v.is_finite()));

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_26b::quantized_experts_stay_quantized_in_memory_and_match_dense_outputs"
    );
}

/// SW-7410 model proof: prepared `q4` and `q8` snapshots of Gemma 4 31B dense and 26B-A4B MoE
/// load without load-time quantization, keep 8-bit embeddings + BF16 vision + 4/8-bit body &
/// experts, and complete multimodal image generation on the target device.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn prepared_q4_and_q8_gemma4_31b_and_26b_generate_with_image() {
    let refs_26b = load_reference_tensors(&Device::Cpu);
    let img = tensor_to_image_ref(&refs_26b["moe_image.raw_rgb"]);

    let mi32_26b = build_mi32_tiny_26b_snapshot(false);
    let src_31b = gemma4_testdata("tiny_31b");

    for (is_moe, src_dir, img) in [
        (false, src_31b.as_path(), img.clone()),
        (true, mi32_26b.path(), img),
    ] {
        for quant in [Quantize::Q4, Quantize::Q8] {
            let bits = match quant {
                Quantize::Q4 => 4u32,
                Quantize::Q8 => 8u32,
                _ => unreachable!(),
            };
            let tier_root = tempfile::tempdir().unwrap();
            let tier_dir = tier_root.path().join("tier");
            let prep = PrepareSpec::quantized(src_dir, &tier_dir, quant);
            crate::prepare::prepare(&prep).unwrap();

            // Load with default `LoadSpec::dense` (`cuda_graphs: None`) so CUDA exercises
            // default graph capture cleanly over device-resident `Q8RowEmbedding`.
            let load_spec = core_llm::LoadSpec::dense(tier_dir.display().to_string());
            let provider = LlamaProvider::load(&load_spec).unwrap();
            assert!(provider.gemma4_vision.is_some());
            assert_eq!(
                provider.load_record().target_quantization(),
                ResidentQuantization::Bits(bits)
            );
            let Decoder::Causal(model) = &provider.model else {
                panic!("expected CausalLm");
            };
            assert!(model.embedding_on_device());
            if model.device().is_cuda() {
                assert_eq!(model.graph_support(), Ok(()));
                assert!(
                    !provider
                        .load_record()
                        .fallbacks
                        .iter()
                        .any(|f| f.starts_with("cuda_graphs:")),
                    "unexpected cuda_graphs fallback: {:?}",
                    provider.load_record().fallbacks
                );
            }
            assert!(model.is_quantized());
            assert_eq!(
                model.resident_quantization(),
                ResidentQuantization::Bits(bits)
            );
            if is_moe {
                assert_all_experts_quantized(model, bits, true);
            } else {
                let census = model.weight_census();
                assert_eq!(census.projections.dense.count, 0);
                assert_eq!(census.projections.ggml.count, 42);
                assert_eq!(census.projections.ggml_8bit, if bits == 4 { 1 } else { 42 });
                assert_eq!(census.projections.ggml_4bit, if bits == 4 { 41 } else { 0 });
            }

            let mut req = greedy_request(
                vec![
                    Content::text("Describe "),
                    Content::Image(img.clone()),
                    Content::text(" briefly."),
                ],
                4,
            );
            req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
            let out = provider.generate(&req, &mut |_| {}).unwrap();
            assert!((1..=4).contains(&out.usage.generated_tokens));
            assert!(out.usage.prompt_tokens > 10);
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_26b::prepared_q4_and_q8_gemma4_31b_and_26b_generate_with_image"
    );
}
