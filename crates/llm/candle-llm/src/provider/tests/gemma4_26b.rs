//! Parity and quantized-expert residency tests for Gemma 4 26B-A4B
//! (`enable_moe_block: true`, `SW-7409` / `SW-F397`) against the shared
//! `crates/llm/testdata/gemma4/tiny_26b_moe/` checkpoint and `tiny_26b_moe_reference.safetensors`.
//!
//! Pure weightless/config/admission checks run in normal `cargo test`; tests that load weights or
//! execute model forwards carry `#[ignore = "model inference; explicit model-proof workflow"]` and
//! emit `MODEL_INFERENCE_BODY_COMPLETED` under `model-inference-proof`.

use candle_core::{DType, Device, IndexOp, Tensor};
use core_llm::{
    Content, ImageRef, ImageSoftTokenBudget, Message, PrepareSpec, ProposerKind, Quantize,
    ResidentQuantization, Role, Sampling, Speculative, TextLlm, TextLlmRequest, ThinkingMode,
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
            (format!("{key}.weight"), w),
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

fn load_tiny_26b_with_assistant() -> LlamaProvider {
    let spec = LoadSpec {
        draft_source: Some(gemma4_testdata("tiny_26b_assistant").display().to_string()),
        ..spec_at(&gemma4_testdata("tiny_26b_moe"), None)
    };
    LlamaProvider::load(&spec).unwrap()
}

fn greedy_26b_request(content: Vec<Content>, max_new_tokens: u32) -> TextLlmRequest {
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

#[test]
fn tiny_26b_assistant_config_and_load_admission() {
    let target_dir = gemma4_testdata("tiny_26b_moe");
    let asst_dir = gemma4_testdata("tiny_26b_assistant");
    assert!(crate::models::is_gemma4_assistant_dir(&asst_dir));
    assert!(!crate::models::is_gemma4_assistant_dir(&target_dir));

    let g26_raw: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("google_26b_config.json")).unwrap(),
    )
    .unwrap();
    let h26_raw: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("huihui_26b_config.json")).unwrap(),
    )
    .unwrap();
    let g26 = ModelConfig::from_json(&g26_raw).unwrap();
    let h26 = ModelConfig::from_json(&h26_raw).unwrap();
    assert_eq!(g26.hidden_size, h26.hidden_size);
    // SW-7416 AT3 CUDA calibration: 26B-A4B MoE stays plain under `auto` on CUDA across every
    // tier (neutral across Google vs huihui-ai configs, E9), while CPU keeps assistant enabled.
    for tier in ["bf16", "q8", "q4", "nvfp4"] {
        assert!(!crate::models::auto_prefers_gemma4_assistant(
            core_llm::DecodeBackend::CandleCuda,
            &g26,
            Some(tier)
        ));
        assert!(!crate::models::auto_prefers_gemma4_assistant(
            core_llm::DecodeBackend::CandleCuda,
            &h26,
            Some(tier)
        ));
    }
    assert!(crate::models::auto_prefers_gemma4_assistant(
        core_llm::DecodeBackend::CandleCpu,
        &g26,
        Some("f32")
    ));
    assert!(crate::models::auto_prefers_gemma4_assistant(
        core_llm::DecodeBackend::CandleCpu,
        &h26,
        Some("f32")
    ));

    let draft_spec = spec_at(&asst_dir, None);
    let est = crate::models::gemma4_assistant_load_memory_estimate(&draft_spec, false, None)
        .expect("assistant priced")
        .expect("valid estimate");
    let target_spec = LoadSpec {
        draft_source: Some(asst_dir.display().to_string()),
        ..spec_at(&target_dir, None)
    };
    let (_, refused) = LlamaProvider::admit_draft(
        &target_spec,
        false,
        (10_000, 10_000 + est.host_required_bytes - 1),
        None,
        None,
    )
    .unwrap()
    .expect("named draft checked");
    assert!(refused.is_err(), "tight memory must refuse 26B assistant");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_26b_assistant_moe_and_batch_match_transformers() {
    let provider = load_tiny_26b_with_assistant();
    assert!(provider
        .descriptor
        .capabilities
        .speculative
        .iter()
        .any(|s| s.proposer == core_llm::SpeculativeProposer::DraftModel));
    let is_cuda = provider.model.device().is_cuda();
    let dev = provider.model.device();
    let Decoder::Causal(target) = &provider.model else {
        panic!("expected CausalLm");
    };
    let asst = &provider
        .gemma4_assistant
        .as_ref()
        .expect("assistant loaded")
        .model;

    let refs_asst = candle_core::safetensors::load(
        gemma4_testdata("tiny_26b_assistant_reference.safetensors"),
        dev,
    )
    .unwrap();
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("tiny_26b_assistant_meta.json")).unwrap(),
    )
    .unwrap();

    // 1. moe_draft (MoE+image donor KV, seq_len=97, constant pos=97).
    let moe_kv = crate::models::Gemma4SharedKv {
        sliding_k: refs_asst["moe_draft.shared_kv.sliding_k"]
            .unsqueeze(0)
            .unwrap(),
        sliding_v: refs_asst["moe_draft.shared_kv.sliding_v"]
            .unsqueeze(0)
            .unwrap(),
        full_k: refs_asst["moe_draft.shared_kv.full_k"]
            .unsqueeze(0)
            .unwrap(),
        full_v: refs_asst["moe_draft.shared_kv.full_v"]
            .unsqueeze(0)
            .unwrap(),
    };
    let moe_kv_len = moe_kv.full_k.dim(2).unwrap() as i32;
    assert_eq!(moe_kv_len, 97);

    let mut cur_tok = tensor_to_i32_vec(&refs_asst["moe_draft.anchor_token_id"])[0];
    let mut cur_hid = refs_asst["moe_draft.last_hidden_state"]
        .unsqueeze(0)
        .unwrap();
    let want_moe_drafts: Vec<i32> = meta["cases"]["moe_draft"]["draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let mut got_moe_drafts = Vec::with_capacity(4);
    for step in 0..4 {
        let step_in = crate::models::Gemma4Assistant::concat_step_inputs(
            &target.embed(&input_ids(&[cur_tok], dev).unwrap()).unwrap(),
            &cur_hid,
        )
        .unwrap();
        let ref_in = refs_asst["moe_draft.step_inputs_embeds"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        assert!(max_abs_diff(&step_in, &ref_in) < if is_cuda { 0.05 } else { 1e-4 });

        let out = asst
            .forward_step_embeds(&step_in, &[moe_kv_len], &moe_kv, None)
            .unwrap();
        let ref_pre = refs_asst["moe_draft.step_pre_projected"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let ref_post = refs_asst["moe_draft.step_post_projected"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let ref_logits = refs_asst["moe_draft.step_logits"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let tol = if is_cuda { 0.25 } else { 5e-4 };
        assert!(
            max_abs_diff(&out.pre_projected, &ref_pre) < tol,
            "moe_draft step {step} pre_projected diff={}",
            max_abs_diff(&out.pre_projected, &ref_pre)
        );
        assert!(
            max_abs_diff(&out.last_hidden_state, &ref_post) < tol,
            "moe_draft step {step} post_projected diff={}",
            max_abs_diff(&out.last_hidden_state, &ref_post)
        );
        assert!(
            max_abs_diff(&out.logits, &ref_logits) < tol,
            "moe_draft step {step} logits diff={}",
            max_abs_diff(&out.logits, &ref_logits)
        );
        let next_id = crate::primitives::sampler::argmax_rows_tensor(
            &out.logits.reshape((1, asst.config().vocab_size)).unwrap(),
        )
        .unwrap()
        .to_vec1::<u32>()
        .unwrap()[0] as i32;
        got_moe_drafts.push(next_id);
        cur_tok = next_id;
        cur_hid = out.last_hidden_state;
    }
    assert_eq!(got_moe_drafts, want_moe_drafts);

    // 2. batch_draft (req0=8, req1=5 left-padded through live MoE target donor KV).
    let b0_ids = tensor_to_i32_vec(&refs_asst["batch_draft.req0.input_ids"]);
    let b1_ids = tensor_to_i32_vec(&refs_asst["batch_draft.req1.input_ids"]);
    let max_b = b0_ids.len().max(b1_ids.len());
    assert_eq!((b0_ids.len(), b1_ids.len(), max_b), (8, 5, 8));
    let mut b_cache = target.new_cache();
    let mut b_pos = vec![0i32; 2 * max_b];
    let mut b_mask = vec![crate::primitives::attention::MASK_NEG; 2 * max_b * max_b];
    let mut b_valid = vec![false; 2 * max_b];
    for (row, (ids, pad)) in [(&b0_ids, 0usize), (&b1_ids, max_b - b1_ids.len())]
        .into_iter()
        .enumerate()
    {
        for q in 0..max_b {
            b_pos[row * max_b + q] = if q < pad { 0 } else { (q - pad) as i32 };
            let off = (row * max_b + q) * max_b;
            if q < pad {
                b_mask[off + q] = 0.0;
            } else {
                b_valid[row * max_b + q] = true;
                for k in pad..=q {
                    b_mask[off + k] = 0.0;
                }
            }
        }
        let _ = ids;
    }
    let emb0 = target.embed(&input_ids(&b0_ids, dev).unwrap()).unwrap();
    let pad_z = Tensor::zeros(
        (1, 3, target.config().hidden_size as usize),
        emb0.dtype(),
        dev,
    )
    .unwrap();
    let emb1 = Tensor::cat(
        &[
            &pad_z,
            &target.embed(&input_ids(&b1_ids, dev).unwrap()).unwrap(),
        ],
        1,
    )
    .unwrap();
    let b_emb = Tensor::cat(&[&emb0, &emb1], 0).unwrap();
    let b_mask_t = Tensor::from_vec(b_mask, (2, 1, max_b, max_b), dev)
        .unwrap()
        .to_dtype(b_emb.dtype())
        .unwrap();
    let b_tables = target.rope_tables(&b_pos, 2, max_b as i32).unwrap();
    let (_, b_hid_opt) = target
        .decode_logits_from_embeds_vision_with_hidden(
            &b_emb,
            &mut b_cache,
            &b_tables,
            crate::primitives::attention::AttnMask::Additive(&b_mask_t),
            Some(&b_mask_t),
            true,
        )
        .unwrap();
    let mut b_cur_hid = b_hid_opt
        .unwrap()
        .narrow(1, max_b - 1, 1)
        .unwrap()
        .contiguous()
        .unwrap();
    let b_kv = target.gemma4_shared_kv_from_cache(&b_cache).unwrap();
    let pair_anchor = tensor_to_i32_vec(&refs_asst["batch_draft.anchor_token_ids"]);
    let mut b_tok = [pair_anchor[0], pair_anchor[1]];
    let want_r0: Vec<i32> = meta["cases"]["batch_draft"]["req0_draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let want_r1: Vec<i32> = meta["cases"]["batch_draft"]["req1_draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let mut got_r0 = Vec::with_capacity(4);
    let mut got_r1 = Vec::with_capacity(4);
    for step in 0..4 {
        let tok_t = Tensor::from_vec(vec![b_tok[0] as u32, b_tok[1] as u32], (2, 1), dev).unwrap();
        let step_in = crate::models::Gemma4Assistant::concat_step_inputs(
            &target.embed(&tok_t).unwrap(),
            &b_cur_hid,
        )
        .unwrap();
        let out = asst
            .forward_step_embeds(&step_in, &[8, 5], &b_kv, Some(&b_valid))
            .unwrap();
        let logits_step = out.logits.squeeze(1).unwrap();
        let tol = if is_cuda { 0.35 } else { 5e-4 };
        assert!(
            max_abs_diff(
                &logits_step.i(0).unwrap(),
                &refs_asst["batch_draft.batched_step_logits"]
                    .i((0, step))
                    .unwrap()
            ) < tol
        );
        assert!(
            max_abs_diff(
                &logits_step.i(1).unwrap(),
                &refs_asst["batch_draft.batched_step_logits"]
                    .i((1, step))
                    .unwrap()
            ) < tol
        );
        let pair = crate::primitives::sampler::argmax_rows_tensor(&logits_step)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        got_r0.push(pair[0] as i32);
        got_r1.push(pair[1] as i32);
        b_tok = [pair[0] as i32, pair[1] as i32];
        b_cur_hid = out.last_hidden_state;
    }
    assert_eq!(got_r0, want_r0);
    assert_eq!(got_r1, want_r1);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_26b::tiny_26b_assistant_moe_and_batch_match_transformers"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_26b_assistant_speculative_greedy_sampled_batch_and_auto() {
    let plain_provider = load_tiny_26b();
    let asst_provider = load_tiny_26b_with_assistant();
    let dev = asst_provider.model.device();
    let refs_tgt = load_reference_tensors(dev);
    let refs_asst = candle_core::safetensors::load(
        gemma4_testdata("tiny_26b_assistant_reference.safetensors"),
        dev,
    )
    .unwrap();
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("tiny_26b_assistant_meta.json")).unwrap(),
    )
    .unwrap();

    // 1. Verified raw token greedy parity against plain & transformers `verified_text_seq`.
    let prompt_ids = tensor_to_i32_vec(&refs_asst["batch_draft.req0.input_ids"]);
    let want_seq: Vec<i32> = meta["cases"]["moe_draft"]["verified_text_seq"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let Decoder::Causal(target) = &asst_provider.model else {
        panic!("expected CausalLm");
    };
    let asst = &asst_provider.gemma4_assistant.as_ref().unwrap().model;
    let mut proposer = crate::decode::Gemma4AssistantProposer::new(target, asst);
    let gen_cfg = crate::decode::GenerationConfig {
        max_new_tokens: 8,
        sampling: crate::primitives::sampler::SamplingParams::default(),
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let run = crate::decode::generate_speculative(
        target,
        &mut proposer,
        crate::decode::SpeculativePrompt::Tokens(&prompt_ids),
        &gen_cfg,
        4,
        &crate::decode::CancelFlag::new(),
        &mut |_| {},
        None,
    )
    .unwrap();
    let mut got_seq = prompt_ids.clone();
    got_seq.extend_from_slice(&run.output.tokens);
    assert_eq!(got_seq, want_seq, "26B verified_text_seq mismatch");
    assert!(run.stats.proposed > 0);

    // 2. End-to-end TextLlm::generate greedy parity on text + MoE image prompts, plus batch!
    //    SW-7416 AT3 CUDA calibration: on CUDA, `Speculative::Auto` resolves directly to plain
    //    (`ProposerKind::None`, skipping both `DraftModel` and `PromptLookup` with zero fallbacks),
    //    while explicit `Speculative::Proposer { proposer: DraftModel, .. }` still runs the
    //    resident assistant draft on both CUDA and CPU (and `Auto` selects `DraftModel` on CPU).
    let is_cuda = dev.is_cuda();
    let explicit_draft = Speculative::Proposer {
        proposer: SpeculativeProposer::DraftModel,
        depth: 4,
    };
    let txt_plain_req = greedy_26b_request(vec![Content::text("Route the MoE experts.")], 10);
    let mut txt_auto_req = txt_plain_req.clone();
    txt_auto_req.speculative = Some(Speculative::Auto);
    let mut txt_draft_req = txt_plain_req.clone();
    txt_draft_req.speculative = Some(explicit_draft);
    let out_txt_plain = plain_provider
        .generate(&txt_plain_req, &mut |_| {})
        .unwrap();
    let out_txt_auto = asst_provider.generate(&txt_auto_req, &mut |_| {}).unwrap();
    assert_eq!(out_txt_auto.text, out_txt_plain.text);
    assert_eq!(out_txt_auto.usage, out_txt_plain.usage);
    let txt_auto_dec = out_txt_auto.decode.as_ref().unwrap();
    if is_cuda {
        assert_eq!(txt_auto_dec.proposer, ProposerKind::None);
        assert_eq!(txt_auto_dec.proposed_tokens, 0);
        assert!(
            txt_auto_dec.fallbacks.is_empty(),
            "CUDA 26B Auto->plain must not emit unexpected fallbacks: {:?}",
            txt_auto_dec.fallbacks
        );
    } else {
        assert_eq!(txt_auto_dec.proposer, ProposerKind::DraftModel);
        if out_txt_plain.usage.generated_tokens > 1 {
            assert!(txt_auto_dec.proposed_tokens > 0);
        }
    }
    let out_txt_draft = asst_provider.generate(&txt_draft_req, &mut |_| {}).unwrap();
    assert_eq!(out_txt_draft.text, out_txt_plain.text);
    assert_eq!(out_txt_draft.usage, out_txt_plain.usage);
    assert_eq!(
        out_txt_draft.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );
    if out_txt_plain.usage.generated_tokens > 1 {
        assert!(out_txt_draft.decode.as_ref().unwrap().proposed_tokens > 0);
    }

    let img = tensor_to_image_ref(&refs_tgt["moe_image.raw_rgb"]);
    let img_plain_req = TextLlmRequest {
        image_soft_token_budget: Some(ImageSoftTokenBudget::B70),
        ..greedy_26b_request(
            vec![
                Content::Image(img.clone()),
                Content::text("What do you see?"),
            ],
            // Beyond `PLAIN_PROBE_MAX_STEPS` (7 plain probe steps after step 0) so `auto` drafts.
            12,
        )
    };
    let mut img_auto_req = img_plain_req.clone();
    img_auto_req.speculative = Some(Speculative::Auto);
    let mut img_draft_req = img_plain_req.clone();
    img_draft_req.speculative = Some(explicit_draft);
    let out_img_plain = plain_provider
        .generate(&img_plain_req, &mut |_| {})
        .unwrap();
    let out_img_auto = asst_provider.generate(&img_auto_req, &mut |_| {}).unwrap();
    assert_eq!(out_img_auto.text, out_img_plain.text);
    assert_eq!(out_img_auto.usage, out_img_plain.usage);
    let img_auto_dec = out_img_auto.decode.as_ref().unwrap();
    if is_cuda {
        assert_eq!(img_auto_dec.proposer, ProposerKind::None);
        assert_eq!(img_auto_dec.proposed_tokens, 0);
        assert!(
            img_auto_dec.fallbacks.is_empty(),
            "CUDA 26B image Auto->plain must not emit unexpected fallbacks: {:?}",
            img_auto_dec.fallbacks
        );
    } else {
        assert_eq!(img_auto_dec.proposer, ProposerKind::DraftModel);
        if out_img_plain.usage.generated_tokens > 1 {
            assert!(img_auto_dec.proposed_tokens > 0);
        }
    }
    let out_img_draft = asst_provider.generate(&img_draft_req, &mut |_| {}).unwrap();
    assert_eq!(out_img_draft.text, out_img_plain.text);
    assert_eq!(out_img_draft.usage, out_img_plain.usage);
    assert_eq!(
        out_img_draft.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );
    if out_img_plain.usage.generated_tokens > 1 {
        assert!(out_img_draft.decode.as_ref().unwrap().proposed_tokens > 0);
    }

    if is_cuda {
        let auto_batch = asst_provider.generate_batch(
            &[txt_auto_req.clone(), img_auto_req.clone()],
            &mut |_, _| {},
        );
        assert_eq!(auto_batch.len(), 2);
        let ab0 = auto_batch[0].as_ref().unwrap();
        let ab1 = auto_batch[1].as_ref().unwrap();
        assert_eq!(ab0.text, out_txt_plain.text);
        assert_eq!(ab1.text, out_img_plain.text);
        assert_eq!(ab0.decode.as_ref().unwrap().proposer, ProposerKind::None);
        assert_eq!(ab1.decode.as_ref().unwrap().proposer, ProposerKind::None);
    }

    let batch_spec_pair = if is_cuda {
        [txt_draft_req, img_draft_req]
    } else {
        [txt_auto_req.clone(), img_auto_req]
    };
    let batch_res = asst_provider.generate_batch(&batch_spec_pair, &mut |_, _| {});
    assert_eq!(batch_res.len(), 2);
    let b0 = batch_res[0].as_ref().unwrap();
    let b1 = batch_res[1].as_ref().unwrap();
    assert_eq!(b0.text, out_txt_plain.text);
    assert_eq!(b0.usage, out_txt_plain.usage);
    assert_eq!(b1.text, out_img_plain.text);
    assert_eq!(b1.usage, out_img_plain.usage);
    assert_eq!(b0.decode.as_ref().unwrap().path, "batched_speculative");
    assert_eq!(
        b0.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );
    assert_eq!(
        b1.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );
    if out_txt_plain.usage.generated_tokens > 1 {
        assert!(b0.decode.as_ref().unwrap().proposed_tokens > 0);
    }
    if out_img_plain.usage.generated_tokens > 1 {
        assert!(b1.decode.as_ref().unwrap().proposed_tokens > 0);
    }

    // Penalized greedy (`temperature == 0` with repetition + generated-only presence penalty) +
    // short-budget cap (`max_new_tokens == 2`) + sampled in one mixed 26B batch.
    let batch_spec_mode = if is_cuda {
        explicit_draft
    } else {
        Speculative::Auto
    };
    let pen_sampling = Sampling {
        temperature: 0.0,
        repetition_penalty: 1.35,
        repetition_context: 16,
        presence_penalty: 0.9,
        presence_penalty_generated_only: true,
        ..Sampling::greedy()
    };
    let pen_plain_req = TextLlmRequest {
        sampling: pen_sampling,
        ..greedy_26b_request(vec![Content::text("dense sparse dense sparse")], 10)
    };
    let mut pen_auto_req = pen_plain_req.clone();
    pen_auto_req.speculative = Some(batch_spec_mode);
    let want_pen_plain = plain_provider
        .generate(&pen_plain_req, &mut |_| {})
        .unwrap();

    let short_plain_req = greedy_26b_request(vec![Content::text("Hi")], 2);
    let mut short_auto_req = short_plain_req.clone();
    short_auto_req.speculative = Some(batch_spec_mode);
    let want_short_plain = plain_provider
        .generate(&short_plain_req, &mut |_| {})
        .unwrap();

    let mut samp_mixed_req = TextLlmRequest {
        sampling: Sampling {
            temperature: 0.85,
            top_k: 4,
            top_p: 1.0,
            ..Sampling::greedy()
        },
        seed: Some(11),
        ..greedy_26b_request(vec![Content::text("Sample 26B")], 8)
    };
    samp_mixed_req.speculative = Some(batch_spec_mode);

    let pen_batch = asst_provider.generate_batch(
        &[pen_auto_req, short_auto_req, samp_mixed_req],
        &mut |_, _| {},
    );
    assert_eq!(pen_batch.len(), 3);
    let p_out0 = pen_batch[0].as_ref().unwrap();
    let p_out1 = pen_batch[1].as_ref().unwrap();
    let p_out2 = pen_batch[2].as_ref().unwrap();
    assert_eq!(p_out0.text, want_pen_plain.text);
    assert_eq!(p_out0.usage, want_pen_plain.usage);
    assert!(p_out0.decode.as_ref().unwrap().proposed_tokens > 0);
    assert_eq!(p_out1.text, want_short_plain.text);
    assert_eq!(p_out1.usage, want_short_plain.usage);
    assert_eq!(p_out1.decode.as_ref().unwrap().proposed_tokens, 0);
    assert_eq!(p_out2.usage.generated_tokens, 8);
    assert!(p_out2.decode.as_ref().unwrap().proposed_tokens > 0);

    // 3. Exact target distribution preservation on drafted/verified `tokens[1]` (both single-request
    //    `generate_speculative` and batched `generate_gemma4_speculative_batch`), plus conservation
    //    theorem check over target & assistant distributions.
    let mut cache = target.new_cache_for(prompt_ids.len() + 4, 1).unwrap();
    let pre = target
        .forward_step(
            &mut cache,
            StepRequest::last(&prompt_ids)
                .as_prefill()
                .with_hidden(true),
        )
        .unwrap();
    let shared_kv = target.shared_kv(&cache).unwrap().unwrap();
    let logits0 = pre
        .logits
        .reshape((1, target.config().vocab_size as usize))
        .unwrap();
    let mc_params = crate::primitives::sampler::SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        top_k: 4,
        ..Default::default()
    };
    let vocab = target.config().vocab_size as usize;

    // Exact tokenwise conservation theorem on step 1 for unrestricted `T=0.9, top_p=1.0`.
    let full_params = crate::primitives::sampler::SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        ..Default::default()
    };
    let p0_raw =
        crate::primitives::sampler::shaped_candidates(&logits0, &prompt_ids, &mc_params, None)
            .unwrap();
    let anchor_tok = p0_raw[0].0;
    let step_in = crate::models::Gemma4Assistant::concat_step_inputs(
        &target
            .embed(&input_ids(&[anchor_tok], dev).unwrap())
            .unwrap(),
        &pre.hidden
            .unwrap()
            .narrow(1, prompt_ids.len() - 1, 1)
            .unwrap(),
    )
    .unwrap();
    let asst_out = asst
        .forward_step_embeds(&step_in, &[prompt_ids.len() as i32], &shared_kv, None)
        .unwrap();
    let mut hist1 = prompt_ids.clone();
    hist1.push(anchor_tok);
    let out_t1 = target
        .forward_step(
            &mut cache,
            StepRequest::last(&[anchor_tok]).with_hidden(true),
        )
        .unwrap();
    let t1_logits = out_t1.logits.reshape((1, vocab)).unwrap();
    let p_full =
        crate::primitives::sampler::shaped_candidates(&t1_logits, &hist1, &full_params, None)
            .unwrap();
    let a_logits = asst_out
        .logits
        .reshape((1, asst.config().vocab_size))
        .unwrap();
    let q_full =
        crate::primitives::sampler::shaped_candidates(&a_logits, &hist1, &full_params, None)
            .unwrap();
    let mut p_vec = vec![0.0f32; vocab];
    let mut q_vec = vec![0.0f32; vocab];
    let ps: f32 = p_full.iter().map(|&(_, w)| w).sum();
    let qs: f32 = q_full.iter().map(|&(_, w)| w).sum();
    for &(id, w) in &p_full {
        p_vec[id as usize] = w / ps;
    }
    for &(id, w) in &q_full {
        q_vec[id as usize] = w / qs;
    }
    let mut p_reject = 0.0f32;
    let mut residual = vec![0.0f32; vocab];
    for i in 0..vocab {
        let a_i = if q_vec[i] > 0.0 {
            (p_vec[i] / q_vec[i]).min(1.0)
        } else {
            1.0
        };
        p_reject += q_vec[i] * (1.0 - a_i);
        residual[i] = (p_vec[i] - q_vec[i]).max(0.0);
    }
    let res_sum: f32 = residual.iter().sum();
    for i in 0..vocab {
        let a_i = if q_vec[i] > 0.0 {
            (p_vec[i] / q_vec[i]).min(1.0)
        } else {
            1.0
        };
        let marginal = q_vec[i] * a_i
            + if res_sum > 0.0 {
                p_reject * (residual[i] / res_sum)
            } else {
                0.0
            };
        assert!((marginal - p_vec[i]).abs() < 1e-5);
    }

    // Exact 2-step target marginal for `tokens[1]` under `mc_params` (`top_k = 4`).
    let p0_sum: f64 = p0_raw.iter().map(|&(_, w)| f64::from(w)).sum();
    let mut p1_exact = vec![0.0f64; vocab];
    for &(tok0, w0) in &p0_raw {
        let p0_i = f64::from(w0) / p0_sum;
        let mut seq_i = prompt_ids.clone();
        seq_i.push(tok0);
        let mut b_cache = target.new_cache_for(seq_i.len() + 1, 1).unwrap();
        let b_out = target
            .forward_step(&mut b_cache, StepRequest::last(&seq_i).as_prefill())
            .unwrap();
        let b_logits = b_out.logits.reshape((1, vocab)).unwrap();
        let p1_cond =
            crate::primitives::sampler::shaped_candidates(&b_logits, &seq_i, &mc_params, None)
                .unwrap();
        let cond_sum: f64 = p1_cond.iter().map(|&(_, w)| f64::from(w)).sum();
        for (tok1, w1) in p1_cond {
            p1_exact[tok1 as usize] += p0_i * (f64::from(w1) / cond_sum);
        }
    }
    let mut pos_tokens: Vec<(usize, f64)> = p1_exact
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, p)| p > 0.0)
        .collect();
    pos_tokens.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut token_to_bucket = vec![usize::MAX; vocab];
    let mut expected_prob: Vec<f64> = Vec::new();
    let mut cur_mass = 0.0f64;
    let mut cur_bin = Vec::new();
    for (tok, p) in pos_tokens {
        cur_bin.push(tok);
        cur_mass += p;
        if cur_mass >= 0.10 {
            let bin_id = expected_prob.len();
            for t in cur_bin.drain(..) {
                token_to_bucket[t] = bin_id;
            }
            expected_prob.push(cur_mass);
            cur_mass = 0.0;
        }
    }
    if !cur_bin.is_empty() {
        let bin_id = expected_prob.len().saturating_sub(1);
        for t in cur_bin {
            token_to_bucket[t] = bin_id;
        }
        expected_prob[bin_id] += cur_mass;
    }
    assert!(expected_prob.len() >= 2);
    let crit = match expected_prob.len() - 1 {
        1 => 10.83,
        2 => 13.82,
        3 => 16.27,
        4 => 18.47,
        5 => 20.52,
        6 => 22.46,
        7 => 24.32,
        8 => 26.12,
        df => 27.88 + 4.0 * (df.saturating_sub(9) as f64),
    };

    // Single-request Monte Carlo check on drafted/verified `tokens[1]` (`N=240`).
    let mut single_counts = vec![0usize; expected_prob.len()];
    let n_single = 240usize;
    for s in 0..n_single {
        let mut prop = crate::decode::Gemma4AssistantProposer::new(target, asst);
        let cfg = crate::decode::GenerationConfig {
            max_new_tokens: 4,
            sampling: mc_params,
            seed: Some(40_000 + s as u64),
            stop_tokens: Vec::new(),
        };
        let run = crate::decode::generate_speculative(
            target,
            &mut prop,
            crate::decode::SpeculativePrompt::Tokens(&prompt_ids),
            &cfg,
            4,
            &crate::decode::CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(run.output.tokens.len(), 4);
        assert!(
            run.stats.proposed > 0,
            "26B single-request sampled run must exercise assistant proposer"
        );
        let tok1 = run.output.tokens[1] as usize;
        let bucket = token_to_bucket[tok1];
        assert_ne!(bucket, usize::MAX);
        single_counts[bucket] += 1;
    }
    let chi2_single: f64 = (0..expected_prob.len())
        .map(|b| {
            let exp = (n_single as f64) * expected_prob[b];
            let obs = single_counts[b] as f64;
            (obs - exp).powi(2) / exp.max(1e-9)
        })
        .sum();
    assert!(
        chi2_single < crit,
        "26B single-request sampled tokens[1] chi2={chi2_single} >= {crit}; counts={single_counts:?}"
    );

    // Batched Monte Carlo check on drafted/verified `tokens[1]` (`N=120` pairs = 240 draws).
    let emb_p = target
        .embed(&input_ids(&prompt_ids, dev).unwrap())
        .unwrap()
        .squeeze(0)
        .unwrap();
    let cancels = [
        crate::decode::CancelFlag::new(),
        crate::decode::CancelFlag::new(),
    ];
    let mut batch_counts = vec![0usize; expected_prob.len()];
    let n_pairs = 120usize;
    for pair in 0..n_pairs {
        let reqs = [
            crate::decode::EmbedsBatchRequest {
                request: crate::decode::BatchRequest {
                    prompt_ids: prompt_ids.clone(),
                    sampling: mc_params,
                    seed: Some(30_000 + (pair as u64) * 2),
                    max_new_tokens: 4,
                    stop_tokens: Vec::new(),
                },
                embeds: emb_p.clone(),
                block_ids: vec![-1i32; prompt_ids.len()],
            },
            crate::decode::EmbedsBatchRequest {
                request: crate::decode::BatchRequest {
                    prompt_ids: prompt_ids.clone(),
                    sampling: mc_params,
                    seed: Some(30_001 + (pair as u64) * 2),
                    max_new_tokens: 4,
                    stop_tokens: Vec::new(),
                },
                embeds: emb_p.clone(),
                block_ids: vec![-1i32; prompt_ids.len()],
            },
        ];
        let out = crate::decode::generate_gemma4_speculative_batch(
            target,
            asst,
            &reqs,
            &cancels,
            4,
            &mut |_, _| {},
        )
        .unwrap();
        for (slot, o) in out.batched.outputs.iter().enumerate() {
            assert_eq!(o.tokens.len(), 4);
            assert!(
                out.speculative[slot].proposed > 0,
                "26B batched sampled slot {slot} must exercise assistant proposer"
            );
            let tok1 = o.tokens[1] as usize;
            let bucket = token_to_bucket[tok1];
            assert_ne!(bucket, usize::MAX);
            batch_counts[bucket] += 1;
        }
    }
    let chi2: f64 = (0..expected_prob.len())
        .map(|b| {
            let exp = ((n_pairs * 2) as f64) * expected_prob[b];
            let obs = batch_counts[b] as f64;
            (obs - exp).powi(2) / exp.max(1e-9)
        })
        .sum();
    assert!(
        chi2 < crit,
        "26B batched sampled tokens[1] chi2={chi2} >= {crit}; counts={batch_counts:?}"
    );

    // 4. AC2: Missing draft falls back cleanly to plain under Speculative::Auto.
    let no_draft_auto = plain_provider.generate(&txt_auto_req, &mut |_| {}).unwrap();
    assert_eq!(no_draft_auto.text, out_txt_plain.text);
    assert_ne!(
        no_draft_auto.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_26b::tiny_26b_assistant_speculative_greedy_sampled_batch_and_auto"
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
