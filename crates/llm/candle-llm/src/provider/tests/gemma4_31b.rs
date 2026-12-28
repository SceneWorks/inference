//! Parity and integration tests for Gemma 4 31B (`Architecture::Gemma4`, `SW-7407` /
//! `SW-F397`) against the shared `crates/llm/testdata/gemma4/tiny_31b/` checkpoint and
//! `tiny_31b_reference.safetensors`.
//!
//! Pure weightless/descriptor checks run in normal `cargo test`; tests that load weights or run
//! forward/generation passes carry `#[ignore = "model inference; explicit model-proof workflow"]`
//! and emit `MODEL_INFERENCE_BODY_COMPLETED` under `model-inference-proof`.

use candle_core::{DType, Device, IndexOp, Tensor};
use core_llm::{
    Content, Error as CoreError, FinishReason as CoreFinish, ImageRef, ImageSoftTokenBudget,
    Message, Role, Sampling, Speculative, StreamEvent as CoreStreamEvent, TextLlm, TextLlmRequest,
    ThinkingMode, VideoRef,
};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::*;
use super::prefix_cache::MemoryOverride;
use super::spec_at;
use crate::decode::batch::{
    generate_embeds_batch, generate_embeds_batch_with_cancels, BatchRequest, EmbedsBatchRequest,
};
use crate::decode::step::{StepModel, StepRequest};
use crate::decode::stream::{FinishReason, StreamEvent};
use crate::decode::CancelFlag;
use crate::models::gemma4_vision::GEMMA4_VISION_FORWARDS;
use crate::models::llama::gemma4_vision_block_ids;
use crate::primitives::kv_cache::KvCacheKind;
use crate::primitives::nn::input_ids;
use crate::primitives::sampler::SamplingParams;

fn gemma4_testdata(name: &str) -> std::path::PathBuf {
    std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/gemma4")).join(name)
}

fn load_tiny_31b() -> LlamaProvider {
    LlamaProvider::load(&spec_at(&gemma4_testdata("tiny_31b"), None)).unwrap()
}

fn load_reference_tensors(device: &Device) -> std::collections::HashMap<String, Tensor> {
    candle_core::safetensors::load(gemma4_testdata("tiny_31b_reference.safetensors"), device)
        .unwrap()
}

fn load_meta() -> serde_json::Value {
    let raw = std::fs::read_to_string(gemma4_testdata("tiny_31b_meta.json")).unwrap();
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

/// Splice projected vision features into embedded `prompt_ids` at `placeholder_id`.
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

/// Run prefill (all logits + last logits) and `steps` one-token-at-a-time greedy decode steps
/// on **both** `StepModel` (`StepKvCache`) and `Reference` (`ContiguousKvCache`), returning
/// `(all_logits, step_greedy_ids, ref_greedy_ids, step_decode_logits, ref_decode_logits)`.
/// Matches `generate_tiny_checkpoint.py::greedy_decode_steps`: `greedy_ids[0]` is chosen from
/// `prefill[-1]` and each `decode_logits[i]` is the logit row emitted *after* feeding `greedy_ids[i]`.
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

    // 1. All-position reference prefill check against HF `logits`.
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

#[test]
fn gemma4_31b_weightless_probes_and_budget_contract_match_requirements() {
    let tmp_31b = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp_31b.path().join("config.json"),
        include_str!("../../../../testdata/gemma4/google_31b_config.json"),
    )
    .unwrap();
    let spec_31b = LoadSpec::dense(tmp_31b.path().to_string_lossy());
    assert!(can_load(&spec_31b));
    assert!(
        can_load_vision(&spec_31b),
        "Architecture::Gemma4 vision config must pass can_load_vision"
    );
    assert!(
        !can_load_audio(&spec_31b),
        "google_31b_config.json has `audio_config: null` and must return false for can_load_audio"
    );

    let tmp_26b = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp_26b.path().join("config.json"),
        include_str!("../../../../testdata/gemma4/google_26b_config.json"),
    )
    .unwrap();
    let spec_26b = LoadSpec::dense(tmp_26b.path().to_string_lossy());
    assert!(can_load(&spec_26b));
    assert!(can_load_vision(&spec_26b));
    assert!(
        !can_load_audio(&spec_26b),
        "google_26b_config.json has `audio_config: null` and must return false for can_load_audio"
    );

    let tiny_spec = LoadSpec::dense(gemma4_testdata("tiny_31b").to_string_lossy());
    assert!(can_load(&tiny_spec));
    assert!(can_load_vision(&tiny_spec));
    assert!(!can_load_audio(&tiny_spec));

    // Explicit `null` modality blocks must never masquerade as active vision/audio configs.
    let tmp_null_media = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp_null_media.path().join("config.json"),
        serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "image_token_id": 258880,
            "audio_token_id": 258881,
            "vision_config": serde_json::Value::Null,
            "audio_config": serde_json::Value::Null,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 3072,
                "intermediate_size": 12288,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 262208
            }
        })
        .to_string(),
    )
    .unwrap();
    let null_media_spec = LoadSpec::dense(tmp_null_media.path().to_string_lossy());
    assert!(can_load(&null_media_spec));
    assert!(
        !can_load_vision(&null_media_spec),
        "`vision_config: null` must not satisfy can_load_vision"
    );
    assert!(
        !can_load_audio(&null_media_spec),
        "`audio_config: null` must not satisfy can_load_audio"
    );

    // Non-multimodal architecture with explicit `"vision_config": null` stays text-loadable.
    let tmp_llama_null_vis = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp_llama_null_vis.path().join("config.json"),
        serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vision_config": serde_json::Value::Null,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 256
        })
        .to_string(),
    )
    .unwrap();
    let llama_null_vis_spec = LoadSpec::dense(tmp_llama_null_vis.path().to_string_lossy());
    assert!(
        can_load(&llama_null_vis_spec),
        "`vision_config: null` must not trigger the VLM refusal in can_load"
    );

    // Gemma4Unified (12B) must stay disabled on vision (`gemma4_vision_is_validated() == false`).
    let tmp_unified = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp_unified.path().join("config.json"),
        serde_json::json!({
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "model_type": "gemma4_unified",
            "image_token_id": 258880,
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "hidden_size": 768
            },
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 3072,
                "intermediate_size": 12288,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 262208
            }
        })
        .to_string(),
    )
    .unwrap();
    let unified_spec = LoadSpec::dense(tmp_unified.path().to_string_lossy());
    assert!(!can_load_vision(&unified_spec));
}

/// SW-7410 AC2 + E8 + E9: Both Gemma 4 31B dense and 26B-A4B MoE price prepared `q4`, `q8`, and
/// `bf16` tiers at their resident weights plus working memory (image tokens at B560/B1120, video
/// frames, 5:1 KV cache, and draft), refuse before loading weights or invoking ViT when memory is
/// insufficient, and remain identical across Google and huihui-ai configs.
#[test]
fn gemma4_31b_and_26b_admission_prices_prepared_tiers_and_refuses_before_work() {
    use core_llm::{PrepareSpec, Quantize};

    // 1. Google vs huihui-ai config geometry & host-embedding pricing are build-agnostic (E9).
    let g31_val: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../testdata/gemma4/google_31b_config.json"
    ))
    .unwrap();
    let h31_val: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../testdata/gemma4/huihui_31b_config.json"
    ))
    .unwrap();
    let g26_val: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../testdata/gemma4/google_26b_config.json"
    ))
    .unwrap();
    let h26_val: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../testdata/gemma4/huihui_26b_config.json"
    ))
    .unwrap();

    for (label, g_val, h_val, hidden) in [
        ("31b", &g31_val, &h31_val, 5376usize),
        ("26b", &g26_val, &h26_val, 2816usize),
    ] {
        let g_dec = PricedDecoder::from_config(Some(g_val));
        let h_dec = PricedDecoder::from_config(Some(h_val));
        assert_eq!(
            g_dec.moe_indexed_table_bytes(),
            h_dec.moe_indexed_table_bytes(),
            "{label} indexed table bytes"
        );
        let g_cfg = crate::config::ModelConfig::from_json(g_val).unwrap();
        let h_cfg = crate::config::ModelConfig::from_json(h_val).unwrap();
        assert_eq!(
            kv_attention_geometry(&g_cfg),
            kv_attention_geometry(&h_cfg),
            "{label} KV geometry"
        );
        // Stored `Q8_0` `embed_tokens` `[262144, hidden / 32, 34]` loads into device-resident
        // `Q8RowEmbedding`, so `host_embedding_bytes` is 0 while device copy prices `Q8RowEmbedding`
        // + tied `Q8_0` `lm_head` identically across Google and huihui-ai builds.
        let hdrs = std::collections::HashMap::from([(
            "model.language_model.embed_tokens.weight".to_string(),
            TensorHeader {
                dtype: "U8".to_string(),
                shape: vec![262_144, hidden / 32, 34],
            },
        )]);
        for (dec, build) in [(&g_dec, "google"), (&h_dec, "huihui")] {
            assert_eq!(
                super::super::admission::host_embedding_bytes(
                    dec,
                    Some("model.language_model"),
                    Some(CopyFormat::Ggml(QuantSpec::q4())),
                    &hdrs,
                ),
                Some(0),
                "{label} {build} stored Q8_0 embed_tokens must stay device-resident (0 host)"
            );
        }
        let (copy_g, _) = super::super::admission::snapshot_quantized_copy_bytes(
            &g_dec,
            Some("model.language_model"),
            CopyFormat::Ggml(QuantSpec::q4()),
            &hdrs,
        )
        .unwrap();
        let (copy_h, _) = super::super::admission::snapshot_quantized_copy_bytes(
            &h_dec,
            Some("model.language_model"),
            CopyFormat::Ggml(QuantSpec::q4()),
            &hdrs,
        )
        .unwrap();
        assert_eq!(copy_g, copy_h, "{label} device Q8RowEmbedding + head copy");
        let expected_embed_dev =
            crate::primitives::quant::Q8RowEmbedding::device_bytes(262_144, hidden).unwrap();
        let expected_head_dev = crate::primitives::projection::ggml_device_bytes(
            262_144 * hidden as u64,
            candle_core::quantized::GgmlDType::Q8_0,
        )
        .unwrap();
        assert_eq!(copy_g, expected_embed_dev + expected_head_dev);
    }

    // 2. Prepared Q4 / Q8 / BF16 resident load estimates + tight-budget refusal before loading.
    let tiny_31b = gemma4_testdata("tiny_31b");
    let aligned_26b = super::gemma4_26b::build_mi32_tiny_26b_snapshot(false);
    let q4_31b_root = tempfile::tempdir().unwrap();
    let q8_31b_root = tempfile::tempdir().unwrap();
    let q4_26b_root = tempfile::tempdir().unwrap();
    let q8_26b_root = tempfile::tempdir().unwrap();

    let q4_31b_dir = q4_31b_root.path().join("tier");
    let q8_31b_dir = q8_31b_root.path().join("tier");
    let q4_26b_dir = q4_26b_root.path().join("tier");
    let q8_26b_dir = q8_26b_root.path().join("tier");

    crate::prepare::prepare(&PrepareSpec::quantized(
        &tiny_31b,
        &q4_31b_dir,
        Quantize::Q4,
    ))
    .unwrap();
    crate::prepare::prepare(&PrepareSpec::quantized(
        &tiny_31b,
        &q8_31b_dir,
        Quantize::Q8,
    ))
    .unwrap();
    crate::prepare::prepare(&PrepareSpec::quantized(
        aligned_26b.path(),
        &q4_26b_dir,
        Quantize::Q4,
    ))
    .unwrap();
    crate::prepare::prepare(&PrepareSpec::quantized(
        aligned_26b.path(),
        &q8_26b_dir,
        Quantize::Q8,
    ))
    .unwrap();

    for (label, bf16_dir, q8_dir, q4_dir) in [
        (
            "31b",
            tiny_31b.as_path(),
            q8_31b_dir.as_path(),
            q4_31b_dir.as_path(),
        ),
        (
            "26b",
            aligned_26b.path(),
            q8_26b_dir.as_path(),
            q4_26b_dir.as_path(),
        ),
    ] {
        let bf16_spec = spec_at(bf16_dir, None);
        let q8_spec = spec_at(q8_dir, None);
        let q4_spec = spec_at(q4_dir, None);

        for cuda in [false, true] {
            let e_bf16 = LlamaProvider::load_memory_estimate(&bf16_spec, cuda).unwrap();
            let e_q8 = LlamaProvider::load_memory_estimate(&q8_spec, cuda).unwrap();
            let e_q4 = LlamaProvider::load_memory_estimate(&q4_spec, cuda).unwrap();
            assert!(
                e_q4.payload_bytes < e_q8.payload_bytes
                    && e_q8.payload_bytes < e_bf16.payload_bytes,
                "{label} cuda={cuda} payload ordering: q4={} q8={} bf16={}",
                e_q4.payload_bytes,
                e_q8.payload_bytes,
                e_bf16.payload_bytes
            );
            assert!(
                e_q4.host_required_bytes < e_q8.host_required_bytes
                    && e_q8.host_required_bytes < e_bf16.host_required_bytes,
                "{label} cuda={cuda} host_required ordering"
            );
            if cuda {
                let d_q4 = e_q4.device_required_bytes.unwrap();
                let d_q8 = e_q8.device_required_bytes.unwrap();
                let d_bf16 = e_bf16.device_required_bytes.unwrap();
                assert!(
                    d_q4 < d_q8 && d_q8 < d_bf16,
                    "{label} CUDA device_required ordering: q4={d_q4} q8={d_q8} bf16={d_bf16}"
                );
            }
        }

        for tier_spec in [&q4_spec, &q8_spec, &bf16_spec] {
            let required = super::admitted_bytes(tier_spec);
            let _tight = MemoryOverride::set(required.saturating_sub(1));
            assert!(
                LlamaProvider::load(tier_spec).is_err(),
                "{label}: tight budget ({}) must refuse before loading weights",
                required.saturating_sub(1)
            );
        }
    }

    // 3. Request working memory: image budgets B560 / B1120, multi-frame video, KV cache, draft
    //    slot, and tight-budget refusal BEFORE ViT runs (`GEMMA4_VISION_FORWARDS == 0`).
    let dummy_img = ImageRef::new(64, 64, vec![128u8; 64 * 64 * 3]).unwrap();
    let dummy_vid = VideoRef {
        frames: vec![dummy_img.clone(), dummy_img.clone(), dummy_img.clone()],
        timestamps: vec![0.0, 1.0, 2.0],
    };

    let dummy_vid_10 = VideoRef {
        frames: vec![dummy_img.clone(); 10],
        timestamps: (0..10).map(|i| i as f32).collect(),
    };

    for (is_moe, dir) in [(false, &q4_31b_dir), (true, &q4_26b_dir)] {
        let provider = LlamaProvider::load(&spec_at(dir, None)).unwrap();
        let prompt_ids = vec![2i32, 250, 2, 3, 4];
        let msg_img = vec![Message {
            role: Role::User,
            content: vec![
                Content::text("Describe "),
                Content::Image(dummy_img.clone()),
            ],
            thinking: None,
            tool_calls: Vec::new(),
        }];
        let msg_vid = vec![Message {
            role: Role::User,
            content: vec![Content::text("Watch "), Content::Video(dummy_vid.clone())],
            thinking: None,
            tool_calls: Vec::new(),
        }];
        let msg_vid_10 = vec![Message {
            role: Role::User,
            content: vec![
                Content::text("Watch "),
                Content::Video(dummy_vid_10.clone()),
            ],
            thinking: None,
            tool_calls: Vec::new(),
        }];

        let (p_70, ws_70) = provider
            .estimate_gemma4_31b_media_geometry(
                &prompt_ids,
                &msg_img,
                Some(ImageSoftTokenBudget::B70),
            )
            .unwrap();
        let (mid_budget, high_budget) = if is_moe {
            // `tiny_26b_moe` caps `position_embedding_size` at 2520 (up to `B280`).
            (ImageSoftTokenBudget::B140, ImageSoftTokenBudget::B280)
        } else {
            // `tiny_31b` supports full `B560` & `B1120`.
            (ImageSoftTokenBudget::B560, ImageSoftTokenBudget::B1120)
        };
        let (p_mid, ws_mid) = provider
            .estimate_gemma4_31b_media_geometry(&prompt_ids, &msg_img, Some(mid_budget))
            .unwrap();
        let (p_high, ws_high) = provider
            .estimate_gemma4_31b_media_geometry(&prompt_ids, &msg_img, Some(high_budget))
            .unwrap();
        let (p_vid, _) = provider
            .estimate_gemma4_31b_media_geometry(&prompt_ids, &msg_vid, None)
            .unwrap();
        let (p_vid_10, _) = provider
            .estimate_gemma4_31b_media_geometry(&prompt_ids, &msg_vid_10, None)
            .unwrap();
        assert!(
            p_70 < p_mid && p_mid < p_high,
            "B70 ({p_70}) < {mid_budget:?} ({p_mid}) < {high_budget:?} ({p_high})"
        );
        assert!(p_vid > p_70, "3-frame video ({p_vid}) > B70 ({p_70})");
        assert!(
            p_vid_10 > p_mid && p_vid_10 > p_vid * 2,
            "10-frame video ({p_vid_10}) scales linearly with frame count"
        );
        assert!(
            0 < ws_70 && ws_70 < ws_mid && ws_mid < ws_high,
            "vision workspace must scale with actual image patch count: B70={ws_70} < {mid_budget:?}={ws_mid} < {high_budget:?}={ws_high}"
        );

        let kv_low = provider
            .request_bytes(DecodeRoute::Reference, p_70, 16, 0)
            .unwrap();
        let kv_high = provider
            .request_bytes(DecodeRoute::Reference, p_high, 16, 0)
            .unwrap();
        assert!(kv_high > kv_low, "KV + scratch scales with image budget");
        let draft_ws = super::super::draft_request_bytes(&provider.model, p_mid, 16, 3).unwrap();
        assert!(draft_ws > 0, "draft request admission must be non-zero");

        GEMMA4_VISION_FORWARDS.store(0, Ordering::SeqCst);
        {
            let _tight = MemoryOverride::set(1);
            let mut req = greedy_request(
                vec![Content::text("Tag "), Content::Image(dummy_img.clone())],
                4,
            );
            req.image_soft_token_budget = Some(mid_budget);
            assert!(
                provider.generate(&req, &mut |_| {}).is_err(),
                "tight request budget must refuse before ViT encode"
            );
        }
        assert_eq!(
            GEMMA4_VISION_FORWARDS.load(Ordering::SeqCst),
            0,
            "refused request must never invoke vision encoder"
        );
    }

    // 4. Prepared Q4 Gemma 4 keeps `embed_tokens` device-resident (`embedding_on_device == true`)
    //    and default `cuda_graphs: None` prices `graph_param_cache_bytes` on CUDA; whereas a
    //    host-resident `QEmbedding` (e.g., MLX-affine `embed_tokens`) refuses CUDA graph capture
    //    and zeros `graph_param_cache_bytes` / `engine_graph_workspace` (never captures a DtoH copy).
    let default_est = LlamaProvider::load_memory_estimate(
        &LoadSpec::dense(q4_31b_dir.display().to_string()),
        true,
    )
    .unwrap();
    if core_llm::defaults::CANDLE_CUDA.cuda_graphs {
        assert!(
            default_est.graph_param_cache_bytes > 0,
            "prepared Q4 Gemma 4 must retain CUDA graph param cache admission"
        );
    }
    let host_qemb_dir = tempfile::tempdir().unwrap();
    let host_cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 8,
        "tie_word_embeddings": false,
        "quantization": {"bits": 4, "group_size": 64}
    });
    std::fs::write(
        host_qemb_dir.path().join("config.json"),
        host_cfg.to_string(),
    )
    .unwrap();
    std::fs::write(
        host_qemb_dir.path().join("tokenizer.json"),
        std::fs::read(tiny_31b.join("tokenizer.json")).unwrap(),
    )
    .unwrap();
    let ones = Tensor::ones((8, 1), DType::BF16, &Device::Cpu).unwrap();
    let bf16 =
        |rows: usize, cols: usize| Tensor::zeros((rows, cols), DType::BF16, &Device::Cpu).unwrap();
    let norm = Tensor::ones(64, DType::BF16, &Device::Cpu).unwrap();
    let host_tensors = std::collections::HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            Tensor::zeros((8, 8), DType::U32, &Device::Cpu).unwrap(),
        ),
        ("model.embed_tokens.scales".to_string(), ones.clone()),
        ("model.embed_tokens.biases".to_string(), ones),
        ("lm_head.weight".to_string(), bf16(8, 64)),
        ("model.norm.weight".to_string(), norm.clone()),
        (
            "model.layers.0.input_layernorm.weight".to_string(),
            norm.clone(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            norm,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            bf16(64, 64),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            bf16(32, 64),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".to_string(),
            bf16(32, 64),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".to_string(),
            bf16(64, 64),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            bf16(128, 64),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".to_string(),
            bf16(128, 64),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".to_string(),
            bf16(64, 128),
        ),
    ]);
    candle_core::safetensors::save(
        &host_tensors,
        host_qemb_dir.path().join("model.safetensors"),
    )
    .unwrap();
    let host_spec = core_llm::LoadSpec {
        cuda_graphs: Some(true),
        ..core_llm::LoadSpec::dense(host_qemb_dir.path().display().to_string())
    };
    let host_est = LlamaProvider::load_memory_estimate(&host_spec, true).unwrap();
    assert_eq!(
        host_est.graph_param_cache_bytes, 0,
        "host-resident QEmbedding must not reserve CUDA graph param cache"
    );
    let host_loaded = LlamaProvider::load(&host_spec).unwrap();
    let Decoder::Causal(ref host_lm) = host_loaded.model else {
        panic!("expected CausalLm");
    };
    assert!(!host_lm.embedding_on_device());
    assert_eq!(host_lm.graph_support(), Err("embedding_not_on_device"));
    assert_eq!(
        super::super::engine_graph_workspace(&host_loaded.model, 0, 16, true, None),
        Some(0)
    );
}

/// AC1 + E1/E2: Non-square image (`160x240` at budget `70` -> `288x480`, `60` soft tokens)
/// matches `tiny_31b_reference.safetensors` across vision encoder output, projected embeddings,
/// prefill logits, and 4 greedy one-token-at-a-time decode steps on both `StepModel` and `Reference`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn vision_non_square_matches_transformers_and_decodes() {
    let provider = load_tiny_31b();
    let is_cuda = provider.model.device().is_cuda();
    let vis = provider
        .gemma4_vision
        .as_ref()
        .expect("Gemma 4 31B vision tower must load");
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    assert!(provider.descriptor().capabilities.supports_vision);
    assert!(provider.descriptor().capabilities.supports_video);
    assert_eq!(
        provider.descriptor().capabilities.image_soft_token_budgets,
        ImageSoftTokenBudget::SUPPORTED.to_vec()
    );

    let refs = load_reference_tensors(model.device());
    let meta = load_meta();
    let expected_greedy: Vec<i32> = meta["cases"]["vision_non_square"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    // 1. Direct tensor parity against `tiny_31b_reference.safetensors` `pixel_values`.
    let direct_vis = vis
        .forward_tower(
            &refs["vision_non_square.pixel_values"],
            &refs["vision_non_square.image_position_ids"],
        )
        .unwrap();
    let direct_proj = vis.project_features(&direct_vis).unwrap();
    let direct_vis_diff = max_abs_diff(&direct_vis, &refs["vision_non_square.vision_output"]);
    let direct_proj_diff = max_abs_diff(&direct_proj, &refs["vision_non_square.projected"]);
    assert!(
        direct_vis_diff < if is_cuda { 0.8 } else { 1e-4 },
        "direct vision_output diff={direct_vis_diff}"
    );
    assert!(
        direct_proj_diff < if is_cuda { 0.15 } else { 1e-4 },
        "direct projected diff={direct_proj_diff}"
    );

    // 2. End-to-end preprocessing from `raw_rgb` at budget 70 -> vision_output, projected, logits,
    // and 4 one-token-at-a-time greedy steps.
    let img = tensor_to_image_ref(&refs["vision_non_square.raw_rgb"]);
    let proc = gemma4_vision::preprocess_gemma4_image(&img, vis.config(), 70).unwrap();
    assert_eq!(proc.num_soft_tokens, 60);
    let (vis_e2e, proj_e2e) = vis.encode_preprocessed_pair(&proc).unwrap();
    let vis_e2e_diff = max_abs_diff(&vis_e2e, &refs["vision_non_square.vision_output"]);
    let proj_e2e_diff = max_abs_diff(&proj_e2e, &refs["vision_non_square.projected"]);
    assert!(
        vis_e2e_diff < if is_cuda { 0.8 } else { 0.02 },
        "e2e vision_output diff={vis_e2e_diff}"
    );
    assert!(
        proj_e2e_diff < if is_cuda { 0.15 } else { 5e-3 },
        "e2e projected diff={proj_e2e_diff}"
    );

    let prompt_ids = tensor_to_i32_vec(&refs["vision_non_square.input_ids"]);
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let embeds = splice_embeddings(model, &prompt_ids, &proj_e2e, img_id);
    let block_ids = gemma4_vision_block_ids(&prompt_ids, img_id, tokens.video_token_id);

    let (all_logits, step_ids, ref_ids, step_dec, ref_dec) =
        run_dual_prefill_and_decode(model, &embeds, &block_ids, 4);
    let logits_diff = max_abs_diff(&all_logits, &refs["vision_non_square.logits"]);
    let step_dec_diff = max_abs_diff(&step_dec, &refs["vision_non_square.decode_logits"]);
    let ref_dec_diff = max_abs_diff(&ref_dec, &refs["vision_non_square.decode_logits"]);
    assert!(
        logits_diff < if is_cuda { 1.0 } else { 0.03 },
        "logits diff={logits_diff}"
    );
    assert!(
        step_dec_diff < if is_cuda { 1.0 } else { 0.03 },
        "step_dec diff={step_dec_diff}"
    );
    assert!(
        ref_dec_diff < if is_cuda { 1.0 } else { 0.03 },
        "ref_dec diff={ref_dec_diff}"
    );
    assert_eq!(step_ids, expected_greedy, "StepModel greedy ids mismatch");
    assert_eq!(ref_ids, expected_greedy, "Reference greedy ids mismatch");

    // 3. End-to-end provider `TextLlm::generate` with `image_soft_token_budget: Some(B70)`.
    let mut req = greedy_request(
        vec![
            Content::text("Describe "),
            Content::Image(img),
            Content::text(" in two words."),
        ],
        4,
    );
    req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let out = provider.generate(&req, &mut |_| {}).unwrap();
    assert_eq!(out.usage.generated_tokens, 4);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::vision_non_square_matches_transformers_and_decodes"
    );
}

/// AC2: `TextLlmRequest::image_soft_token_budget` supports `[70, 140, 280, 560, 1120]`, verified
/// numerically against `vision_budget_alt` (140 vs 70 -> 126 vs 60 soft tokens, projected + logits)
/// and through `TextLlm::generate` prompt token counts.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn vision_budget_alt_and_all_supported_budgets_work() {
    let provider = load_tiny_31b();
    let is_cuda = provider.model.device().is_cuda();
    let vis = provider.gemma4_vision.as_ref().unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let img = tensor_to_image_ref(&refs["vision_non_square.raw_rgb"]);

    // Verify all 5 reference budgets pass capability validation and produce expected soft counts.
    for budget in ImageSoftTokenBudget::SUPPORTED {
        let mut req = greedy_request(vec![Content::Image(img.clone())], 2);
        req.image_soft_token_budget = Some(budget);
        provider
            .descriptor()
            .capabilities
            .validate_request(PROVIDER_ID, &req)
            .unwrap();
        let (proj, n_soft) = vis.encode_image(&img, Some(budget)).unwrap();
        assert!(n_soft > 0 && n_soft <= budget.as_usize());
        assert_eq!(proj.dim(0).unwrap(), n_soft);
    }

    // Verify exact `vision_budget_alt` (budget=140 -> 126 soft tokens, seq_len=177).
    let (proj_140, n_soft_140) = vis
        .encode_image(&img, Some(ImageSoftTokenBudget::B140))
        .unwrap();
    assert_eq!(n_soft_140, 126);
    let proj_diff = max_abs_diff(&proj_140, &refs["vision_budget_alt.projected"]);
    assert!(
        proj_diff < if is_cuda { 0.2 } else { 0.01 },
        "budget 140 projected diff={proj_diff}"
    );

    let prompt_ids = tensor_to_i32_vec(&refs["vision_budget_alt.input_ids"]);
    assert_eq!(prompt_ids.len(), 177);
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let embeds = splice_embeddings(model, &prompt_ids, &proj_140, img_id);
    let block_ids = gemma4_vision_block_ids(&prompt_ids, img_id, tokens.video_token_id);
    let sliding_mask = model
        .gemma4_sliding_mask(&[&block_ids], &[0], prompt_ids.len())
        .unwrap();
    let mut cache = model.new_cache();
    let logits_140 = model
        .decode_logits_all_from_embeds_vision(&embeds, &mut cache, sliding_mask.as_ref())
        .unwrap()
        .squeeze(0)
        .unwrap();
    let logits_diff = max_abs_diff(&logits_140, &refs["vision_budget_alt.logits"]);
    assert!(
        logits_diff < if is_cuda { 1.0 } else { 0.05 },
        "budget 140 logits diff={logits_diff}"
    );

    // End-to-end provider prompt token count delta: 126 - 60 = +66 tokens between B140 and B70.
    let mut r70 = greedy_request(
        vec![Content::Image(img.clone()), Content::text("Describe")],
        1,
    );
    r70.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let mut r140 = greedy_request(vec![Content::Image(img), Content::text("Describe")], 1);
    r140.image_soft_token_budget = Some(ImageSoftTokenBudget::B140);
    let out70 = provider.generate(&r70, &mut |_| {}).unwrap();
    let out140 = provider.generate(&r140, &mut |_| {}).unwrap();
    assert_eq!(out140.usage.prompt_tokens - out70.usage.prompt_tokens, 66);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::vision_budget_alt_and_all_supported_budgets_work"
    );
}

/// AC1: Multiple images in one prompt receive separate per-image bidirectional spans, match HF
/// `projected`, `logits`, and 3 greedy decode steps, and exhibit strong sensitivity when
/// bidirectional vision attention is disabled.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn multi_image_uses_separate_bidirectional_spans() {
    let provider = load_tiny_31b();
    let is_cuda = provider.model.device().is_cuda();
    let vis = provider.gemma4_vision.as_ref().unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let meta = load_meta();
    let expected_greedy: Vec<i32> = meta["cases"]["multi_image"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    let img0 = tensor_to_image_ref(&refs["multi_image.raw_rgb_0"]);
    let img1 = tensor_to_image_ref(&refs["multi_image.raw_rgb_1"]);
    let (p0, c0) = vis
        .encode_image(&img0, Some(ImageSoftTokenBudget::B70))
        .unwrap();
    let (p1, c1) = vis
        .encode_image(&img1, Some(ImageSoftTokenBudget::B70))
        .unwrap();
    assert_eq!((c0, c1), (55, 66));

    let proj = gemma4_vision::concat_projected(&[p0, p1]).unwrap();
    let proj_diff = max_abs_diff(&proj, &refs["multi_image.projected"]);
    assert!(
        proj_diff < if is_cuda { 0.2 } else { 0.01 },
        "multi_image projected diff={proj_diff}"
    );

    let prompt_ids = tensor_to_i32_vec(&refs["multi_image.input_ids"]);
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let block_ids = gemma4_vision_block_ids(&prompt_ids, img_id, tokens.video_token_id);
    // Verify strictly two disjoint non-negative spans (0 and 1).
    let unique_blocks: std::collections::BTreeSet<i32> =
        block_ids.iter().copied().filter(|&b| b >= 0).collect();
    assert_eq!(unique_blocks.into_iter().collect::<Vec<_>>(), vec![0, 1]);

    let embeds = splice_embeddings(model, &prompt_ids, &proj, img_id);
    let (all_logits, step_ids, ref_ids, step_dec, ref_dec) =
        run_dual_prefill_and_decode(model, &embeds, &block_ids, 3);
    let mi_logits_diff = max_abs_diff(&all_logits, &refs["multi_image.logits"]);
    let mi_step_dec_diff = max_abs_diff(&step_dec, &refs["multi_image.decode_logits"]);
    let mi_ref_dec_diff = max_abs_diff(&ref_dec, &refs["multi_image.decode_logits"]);
    assert!(
        mi_logits_diff < if is_cuda { 1.0 } else { 0.1 },
        "multi_image logits diff={mi_logits_diff}, step_ids={step_ids:?}, ref_ids={ref_ids:?}, expected={expected_greedy:?}"
    );
    assert!(
        mi_step_dec_diff < if is_cuda { 1.0 } else { 0.1 },
        "multi_image step_dec diff={mi_step_dec_diff}"
    );
    assert!(
        mi_ref_dec_diff < if is_cuda { 1.0 } else { 0.1 },
        "multi_image ref_dec diff={mi_ref_dec_diff}"
    );
    assert_eq!(step_ids, expected_greedy);
    assert_eq!(ref_ids, expected_greedy);

    // Causal-only sensitivity check: turning off bidirectional overlay changes prefill logits.
    let mut causal_cache = model.new_cache();
    let causal_only = model
        .decode_logits_all_from_embeds_vision(&embeds, &mut causal_cache, None)
        .unwrap()
        .squeeze(0)
        .unwrap();
    let bidir_diff = max_abs_diff(&all_logits, &causal_only);
    assert!(
        bidir_diff > 1.0,
        "expected strong bidirectional sensitivity vs causal, got {bidir_diff}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::multi_image_uses_separate_bidirectional_spans"
    );
}

/// AC1 + E2: Video input (3 frames at 70 soft tokens/frame -> 63 soft tokens each = 189 total)
/// matches `video.projected`, `video.logits`, `video.decode_logits`, and `video.greedy_ids`, and
/// runs end-to-end through `TextLlm::generate` with `Content::Video`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn video_frames_encode_with_per_frame_spans_and_match_transformers() {
    let provider = load_tiny_31b();
    let is_cuda = provider.model.device().is_cuda();
    let vis = provider.gemma4_vision.as_ref().unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let meta = load_meta();
    let expected_greedy: Vec<i32> = meta["cases"]["video"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    let frames_t = &refs["video.frames"];
    let n_frames = frames_t.dim(0).unwrap();
    assert_eq!(n_frames, 3);
    let frames: Vec<ImageRef> = (0..n_frames)
        .map(|i| tensor_to_image_ref(&frames_t.i(i).unwrap()))
        .collect();
    let (proj, frame_counts) = vis.encode_frames(&frames, None).unwrap();
    assert_eq!(frame_counts, vec![63, 63, 63]);
    let proj_diff = max_abs_diff(&proj, &refs["video.projected"]);
    assert!(
        proj_diff < if is_cuda { 0.2 } else { 0.02 },
        "video projected diff={proj_diff}"
    );

    let prompt_ids = tensor_to_i32_vec(&refs["video.input_ids"]);
    let tokens = vis.tokens();
    let vid_id = tokens.video_token_id.unwrap();
    let block_ids =
        gemma4_vision_block_ids(&prompt_ids, tokens.image_token_id.unwrap(), Some(vid_id));
    let unique_blocks: std::collections::BTreeSet<i32> =
        block_ids.iter().copied().filter(|&b| b >= 0).collect();
    assert_eq!(
        unique_blocks.into_iter().collect::<Vec<_>>(),
        vec![0, 1, 2],
        "each video frame must occupy its own bidirectional span"
    );

    let embeds = splice_embeddings(model, &prompt_ids, &proj, vid_id);
    let (all_logits, step_ids, ref_ids, step_dec, ref_dec) =
        run_dual_prefill_and_decode(model, &embeds, &block_ids, 3);
    let logits_diff = max_abs_diff(&all_logits, &refs["video.logits"]);
    let vid_step_dec_diff = max_abs_diff(&step_dec, &refs["video.decode_logits"]);
    let vid_ref_dec_diff = max_abs_diff(&ref_dec, &refs["video.decode_logits"]);
    assert!(
        logits_diff < if is_cuda { 1.0 } else { 0.15 },
        "video logits diff={logits_diff}"
    );
    assert!(
        vid_step_dec_diff < if is_cuda { 1.0 } else { 0.15 },
        "video step_dec diff={vid_step_dec_diff}, step_ids={step_ids:?}, ref_ids={ref_ids:?}, expected={expected_greedy:?}"
    );
    assert!(
        vid_ref_dec_diff < if is_cuda { 1.0 } else { 0.15 },
        "video ref_dec diff={vid_ref_dec_diff}"
    );
    assert_eq!(step_ids, expected_greedy);
    assert_eq!(ref_ids, expected_greedy);

    // End-to-end provider generation with `Content::Video`.
    let video = VideoRef::new(frames, vec![0.0, 1.0, 2.0]).unwrap();
    let req = greedy_request(
        vec![Content::Video(video), Content::text("What changes?")],
        3,
    );
    let out = provider.generate(&req, &mut |_| {}).unwrap();
    assert_eq!(out.usage.generated_tokens, 3);
    assert!(out.usage.prompt_tokens >= 189);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::video_frames_encode_with_per_frame_spans_and_match_transformers"
    );
}

/// AC1: Context past the 1,024-token sliding window (`1040` tokens + 2 greedy one-token decode
/// steps) matches `long_context.last_logits`, `decode_logits`, and `greedy_ids` on both `StepModel`
/// and `Reference`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn long_context_past_sliding_window_matches_transformers() {
    let provider = load_tiny_31b();
    let is_cuda = provider.model.device().is_cuda();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let meta = load_meta();
    let expected_greedy: Vec<i32> = meta["cases"]["long_context"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    let prompt_ids = tensor_to_i32_vec(&refs["long_context.input_ids"]);
    assert_eq!(prompt_ids.len(), 1040);
    let ids_t = input_ids(&prompt_ids, model.device()).unwrap();
    let embeds = model.embed_input_ids(&ids_t).unwrap();
    let block_ids = vec![-1i32; prompt_ids.len()];
    let (all_logits, step_ids, ref_ids, step_dec, ref_dec) =
        run_dual_prefill_and_decode(model, &embeds, &block_ids, 2);

    let last_row = all_logits.narrow(0, prompt_ids.len() - 1, 1).unwrap();
    let lc_last_diff = max_abs_diff(&last_row, &refs["long_context.last_logits"]);
    let lc_step_dec_diff = max_abs_diff(&step_dec, &refs["long_context.decode_logits"]);
    let lc_ref_dec_diff = max_abs_diff(&ref_dec, &refs["long_context.decode_logits"]);
    assert!(
        lc_last_diff < if is_cuda { 1.0 } else { 1e-4 },
        "long_context last_logits diff={lc_last_diff}"
    );
    assert!(
        lc_step_dec_diff < if is_cuda { 1.0 } else { 1e-4 },
        "long_context step_dec diff={lc_step_dec_diff}, ref_dec_diff={lc_ref_dec_diff}, step_ids={step_ids:?}, ref_ids={ref_ids:?}, expected={expected_greedy:?}"
    );
    assert!(
        lc_ref_dec_diff < if is_cuda { 1.0 } else { 1e-4 },
        "long_context ref_dec diff={lc_ref_dec_diff}"
    );
    assert_eq!(step_ids, expected_greedy);
    assert_eq!(ref_ids, expected_greedy);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::long_context_past_sliding_window_matches_transformers"
    );
}

/// AC3: Mixed batch (`req0` image+text + `req1` text-only) matches both HF reference greedy tokens
/// via `generate_embeds_batch` and end-to-end single-request `TextLlm::generate` via
/// `TextLlm::generate_batch`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn batch_pair_mixed_vision_and_text_matches_single_requests() {
    let provider = load_tiny_31b();
    let vis = provider.gemma4_vision.as_ref().unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let meta = load_meta();
    let exp0: Vec<i32> = meta["cases"]["batch_pair"]["req0"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let exp1: Vec<i32> = meta["cases"]["batch_pair"]["req1"]["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    // 1. Batched exact-reference parity (`batch_pair.req0` + `batch_pair.req1`).
    let img0 = tensor_to_image_ref(&refs["batch_pair.req0.raw_rgb"]);
    let (proj0, n0) = vis
        .encode_image(&img0, Some(ImageSoftTokenBudget::B70))
        .unwrap();
    assert_eq!(n0, 60);
    let ids0 = tensor_to_i32_vec(&refs["batch_pair.req0.input_ids"]);
    let ids1 = tensor_to_i32_vec(&refs["batch_pair.req1.input_ids"]);
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let emb0 = splice_embeddings(model, &ids0, &proj0, img_id)
        .squeeze(0)
        .unwrap();
    let emb1 = model
        .embed_input_ids(&input_ids(&ids1, model.device()).unwrap())
        .unwrap()
        .squeeze(0)
        .unwrap();
    let block0 = gemma4_vision_block_ids(&ids0, img_id, tokens.video_token_id);
    let block1 = vec![-1i32; ids1.len()];

    let greedy_params = SamplingParams::from(&Sampling::greedy());
    let batch_reqs = vec![
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: ids0,
                sampling: greedy_params,
                seed: Some(0),
                max_new_tokens: 3,
                stop_tokens: vec![],
            },
            embeds: emb0,
            block_ids: block0,
        },
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: ids1,
                sampling: greedy_params,
                seed: Some(0),
                max_new_tokens: 3,
                stop_tokens: vec![],
            },
            embeds: emb1,
            block_ids: block1,
        },
    ];
    let batch_outs =
        generate_embeds_batch(model, &batch_reqs, &CancelFlag::new(), &mut |_, _| {}).unwrap();
    assert_eq!(batch_outs[0].tokens, exp0);
    assert_eq!(batch_outs[1].tokens, exp1);

    // 2. End-to-end `TextLlm::generate_batch` vs single `TextLlm::generate`.
    let mut r0 = greedy_request(
        vec![
            Content::text("Tag "),
            Content::Image(img0),
            Content::text("!"),
        ],
        3,
    );
    r0.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let r1 = greedy_request(vec![Content::text("Hi!")], 3);
    assert!(provider.batchable(&r0));
    assert!(provider.batchable(&r1));

    let single0 = provider.generate(&r0, &mut |_| {}).unwrap();
    let single1 = provider.generate(&r1, &mut |_| {}).unwrap();
    let batched = provider.generate_batch(&[r0.clone(), r1.clone()], &mut |_, _| {});
    let b0 = batched[0].as_ref().unwrap();
    let b1 = batched[1].as_ref().unwrap();
    assert_eq!(b0.text, single0.text);
    assert_eq!(b0.usage, single0.usage);
    assert_eq!(b1.text, single1.text);
    assert_eq!(b1.usage, single1.usage);

    // 3. Execution reports from Gemma 4 batched path must report batched growing-cache metadata
    //    and real prefill/target forward counts (never hardcoded "continuous"/"paged"/0).
    for out in [b0, b1] {
        let decode = out
            .decode
            .as_ref()
            .expect("batched Gemma 4 output must carry DecodeReport");
        assert_eq!(decode.path, "batched");
        assert_eq!(decode.kv_cache, KvCacheKind::Growing.label());
        assert_eq!(decode.prefill_forwards, 1);
        let expected_decode_steps = out.usage.generated_tokens.saturating_sub(1) as u64;
        assert_eq!(decode.verify_steps, expected_decode_steps);
        assert_eq!(decode.target_forwards, 1 + expected_decode_steps);
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::batch_pair_mixed_vision_and_text_matches_single_requests"
    );
}

/// Regression tests for `SW-7407` review findings:
/// - `VideoRef::validate()` rejects malformed videos up front before any ViT forward.
/// - Batch admission prices padded `mp` KV cache + dense `[N, 1, mp, mp]` masks and defers ViT
///   until `>= 2` requests admit (so `< 2` fallback executes ViT at most once).
/// - Pre-inference and mid-flight cancellation retire cancelled lanes cleanly while letting
///   uncancelled lanes finish identically, and exit early when all lanes cancel.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn batch_gemma4_admission_defers_vit_validates_video_and_honors_mid_flight_cancel() {
    let provider = load_tiny_31b();
    let vis = provider.gemma4_vision.as_ref().unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected CausalLm");
    };
    let refs = load_reference_tensors(model.device());
    let img0 = tensor_to_image_ref(&refs["batch_pair.req0.raw_rgb"]);

    // 1. Malformed `VideoRef` is rejected up front before ViT encode or `< 2` fallback runs ViT twice.
    let mut r_good = greedy_request(
        vec![
            Content::text("Tag "),
            Content::Image(img0.clone()),
            Content::text("!"),
        ],
        3,
    );
    r_good.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let bad_vid = VideoRef {
        frames: vec![img0.clone(), img0.clone()],
        timestamps: vec![2.0, 1.0],
    };
    let r_bad_vid = greedy_request(vec![Content::text("Watch "), Content::Video(bad_vid)], 3);

    GEMMA4_VISION_FORWARDS.store(0, Ordering::SeqCst);
    let bad_batch = provider.generate_batch(&[r_good.clone(), r_bad_vid], &mut |_, _| {});
    assert!(
        matches!(bad_batch[1], Err(CoreError::InvalidRequest(_))),
        "malformed VideoRef must be refused with InvalidRequest, got {:?}",
        bad_batch[1]
    );
    assert!(bad_batch[0].is_ok());
    assert_eq!(
        GEMMA4_VISION_FORWARDS.load(Ordering::SeqCst),
        1,
        "ViT encoder must run only once in single fallback when malformed peer prevents batching"
    );

    // 2. Padded-width + mask admission math & deferred ViT on tight memory budget.
    let r_text_short = greedy_request(vec![Content::text("Hi!")], 3);
    let single_img = provider.generate(&r_good, &mut |_| {}).unwrap();
    let single_txt = provider.generate(&r_text_short, &mut |_| {}).unwrap();
    let p_img = single_img.usage.prompt_tokens as usize;
    let p_txt = single_txt.usage.prompt_tokens as usize;
    assert!(p_img > p_txt);

    let media_ws = request_media_workspace_bytes(&r_good.messages).unwrap();
    let (_, r_good_prompt_ids, _) = provider
        .render_request_with_segments(&r_good, &r_good.messages)
        .unwrap();
    let (_, vis_ws) = provider
        .estimate_gemma4_31b_media_geometry(
            &r_good_prompt_ids,
            &r_good.messages,
            r_good.image_soft_token_budget,
        )
        .unwrap();
    let dtype_bytes = model.compute_dtype().size_in_bytes() as u64;
    let per_padded_kv = provider
        .request_bytes(DecodeRoute::Reference, p_img, 3, 0)
        .unwrap();
    let per_mask_bytes = (2 * p_img * p_img) as u64 * (4 + dtype_bytes);
    let batch_req_bytes = provider
        .gemma4_batch_required_bytes(
            model,
            &[(p_img, 3, true), (p_txt, 3, false)],
            vis_ws + media_ws,
        )
        .unwrap();
    // 2 sequences padded to `p_img` + both `[2, 1, p_img, p_img]` full & sliding masks + workspace.
    assert!(
        batch_req_bytes >= 2 * per_padded_kv + 2 * per_mask_bytes + vis_ws + media_ws,
        "batch_req_bytes={batch_req_bytes} must include padded KV and both masks"
    );
    let single_need = provider
        .spliced_request_bytes(DecodeRoute::Reference, p_img, 3)
        .unwrap()
        .max(per_padded_kv + media_ws);
    assert!(
        single_need < batch_req_bytes,
        "single request need ({single_need}) must fit strictly below batched need ({batch_req_bytes})"
    );

    {
        let _tight = MemoryOverride::set(batch_req_bytes - 1);
        GEMMA4_VISION_FORWARDS.store(0, Ordering::SeqCst);
        let fallback_batch =
            provider.generate_batch(&[r_good.clone(), r_text_short.clone()], &mut |_, _| {});
        let fb0 = fallback_batch[0].as_ref().unwrap();
        let fb1 = fallback_batch[1].as_ref().unwrap();
        assert_eq!(fb0.text, single_img.text);
        assert_eq!(fb1.text, single_txt.text);
        assert_ne!(
            fb0.decode.as_ref().unwrap().path,
            "batched",
            "tight memory below padded batch admission must fall back before batching"
        );
        assert_eq!(
            GEMMA4_VISION_FORWARDS.load(Ordering::SeqCst),
            1,
            "deferred ViT must execute once during fallback, never twice"
        );
    }

    // 3. Low-level `generate_embeds_batch_with_cancels`: mid-flight per-lane cancel & all-cancel exit.
    let (proj0, _) = vis
        .encode_image(&img0, Some(ImageSoftTokenBudget::B70))
        .unwrap();
    let ids0 = tensor_to_i32_vec(&refs["batch_pair.req0.input_ids"]);
    let ids1 = tensor_to_i32_vec(&refs["batch_pair.req1.input_ids"]);
    let tokens = vis.tokens();
    let img_id = tokens.image_token_id.unwrap();
    let emb0 = splice_embeddings(model, &ids0, &proj0, img_id)
        .squeeze(0)
        .unwrap();
    let emb1 = model
        .embed_input_ids(&input_ids(&ids1, model.device()).unwrap())
        .unwrap()
        .squeeze(0)
        .unwrap();
    let block0 = gemma4_vision_block_ids(&ids0, img_id, tokens.video_token_id);
    let block1 = vec![-1i32; ids1.len()];
    let greedy_params = SamplingParams::from(&Sampling::greedy());

    let pair = vec![
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: ids0.clone(),
                sampling: greedy_params,
                seed: Some(0),
                max_new_tokens: 5,
                stop_tokens: vec![],
            },
            embeds: emb0.clone(),
            block_ids: block0.clone(),
        },
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: ids1.clone(),
                sampling: greedy_params,
                seed: Some(0),
                max_new_tokens: 5,
                stop_tokens: vec![],
            },
            embeds: emb1.clone(),
            block_ids: block1.clone(),
        },
    ];
    let baseline =
        generate_embeds_batch_with_cancels(model, &pair, &[], &CancelFlag::new(), &mut |_, _| {})
            .unwrap();
    assert_eq!(baseline.outputs[1].tokens.len(), 5);

    // 3a. Cancel lane 0 after prefill token (`step == 0`), keeping lane 1 active for all 5 tokens.
    let c0 = CancelFlag::new();
    let c1 = CancelFlag::new();
    let cancels = [c0.clone(), c1.clone()];
    let mid_outcome = generate_embeds_batch_with_cancels(
        model,
        &pair,
        &cancels,
        &CancelFlag::new(),
        &mut |b, ev| {
            if b == 0 && matches!(ev, StreamEvent::Token { step: 0, .. }) {
                c0.cancel();
            }
        },
    )
    .unwrap();
    assert_eq!(
        mid_outcome.outputs[0].finish_reason,
        FinishReason::Cancelled
    );
    assert_eq!(mid_outcome.outputs[0].tokens.len(), 1);
    assert_eq!(mid_outcome.decode_steps[0], 0);
    assert_eq!(mid_outcome.outputs[1].tokens, baseline.outputs[1].tokens);
    assert_eq!(mid_outcome.decode_steps[1], 4);

    // 3b. Cancel ALL lanes mid-flight (`step == 1`), stopping decode early before remaining steps.
    let ca = CancelFlag::new();
    let cb = CancelFlag::new();
    let all_cancels = [ca.clone(), cb.clone()];
    let all_outcome = generate_embeds_batch_with_cancels(
        model,
        &pair,
        &all_cancels,
        &CancelFlag::new(),
        &mut |_, ev| {
            if matches!(ev, StreamEvent::Token { step: 1, .. }) {
                ca.cancel();
                cb.cancel();
            }
        },
    )
    .unwrap();
    assert_eq!(
        all_outcome.outputs[0].finish_reason,
        FinishReason::Cancelled
    );
    assert_eq!(
        all_outcome.outputs[1].finish_reason,
        FinishReason::Cancelled
    );
    assert_eq!(all_outcome.outputs[0].tokens.len(), 2);
    assert_eq!(all_outcome.outputs[1].tokens.len(), 2);
    assert_eq!(all_outcome.decode_steps, vec![1, 1]);

    // 4. End-to-end `TextLlm::generate_batch` + `generate_batch_with_execution_report` cancellation.
    // 4a. Pre-inference cancel returns `CoreError::Canceled` without affecting peer.
    let mut r_pre_cancel = r_good.clone();
    r_pre_cancel.cancel = Default::default();
    r_pre_cancel.cancel.cancel();
    let pre_res = provider.generate_batch(&[r_pre_cancel, r_text_short.clone()], &mut |_, _| {});
    assert!(matches!(pre_res[0], Err(CoreError::Canceled)));
    assert_eq!(pre_res[1].as_ref().unwrap().text, single_txt.text);

    // 4b. Mid-flight cancel of lane 0 inside `TextLlm::generate_batch` callback preserves peer output.
    let mut r0_mid = r_good;
    r0_mid.cancel = Default::default();
    r0_mid.max_new_tokens = 8;
    let r1_keep = greedy_request(vec![Content::text("Hi!")], 8);
    let single_keep = provider.generate(&r1_keep, &mut |_| {}).unwrap();
    let fired = AtomicUsize::new(0);
    let mid_batch = provider.generate_batch(&[r0_mid.clone(), r1_keep.clone()], &mut |slot, ev| {
        if slot == 0
            && matches!(ev, CoreStreamEvent::Token { .. })
            && fired.fetch_add(1, Ordering::Relaxed) == 0
        {
            r0_mid.cancel.cancel();
        }
    });
    assert!(
        fired.load(Ordering::Relaxed) > 0,
        "lane 0 must emit Token to exercise mid-flight cancel"
    );
    let m0 = mid_batch[0].as_ref().unwrap();
    assert_eq!(m0.finish_reason, Some(CoreFinish::Cancelled));
    assert!(m0.usage.generated_tokens < 8);
    let m1 = mid_batch[1].as_ref().unwrap();
    assert_eq!(m1.text, single_keep.text);
    assert_eq!(m1.usage, single_keep.usage);

    // 4c. `generate_batch_with_execution_report` surfaces `CoreError::Canceled` for cancelled lane
    //     while delivering the completed report for the uncancelled lane.
    r0_mid.cancel = Default::default();
    let fired_rep = AtomicUsize::new(0);
    let mid_rep = provider.generate_batch_with_execution_report(
        &[r0_mid.clone(), r1_keep],
        &mut |slot, ev| {
            if slot == 0
                && matches!(ev, CoreStreamEvent::Token { .. })
                && fired_rep.fetch_add(1, Ordering::Relaxed) == 0
            {
                r0_mid.cancel.cancel();
            }
        },
    );
    assert!(
        fired_rep.load(Ordering::Relaxed) > 0,
        "lane 0 must emit Token in execution report test"
    );
    assert!(matches!(mid_rep[0], Err(CoreError::Canceled)));
    assert_eq!(mid_rep[1].as_ref().unwrap().output.text, single_keep.text);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::batch_gemma4_admission_defers_vit_validates_video_and_honors_mid_flight_cancel"
    );
}

fn spec_with_draft(source: &std::path::Path, draft: &std::path::Path) -> LoadSpec {
    LoadSpec {
        draft_source: Some(draft.display().to_string()),
        ..spec_at(source, None)
    }
}

fn load_tiny_31b_with_assistant() -> LlamaProvider {
    LlamaProvider::load(&spec_with_draft(
        &gemma4_testdata("tiny_31b"),
        &gemma4_testdata("tiny_31b_assistant"),
    ))
    .unwrap()
}

#[test]
fn tiny_31b_assistant_config_compatibility_and_load_oom_refusal() {
    let target_dir = gemma4_testdata("tiny_31b");
    let asst_dir = gemma4_testdata("tiny_31b_assistant");
    assert!(crate::models::is_gemma4_assistant_dir(&asst_dir));
    assert!(!crate::models::is_gemma4_assistant_dir(&target_dir));

    // Verify load memory pricing for tiny assistant across CPU and CUDA without loading weights.
    let draft_spec = spec_at(&asst_dir, None);
    let cpu_est = crate::models::gemma4_assistant_load_memory_estimate(&draft_spec, false, None)
        .expect("assistant dir priced")
        .expect("valid CPU estimate");
    let cuda_est = crate::models::gemma4_assistant_load_memory_estimate(&draft_spec, true, None)
        .expect("assistant dir priced")
        .expect("valid CUDA estimate");
    assert!(cpu_est.host_required_bytes > 0);
    assert!(cuda_est.device_required_bytes.unwrap_or(0) > 0);
    assert!(
        cuda_est.device_required_bytes.unwrap() < cpu_est.host_required_bytes,
        "BF16 CUDA resident estimate should be tighter than F32 CPU estimate"
    );

    // E9: Google vs huihui-ai config neutrality for compatibility & auto preference.
    let g_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("google_31b_config.json")).unwrap(),
    )
    .unwrap();
    let h_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("huihui_31b_config.json")).unwrap(),
    )
    .unwrap();
    let g_model = ModelConfig::from_json(&g_cfg).unwrap();
    let h_model = ModelConfig::from_json(&h_cfg).unwrap();
    assert_eq!(g_model.hidden_size, h_model.hidden_size);
    assert!(crate::models::auto_prefers_gemma4_assistant(
        core_llm::DecodeBackend::CandleCuda,
        &g_model,
        Some("bf16")
    ));
    assert!(crate::models::auto_prefers_gemma4_assistant(
        core_llm::DecodeBackend::CandleCuda,
        &h_model,
        Some("bf16")
    ));

    // Load-time OOM admission refuses assistant cleanly while leaving target admitted (CPU & CUDA).
    let target_spec = spec_with_draft(&target_dir, &asst_dir);
    let (_, cpu_refusal) = LlamaProvider::admit_draft(
        &target_spec,
        false,
        (10_000, 10_000 + cpu_est.host_required_bytes - 1),
        None,
        None,
    )
    .unwrap()
    .expect("named draft checked");
    assert!(
        cpu_refusal.is_err(),
        "tight CPU budget must refuse assistant"
    );

    let dev_req = cuda_est.device_required_bytes.unwrap();
    let (_, cuda_refusal) = LlamaProvider::admit_draft(
        &target_spec,
        true,
        (10_000, u64::MAX),
        Some((10_000, 10_000 + dev_req - 1)),
        None,
    )
    .unwrap()
    .expect("named draft checked");
    assert!(
        cuda_refusal.is_err(),
        "tight CUDA VRAM budget must refuse assistant"
    );
}

#[test]
fn tiny_31b_assistant_auto_fallback_without_draft_and_oom_withdrawal_policy() {
    // Missing draft capability -> `resolve_auto_candidates` falls back cleanly without DraftModel.
    let no_draft_caps = core_llm::TextLlmCapabilities {
        max_context_tokens: 4096,
        ..Default::default()
    };
    let no_draft_plan = core_llm::resolve_auto_candidates(
        &no_draft_caps,
        core_llm::AutoCandidateContext {
            prompt_tokens: 64,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert!(
        !no_draft_plan.kinds().contains(&ProposerKind::DraftModel),
        "absent draft must never enter auto candidates"
    );

    // Installed compatible draft -> `DraftModel` ranks ahead of `PromptLookup` & `None`.
    let mut with_draft_caps = no_draft_caps;
    with_draft_caps
        .speculative
        .push(core_llm::ProposerCapabilities {
            proposer: core_llm::SpeculativeProposer::DraftModel,
            recommended_depth: 4,
            max_depth: 7,
        });
    let with_draft_plan = core_llm::resolve_auto_candidates(
        &with_draft_caps,
        core_llm::AutoCandidateContext {
            draft_context: 131_072,
            prompt_tokens: 64,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert_eq!(with_draft_plan.primary().proposer, ProposerKind::DraftModel);
    assert_eq!(with_draft_plan.primary().recommended_depth, 4);

    // Request OOM triggers clean `withdraws_auto_draft_model` + second resolution without DraftModel.
    let oom_err = CoreError::RequestResourceExhausted(core_llm::RequestResourceExhausted {
        mid_request: false,
        prompt_tokens: 64,
        max_new_tokens: 32,
        max_context_tokens: 4096,
        required_bytes: 1000,
        available_bytes: 500,
    });
    assert!(core_llm::withdraws_auto_draft_model(
        Speculative::Auto,
        ProposerKind::DraftModel,
        &oom_err
    ));
    let withdrawn_plan = core_llm::resolve_auto_candidates(
        &with_draft_caps,
        core_llm::AutoCandidateContext {
            draft_model_withheld: true,
            draft_context: 131_072,
            prompt_tokens: 64,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert_ne!(withdrawn_plan.primary().proposer, ProposerKind::DraftModel);
    assert!(
        withdrawn_plan
            .fallbacks
            .iter()
            .any(|f| f == core_llm::AUTO_DRAFT_MODEL_NOT_ADMITTED),
        "{:?}",
        withdrawn_plan.fallbacks
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_31b_assistant_forward_and_ordered_head_match_transformers() {
    let provider = load_tiny_31b_with_assistant();
    assert!(
        provider
            .descriptor
            .capabilities
            .speculative
            .iter()
            .any(|s| { s.proposer == core_llm::SpeculativeProposer::DraftModel }),
        "assistant draft should advertise DraftModel capability"
    );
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
        gemma4_testdata("tiny_31b_assistant_reference.safetensors"),
        dev,
    )
    .unwrap();
    let refs_tgt = load_reference_tensors(dev);
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("tiny_31b_assistant_meta.json")).unwrap(),
    )
    .unwrap();

    // 1. vision_draft (seq_len=111, 4 draft steps, constant pos=111) + shared-KV ablation.
    let vis_sk = refs_asst["vision_draft.shared_kv.sliding_k"]
        .unsqueeze(0)
        .unwrap();
    let vis_sv = refs_asst["vision_draft.shared_kv.sliding_v"]
        .unsqueeze(0)
        .unwrap();
    let vis_fk = refs_asst["vision_draft.shared_kv.full_k"]
        .unsqueeze(0)
        .unwrap();
    let vis_fv = refs_asst["vision_draft.shared_kv.full_v"]
        .unsqueeze(0)
        .unwrap();
    let vis_kv = crate::models::Gemma4SharedKv {
        sliding_k: vis_sk,
        sliding_v: vis_sv,
        full_k: vis_fk,
        full_v: vis_fv,
    };
    let vis_kv_len = vis_kv.full_k.dim(2).unwrap() as i32;
    assert_eq!(vis_kv_len, 111);

    let mut cur_tok = tensor_to_i32_vec(&refs_asst["vision_draft.anchor_token_id"])[0];
    let mut cur_hid = refs_asst["vision_draft.last_hidden_state"]
        .unsqueeze(0)
        .unwrap();
    let want_vis_drafts: Vec<i32> = meta["cases"]["vision_draft"]["draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let mut got_vis_drafts = Vec::with_capacity(4);
    for step in 0..4 {
        let tok_t = input_ids(&[cur_tok], dev).unwrap();
        let tok_emb = target.embed(&tok_t).unwrap();
        let step_in =
            crate::models::Gemma4Assistant::concat_step_inputs(&tok_emb, &cur_hid).unwrap();
        let ref_in = refs_asst["vision_draft.step_inputs_embeds"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let in_diff = max_abs_diff(&step_in, &ref_in);
        assert!(
            in_diff < if is_cuda { 0.05 } else { 1e-4 },
            "vision_draft step {step} inputs_embeds diff={in_diff}"
        );

        let out = asst
            .forward_step_embeds(&step_in, &[vis_kv_len], &vis_kv, None)
            .unwrap();
        let ref_pre = refs_asst["vision_draft.step_pre_projected"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let ref_post = refs_asst["vision_draft.step_post_projected"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let ref_logits = refs_asst["vision_draft.step_logits"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let tol = if is_cuda { 0.25 } else { 5e-4 };
        assert!(
            max_abs_diff(&out.pre_projected, &ref_pre) < tol,
            "vision_draft step {step} pre_projected diff={}",
            max_abs_diff(&out.pre_projected, &ref_pre)
        );
        assert!(
            max_abs_diff(&out.last_hidden_state, &ref_post) < tol,
            "vision_draft step {step} post_projected diff={}",
            max_abs_diff(&out.last_hidden_state, &ref_post)
        );
        let ldiff = max_abs_diff(&out.logits, &ref_logits);
        assert!(ldiff < tol, "vision_draft step {step} logits diff={ldiff}");

        let next_id = crate::primitives::sampler::argmax_rows_tensor(
            &out.logits.reshape((1, asst.config().vocab_size)).unwrap(),
        )
        .unwrap()
        .to_vec1::<u32>()
        .unwrap()[0] as i32;
        got_vis_drafts.push(next_id);
        cur_tok = next_id;
        cur_hid = out.last_hidden_state;
    }
    assert_eq!(got_vis_drafts, want_vis_drafts);

    // Ablation: zeroing shared KV substantially shifts assistant logits.
    let zero_kv = crate::models::Gemma4SharedKv {
        sliding_k: vis_kv.sliding_k.zeros_like().unwrap(),
        sliding_v: vis_kv.sliding_v.zeros_like().unwrap(),
        full_k: vis_kv.full_k.zeros_like().unwrap(),
        full_v: vis_kv.full_v.zeros_like().unwrap(),
    };
    let tok0 = input_ids(
        &[tensor_to_i32_vec(&refs_asst["vision_draft.anchor_token_id"])[0]],
        dev,
    )
    .unwrap();
    let hid0 = refs_asst["vision_draft.last_hidden_state"]
        .unsqueeze(0)
        .unwrap();
    let in0 =
        crate::models::Gemma4Assistant::concat_step_inputs(&target.embed(&tok0).unwrap(), &hid0)
            .unwrap();
    let ablated = asst
        .forward_step_embeds(&in0, &[vis_kv_len], &zero_kv, None)
        .unwrap();
    let sens = max_abs_diff(
        &ablated.logits.squeeze(0).unwrap().squeeze(0).unwrap(),
        &refs_asst["vision_draft.step_logits"].i(0).unwrap(),
    );
    assert!(sens > 0.05, "shared_kv ablation diff={sens} too small");

    // 2. long_context_draft (seq_len=1040 > sliding_window=1024): captures live donor KV from target.
    let long_ids = tensor_to_i32_vec(&refs_tgt["long_context.input_ids"]);
    assert_eq!(long_ids.len(), 1040);
    let mut lc_cache = target.new_cache_for(long_ids.len() + 8, 1).unwrap();
    let lc_pre = target
        .forward_step(
            &mut lc_cache,
            StepRequest::last(&long_ids).as_prefill().with_hidden(true),
        )
        .unwrap();
    let lc_kv = target
        .gemma4_shared_kv_from_step_cache(&lc_cache)
        .unwrap()
        .expect("target shared_kv captured");
    assert_eq!(lc_kv.sliding_k.dim(2).unwrap(), 1040);
    let mut lc_tok = tensor_to_i32_vec(&refs_asst["long_context_draft.anchor_token_id"])[0];
    let mut lc_hid = lc_pre
        .hidden
        .unwrap()
        .narrow(1, long_ids.len() - 1, 1)
        .unwrap();
    let want_lc_drafts: Vec<i32> = meta["cases"]["long_context_draft"]["draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let mut got_lc_drafts = Vec::with_capacity(4);
    for step in 0..4 {
        let t = input_ids(&[lc_tok], dev).unwrap();
        let e =
            crate::models::Gemma4Assistant::concat_step_inputs(&target.embed(&t).unwrap(), &lc_hid)
                .unwrap();
        let out = asst.forward_step_embeds(&e, &[1040], &lc_kv, None).unwrap();
        let ref_l = refs_asst["long_context_draft.step_logits"]
            .i(step)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let diff = max_abs_diff(&out.logits, &ref_l);
        assert!(
            diff < if is_cuda { 0.35 } else { 5e-4 },
            "long_context_draft step {step} logits diff={diff}"
        );
        let next_id = crate::primitives::sampler::argmax_rows_tensor(
            &out.logits.reshape((1, asst.config().vocab_size)).unwrap(),
        )
        .unwrap()
        .to_vec1::<u32>()
        .unwrap()[0] as i32;
        got_lc_drafts.push(next_id);
        lc_tok = next_id;
        lc_hid = out.last_hidden_state;
    }
    assert_eq!(got_lc_drafts, want_lc_drafts);

    // 3. batch_pair_draft (left-padded batch req0=93 vision+text, req1=29 text) using live target
    //    multimodal batch donor KV.
    let bp0_ids = tensor_to_i32_vec(&refs_tgt["batch_pair.req0.input_ids"]);
    let bp1_ids = tensor_to_i32_vec(&refs_tgt["batch_pair.req1.input_ids"]);
    let max_bp = bp0_ids.len().max(bp1_ids.len());
    assert_eq!((bp0_ids.len(), bp1_ids.len(), max_bp), (93, 29, 93));
    let vis = provider.gemma4_vision.as_ref().unwrap();
    let bp_img0 = tensor_to_image_ref(&refs_tgt["batch_pair.req0.raw_rgb"]);
    let (bp_proj0, _) = vis
        .encode_image(&bp_img0, Some(ImageSoftTokenBudget::B70))
        .unwrap();
    let img_tok_id = vis.tokens().image_token_id.unwrap();
    let bp0_blk = gemma4_vision_block_ids(&bp0_ids, img_tok_id, vis.tokens().video_token_id);
    let bp1_blk = vec![-1i32; bp1_ids.len()];
    let mut bp_cache = target.new_cache();
    let mut b_pos = vec![0i32; 2 * max_bp];
    let mut b_full = vec![crate::primitives::attention::MASK_NEG; 2 * max_bp * max_bp];
    let mut valid_kv = vec![false; 2 * max_bp];
    let pad0 = max_bp - bp0_ids.len();
    let pad1 = max_bp - bp1_ids.len();
    for (row, pad) in [pad0, pad1].into_iter().enumerate() {
        for q in 0..max_bp {
            b_pos[row * max_bp + q] = if q < pad { 0 } else { (q - pad) as i32 };
            let off = (row * max_bp + q) * max_bp;
            if q < pad {
                b_full[off + q] = 0.0;
            } else {
                valid_kv[row * max_bp + q] = true;
                for k in pad..=q {
                    b_full[off + k] = 0.0;
                }
            }
        }
    }
    let bp_embeds_0 = splice_embeddings(target, &bp0_ids, &bp_proj0, img_tok_id);
    let pad1_z = Tensor::zeros(
        (1, pad1, target.config().hidden_size as usize),
        bp_embeds_0.dtype(),
        dev,
    )
    .unwrap();
    let bp_embeds_1 = Tensor::cat(
        &[
            &pad1_z,
            &target.embed(&input_ids(&bp1_ids, dev).unwrap()).unwrap(),
        ],
        1,
    )
    .unwrap();
    let bp_embeds = Tensor::cat(&[&bp_embeds_0, &bp_embeds_1], 0).unwrap();
    let bp_full_m = Tensor::from_vec(b_full, (2, 1, max_bp, max_bp), dev)
        .unwrap()
        .to_dtype(bp_embeds.dtype())
        .unwrap();
    let bp_sliding_m = target
        .gemma4_sliding_mask(&[&bp0_blk[..], &bp1_blk[..]], &[pad0, pad1], max_bp)
        .unwrap();
    let bp_tables = target.rope_tables(&b_pos, 2, max_bp as i32).unwrap();
    let (_, bp_hid_opt) = target
        .decode_logits_from_embeds_vision_with_hidden(
            &bp_embeds,
            &mut bp_cache,
            &bp_tables,
            crate::primitives::attention::AttnMask::Additive(&bp_full_m),
            bp_sliding_m.as_ref(),
            true,
        )
        .unwrap();
    let bp_hid_all = bp_hid_opt.unwrap();
    let mut bp_cur_hid = bp_hid_all
        .narrow(1, max_bp - 1, 1)
        .unwrap()
        .contiguous()
        .unwrap();
    let bp_kv = target.gemma4_shared_kv_from_cache(&bp_cache).unwrap();
    let anchor_pair = tensor_to_i32_vec(&refs_asst["batch_pair_draft.anchor_token_ids"]);

    // Verify batched assistant vs single-request Candle assistant (`< 1e-4` CPU) independently
    // of upstream ViT resize rounding, and verify against PyTorch reference & argmax draft IDs.
    let mut bp0_single_cache = target.new_cache_for(bp0_ids.len() + 4, 1).unwrap();
    let bp0_single_sliding = target
        .gemma4_sliding_mask(&[&bp0_blk[..]], &[0], bp0_ids.len())
        .unwrap();
    let (_, bp0_single_h) = target
        .step_prefill_from_embeds_vision_with_hidden(
            &bp_embeds_0,
            &mut bp0_single_cache,
            bp0_single_sliding.as_ref(),
            true,
        )
        .unwrap();
    let bp0_single_kv = target.shared_kv(&bp0_single_cache).unwrap().unwrap();
    let mut bp0_s_hid = bp0_single_h
        .unwrap()
        .narrow(1, bp0_ids.len() - 1, 1)
        .unwrap();
    let mut bp0_s_tok = anchor_pair[0];

    let mut bp1_single_cache = target.new_cache_for(bp1_ids.len() + 4, 1).unwrap();
    let bp1_single_pre = target
        .forward_step(
            &mut bp1_single_cache,
            StepRequest::last(&bp1_ids).as_prefill().with_hidden(true),
        )
        .unwrap();
    let bp1_single_kv = target.shared_kv(&bp1_single_cache).unwrap().unwrap();
    let mut bp1_s_hid = bp1_single_pre
        .hidden
        .unwrap()
        .narrow(1, bp1_ids.len() - 1, 1)
        .unwrap();
    let mut bp1_s_tok = anchor_pair[1];

    let mut bp_tok = [anchor_pair[0], anchor_pair[1]];
    let want_bp0: Vec<i32> = meta["cases"]["batch_pair_draft"]["req0_draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let want_bp1: Vec<i32> = meta["cases"]["batch_pair_draft"]["req1_draft_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let mut got_bp0 = Vec::with_capacity(4);
    let mut got_bp1 = Vec::with_capacity(4);
    for step in 0..4 {
        let tok_t =
            Tensor::from_vec(vec![bp_tok[0] as u32, bp_tok[1] as u32], (2, 1), dev).unwrap();
        let step_in = crate::models::Gemma4Assistant::concat_step_inputs(
            &target.embed(&tok_t).unwrap(),
            &bp_cur_hid,
        )
        .unwrap();
        let out = asst
            .forward_step_embeds(&step_in, &[93, 29], &bp_kv, Some(&valid_kv))
            .unwrap();
        let logits_step = out.logits.squeeze(1).unwrap();

        let s0_in = crate::models::Gemma4Assistant::concat_step_inputs(
            &target
                .embed(&input_ids(&[bp0_s_tok], dev).unwrap())
                .unwrap(),
            &bp0_s_hid,
        )
        .unwrap();
        let s0_out = asst
            .forward_step_embeds(&s0_in, &[93], &bp0_single_kv, None)
            .unwrap();
        let s1_in = crate::models::Gemma4Assistant::concat_step_inputs(
            &target
                .embed(&input_ids(&[bp1_s_tok], dev).unwrap())
                .unwrap(),
            &bp1_s_hid,
        )
        .unwrap();
        let s1_out = asst
            .forward_step_embeds(&s1_in, &[29], &bp1_single_kv, None)
            .unwrap();

        let b_vs_s0 = max_abs_diff(
            &logits_step.i(0).unwrap(),
            &s0_out.logits.squeeze(0).unwrap().squeeze(0).unwrap(),
        );
        let b_vs_s1 = max_abs_diff(
            &logits_step.i(1).unwrap(),
            &s1_out.logits.squeeze(0).unwrap().squeeze(0).unwrap(),
        );
        let single_tol = if is_cuda { 0.05 } else { 1e-4 };
        assert!(
            b_vs_s0 < single_tol,
            "batch_pair req0 batched vs single step {step} diff={b_vs_s0}"
        );
        assert!(
            b_vs_s1 < single_tol,
            "batch_pair req1 batched vs single step {step} diff={b_vs_s1}"
        );

        let ref_s0 = refs_asst["batch_pair_draft.batched_step_logits"]
            .i((0, step))
            .unwrap();
        let ref_s1 = refs_asst["batch_pair_draft.batched_step_logits"]
            .i((1, step))
            .unwrap();
        let d0 = max_abs_diff(&logits_step.i(0).unwrap(), &ref_s0);
        let d1 = max_abs_diff(&logits_step.i(1).unwrap(), &ref_s1);
        let next_pair = crate::primitives::sampler::argmax_rows_tensor(&logits_step)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        // `req0` runs live Candle ViT preprocess+encode from `raw_rgb` (same upstream PIL-vs-Rust
        // resize rounding documented in `vision_non_square_matches_transformers_and_decodes`); at
        // step 0 it agrees within `0.2` and picks `want_bp0[0] == 83`, while at step 1 `0.45`
        // ViT-originated drift can exceed the `0.074` random-seed top-2 margin `[218, 179]` and
        // diverge at step 2+. Meanwhile `b_vs_s0 < 1e-4` proves exact batched-vs-single Candle
        // parity on all 4 steps, and `req1` (text-only) matches PyTorch `< 5e-4` on all 4 steps.
        if step == 0 {
            assert!(
                d0 < if is_cuda { 0.35 } else { 0.2 },
                "batch_pair_draft req0 step 0 diff={d0}"
            );
            assert_eq!(next_pair[0] as i32, want_bp0[0]);
        }
        assert!(
            d1 < if is_cuda { 0.35 } else { 5e-4 },
            "batch_pair_draft req1 step {step} diff={d1}"
        );

        got_bp0.push(next_pair[0] as i32);
        got_bp1.push(next_pair[1] as i32);
        bp_tok = [next_pair[0] as i32, next_pair[1] as i32];
        bp_cur_hid = out.last_hidden_state;
        bp0_s_tok = next_pair[0] as i32;
        bp0_s_hid = s0_out.last_hidden_state;
        bp1_s_tok = next_pair[1] as i32;
        bp1_s_hid = s1_out.last_hidden_state;
    }
    assert_eq!(got_bp0[0], want_bp0[0]);
    assert_eq!(got_bp1, want_bp1);

    // 4. ordered_head (`Gemma4AssistantMaskedEmbedder`) matches `ordered_head.*` reference tensors.
    let ord_hidden = refs_asst["ordered_head.hidden"]
        .unsqueeze(0)
        .unwrap()
        .to_dtype(asst.dtype())
        .unwrap();
    let ord_centroids = refs_asst["ordered_head.centroids_weight"].clone();
    let ord_perm = &refs_asst["ordered_head.token_ordering"];
    let asst_weights =
        crate::primitives::Weights::from_dir(gemma4_testdata("tiny_31b_assistant"), dev).unwrap();
    let lm_head_w = asst_weights
        .require("model.embed_tokens.weight")
        .unwrap()
        .to_dtype(asst.dtype())
        .unwrap();
    let me = crate::models::Gemma4AssistantMaskedEmbedder::from_tensors(
        ord_centroids,
        ord_perm,
        16,
        4,
        256,
        asst.config().hidden_size,
        asst.dtype(),
        dev,
    )
    .unwrap();
    let (c_logits, topk_c, sel_can, masked_logits) =
        me.forward_detailed(&ord_hidden, &lm_head_w).unwrap();
    assert!(
        max_abs_diff(
            &c_logits.squeeze(0).unwrap(),
            &refs_asst["ordered_head.centroid_logits"]
        ) < if is_cuda { 0.05 } else { 1e-4 }
    );
    assert_eq!(
        tensor_to_i32_vec(&topk_c),
        tensor_to_i32_vec(&refs_asst["ordered_head.topk_centroids"])
    );
    assert_eq!(
        tensor_to_i32_vec(&sel_can),
        tensor_to_i32_vec(&refs_asst["ordered_head.selected_canonical"])
    );
    let ord_diff = max_abs_diff(
        &masked_logits.squeeze(0).unwrap(),
        &refs_asst["ordered_head.logits"],
    );
    assert!(
        ord_diff < if is_cuda { 0.1 } else { 1e-4 },
        "ordered_head logits diff={ord_diff}"
    );
    let top_ord =
        crate::primitives::sampler::argmax_rows_tensor(&masked_logits.squeeze(1).unwrap())
            .unwrap()
            .to_vec1::<u32>()
            .unwrap()[0];
    assert_eq!(
        top_ord as i64,
        meta["cases"]["ordered_head"]["top_token_id"]
            .as_i64()
            .unwrap()
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::tiny_31b_assistant_forward_and_ordered_head_match_transformers"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_31b_assistant_greedy_text_image_and_batch_match_plain() {
    let plain_provider = load_tiny_31b();
    let asst_provider = load_tiny_31b_with_assistant();
    let dev = plain_provider.model.device();
    let refs_tgt = load_reference_tensors(dev);
    let meta_asst: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("tiny_31b_assistant_meta.json")).unwrap(),
    )
    .unwrap();

    // 1. Raw token sequence greedy parity against plain & transformers verified_text_seq.
    let txt_ids = tensor_to_i32_vec(&refs_tgt["batch_pair.req1.input_ids"]);
    let want_seq: Vec<i32> = meta_asst["cases"]["vision_draft"]["verified_text_seq"]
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
        sampling: SamplingParams::default(),
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let spec_run = crate::decode::generate_speculative(
        target,
        &mut proposer,
        crate::decode::SpeculativePrompt::Tokens(&txt_ids),
        &gen_cfg,
        4,
        &CancelFlag::new(),
        &mut |_| {},
        None,
    )
    .unwrap();
    let mut full_got = txt_ids.clone();
    full_got.extend_from_slice(&spec_run.output.tokens);
    assert_eq!(
        full_got, want_seq,
        "verified_text_seq mismatch vs transformers"
    );
    assert!(proposer.draft_forwards() > 0);
    assert!(spec_run.stats.proposed > 0);

    // 2. End-to-end TextLlm::generate (`Speculative::Auto` vs `Speculative::Off`) on text + image.
    let text_req_plain =
        greedy_request(vec![Content::text("Compare dense and sparse layers.")], 10);
    let mut text_req_auto = text_req_plain.clone();
    text_req_auto.speculative = Some(Speculative::Auto);
    let out_txt_plain = plain_provider
        .generate(&text_req_plain, &mut |_| {})
        .unwrap();
    let out_txt_auto = asst_provider.generate(&text_req_auto, &mut |_| {}).unwrap();
    assert_eq!(out_txt_auto.text, out_txt_plain.text);
    assert_eq!(out_txt_auto.usage, out_txt_plain.usage);
    let rep_txt = out_txt_auto.decode.as_ref().unwrap();
    assert_eq!(rep_txt.proposer, ProposerKind::DraftModel);
    assert!(rep_txt.proposed_tokens > 0);

    let img = tensor_to_image_ref(&refs_tgt["vision_non_square.raw_rgb"]);
    let img_req_plain = TextLlmRequest {
        image_soft_token_budget: Some(ImageSoftTokenBudget::B70),
        ..greedy_request(
            vec![
                Content::text("Tag "),
                Content::Image(img.clone()),
                Content::text("!"),
            ],
            // Beyond `PLAIN_PROBE_MAX_STEPS` (7 plain probe steps after step 0) so `auto` drafts.
            12,
        )
    };
    let mut img_req_auto = img_req_plain.clone();
    img_req_auto.speculative = Some(Speculative::Auto);
    let out_img_plain = plain_provider
        .generate(&img_req_plain, &mut |_| {})
        .unwrap();
    let out_img_auto = asst_provider.generate(&img_req_auto, &mut |_| {}).unwrap();
    assert_eq!(out_img_auto.text, out_img_plain.text);
    assert_eq!(out_img_auto.usage, out_img_plain.usage);
    let rep_img = out_img_auto.decode.as_ref().unwrap();
    assert_eq!(rep_img.proposer, ProposerKind::DraftModel);
    if out_img_plain.usage.generated_tokens > 1 {
        assert!(
            rep_img.proposed_tokens > 0,
            "expected proposed_tokens > 0 when generated_tokens={} > 1; decode={rep_img:?}, text={:?}",
            out_img_plain.usage.generated_tokens,
            out_img_plain.text
        );
    }

    // 3. Multi-request batched greedy speculative decode (`generate_batch`) mixes text + image
    //    and matches single-request plain outputs 100%.
    //    Use a short prompt with >= 0.078 BF16 argmax margin across all 10 steps (avoids a
    //    0.000 BF16 cuBLAS batch-vs-single tie on random weights).
    let mut text_short = greedy_request(vec![Content::text("List colors.")], 10);
    text_short.speculative = Some(Speculative::Auto);
    let mut text_short_plain = text_short.clone();
    text_short_plain.speculative = Some(Speculative::Off);
    let out_short_plain = plain_provider
        .generate(&text_short_plain, &mut |_| {})
        .unwrap();

    let batch_reqs = [text_req_auto, img_req_auto, text_short];
    let batch_res = asst_provider.generate_batch(&batch_reqs, &mut |_, _| {});
    assert_eq!(batch_res.len(), 3);
    for (slot, (got, want_plain)) in batch_res
        .iter()
        .zip([&out_txt_plain, &out_img_plain, &out_short_plain])
        .enumerate()
    {
        let out = got.as_ref().expect("batched speculative output");
        assert_eq!(out.text, want_plain.text, "batch slot {slot} text mismatch");
        assert_eq!(
            out.usage, want_plain.usage,
            "batch slot {slot} usage mismatch"
        );
        let rep = out.decode.as_ref().unwrap();
        assert_eq!(rep.path, "batched_speculative");
        assert_eq!(rep.proposer, ProposerKind::DraftModel);
        if want_plain.usage.generated_tokens > 1 {
            assert!(rep.proposed_tokens > 0);
        }
    }

    // 4. Penalized greedy (`temperature == 0` with repetition + generated-only presence penalty)
    //    and heterogeneous `max_new_tokens` inside `!all_greedy` mixed batches (Findings 1, 2, 3).
    let pen_sampling = Sampling {
        temperature: 0.0,
        repetition_penalty: 1.35,
        repetition_context: 16,
        presence_penalty: 0.9,
        presence_penalty_generated_only: true,
        ..Sampling::greedy()
    };
    let pen_txt_plain = TextLlmRequest {
        sampling: pen_sampling,
        ..greedy_request(vec![Content::text("zero one two")], 10)
    };
    let mut pen_txt_auto = pen_txt_plain.clone();
    pen_txt_auto.speculative = Some(Speculative::Auto);
    let want_pen_txt = plain_provider
        .generate(&pen_txt_plain, &mut |_| {})
        .unwrap();

    let short_budget_plain = greedy_request(vec![Content::text("Hi")], 2);
    let mut short_budget_auto = short_budget_plain.clone();
    short_budget_auto.speculative = Some(Speculative::Auto);
    let want_short_budget = plain_provider
        .generate(&short_budget_plain, &mut |_| {})
        .unwrap();

    let pen_img_plain = TextLlmRequest {
        image_soft_token_budget: Some(ImageSoftTokenBudget::B70),
        sampling: pen_sampling,
        ..greedy_request(
            vec![
                Content::text("Tag "),
                Content::Image(img.clone()),
                Content::text(" Tag!"),
            ],
            7,
        )
    };
    let mut pen_img_auto = pen_img_plain.clone();
    pen_img_auto.speculative = Some(Speculative::Auto);
    let want_pen_img = plain_provider
        .generate(&pen_img_plain, &mut |_| {})
        .unwrap();

    let mut mixed_sampled = TextLlmRequest {
        sampling: Sampling {
            temperature: 0.85,
            top_k: 4,
            top_p: 1.0,
            ..Sampling::greedy()
        },
        seed: Some(42),
        ..greedy_request(vec![Content::text("Sample alongside penalized")], 8)
    };
    mixed_sampled.speculative = Some(Speculative::Auto);

    let mixed_batch = asst_provider.generate_batch(
        &[pen_txt_auto, short_budget_auto, mixed_sampled, pen_img_auto],
        &mut |_, _| {},
    );
    assert_eq!(mixed_batch.len(), 4);
    let b_pen_txt = mixed_batch[0].as_ref().unwrap();
    let b_short = mixed_batch[1].as_ref().unwrap();
    let b_samp = mixed_batch[2].as_ref().unwrap();
    let b_pen_img = mixed_batch[3].as_ref().unwrap();
    assert_eq!(b_pen_txt.text, want_pen_txt.text);
    assert_eq!(b_pen_txt.usage, want_pen_txt.usage);
    assert!(b_pen_txt.decode.as_ref().unwrap().proposed_tokens > 0);
    assert_eq!(b_short.text, want_short_budget.text);
    assert_eq!(b_short.usage, want_short_budget.usage);
    assert_eq!(b_short.decode.as_ref().unwrap().proposed_tokens, 0);
    assert_eq!(b_samp.usage.generated_tokens, 8);
    assert!(b_samp.decode.as_ref().unwrap().proposed_tokens > 0);
    assert_eq!(b_pen_img.text, want_pen_img.text);
    assert_eq!(b_pen_img.usage, want_pen_img.usage);
    assert!(b_pen_img.decode.as_ref().unwrap().proposed_tokens > 0);

    // Also verify `for_prompt` + per-lane `lane_draft_caps` (`max_new_tokens == 3 < 1 + 4`) cleanly.
    let Decoder::Causal(target_model) = &asst_provider.model else {
        panic!("expected CausalLm");
    };
    let asst_model = &asst_provider.gemma4_assistant.as_ref().unwrap().model;
    let prompt_p = tensor_to_i32_vec(
        &load_reference_tensors(target_model.device())["batch_pair.req1.input_ids"],
    );
    let emb_p = target_model
        .embed_input_ids(&input_ids(&prompt_p, target_model.device()).unwrap())
        .unwrap()
        .squeeze(0)
        .unwrap();
    let mut pen_gen_only = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 1.25,
        repetition_context: 16,
        presence_penalty: 1.5,
        presence_penalty_generated_only: true,
        ..Default::default()
    };
    let sampled_k = SamplingParams {
        temperature: 0.9,
        top_k: 4,
        top_p: 1.0,
        ..Default::default()
    };
    let cap_reqs = [
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: prompt_p.clone(),
                sampling: pen_gen_only,
                seed: Some(7),
                max_new_tokens: 3,
                stop_tokens: Vec::new(),
            },
            embeds: emb_p.clone(),
            block_ids: vec![-1i32; prompt_p.len()],
        },
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: prompt_p.clone(),
                sampling: sampled_k,
                seed: Some(8),
                max_new_tokens: 2,
                stop_tokens: Vec::new(),
            },
            embeds: emb_p.clone(),
            block_ids: vec![-1i32; prompt_p.len()],
        },
        EmbedsBatchRequest {
            request: BatchRequest {
                prompt_ids: prompt_p.clone(),
                sampling: sampled_k,
                seed: Some(9),
                max_new_tokens: 6,
                stop_tokens: Vec::new(),
            },
            embeds: emb_p,
            block_ids: vec![-1i32; prompt_p.len()],
        },
    ];
    let cancels = [CancelFlag::new(), CancelFlag::new(), CancelFlag::new()];
    let cap_out = crate::decode::generate_gemma4_speculative_batch(
        target_model,
        asst_model,
        &cap_reqs,
        &cancels,
        4,
        &mut |_, _| {},
    )
    .unwrap();
    assert_eq!(cap_out.batched.outputs[0].tokens.len(), 3);
    assert!(cap_out.speculative[0].proposed <= 2);
    assert_eq!(cap_out.batched.outputs[1].tokens.len(), 2);
    assert_eq!(cap_out.speculative[1].proposed, 0);
    assert_eq!(cap_out.batched.outputs[2].tokens.len(), 6);
    assert!(cap_out.speculative[2].proposed > 0);
    pen_gen_only = pen_gen_only.for_prompt(prompt_p.len());
    let plain_pen = crate::decode::generate(
        target_model,
        &prompt_p,
        &crate::decode::GenerationConfig {
            max_new_tokens: 3,
            sampling: pen_gen_only,
            seed: Some(7),
            stop_tokens: Vec::new(),
        },
        &CancelFlag::new(),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(cap_out.batched.outputs[0].tokens, plain_pen.tokens);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::tiny_31b_assistant_greedy_text_image_and_batch_match_plain"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_31b_assistant_sampled_preserves_target_distribution_and_auto_fallback() {
    let asst_dir = gemma4_testdata("tiny_31b_assistant");
    let tgt_dir = gemma4_testdata("tiny_31b");
    let plain_provider = load_tiny_31b();
    let asst_provider = load_tiny_31b_with_assistant();
    let dev = asst_provider.model.device();
    let Decoder::Causal(target) = &asst_provider.model else {
        panic!("expected CausalLm");
    };
    let asst = &asst_provider.gemma4_assistant.as_ref().unwrap().model;
    let refs_tgt = load_reference_tensors(dev);
    let prompt_ids = tensor_to_i32_vec(&refs_tgt["batch_pair.req1.input_ids"]);

    // 1. Exact rejection-sampling conservation theorem over target & assistant next-token dists.
    let mut cache = target.new_cache_for(prompt_ids.len() + 4, 1).unwrap();
    let out_t = target
        .forward_step(
            &mut cache,
            StepRequest::last(&prompt_ids)
                .as_prefill()
                .with_hidden(true),
        )
        .unwrap();
    let shared_kv = target.shared_kv(&cache).unwrap().unwrap();
    let first_logits = out_t
        .logits
        .reshape((1, target.config().vocab_size as usize))
        .unwrap();
    let params = SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        ..Default::default()
    };
    let target_dist =
        crate::primitives::sampler::shaped_candidates(&first_logits, &prompt_ids, &params, None)
            .unwrap();
    let cur_tok = target_dist[0].0;
    let step_in = crate::models::Gemma4Assistant::concat_step_inputs(
        &target.embed(&input_ids(&[cur_tok], dev).unwrap()).unwrap(),
        &out_t
            .hidden
            .unwrap()
            .narrow(1, prompt_ids.len() - 1, 1)
            .unwrap(),
    )
    .unwrap();
    let asst_out = asst
        .forward_step_embeds(&step_in, &[prompt_ids.len() as i32], &shared_kv, None)
        .unwrap();
    let next_cache_pos = prompt_ids.len() as i32;
    let out_t1 = target
        .forward_step(&mut cache, StepRequest::last(&[cur_tok]).with_hidden(true))
        .unwrap();
    assert_eq!(
        crate::primitives::decode_cache::DecodeCache::len(&cache),
        next_cache_pos + 1
    );
    let t1_logits = out_t1
        .logits
        .reshape((1, target.config().vocab_size as usize))
        .unwrap();
    let mut hist1 = prompt_ids.clone();
    hist1.push(cur_tok);
    let p_dist =
        crate::primitives::sampler::shaped_candidates(&t1_logits, &hist1, &params, None).unwrap();
    let a_logits = asst_out
        .logits
        .reshape((1, asst.config().vocab_size))
        .unwrap();
    let q_dist =
        crate::primitives::sampler::shaped_candidates(&a_logits, &hist1, &params, None).unwrap();

    let vocab = target.config().vocab_size as usize;
    let p_sum: f32 = p_dist.iter().map(|&(_, w)| w).sum();
    let q_sum: f32 = q_dist.iter().map(|&(_, w)| w).sum();
    let mut p_vec = vec![0.0f32; vocab];
    let mut q_vec = vec![0.0f32; vocab];
    for &(id, w) in &p_dist {
        p_vec[id as usize] = w / p_sum;
    }
    for &(id, w) in &q_dist {
        q_vec[id as usize] = w / q_sum;
    }
    let mut residual = vec![0.0f32; vocab];
    let mut p_reject = 0.0f32;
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
        assert!(
            (marginal - p_vec[i]).abs() < 1e-5,
            "marginal distribution skew at token {i}: got {marginal} vs {}",
            p_vec[i]
        );
    }

    // 2. Seeded Monte Carlo goodness-of-fit test on drafted/verified `tokens[1]` against exact
    //    target 2-step marginal (`P_target(t1 = v) = sum_{t0} P(t0 | hist1) P(t1 = v | hist1, t0)`).
    //    `tokens[1]` is emitted AFTER `Gemma4AssistantProposer::propose` + `accept_token`, never
    //    the prefill token `tokens[0]`.
    let mc_params = SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        top_k: 4,
        ..Default::default()
    };
    let p0_raw =
        crate::primitives::sampler::shaped_candidates(&t1_logits, &hist1, &mc_params, None)
            .unwrap();
    let p0_sum: f64 = p0_raw.iter().map(|&(_, w)| f64::from(w)).sum();
    let mut p1_exact = vec![0.0f64; vocab];
    for &(tok0, w0) in &p0_raw {
        let p0_i = f64::from(w0) / p0_sum;
        let mut seq_i = hist1.clone();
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
    let total_p1: f64 = p1_exact.iter().sum();
    assert!((total_p1 - 1.0).abs() < 1e-5, "p1_exact sum={total_p1}");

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
    assert!(
        expected_prob.len() >= 2,
        "need >= 2 grouped bins for chi-square, got {:?}",
        expected_prob
    );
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

    // Check sampled single-request `generate_speculative` starting from `hist1`.
    let prefix_with_cur = hist1.clone();
    let mut single_counts = vec![0usize; expected_prob.len()];
    let n_single = 240usize;
    for s in 0..n_single {
        let mut prop = crate::decode::Gemma4AssistantProposer::new(target, asst);
        let cfg = crate::decode::GenerationConfig {
            max_new_tokens: 4,
            sampling: mc_params,
            seed: Some(10_000 + s as u64),
            stop_tokens: Vec::new(),
        };
        let run = crate::decode::generate_speculative(
            target,
            &mut prop,
            crate::decode::SpeculativePrompt::Tokens(&prefix_with_cur),
            &cfg,
            4,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(run.output.tokens.len(), 4);
        assert!(
            run.stats.proposed > 0,
            "single-request sampled run must exercise assistant proposer"
        );
        let tok1 = run.output.tokens[1] as usize;
        assert!(tok1 < vocab);
        let bucket = token_to_bucket[tok1];
        assert_ne!(
            bucket,
            usize::MAX,
            "sampled token {tok1} had zero target prob"
        );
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
        "single-request sampled tokens[1] chi2={chi2_single} >= {crit}; counts={single_counts:?}, expected={expected_prob:?}"
    );

    // Check batched stochastic sampling (`generate_gemma4_speculative_batch`) on drafted/verified
    // `tokens[1]` over N=120 paired runs (240 draws).
    let prefix_t = input_ids(&prefix_with_cur, dev).unwrap();
    let prefix_emb = target.embed(&prefix_t).unwrap().squeeze(0).unwrap();
    let mut batch_counts = vec![0usize; expected_prob.len()];
    let n_pairs = 120usize;
    let dummy_cancels = [CancelFlag::new(), CancelFlag::new()];
    for pair_idx in 0..n_pairs {
        let b_reqs = [
            EmbedsBatchRequest {
                request: BatchRequest {
                    prompt_ids: prefix_with_cur.clone(),
                    sampling: mc_params,
                    seed: Some(20_000 + (pair_idx as u64) * 2),
                    max_new_tokens: 4,
                    stop_tokens: Vec::new(),
                },
                embeds: prefix_emb.clone(),
                block_ids: vec![-1i32; prefix_with_cur.len()],
            },
            EmbedsBatchRequest {
                request: BatchRequest {
                    prompt_ids: prefix_with_cur.clone(),
                    sampling: mc_params,
                    seed: Some(20_001 + (pair_idx as u64) * 2),
                    max_new_tokens: 4,
                    stop_tokens: Vec::new(),
                },
                embeds: prefix_emb.clone(),
                block_ids: vec![-1i32; prefix_with_cur.len()],
            },
        ];
        let b_out = crate::decode::generate_gemma4_speculative_batch(
            target,
            asst,
            &b_reqs,
            &dummy_cancels,
            4,
            &mut |_, _| {},
        )
        .unwrap();
        for (slot, o) in b_out.batched.outputs.iter().enumerate() {
            assert_eq!(o.tokens.len(), 4);
            assert!(
                b_out.speculative[slot].proposed > 0,
                "batched sampled slot {slot} must exercise assistant proposer"
            );
            let tok1 = o.tokens[1] as usize;
            assert!(tok1 < vocab);
            let bucket = token_to_bucket[tok1];
            assert_ne!(
                bucket,
                usize::MAX,
                "batched sampled token {tok1} had zero target prob"
            );
            batch_counts[bucket] += 1;
        }
    }
    let chi2_batch: f64 = (0..expected_prob.len())
        .map(|b| {
            let exp = ((n_pairs * 2) as f64) * expected_prob[b];
            let obs = batch_counts[b] as f64;
            (obs - exp).powi(2) / exp.max(1e-9)
        })
        .sum();
    assert!(
        chi2_batch < crit,
        "batched sampled tokens[1] chi2={chi2_batch} >= {crit}; counts={batch_counts:?}, expected={expected_prob:?}"
    );

    let mut sampled_req = TextLlmRequest {
        messages: vec![Message {
            role: Role::User,
            content: vec![Content::text("Count carefully")],
            thinking: None,
            tool_calls: Vec::new(),
        }],
        sampling: Sampling {
            temperature: 0.9,
            top_p: 1.0,
            ..Sampling::greedy()
        },
        max_new_tokens: 4,
        seed: Some(1),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Auto),
        ..Default::default()
    };
    let mut batch_draws_ok = 0usize;
    for s in 0..4usize {
        sampled_req.seed = Some(500 + s as u64 * 2);
        let mut req_b = sampled_req.clone();
        req_b.messages = vec![Message {
            role: Role::User,
            content: vec![Content::text("Short")],
            thinking: None,
            tool_calls: Vec::new(),
        }];
        req_b.seed = Some(501 + s as u64 * 2);
        let res = asst_provider.generate_batch(&[sampled_req.clone(), req_b], &mut |_, _| {});
        for r in res {
            let out = r.unwrap();
            assert_eq!(out.usage.generated_tokens, 4);
            assert_eq!(
                out.decode.as_ref().unwrap().proposer,
                ProposerKind::DraftModel
            );
            assert!(out.decode.as_ref().unwrap().proposed_tokens > 0);
            batch_draws_ok += 1;
        }
    }
    assert_eq!(batch_draws_ok, 8);

    // 3. AC2 + E9: `speculative: auto` without draft, mismatched draft, & OOM fallback.
    let probe_req = greedy_request(vec![Content::text("Hello")], 6);
    let plain_res = plain_provider.generate(&probe_req, &mut |_| {}).unwrap();
    let mut auto_no_draft = probe_req.clone();
    auto_no_draft.speculative = Some(Speculative::Auto);
    let no_draft_res = plain_provider
        .generate(&auto_no_draft, &mut |_| {})
        .unwrap();
    assert_eq!(no_draft_res.text, plain_res.text);
    assert_ne!(
        no_draft_res.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );

    // Incompatible assistant in tempdir -> target loads safely without assistant and serves auto!
    let bad_asst = tempfile::tempdir().unwrap();
    let mut bad_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(asst_dir.join("config.json")).unwrap())
            .unwrap();
    bad_cfg["backbone_hidden_size"] = serde_json::json!(999);
    std::fs::write(bad_asst.path().join("config.json"), bad_cfg.to_string()).unwrap();
    std::fs::copy(
        asst_dir.join("model.safetensors"),
        bad_asst.path().join("model.safetensors"),
    )
    .unwrap();
    let refused_asst_provider =
        LlamaProvider::load(&spec_with_draft(&tgt_dir, bad_asst.path())).unwrap();
    assert!(refused_asst_provider.gemma4_assistant.is_none());
    assert!(
        !refused_asst_provider.load_record().fallbacks.is_empty(),
        "incompatible assistant refusal should be logged"
    );
    let fallback_out = refused_asst_provider
        .generate(&auto_no_draft, &mut |_| {})
        .unwrap();
    assert_eq!(fallback_out.text, plain_res.text);

    // E9 neutrality: target copy with huihui-like metadata loads and accepts assistant identically.
    let h_tgt = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(&tgt_dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), h_tgt.path().join(entry.file_name())).unwrap();
        }
    }
    let mut h_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(h_tgt.path().join("config.json")).unwrap())
            .unwrap();
    h_cfg["_name_or_path"] = serde_json::json!("huihui-ai/gemma-4-31B-it-abliterated");
    std::fs::write(h_tgt.path().join("config.json"), h_cfg.to_string()).unwrap();
    let huihui_provider = LlamaProvider::load(&spec_with_draft(h_tgt.path(), &asst_dir)).unwrap();
    assert!(huihui_provider.gemma4_assistant.is_some());
    let huihui_out = huihui_provider
        .generate(&auto_no_draft, &mut |_| {})
        .unwrap();
    assert_eq!(huihui_out.text, plain_res.text);
    assert_eq!(
        huihui_out.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );

    // OOM fallback: tight MemoryOverride forces request withdrawal of DraftModel under Speculative::Auto,
    // both on single requests and batched Gemma 4 runs.
    let rendered_prompt_len = asst_provider
        .render_request_with_segments(&auto_no_draft, &auto_no_draft.messages)
        .unwrap()
        .1
        .len();
    let fallback_req_bytes = asst_provider
        .request_bytes(
            DecodeRoute::Engine {
                proposer: ProposerKind::PromptLookup,
                drafts: 4,
            },
            rendered_prompt_len,
            6,
            0,
        )
        .unwrap();
    let draft_req_bytes = asst_provider
        .request_bytes(
            DecodeRoute::Engine {
                proposer: ProposerKind::DraftModel,
                drafts: 4,
            },
            rendered_prompt_len,
            6,
            0,
        )
        .unwrap();
    assert!(draft_req_bytes > fallback_req_bytes);
    {
        let _tight = MemoryOverride::set(fallback_req_bytes);
        let oom_fallback = asst_provider.generate(&auto_no_draft, &mut |_| {}).unwrap();
        assert_eq!(oom_fallback.text, plain_res.text);
        let rep = oom_fallback.decode.as_ref().unwrap();
        assert_ne!(rep.proposer, ProposerKind::DraftModel);
        assert!(
            rep.fallbacks
                .iter()
                .any(|f| f == core_llm::AUTO_DRAFT_MODEL_NOT_ADMITTED),
            "{:?}",
            rep.fallbacks
        );
    }
    let plain_batch_bytes = asst_provider
        .gemma4_batch_required_bytes(
            target,
            &[
                (rendered_prompt_len, 6, false),
                (rendered_prompt_len, 6, false),
            ],
            0,
        )
        .unwrap();
    {
        let _tight_batch = MemoryOverride::set(plain_batch_bytes);
        let batch_oom =
            asst_provider.generate_batch(&[auto_no_draft.clone(), auto_no_draft], &mut |_, _| {});
        assert_eq!(batch_oom.len(), 2);
        for item in batch_oom {
            let out = item.unwrap();
            assert_eq!(out.text, plain_res.text);
            let rep = out.decode.as_ref().unwrap();
            assert_ne!(rep.proposer, ProposerKind::DraftModel);
            assert!(
                rep.fallbacks
                    .iter()
                    .any(|f| f == core_llm::AUTO_DRAFT_MODEL_NOT_ADMITTED),
                "{:?}",
                rep.fallbacks
            );
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::tiny_31b_assistant_sampled_preserves_target_distribution_and_auto_fallback"
    );
}

#[test]
fn gemma4_31b_dflash2_load_pricing_and_dual_draft_auto_policy() {
    use core_llm::{
        gemma4_31b_preferred_proposer, resolve_auto_candidates, AutoCandidateContext,
        BlockDraftConfig, BlockDraftFamily, BlockDraftFormat, DecodeBackend, LoadSpec,
        ProposerCapabilities, ProposerKind, Quantize, ResidentQuantization, SpeculativeProposer,
        TextLlmCapabilities,
    };

    let tiny_dflash2 = gemma4_testdata("tiny_31b_dflash2");
    assert_eq!(
        BlockDraftFormat::of_dir(&tiny_dflash2),
        Some(BlockDraftFormat::DFlash2)
    );
    let cfg = BlockDraftConfig::read(&tiny_dflash2).unwrap();
    assert_eq!(cfg.verifier_family, Some(BlockDraftFamily::Gemma4));
    assert_eq!(cfg.target_layer_ids, vec![0, 2, 4]);
    assert_eq!(cfg.mask_token_id, 4);

    // Pricing on both CPU and CUDA: on real RedHat 31B dims (hidden=5376, multiple of Q4_K block
    // size 256), Q8 strictly exceeds Q4 and shadow lm_head adds priced bytes on top; on tiny_31b
    // (hidden=64, below Q4_K's 256-elem superblock), Q4 safely falls back to Q8_0 (Q8 >= Q4) and
    // shadow lm_head still adds priced bytes.
    let real_tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        real_tmp.path().join("config.json"),
        include_str!("../../../../testdata/gemma4/redhat_31b_dflash2_config.json"),
    )
    .unwrap();
    let real_q8_spec = LoadSpec::dense(real_tmp.path().to_string_lossy().into_owned());
    let real_q4_spec = real_q8_spec.clone().with_draft_quantize(Quantize::Q4);
    let real_shadow_spec = real_q8_spec
        .clone()
        .with_draft_lm_head_quantize(Quantize::Q8);

    let tiny_q8_spec = LoadSpec::dense(tiny_dflash2.to_string_lossy().into_owned());
    let tiny_q4_spec = tiny_q8_spec.clone().with_draft_quantize(Quantize::Q4);
    let tiny_shadow_spec = tiny_q8_spec
        .clone()
        .with_draft_lm_head_quantize(Quantize::Q8);
    for cuda in [false, true] {
        let r_q8 = block_draft_load_estimate(&real_q8_spec, cuda)
            .expect("real dflash2 format detected")
            .unwrap();
        let r_q4 = block_draft_load_estimate(&real_q4_spec, cuda)
            .expect("real dflash2 format detected")
            .unwrap();
        let r_shadow = block_draft_load_estimate(&real_shadow_spec, cuda)
            .expect("real dflash2 format detected")
            .unwrap();
        if cuda {
            let r_q8_dev = r_q8.device_required_bytes.unwrap();
            let r_q4_dev = r_q4.device_required_bytes.unwrap();
            let r_shadow_dev = r_shadow.device_required_bytes.unwrap();
            assert!(
                r_q8_dev > r_q4_dev,
                "real 31B CUDA: Q8 device {r_q8_dev} should strictly exceed Q4 {r_q4_dev}"
            );
            assert!(
                r_shadow_dev > r_q8_dev,
                "real 31B CUDA: shadow device {r_shadow_dev} should exceed base {r_q8_dev}"
            );
            assert!(
                r_shadow.host_required_bytes > r_q8.host_required_bytes,
                "real 31B CUDA: shadow host {} should price aligned staging buffer over base {}",
                r_shadow.host_required_bytes,
                r_q8.host_required_bytes
            );
        } else {
            assert!(
                r_q8.host_required_bytes > r_q4.host_required_bytes,
                "real 31B CPU: Q8 host {} should strictly exceed Q4 {}",
                r_q8.host_required_bytes,
                r_q4.host_required_bytes
            );
            assert!(
                r_shadow.host_required_bytes > r_q8.host_required_bytes,
                "real 31B CPU: shadow host {} should exceed base {}",
                r_shadow.host_required_bytes,
                r_q8.host_required_bytes
            );
        }

        let e_q8 = block_draft_load_estimate(&tiny_q8_spec, cuda)
            .expect("dflash2 format detected")
            .unwrap();
        let e_q4 = block_draft_load_estimate(&tiny_q4_spec, cuda)
            .expect("dflash2 format detected")
            .unwrap();
        let e_shadow = block_draft_load_estimate(&tiny_shadow_spec, cuda)
            .expect("dflash2 format detected")
            .unwrap();
        assert!(e_q8.payload_bytes > 0);
        if cuda {
            let d_q8 = e_q8.device_required_bytes.unwrap();
            let d_q4 = e_q4.device_required_bytes.unwrap();
            let d_shadow = e_shadow.device_required_bytes.unwrap();
            assert!(
                d_q8 > d_q4,
                "tiny CUDA: Q8 device {d_q8} should exceed Q4 {d_q4}"
            );
            assert!(
                d_shadow > d_q8,
                "tiny CUDA: shadow device {d_shadow} should exceed base {d_q8}"
            );
        } else {
            assert!(
                e_q8.host_required_bytes > e_q4.host_required_bytes,
                "tiny CPU: Q8 host {} should exceed Q4 {}",
                e_q8.host_required_bytes,
                e_q4.host_required_bytes
            );
            assert!(
                e_shadow.host_required_bytes > e_q8.host_required_bytes,
                "tiny CPU: shadow host {} should exceed base {}",
                e_shadow.host_required_bytes,
                e_q8.host_required_bytes
            );
        }
    }

    // Dual-draft `LoadSpec` preserves both `draft_source` (assistant) and `block_draft_source` (DFlash2).
    let dual = LoadSpec::dense("target")
        .with_draft("assistant")
        .with_block_draft("dflash2");
    assert_eq!(dual.draft_source.as_deref(), Some("assistant"));
    assert_eq!(dual.block_draft_source.as_deref(), Some("dflash2"));

    // SW-7413 Finding #2: CUDA load admission must include `block_draft_source` in `hidden_steps`
    // even when `draft_source` is `None`, pricing CUDA graph param cache for hidden-step shapes.
    let tiny_31b = gemma4_testdata("tiny_31b");
    let plain_cuda_est =
        LlamaProvider::load_memory_estimate(&LoadSpec::dense(tiny_31b.to_string_lossy()), true)
            .unwrap();
    let via_block_draft_est = LlamaProvider::load_memory_estimate(
        &LoadSpec::dense(tiny_31b.to_string_lossy())
            .with_block_draft(tiny_dflash2.to_string_lossy().into_owned()),
        true,
    )
    .unwrap();
    let via_draft_est = LlamaProvider::load_memory_estimate(
        &LoadSpec::dense(tiny_31b.to_string_lossy())
            .with_draft(tiny_dflash2.to_string_lossy().into_owned()),
        true,
    )
    .unwrap();
    assert_eq!(
        via_block_draft_est.graph_param_cache_bytes, via_draft_est.graph_param_cache_bytes,
        "`block_draft_source` must price the same CUDA graph hidden-step param cache as `draft_source`"
    );
    if core_llm::defaults::CANDLE_CUDA.cuda_graphs {
        assert!(
            via_block_draft_est.graph_param_cache_bytes > plain_cuda_est.graph_param_cache_bytes,
            "CUDA load with `block_draft_source` ({}) must price hidden-step graphs above plain ({})",
            via_block_draft_est.graph_param_cache_bytes,
            plain_cuda_est.graph_param_cache_bytes
        );
    }

    // Preference table across Candle CUDA & Candle CPU tiers + automatic fallback when withheld.
    let caps = TextLlmCapabilities {
        speculative: vec![
            ProposerCapabilities {
                proposer: SpeculativeProposer::DraftModel,
                max_depth: 4,
                recommended_depth: 4,
            },
            ProposerCapabilities {
                proposer: SpeculativeProposer::BlockDraft,
                max_depth: 7,
                recommended_depth: 7,
            },
            ProposerCapabilities {
                proposer: SpeculativeProposer::PromptLookup,
                max_depth: 4,
                recommended_depth: 4,
            },
        ],
        ..Default::default()
    };
    assert_eq!(
        gemma4_31b_preferred_proposer(DecodeBackend::CandleCuda, ResidentQuantization::Dense),
        SpeculativeProposer::DraftModel
    );
    assert_eq!(
        gemma4_31b_preferred_proposer(DecodeBackend::CandleCuda, ResidentQuantization::Bits(8)),
        SpeculativeProposer::DraftModel
    );
    assert_eq!(
        gemma4_31b_preferred_proposer(DecodeBackend::CandleCuda, ResidentQuantization::Bits(4)),
        SpeculativeProposer::DraftModel
    );
    assert_eq!(
        gemma4_31b_preferred_proposer(DecodeBackend::CandleCpu, ResidentQuantization::Dense),
        SpeculativeProposer::DraftModel
    );

    let prefer_block = resolve_auto_candidates(
        &caps,
        AutoCandidateContext {
            auto_prefers_block_draft: true,
            auto_prefers_draft_model: false,
            prompt_tokens: 32,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert_eq!(prefer_block.primary().proposer, ProposerKind::BlockDraft);

    // Withholding BlockDraft on a BlockDraft-preferred tier falls back cleanly to DraftModel.
    let block_withheld = resolve_auto_candidates(
        &caps,
        AutoCandidateContext {
            auto_prefers_block_draft: false,
            auto_prefers_draft_model: false,
            block_draft_withheld: true,
            prompt_tokens: 32,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert_eq!(block_withheld.primary().proposer, ProposerKind::DraftModel);

    // CUDA BF16/Q8/Q4 and CPU prefer DraftModel, falling back to BlockDraft when DraftModel is withheld.
    let draft_plan = resolve_auto_candidates(
        &caps,
        AutoCandidateContext {
            auto_prefers_block_draft: false,
            auto_prefers_draft_model: true,
            prompt_tokens: 32,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert_eq!(draft_plan.primary().proposer, ProposerKind::DraftModel);
    let draft_withheld = resolve_auto_candidates(
        &caps,
        AutoCandidateContext {
            auto_prefers_block_draft: false,
            auto_prefers_draft_model: false,
            draft_model_withheld: true,
            prompt_tokens: 32,
            max_new_tokens: 32,
            ..Default::default()
        },
    );
    assert_eq!(draft_withheld.primary().proposer, ProposerKind::BlockDraft);
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_31b_dflash2_forward_parity_and_greedy_text_image_match_plain() {
    use crate::models::block_draft::{BlockDraft, DraftSource, TargetHead};

    let tgt_dir = gemma4_testdata("tiny_31b");
    let df_dir = gemma4_testdata("tiny_31b_dflash2");
    let plain_provider = load_tiny_31b();
    let dev = plain_provider.model.device().clone();
    let is_cuda = dev.is_cuda();
    let Decoder::Causal(target) = &plain_provider.model else {
        panic!("expected CausalLm");
    };
    let vis = plain_provider
        .gemma4_vision
        .as_ref()
        .expect("Gemma 4 31B vision tower must load");

    // 1. Exact numerical DFlash2 forward parity against `tiny_31b_dflash2_reference.safetensors`:
    //    confirms 1-based->0-based target layer outputs, raw unscaled `embed_raw`, and unsoftcapped
    //    `lm_head_raw` on BOTH Candle CPU (F32) and Candle CUDA (BF16).
    let df_cfg = core_llm::BlockDraftConfig::read(&df_dir).unwrap();
    let mismatches = df_cfg.mismatches(&core_llm::BlockDraftTarget {
        family: plain_provider.model.block_draft_family(),
        hidden_size: target.config().hidden_size as usize,
        num_layers: target.config().num_layers,
        vocab_size: target.config().vocab_size as usize,
        tokenizer_vocab: plain_provider.tokenizer.vocab_size(),
    });
    assert!(
        mismatches.is_empty(),
        "unexpected mismatches: {mismatches:?}"
    );
    let df_source = DraftSource::open(&df_dir).unwrap();
    let dense_draft = BlockDraft::from_source(
        &df_source,
        df_cfg.clone(),
        None,
        &dev,
        target.compute_dtype(),
    )
    .unwrap();

    let refs_tgt = load_reference_tensors(&dev);
    let refs_df = candle_core::safetensors::load(
        gemma4_testdata("tiny_31b_dflash2_reference.safetensors"),
        &dev,
    )
    .unwrap();
    let meta_df: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(gemma4_testdata("tiny_31b_dflash2_meta.json")).unwrap(),
    )
    .unwrap();

    let prompt_ids = tensor_to_i32_vec(&refs_tgt["vision_non_square.input_ids"]);
    let vis_tokens = vis.tokens();
    let image_token_id = vis_tokens.image_token_id.unwrap();
    let vis_out = vis
        .forward_tower(
            &refs_tgt["vision_non_square.pixel_values"],
            &refs_tgt["vision_non_square.image_position_ids"],
        )
        .unwrap();
    let projected = vis.project_features(&vis_out).unwrap();
    let embeds = splice_embeddings(target, &prompt_ids, &projected, image_token_id);
    let block_ids = gemma4_vision_block_ids(&prompt_ids, image_token_id, vis_tokens.video_token_id);
    let sliding_mask = target
        .gemma4_sliding_mask(&[&block_ids], &[0], prompt_ids.len())
        .unwrap();

    let mut step_cache = target.new_cache_for(prompt_ids.len() + 16, 0).unwrap();
    let kept = df_cfg.context_rows().unwrap();
    let (_prefill_logits, taps) = target
        .step_prefill_from_embeds_vision_tapped(
            &embeds,
            &mut step_cache,
            sliding_mask.as_ref(),
            &df_cfg.target_layer_ids,
            Some(kept),
        )
        .unwrap();
    let ref_taps_full = &refs_df["taps"];
    let seq_len = prompt_ids.len();
    let ref_taps_tail = ref_taps_full
        .narrow(0, seq_len - kept, kept)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let taps_diff = max_abs_diff(&taps, &ref_taps_tail);
    assert!(
        taps_diff < if is_cuda { 1.5 } else { 1e-3 },
        "dflash2 taps diff={taps_diff}"
    );

    let ctx_proj = dense_draft.test_project_context(&taps).unwrap();
    let ref_ctx_tail = refs_df["context"]
        .narrow(0, seq_len - kept, kept)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let ctx_diff = max_abs_diff(&ctx_proj, &ref_ctx_tail);
    assert!(
        ctx_diff < if is_cuda { 0.5 } else { 1e-3 },
        "dflash2 context diff={ctx_diff}"
    );

    // Feed reference tail taps at exact position `seq_len - kept` to isolate draft parity.
    let mut df_ctx = dense_draft.new_context((seq_len - kept) as i32);
    dense_draft
        .append_context(&mut df_ctx, &ref_taps_tail)
        .unwrap();

    let block_ids_in = tensor_to_i32_vec(&refs_df["block_ids"]);
    let anchor = block_ids_in[0];
    let block_t = input_ids(&block_ids_in, &dev).unwrap();
    let raw_embeds = target.embed_raw(&block_t).unwrap();
    let embed_diff = max_abs_diff(&raw_embeds.squeeze(0).unwrap(), &refs_df["block_embeds"]);
    assert!(
        embed_diff < if is_cuda { 0.05 } else { 1e-5 },
        "raw embed_tokens diff={embed_diff}"
    );
    let draft_rows = dense_draft
        .test_dflash2_block_rows(&df_ctx, &raw_embeds)
        .unwrap();
    let n_rows = block_ids_in.len() - 1;
    let ref_block_rows = refs_df["block"].narrow(0, 1, n_rows).unwrap();
    let block_diff = max_abs_diff(&draft_rows, &ref_block_rows);
    assert!(
        block_diff < if is_cuda { 0.35 } else { 1e-3 },
        "dflash2 block diff={block_diff}"
    );

    // Raw unsoftcapped LM head matches `unary_logits`.
    let unary_logits = TargetHead::logits(target, &draft_rows).unwrap();
    let unary_diff = max_abs_diff(&unary_logits, &refs_df["unary_logits"]);
    assert!(
        unary_diff < if is_cuda { 0.35 } else { 1e-3 },
        "dflash2 unary_logits diff={unary_diff}"
    );

    // Sensitivity check: mistakenly scaling `embed_tokens` by `sqrt(hidden_size)` breaks logits!
    let scaled_embeds = target.embed(&block_t).unwrap();
    let scaled_rows = dense_draft
        .test_dflash2_block_rows(&df_ctx, &scaled_embeds)
        .unwrap();
    let scaled_unary = TargetHead::logits(target, &scaled_rows).unwrap();
    let scaled_diff = max_abs_diff(&scaled_unary, &refs_df["unary_logits"]);
    assert!(
        scaled_diff > 1.0,
        "expected large error when scaling embeddings by sqrt(hidden_size), got {scaled_diff}"
    );

    let (cand_rows, scores_flat) = dense_draft
        .propose(&df_ctx, &raw_embeds, n_rows, anchor, target)
        .unwrap();
    let ref_cand: Vec<Vec<i32>> = refs_df["candidates"]
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec2::<i64>()
        .unwrap()
        .into_iter()
        .map(|row| row.into_iter().map(|v| v as i32).collect())
        .collect();
    let ref_scores = refs_df["scores"]
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let k = df_cfg.head_topk;
    let mut scores_diff = 0.0f32;
    for row in 0..n_rows {
        let mut got_sorted = cand_rows[row].clone();
        let mut ref_sorted = ref_cand[row].clone();
        got_sorted.sort_unstable();
        ref_sorted.sort_unstable();
        assert_eq!(got_sorted, ref_sorted, "row {row} candidate set mismatch");
        let col = |r: usize, id: i32| {
            ref_cand[r]
                .iter()
                .position(|&x| x == id)
                .unwrap_or_else(|| panic!("row {r}: cand {id} missing from {:?}", ref_cand[r]))
        };
        for from in 0..k {
            let their_from = if row == 0 {
                from
            } else {
                col(row - 1, cand_rows[row - 1][from])
            };
            for to in 0..k {
                let their_to = col(row, cand_rows[row][to]);
                let got = scores_flat[(row * k + from) * k + to];
                let want = ref_scores[(row * k + their_from) * k + their_to];
                scores_diff = scores_diff.max((got - want).abs());
            }
        }
    }
    assert!(
        scores_diff < if is_cuda { 0.5 } else { 2e-3 },
        "dflash2 scores diff={scores_diff}"
    );

    let want_path: Vec<i32> = meta_df["path"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let anchor_t = Tensor::new(&[anchor as u32], &dev).unwrap();
    let device_path: Vec<i32> = dense_draft
        .propose_device(&df_ctx, &raw_embeds, n_rows, &anchor_t, anchor, target)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<u32>()
        .unwrap()
        .into_iter()
        .map(|v| v as i32)
        .collect();
    let mut host_path = Vec::with_capacity(n_rows);
    let mut prev_col = 0usize;
    for (row, cands) in cand_rows.iter().enumerate().take(n_rows) {
        let base = (row * k + prev_col) * k;
        let best_col = (0..k)
            .max_by(|&a, &b| scores_flat[base + a].total_cmp(&scores_flat[base + b]))
            .unwrap();
        host_path.push(cands[best_col]);
        prev_col = best_col;
    }
    assert_eq!(
        device_path, host_path,
        "dflash2 device vs host path mismatch"
    );
    if !is_cuda {
        assert_eq!(device_path, want_path, "dflash2 greedy path mismatch");
    }

    // 2. End-to-end TextLlm::generate (greedy text + non-square image + warm prefix cache)
    //    matches plain decode identically with `proposed_tokens > 0`.
    let df_spec = spec_at(&tgt_dir, None).with_block_draft(df_dir.to_string_lossy().into_owned());
    let df_provider = LlamaProvider::load(&df_spec).unwrap();
    let lr = df_provider.load_report().unwrap();
    assert!(
        lr.block_draft.as_ref().is_some_and(|d| d.refusal.is_none()),
        "DFlash2 block_draft must load cleanly: {lr:?}"
    );
    assert!(df_provider
        .descriptor()
        .capabilities
        .speculative
        .iter()
        .any(|c| c.proposer == SpeculativeProposer::BlockDraft));

    // Keep total turn-1 tokens (47 prompt + 14 generated = 61 <= 63 = sliding_window - 1) inside
    // `tiny_31b_dflash2`'s sliding window so the co-cached `PrefixEntry::Kv` DFlash2 snapshot
    // retains all rows from position 0 and restores `Some(...)` on the warm turn-2 prefix hit.
    let text_plain_req = greedy_request(vec![Content::text("Tag scene.")], 14);
    let mut text_df_req = text_plain_req.clone();
    text_df_req.speculative = Some(Speculative::Proposer {
        proposer: SpeculativeProposer::BlockDraft,
        depth: 7,
    });
    let out_txt_plain = plain_provider
        .generate(&text_plain_req, &mut |_| {})
        .unwrap();
    let out_txt_df = df_provider.generate(&text_df_req, &mut |_| {}).unwrap();
    assert_eq!(out_txt_df.text, out_txt_plain.text);
    assert_eq!(out_txt_df.usage, out_txt_plain.usage);
    let rep_txt = out_txt_df.decode.as_ref().unwrap();
    assert_eq!(rep_txt.proposer, ProposerKind::BlockDraft);
    assert!(rep_txt.proposed_tokens > 0);

    // Warm prefix-cache hit on turn 2 restores co-cached `PrefixEntry::Kv` block_draft snapshot
    // and preserves greedy text parity.
    let rendered_prompt = df_provider
        .render_request_with_segments(&text_df_req, &text_df_req.messages)
        .unwrap()
        .1;
    let probe_id = df_provider.block_draft.as_ref().unwrap().model.identity();
    {
        let Decoder::Causal(ref lm) = df_provider.model else {
            panic!("expected CausalLm");
        };
        let mut probe_step = lm.new_cache_for(rendered_prompt.len() + 4, 0).unwrap();
        let restored = df_provider
            .prefix_cache()
            .restore_with_diagnostic_for_adapter_with_draft(
                None,
                &mut probe_step,
                &rendered_prompt,
                false,
                Some(probe_id),
            )
            .unwrap()
            .restored
            .expect("turn 1 must populate prefix cache");
        assert!(restored.reused > 0, "expected non-zero prefix hit");
        let bd_snap = restored
            .block_draft
            .expect("PrefixEntry::Kv must restore co-cached DFlash2 snapshot on warm turn");
        assert_eq!(bd_snap.next_position(), restored.reused as i32);
        assert_eq!(bd_snap.rows(), restored.reused);
    }
    let out_txt_warm = df_provider.generate(&text_df_req, &mut |_| {}).unwrap();
    assert_eq!(out_txt_warm.text, out_txt_plain.text);
    let warm_rep = out_txt_warm.decode.as_ref().unwrap();
    assert_eq!(warm_rep.proposer, ProposerKind::BlockDraft);
    assert!(
        warm_rep.prefix_hit_tokens > 0 && warm_rep.prefix_cache.path == "hit",
        "warm turn must hit prefix cache: {warm_rep:?}"
    );

    // Non-square image greedy parity under DFlash2.
    let img = tensor_to_image_ref(&refs_tgt["vision_non_square.raw_rgb"]);
    let img_plain_req = TextLlmRequest {
        image_soft_token_budget: Some(ImageSoftTokenBudget::B70),
        ..greedy_request(
            vec![
                Content::text("Tag "),
                Content::Image(img.clone()),
                Content::text("!"),
            ],
            12,
        )
    };
    let mut img_df_req = img_plain_req.clone();
    img_df_req.speculative = Some(Speculative::Proposer {
        proposer: SpeculativeProposer::BlockDraft,
        depth: 7,
    });
    let out_img_plain = plain_provider
        .generate(&img_plain_req, &mut |_| {})
        .unwrap();
    let out_img_df = df_provider.generate(&img_df_req, &mut |_| {}).unwrap();
    assert_eq!(out_img_df.text, out_img_plain.text);
    assert_eq!(out_img_df.usage, out_img_plain.usage);
    let rep_img = out_img_df.decode.as_ref().unwrap();
    assert_eq!(rep_img.proposer, ProposerKind::BlockDraft);
    assert!(rep_img.proposed_tokens > 0);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::tiny_31b_dflash2_forward_parity_and_greedy_text_image_match_plain"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_31b_dflash2_sampled_distribution_and_dual_draft_auto_selection() {
    use core_llm::{DecodeBackend, ResidentQuantization};

    let tgt_dir = gemma4_testdata("tiny_31b");
    let asst_dir = gemma4_testdata("tiny_31b_assistant");
    let df_dir = gemma4_testdata("tiny_31b_dflash2");

    // 1. Sampled distribution preservation on drafted/verified `tokens[1]` (NOT prefill `tokens[0]`)
    //    via Pearson chi-square against the exact 2-step target marginal.
    let df_spec = spec_at(&tgt_dir, None).with_block_draft(df_dir.to_string_lossy().into_owned());
    let df_provider = LlamaProvider::load(&df_spec).unwrap();
    let dev = df_provider.model.device().clone();
    let is_cuda = dev.is_cuda();
    let Decoder::Causal(target) = &df_provider.model else {
        panic!("expected CausalLm");
    };
    let block_draft = &df_provider.block_draft.as_ref().unwrap().model;
    let refs_tgt = load_reference_tensors(&dev);
    let prompt_ids = tensor_to_i32_vec(&refs_tgt["batch_pair.req1.input_ids"]);
    let vocab = target.config().vocab_size as usize;

    let mc_params = SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        top_k: 4,
        ..Default::default()
    };
    let mut cache0 = target.new_cache_for(prompt_ids.len() + 2, 1).unwrap();
    let out0 = target
        .forward_step(&mut cache0, StepRequest::last(&prompt_ids).as_prefill())
        .unwrap();
    let p0_raw = crate::primitives::sampler::shaped_candidates(
        &out0.logits.reshape((1, vocab)).unwrap(),
        &prompt_ids,
        &mc_params,
        None,
    )
    .unwrap();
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
        let p1_cond = crate::primitives::sampler::shaped_candidates(
            &b_out.logits.reshape((1, vocab)).unwrap(),
            &seq_i,
            &mc_params,
            None,
        )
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

    let tapped = crate::decode::TappedCausalLm::for_draft(target, block_draft);
    let mut counts = vec![0usize; expected_prob.len()];
    let n_draws = 200usize;
    for s in 0..n_draws {
        let mut prop = crate::decode::BlockDraftProposer::for_causal(block_draft, target);
        let cfg = crate::decode::GenerationConfig {
            max_new_tokens: 4,
            sampling: mc_params,
            seed: Some(30_000 + s as u64),
            stop_tokens: Vec::new(),
        };
        let run = crate::decode::generate_speculative(
            &tapped,
            &mut prop,
            crate::decode::SpeculativePrompt::Tokens(&prompt_ids),
            &cfg,
            4,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(run.output.tokens.len(), 4);
        assert!(
            run.stats.proposed > 0,
            "sampled DFlash2 run must exercise block draft proposer"
        );
        let tok1 = run.output.tokens[1] as usize;
        let bucket = token_to_bucket[tok1];
        assert_ne!(
            bucket,
            usize::MAX,
            "sampled tok1 {tok1} had zero target prob"
        );
        counts[bucket] += 1;
    }
    let chi2: f64 = (0..expected_prob.len())
        .map(|b| {
            let exp = (n_draws as f64) * expected_prob[b];
            let obs = counts[b] as f64;
            (obs - exp).powi(2) / exp.max(1e-9)
        })
        .sum();
    assert!(
        chi2 < crit,
        "DFlash2 sampled tokens[1] chi2={chi2} >= {crit}; counts={counts:?}, expected={expected_prob:?}"
    );

    // 2. Dual-draft `Speculative::Auto` selection (AC2 + E9):
    //    - Both drafts loaded -> picks `gemma4_31b_preferred_proposer(backend, Dense)`
    //    - Explicit `BlockDraft` and `DraftModel` overrides both work on the same provider
    //    - Single-draft installs (only DFlash2, only Assistant) pick their installed draft under Auto
    //    - E9 neutrality: huihui-ai metadata copy behaves identically
    //    - Tight `MemoryOverride` withdraws preferred draft cleanly under Auto
    let dual_spec = spec_at(&tgt_dir, None)
        .with_draft(asst_dir.to_string_lossy().into_owned())
        .with_block_draft(df_dir.to_string_lossy().into_owned());
    let dual_provider = LlamaProvider::load(&dual_spec).unwrap();
    let dual_lr = dual_provider.load_report().unwrap();
    assert!(dual_lr.draft.as_ref().is_some_and(|d| d.refusal.is_none()));
    assert!(dual_lr
        .block_draft
        .as_ref()
        .is_some_and(|d| d.refusal.is_none()));

    let probe_off = greedy_request(vec![Content::text("Compare dense and sparse layers.")], 10);
    let mut probe_auto = probe_off.clone();
    probe_auto.speculative = Some(Speculative::Auto);
    let mut probe_block = probe_off.clone();
    probe_block.speculative = Some(Speculative::Proposer {
        proposer: SpeculativeProposer::BlockDraft,
        depth: 7,
    });
    let mut probe_asst = probe_off.clone();
    probe_asst.speculative = Some(Speculative::Proposer {
        proposer: SpeculativeProposer::DraftModel,
        depth: 4,
    });

    let plain_out = dual_provider.generate(&probe_off, &mut |_| {}).unwrap();
    let expected_dual: ProposerKind = core_llm::gemma4_31b_preferred_proposer(
        if is_cuda {
            DecodeBackend::CandleCuda
        } else {
            DecodeBackend::CandleCpu
        },
        ResidentQuantization::Dense,
    )
    .into();

    let auto_out = dual_provider.generate(&probe_auto, &mut |_| {}).unwrap();
    assert_eq!(auto_out.text, plain_out.text);
    assert_eq!(auto_out.decode.as_ref().unwrap().proposer, expected_dual);
    assert!(auto_out.decode.as_ref().unwrap().proposed_tokens > 0);

    let explicit_block = dual_provider.generate(&probe_block, &mut |_| {}).unwrap();
    assert_eq!(explicit_block.text, plain_out.text);
    assert_eq!(
        explicit_block.decode.as_ref().unwrap().proposer,
        ProposerKind::BlockDraft
    );
    assert!(explicit_block.decode.as_ref().unwrap().proposed_tokens > 0);

    let explicit_asst = dual_provider.generate(&probe_asst, &mut |_| {}).unwrap();
    assert_eq!(explicit_asst.text, plain_out.text);
    assert_eq!(
        explicit_asst.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );
    assert!(explicit_asst.decode.as_ref().unwrap().proposed_tokens > 0);

    // SW-7413 Finding #1: dual-draft `generate_batch` under `Speculative::Auto` withholds
    // `BlockDraft` (batched decode supports `DraftModel`, not `BlockDraft`) so it runs the
    // resident assistant draft even on tiers where single-request prefers `BlockDraft` (CUDA BF16).
    let mut probe_auto_b = greedy_request(vec![Content::text("Short")], 10);
    probe_auto_b.speculative = Some(Speculative::Auto);
    let plain_b = dual_provider
        .generate(
            &greedy_request(vec![Content::text("Short")], 10),
            &mut |_| {},
        )
        .unwrap();
    let batch_res =
        dual_provider.generate_batch(&[probe_auto.clone(), probe_auto_b], &mut |_, _| {});
    assert_eq!(batch_res.len(), 2);
    let batch_0 = batch_res[0].as_ref().unwrap();
    let batch_1 = batch_res[1].as_ref().unwrap();
    assert_eq!(batch_0.text, plain_out.text);
    assert_eq!(batch_1.text, plain_b.text);
    for (idx, out) in [(0, batch_0), (1, batch_1)] {
        let rep = out.decode.as_ref().unwrap();
        assert_eq!(
            rep.proposer,
            ProposerKind::DraftModel,
            "dual-draft batch item {idx} must run DraftModel under Auto (not drop to plain)"
        );
        assert!(
            rep.proposed_tokens > 0,
            "dual-draft batch item {idx} must propose tokens"
        );
    }

    // Only DFlash2 installed -> `Speculative::Auto` runs `BlockDraft`.
    let only_df_auto = df_provider.generate(&probe_auto, &mut |_| {}).unwrap();
    assert_eq!(only_df_auto.text, plain_out.text);
    assert_eq!(
        only_df_auto.decode.as_ref().unwrap().proposer,
        ProposerKind::BlockDraft
    );
    assert!(only_df_auto.decode.as_ref().unwrap().proposed_tokens > 0);

    // E9 vendor neutrality: huihui-ai metadata copy loads dual drafts and selects identically.
    let h_tgt = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(&tgt_dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), h_tgt.path().join(entry.file_name())).unwrap();
        }
    }
    let mut h_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(h_tgt.path().join("config.json")).unwrap())
            .unwrap();
    h_cfg["_name_or_path"] = serde_json::json!("huihui-ai/gemma-4-31B-it-abliterated");
    std::fs::write(h_tgt.path().join("config.json"), h_cfg.to_string()).unwrap();
    let huihui_dual = LlamaProvider::load(
        &spec_at(h_tgt.path(), None)
            .with_draft(asst_dir.to_string_lossy().into_owned())
            .with_block_draft(df_dir.to_string_lossy().into_owned()),
    )
    .unwrap();
    let huihui_auto = huihui_dual.generate(&probe_auto, &mut |_| {}).unwrap();
    assert_eq!(huihui_auto.text, plain_out.text);
    assert_eq!(huihui_auto.decode.as_ref().unwrap().proposer, expected_dual);

    // OOM withdrawal: tight budget withdraws DFlash2 on DFlash2-only provider under Auto cleanly.
    // Price eager (`cuda_graphs = false`) request bytes so `MemoryOverride::set(df_eager_min_bytes - 1)`
    // refuses both graphed and eager `BlockDraft(1)` while eager `Plain` still fits.
    let rendered_prompt_len = df_provider
        .render_request_with_segments(&probe_auto, &probe_auto.messages)
        .unwrap()
        .1
        .len();
    let plain_eager_bytes = df_provider
        .request_bytes_eager(
            DecodeRoute::Engine {
                proposer: ProposerKind::None,
                drafts: 0,
            },
            rendered_prompt_len,
            10,
            0,
        )
        .unwrap();
    let df_eager_min_bytes = df_provider
        .request_bytes_eager(
            DecodeRoute::Engine {
                proposer: ProposerKind::BlockDraft,
                drafts: 1,
            },
            rendered_prompt_len,
            10,
            0,
        )
        .unwrap();
    assert!(df_eager_min_bytes > plain_eager_bytes);
    // Clear evictable prefix entries (which now include co-cached `PrefixEntry::Kv` block_draft
    // bytes) so the tight `MemoryOverride` prevents `BlockDraft` at any depth `>= 1` on both
    // F32 CPU and BF16 CUDA while plain decode still fits.
    df_provider.clear_prefix_cache();
    {
        let _tight = MemoryOverride::set(df_eager_min_bytes.saturating_sub(1));
        let oom_out = df_provider.generate(&probe_auto, &mut |_| {}).unwrap();
        assert_eq!(oom_out.text, plain_out.text);
        let rep = oom_out.decode.as_ref().unwrap();
        assert_ne!(rep.proposer, ProposerKind::BlockDraft);
        assert!(
            rep.fallbacks
                .iter()
                .any(|f| f == core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED),
            "expected AUTO_BLOCK_DRAFT_NOT_ADMITTED in {:?}",
            rep.fallbacks
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::gemma4_31b::tiny_31b_dflash2_sampled_distribution_and_dual_draft_auto_selection"
    );
}

#[test]
fn gemma4_31b_bf16_request_workspace_pricing_fits_under_35_gib_and_covers_allocation() {
    let raw = std::fs::read_to_string(gemma4_testdata("google_31b_config.json")).unwrap();
    let top: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let cfg = ModelConfig::from_json(&top).unwrap();
    assert_eq!(cfg.architecture, Architecture::Gemma4);
    assert_eq!(cfg.num_layers, 60);

    let devices = vec![Device::Cpu; cfg.num_layers];
    let bf16_layout = crate::models::llama::kv_layout_for_config(&cfg, DType::BF16, &devices);
    let f32_layout = crate::models::llama::kv_layout_for_config(&cfg, DType::F32, &devices);

    let prompt = 17_000usize;
    let max_new_tokens = 2_048u32;
    let total_positions = prompt + max_new_tokens as usize;
    let actual_bf16_kv = bf16_layout.static_bytes(total_positions) as u64;
    // 50 sliding layers (16 * 256 * 2) + 10 full layers (4 * 512 * 2) in BF16 (2 bytes).
    let expected_kv_per_pos = (50u64 * 16 * 512 + 10 * 4 * 1024) * 2;
    assert_eq!(actual_bf16_kv, expected_kv_per_pos * total_positions as u64);

    let gib = 1u64 << 30;
    let budget_35_gib = 35 * gib;

    // Plain decode (no proposer) in BF16 must fit strictly below 35 GiB (inside 38.15 GiB free
    // on a 96 GiB card) while strictly exceeding the exact StepKvCache preallocation.
    let priced_plain = gemma4_priced_request_bytes(
        &cfg,
        &bf16_layout,
        0,
        DecodeRoute::PLAIN_ENGINE,
        prompt,
        max_new_tokens,
        0,
        0,
    )
    .unwrap();
    assert!(
        priced_plain > actual_bf16_kv,
        "priced_plain ({priced_plain}) must strictly exceed actual KV allocation ({actual_bf16_kv})"
    );
    assert!(
        priced_plain < budget_35_gib,
        "priced_plain ({:.2} GiB) must be strictly below 35 GiB",
        priced_plain as f64 / gib as f64
    );

    // Speculative routes (PromptLookup / BlockDraft) also stay strictly above their overshot
    // StepKvCache allocation and strictly below 35 GiB without the legacy 2x KV-clone multiplier.
    for (proposer, drafts) in [
        (ProposerKind::PromptLookup, 4u32),
        (ProposerKind::BlockDraft, 7u32),
    ] {
        let route = DecodeRoute::Engine { proposer, drafts };
        let overshot_kv = bf16_layout.static_bytes(total_positions + drafts as usize) as u64;
        let priced =
            gemma4_priced_request_bytes(&cfg, &bf16_layout, 0, route, prompt, max_new_tokens, 0, 0)
                .unwrap();
        assert!(
            priced > overshot_kv && priced > priced_plain,
            "{proposer:?}({drafts}): priced ({priced}) must exceed overshot KV ({overshot_kv}) and plain ({priced_plain})"
        );
        assert!(
            priced < budget_35_gib,
            "{proposer:?}({drafts}): priced ({:.2} GiB) must be strictly below 35 GiB",
            priced as f64 / gib as f64
        );
    }

    // Tight-budget admission refusal stays exact at `priced - 1`.
    let err = core_llm::admit_request_memory_with_geometry(
        prompt,
        max_new_tokens,
        cfg.max_position_embeddings as usize,
        priced_plain,
        priced_plain - 1,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            CoreError::RequestResourceExhausted(ref ex)
                if ex.required_bytes == priced_plain && ex.available_bytes == priced_plain - 1
        ),
        "expected RequestResourceExhausted, got {err:?}"
    );
    core_llm::admit_request_memory_with_geometry(
        prompt,
        max_new_tokens,
        cfg.max_position_embeddings as usize,
        priced_plain,
        priced_plain,
    )
    .unwrap();

    // FP32 prices strictly higher than BF16 (2x KV and 2x activation element width).
    let priced_f32 = gemma4_priced_request_bytes(
        &cfg,
        &f32_layout,
        0,
        DecodeRoute::PLAIN_ENGINE,
        prompt,
        max_new_tokens,
        0,
        0,
    )
    .unwrap();
    assert!(priced_f32 > priced_plain);
    assert!(priced_f32 > f32_layout.static_bytes(total_positions) as u64);

    // SW-7416 AT4 CUDA memory anchor check: 31B `describe` request (`prompt = 2230`,
    // `max_new_tokens = 256`, 560-budget image = 5040 patches) with tiled vision workspace
    // must fit comfortably under 3.5 GiB (so 31B q4 fits on a 24 GiB card!).
    let vcfg = core_llm::gemma4::Gemma4Descriptor::from_json(&top)
        .unwrap()
        .unwrap()
        .vision
        .unwrap();
    let vis_ws_560 = crate::models::gemma4_vision::vision_workspace_bytes(
        &vcfg,
        560 * vcfg.pooling_kernel_size * vcfg.pooling_kernel_size,
    );
    let describe_2230 = gemma4_priced_request_bytes(
        &cfg,
        &bf16_layout,
        0,
        DecodeRoute::PLAIN_ENGINE,
        2_230,
        256,
        vis_ws_560,
        0,
    )
    .unwrap();
    let budget_3500_mib = (35 * gib) / 10;
    assert!(
        describe_2230 < budget_3500_mib,
        "31B describe (2230 prompt + 256 gen + 560-budget image) priced {:.2} GiB >= 3.5 GiB (vis_ws={:.2} GiB)",
        describe_2230 as f64 / gib as f64,
        vis_ws_560 as f64 / gib as f64
    );

    // KV-shared tail layers contribute zero KV cache bytes while still covering actual allocation.
    let mut shared_top = top;
    shared_top["text_config"]["num_kv_shared_layers"] = serde_json::json!(12);
    let shared_cfg = ModelConfig::from_json(&shared_top).unwrap();
    let shared_layout =
        crate::models::llama::kv_layout_for_config(&shared_cfg, DType::BF16, &devices);
    let shared_kv = shared_layout.static_bytes(total_positions) as u64;
    let priced_shared = gemma4_priced_request_bytes(
        &shared_cfg,
        &shared_layout,
        0,
        DecodeRoute::PLAIN_ENGINE,
        prompt,
        max_new_tokens,
        0,
        0,
    )
    .unwrap();
    assert!(shared_kv < actual_bf16_kv);
    assert!(priced_shared > shared_kv);
    assert!(priced_shared < priced_plain);
}

#[test]
fn gemma4_assistant_batch_admission_prices_gaps_and_matches_shared_sliding_mask() {
    let mut spec = LoadSpec::dense(gemma4_testdata("tiny_31b").to_string_lossy().into_owned());
    spec.draft_source = Some(
        gemma4_testdata("tiny_31b_assistant")
            .to_string_lossy()
            .into_owned(),
    );
    let provider = LlamaProvider::load(&spec).unwrap();
    let Decoder::Causal(target) = &provider.model else {
        panic!("expected CausalLm");
    };
    let asst = &provider
        .gemma4_assistant
        .as_ref()
        .expect("assistant loaded")
        .model;

    // 1. Text-only batch: `target.gemma4_sliding_mask` returns `None`, so prefill allocates only
    //    `full_mask` (1x `[N, 1, mp, mp]`); multimodal batch returns `Some(mask)` (2x).
    let text_r0 = vec![-1i32; 16];
    let text_r1 = vec![-1i32; 10];
    assert!(
        target
            .gemma4_sliding_mask(&[&text_r0, &text_r1], &[0, 6], 16)
            .unwrap()
            .is_none(),
        "text-only batch must not allocate an explicit prefill sliding mask"
    );

    // Vision span longer than `tiny_31b`'s sliding_window (32): `gemma4_sliding_mask` allows
    // future tokens in the same vision block past `q + sliding_window`.
    let window = target
        .config()
        .gemma4
        .as_deref()
        .and_then(|g| g.sliding.sliding_window)
        .unwrap() as usize;
    let span = window + 6;
    let mut vis_r0 = vec![0i32; span + 2];
    vis_r0[0] = -1;
    vis_r0[span + 1] = -1;
    let vis_mask = target
        .gemma4_sliding_mask(
            &[&vis_r0, &text_r1],
            &[0, vis_r0.len() - text_r1.len()],
            vis_r0.len(),
        )
        .unwrap()
        .expect("multimodal batch must build shared sliding-vision mask");
    let flat = vis_mask
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let s = vis_r0.len();
    // q = 1 (first token of vision block) must see k = 1 + window + 2 (still inside same block).
    assert_eq!(flat[s + (1 + window + 2)], 0.0);
    // q = span (last token of vision block) must still mask k = 1 (beyond causal lower bound).
    assert!(flat[span * s + 1] < -1e20);

    // 2. Assistant batch admission prices accumulated verification gaps (`physical_gen_cap`) +
    //    verify overshoot + Step B verify masks + assistant step workspace.
    let slots_text = [(16usize, 20u32, false), (10usize, 20u32, false)];
    let slots_media = [(16usize, 20u32, true), (10usize, 20u32, false)];
    let depth = 3u32;
    let plain_text = provider
        .gemma4_batch_required_bytes(target, &slots_text, 0)
        .unwrap();
    let asst_text = provider
        .gemma4_assistant_batch_required_bytes(target, &slots_text, 0, depth)
        .unwrap();
    let asst_media = provider
        .gemma4_assistant_batch_required_bytes(target, &slots_media, 0, depth)
        .unwrap();

    let per_pos = target.kv_layout().bytes_per_position() as u64;
    let dtype_bytes = target.compute_dtype().size_in_bytes() as u64;
    let prefill_mask_bytes = 2u64 * 16 * 16 * (4 + dtype_bytes);
    assert_eq!(
        asst_media - asst_text,
        prefill_mask_bytes,
        "multimodal assistant batch must add exactly one prefill sliding mask over text-only"
    );

    // `physical_gen_cap = min(20+20, 20*(1+3)) = 40`, so extra KV columns beyond `max_gen = 20`
    // are `(40 - 20) + depth(3) = 23` per lane, strictly more than `depth(3)` alone.
    let gap_plus_overshoot_kv = 2u64 * (20 + u64::from(depth)) * per_pos;
    let asst_step = 2u64 * crate::models::gemma4_assistant_request_bytes(asst).unwrap();
    assert!(
        asst_text >= plain_text + gap_plus_overshoot_kv + asst_step,
        "asst_text={asst_text} must cover plain ({plain_text}) + gap/overshoot KV ({gap_plus_overshoot_kv}) + assistant step ({asst_step})"
    );
}
