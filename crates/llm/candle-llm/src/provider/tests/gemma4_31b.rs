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

        let (p_70, _) = provider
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
        assert!(ws_mid > 0 && ws_mid == ws_high);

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
    let vis_ws = vis.max_workspace_bytes();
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
