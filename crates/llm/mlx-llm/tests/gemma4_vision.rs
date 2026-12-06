//! Gemma 4 31B multimodal (`Gemma4ForConditionalGeneration` / `gemma4_vision`) parity and
//! capability suite against `crates/llm/testdata/gemma4/tiny_31b/`.
//!
//! Covers:
//! - AC1: `vision_non_square` (encoder, projector, prefill logits, 4 greedy decode steps),
//!   `multi_image` (separate per-image bidirectional spans + causal-only divergence check),
//!   `video` (3 frames at budget 70 = 189 soft tokens), 1-token-at-a-time decode, and
//!   `long_context` past the 1,024-token sliding window (1,040 tokens + 2 decode steps).
//! - AC2: `TextLlmRequest::image_soft_token_budget` across `{70, 140, 280, 560, 1120}`,
//!   `vision_budget_alt` (140 vs 70), and provider capability/request validation.
//! - AC3: `batch_pair` (mixed image+text + text-only) producing the same decoded tokens as each
//!   request alone via both `CausalLm` masked batching and `LlamaProvider::generate_batch`.

use std::path::PathBuf;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::{Array, Dtype};

use mlx_llm::core_llm::{
    Content, Gemma4Descriptor, ImageRef, ImageSoftTokenBudget, LoadSpec, Message, Role, Sampling,
    Speculative, TextLlm, TextLlmCapabilities, TextLlmRequest, ThinkingMode, VideoRef,
};
use mlx_llm::models::gemma4_vision::Gemma4VisionTower;
use mlx_llm::models::llama::gemma4_vision_block_ids;
use mlx_llm::primitives::nn::{input_ids, input_ids_batch};
use mlx_llm::primitives::Weights;
use mlx_llm::{CausalLm, EncoderLoadOptions, LlamaProvider, ModelConfig};

fn user_with_images(text: &str, images: Vec<ImageRef>) -> Message {
    let mut content: Vec<Content> = images.into_iter().map(Content::Image).collect();
    if !text.is_empty() {
        content.push(Content::text(text));
    }
    Message {
        role: Role::User,
        content,
        thinking: None,
        tool_calls: Vec::new(),
    }
}

fn gemma4_testdata() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/gemma4")
}

fn tiny_31b_dir() -> PathBuf {
    gemma4_testdata().join("tiny_31b")
}

fn tiny_31b_ref_path() -> PathBuf {
    gemma4_testdata().join("tiny_31b_reference.safetensors")
}

fn tiny_31b_meta() -> serde_json::Value {
    let raw = std::fs::read_to_string(gemma4_testdata().join("tiny_31b_meta.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn tiny_31b_config_value() -> serde_json::Value {
    let raw = std::fs::read_to_string(tiny_31b_dir().join("config.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn load_f32_tiny_31b() -> (CausalLm, Gemma4VisionTower, Gemma4Descriptor) {
    let cfg_val = tiny_31b_config_value();
    let cfg = ModelConfig::from_json(&cfg_val).unwrap();
    let desc = Gemma4Descriptor::from_json(&cfg_val).unwrap().unwrap();
    let weights = Weights::from_file(tiny_31b_dir().join("model.safetensors")).unwrap();
    let lm = CausalLm::from_weights_with_dtypes(
        &weights,
        "",
        cfg,
        None,
        Dtype::Float32,
        Dtype::Float32,
        &EncoderLoadOptions::full(),
    )
    .unwrap();
    let tower =
        Gemma4VisionTower::try_from_weights(&weights, &desc, Dtype::Float32, Dtype::Float32)
            .unwrap()
            .expect("tiny_31b ships gemma4_vision weights");
    (lm, tower, desc)
}

fn load_bf16_tiny_31b_provider() -> LlamaProvider {
    LlamaProvider::load(&LoadSpec::dense(tiny_31b_dir().display().to_string())).unwrap()
}

fn host_f32(a: &Array) -> Vec<f32> {
    let f = if a.dtype() == Dtype::Float32 {
        a.clone()
    } else {
        a.as_dtype(Dtype::Float32).unwrap()
    };
    MlxExecPolicy::new().materialize(&f).unwrap();
    f.as_slice::<f32>().to_vec()
}

fn host_i32(a: &Array) -> Vec<i32> {
    let i = if a.dtype() == Dtype::Int32 {
        a.clone()
    } else {
        a.as_dtype(Dtype::Int32).unwrap()
    };
    MlxExecPolicy::new().materialize(&i).unwrap();
    i.as_slice::<i32>().to_vec()
}

fn host_u8(a: &Array) -> Vec<u8> {
    MlxExecPolicy::new().materialize(a).unwrap();
    a.as_slice::<u8>().to_vec()
}

fn argmax_row(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as i32)
        .expect("non-empty logits row")
}

fn assert_rel_close(got: &[f32], want: &[f32], rel_tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let scale = want.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1.0);
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err <= rel_tol * scale,
        "{what}: max_abs={err:.6} > tol*scale={:.6} (scale={scale:.6}, rel={:.6})",
        rel_tol * scale,
        err / scale
    );
}

fn splice_and_decode_steps(
    lm: &CausalLm,
    ids: &[i32],
    feats: Option<(&Array, &[i32])>,
    img_tok: i32,
    vid_tok: Option<i32>,
    steps: usize,
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<i32>) {
    let mut cache = lm.new_cache();
    let prefill_logits = match feats {
        Some((vis_feats, placeholders)) => {
            let mut embeds = lm.embed_input_ids(&input_ids(ids)).unwrap();
            embeds = lm
                .splice_vision_features(&embeds, ids, vis_feats, placeholders)
                .unwrap();
            lm.decode_logits_all_from_embeds_mm(&embeds, ids, Some(img_tok), vid_tok, &mut cache, 0)
                .unwrap()
        }
        None => lm
            .decode_logits_all(&input_ids(ids), &mut cache, 0)
            .unwrap(),
    };
    let all_logits = host_f32(&prefill_logits);
    let vocab = lm.config().vocab_size as usize;
    let mut next_tok = argmax_row(&all_logits[all_logits.len() - vocab..]);
    let mut greedy_ids = Vec::with_capacity(steps);
    let mut step_logits = Vec::with_capacity(steps);
    for offset in (ids.len() as i32..).take(steps) {
        greedy_ids.push(next_tok);
        let next_logits = lm
            .decode_logits(&input_ids(&[next_tok]), &mut cache, offset)
            .unwrap();
        let row = host_f32(&next_logits);
        next_tok = argmax_row(&row);
        step_logits.push(row);
    }
    (all_logits, step_logits, greedy_ids)
}

fn greedy_text_req(messages: Vec<Message>, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages,
        max_new_tokens,
        sampling: Sampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        seed: Some(0),
        ..Default::default()
    }
}

/// Pure host contract test (zero model compute): verifies 31B and `tiny_31b` advertise all 5
/// soft-token budgets and enforce capability validation.
#[test]
fn gemma4_31b_request_budgets_and_validation_contract() {
    for raw in [
        include_str!("../../testdata/gemma4/google_31b_config.json"),
        include_str!("../../testdata/gemma4/tiny_31b/config.json"),
    ] {
        let v: serde_json::Value = serde_json::from_str(raw).unwrap();
        let desc = Gemma4Descriptor::from_json(&v).unwrap().unwrap();
        let vision = desc.vision.as_ref().unwrap();
        let budgets = vision.supported_budgets();
        assert_eq!(budgets, ImageSoftTokenBudget::SUPPORTED);

        let caps = TextLlmCapabilities {
            supports_vision: true,
            supports_video: desc.tokens.video_token_id.is_some(),
            image_soft_token_budgets: budgets,
            max_context_tokens: desc.decoder.max_position_embeddings as usize,
            ..Default::default()
        };
        assert!(caps.supports_video);

        for &budget in &ImageSoftTokenBudget::SUPPORTED {
            let mut req = greedy_text_req(
                vec![user_with_images(
                    "Describe",
                    vec![ImageRef::new(4, 4, vec![0; 48]).unwrap()],
                )],
                4,
            );
            req.image_soft_token_budget = Some(budget);
            caps.validate_request("mlx-llama", &req).unwrap();
        }
    }

    // Invalid soft-token budgets are rejected cleanly by the contract type itself.
    for bad in [0u32, 71, 256, 1024, 2240] {
        assert!(ImageSoftTokenBudget::try_new(bad).is_err());
    }
}

/// Pure host span check (zero model compute): verifies contiguous image/video spans get distinct
/// non-negative block IDs while BOI/EOI/text/timestamp tokens get `-1`.
#[test]
fn gemma4_vision_block_ids_separate_images_and_video_frames() {
    // 2 images: BOI=249, image=250, EOI=251
    let mut multi = vec![2, 10];
    multi.push(249);
    multi.extend(std::iter::repeat_n(250, 5));
    multi.push(251);
    multi.push(42);
    multi.push(249);
    multi.extend(std::iter::repeat_n(250, 4));
    multi.push(251);
    let blocks = gemma4_vision_block_ids(&multi, Some(250), Some(252)).unwrap();
    assert_eq!(blocks.iter().filter(|&&b| b == 0).count(), 5);
    assert_eq!(blocks.iter().filter(|&&b| b == 1).count(), 4);
    assert_eq!(blocks[2], -1); // BOI
    assert_eq!(blocks[8], -1); // EOI

    // 3 video frames: BOI=249, video=252, EOI=251 separated by timestamps
    let mut vid = vec![2, 21, 21, 31, 21, 21, 5];
    for frame in 0..3 {
        if frame > 0 {
            vid.extend_from_slice(&[5, 21, 21, 31, 21, 21 + frame, 5]);
        }
        vid.push(249);
        vid.extend(std::iter::repeat_n(252, 6));
        vid.push(251);
    }
    let vblocks = gemma4_vision_block_ids(&vid, Some(250), Some(252)).unwrap();
    for frame in 0..3i32 {
        assert_eq!(vblocks.iter().filter(|&&b| b == frame).count(), 6);
    }
}

/// AC1(1) + AC2: `vision_non_square` (encoder, projector, prefill logits, 4 decode steps) and
/// `vision_budget_alt` (140 vs 70), plus full `LlamaProvider` capabilities & budget end-to-end.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn vision_non_square_and_budget_alt_match_transformers() {
    let meta = tiny_31b_meta();
    let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();
    let (lm_f32, tower_f32, desc) = load_f32_tiny_31b();

    let raw_t = ref_w.require("vision_non_square.raw_rgb").unwrap();
    let raw_bytes = host_u8(raw_t);
    let img = ImageRef::new(240, 160, raw_bytes).unwrap();

    // 1. vision_non_square @ budget 70 -> 60 soft tokens, seq_len 111, 4 decode steps
    let (proj_70, n70) = tower_f32
        .encode_image(&img, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n70, 60);
    let exp_proj_70 = host_f32(ref_w.require("vision_non_square.projected").unwrap());
    assert_rel_close(
        &host_f32(&proj_70),
        &exp_proj_70,
        6e-3,
        "vision_non_square.projected",
    );

    let ids_70 = host_i32(ref_w.require("vision_non_square.input_ids").unwrap());
    assert_eq!(ids_70.len(), 111);
    let exp_logits_70 = host_f32(ref_w.require("vision_non_square.logits").unwrap());
    let exp_dec_logits_70 = host_f32(ref_w.require("vision_non_square.decode_logits").unwrap());
    let exp_greedy_70 = host_i32(ref_w.require("vision_non_square.greedy_ids").unwrap());
    assert_eq!(exp_greedy_70, vec![175, 118, 34, 34]);

    let (got_logits_70, got_dec_70, got_greedy_70) = splice_and_decode_steps(
        &lm_f32,
        &ids_70,
        Some((&proj_70, &[desc.tokens.image_token_id.unwrap()])),
        desc.tokens.image_token_id.unwrap(),
        desc.tokens.video_token_id,
        4,
    );
    assert_rel_close(
        &got_logits_70,
        &exp_logits_70,
        2e-2,
        "vision_non_square.logits",
    );
    assert_eq!(
        got_greedy_70, exp_greedy_70,
        "F32 vision_non_square greedy_ids"
    );
    let flat_dec_70: Vec<f32> = got_dec_70.into_iter().flatten().collect();
    assert_rel_close(
        &flat_dec_70,
        &exp_dec_logits_70,
        2e-2,
        "vision_non_square.decode_logits",
    );

    // 2. vision_budget_alt @ budget 140 -> 126 soft tokens, seq_len 177
    let (proj_140, n140) = tower_f32
        .encode_image(&img, ImageSoftTokenBudget::B140)
        .unwrap();
    assert_eq!(n140, meta["cases"]["vision_budget_alt"]["num_soft_tokens"]);
    let exp_proj_140 = host_f32(ref_w.require("vision_budget_alt.projected").unwrap());
    assert_rel_close(
        &host_f32(&proj_140),
        &exp_proj_140,
        6e-3,
        "vision_budget_alt.projected",
    );

    let ids_140 = host_i32(ref_w.require("vision_budget_alt.input_ids").unwrap());
    assert_eq!(ids_140.len(), 177);
    let exp_logits_140 = host_f32(ref_w.require("vision_budget_alt.logits").unwrap());
    let (got_logits_140, _, _) = splice_and_decode_steps(
        &lm_f32,
        &ids_140,
        Some((&proj_140, &[desc.tokens.image_token_id.unwrap()])),
        desc.tokens.image_token_id.unwrap(),
        desc.tokens.video_token_id,
        0,
    );
    assert_rel_close(
        &got_logits_140,
        &exp_logits_140,
        4e-2,
        "vision_budget_alt.logits",
    );

    // 3. End-to-end production BF16 LlamaProvider: capabilities, all 5 budgets accepted, and
    //    `image_soft_token_budget` (70 vs 140) drives prompt token expansion + generation.
    let provider = load_bf16_tiny_31b_provider();
    let caps = &provider.descriptor().capabilities;
    assert!(caps.supports_vision);
    assert!(caps.supports_video);
    assert!(!caps.supports_audio);
    assert_eq!(
        caps.image_soft_token_budgets,
        ImageSoftTokenBudget::SUPPORTED
    );

    for &budget in &ImageSoftTokenBudget::SUPPORTED {
        let mut req = greedy_text_req(vec![user_with_images("Describe", vec![img.clone()])], 2);
        req.image_soft_token_budget = Some(budget);
        provider.validate(&req).unwrap();
    }

    let mut req_70 = greedy_text_req(vec![user_with_images("Describe", vec![img.clone()])], 4);
    req_70.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let out_70 = provider.generate(&req_70, &mut |_| {}).unwrap();

    let mut req_140 = greedy_text_req(vec![user_with_images("Describe", vec![img])], 4);
    req_140.image_soft_token_budget = Some(ImageSoftTokenBudget::B140);
    let out_140 = provider.generate(&req_140, &mut |_| {}).unwrap();

    assert_eq!(
        out_140.usage.prompt_tokens - out_70.usage.prompt_tokens,
        (n140 - n70) as u32,
        "budget 140 vs 70 must expand soft tokens cleanly"
    );
    assert_eq!(out_70.usage.generated_tokens, 4);
    assert_eq!(out_140.usage.generated_tokens, 4);

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma4_vision::vision_non_square_and_budget_alt_match_transformers");
}

/// AC1(2): Multi-image prompt with separate per-image bidirectional spans matches transformers.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn multi_image_separate_spans_match_transformers() {
    let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();
    let (lm_f32, tower_f32, desc) = load_f32_tiny_31b();

    let img0 = ImageRef::new(
        96,
        48,
        host_u8(ref_w.require("multi_image.raw_rgb_0").unwrap()),
    )
    .unwrap();
    let img1 = ImageRef::new(
        48,
        84,
        host_u8(ref_w.require("multi_image.raw_rgb_1").unwrap()),
    )
    .unwrap();

    let (p0, n0) = tower_f32
        .encode_image(&img0, ImageSoftTokenBudget::B70)
        .unwrap();
    let (p1, n1) = tower_f32
        .encode_image(&img1, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!((n0, n1), (55, 66));
    let combined = mlx_rs::ops::concatenate_axis(&[&p0, &p1], 0).unwrap();
    let exp_proj = host_f32(ref_w.require("multi_image.projected").unwrap());
    assert_rel_close(
        &host_f32(&combined),
        &exp_proj,
        6e-3,
        "multi_image.projected",
    );

    let ids = host_i32(ref_w.require("multi_image.input_ids").unwrap());
    assert_eq!(ids.len(), 165);
    let img_tok = desc.tokens.image_token_id.unwrap();
    let vid_tok = desc.tokens.video_token_id;
    let blocks = gemma4_vision_block_ids(&ids, Some(img_tok), vid_tok).unwrap();
    assert_eq!(blocks.iter().filter(|&&b| b == 0).count(), 55);
    assert_eq!(blocks.iter().filter(|&&b| b == 1).count(), 66);

    let (got_logits, got_dec, got_greedy) = splice_and_decode_steps(
        &lm_f32,
        &ids,
        Some((&combined, &[img_tok])),
        img_tok,
        vid_tok,
        3,
    );
    let exp_logits = host_f32(ref_w.require("multi_image.logits").unwrap());
    let exp_dec = host_f32(ref_w.require("multi_image.decode_logits").unwrap());
    let exp_greedy = host_i32(ref_w.require("multi_image.greedy_ids").unwrap());
    assert_rel_close(&got_logits, &exp_logits, 7e-2, "multi_image.logits");
    assert_eq!(got_greedy, exp_greedy, "multi_image greedy_ids");
    let flat_dec: Vec<f32> = got_dec.into_iter().flatten().collect();
    assert_rel_close(&flat_dec, &exp_dec, 3e-2, "multi_image.decode_logits");

    // Discrimination check: plain causal prefill (no bidirectional vision overlay) must diverge
    // substantially, proving separate bidirectional attention is load-bearing.
    let mut causal_cache = lm_f32.new_cache();
    let mut embeds = lm_f32.embed_input_ids(&input_ids(&ids)).unwrap();
    embeds = lm_f32
        .splice_vision_features(&embeds, &ids, &combined, &[img_tok])
        .unwrap();
    let causal_last = lm_f32
        .decode_logits_from_embeds(&embeds, &mut causal_cache, 0)
        .unwrap();
    let vocab = lm_f32.config().vocab_size as usize;
    let bidir_last = &got_logits[got_logits.len() - vocab..];
    let causal_diff = host_f32(&causal_last)
        .iter()
        .zip(bidir_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        causal_diff > 1.0,
        "bidirectional vision attention must be load-bearing (got diff {causal_diff})"
    );

    // End-to-end production BF16 LlamaProvider multi-image call
    let provider = load_bf16_tiny_31b_provider();
    let mut req = greedy_text_req(vec![user_with_images("Compare", vec![img0, img1])], 3);
    req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let out = provider.generate(&req, &mut |_| {}).unwrap();
    assert!(out.usage.prompt_tokens > 121);
    assert_eq!(out.usage.generated_tokens, 3);

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma4_vision::multi_image_separate_spans_match_transformers");
}

/// AC1(3): Video input (3 frames at budget 70 -> 63 soft tokens/frame = 189) matches transformers.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn video_frames_match_transformers() {
    let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();
    let (lm_f32, tower_f32, desc) = load_f32_tiny_31b();

    let frames_t = ref_w.require("video.frames").unwrap();
    assert_eq!(frames_t.shape(), &[3, 48, 64, 3]);
    let frames_bytes = host_u8(frames_t);
    let frame_bytes_each = 48 * 64 * 3;
    let frame_refs: Vec<ImageRef> = (0..3)
        .map(|i| {
            let s = i * frame_bytes_each;
            ImageRef::new(64, 48, frames_bytes[s..s + frame_bytes_each].to_vec()).unwrap()
        })
        .collect();
    let video = VideoRef::new(frame_refs.clone(), vec![0.0, 1.0, 2.0]).unwrap();

    let (proj_vid, n_per_frame) = tower_f32
        .encode_video(&video, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n_per_frame, 63);
    assert_eq!(proj_vid.shape(), &[189, 64]);
    let exp_proj = host_f32(ref_w.require("video.projected").unwrap());
    let proj_vid_host = host_f32(&proj_vid);
    assert_rel_close(&proj_vid_host, &exp_proj, 6e-3, "video.projected");

    // Verify chunked batched video encoding (> VIDEO_FRAME_CHUNK = 4 frames) splits across chunks
    // (`4 + 1`) while producing bit-consistent per-frame projections.
    let video5 = VideoRef::new(
        vec![
            frame_refs[0].clone(),
            frame_refs[1].clone(),
            frame_refs[2].clone(),
            frame_refs[0].clone(),
            frame_refs[1].clone(),
        ],
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let (proj_vid5, n5) = tower_f32
        .encode_video(&video5, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n5, 63);
    assert_eq!(proj_vid5.shape(), &[315, 64]);
    let proj_vid5_host = host_f32(&proj_vid5);
    assert_rel_close(
        &proj_vid5_host[..189 * 64],
        &proj_vid_host,
        1e-5,
        "video5.chunk0_3frames",
    );
    assert_rel_close(
        &proj_vid5_host[189 * 64..],
        &proj_vid_host[..126 * 64],
        1e-5,
        "video5.chunk_boundary_frames",
    );

    let ids = host_i32(ref_w.require("video.input_ids").unwrap());
    assert_eq!(ids.len(), 255);
    let img_tok = desc.tokens.image_token_id.unwrap();
    let vid_tok = desc.tokens.video_token_id.unwrap();
    let (got_logits, got_dec, got_greedy) = splice_and_decode_steps(
        &lm_f32,
        &ids,
        Some((&proj_vid, &[vid_tok])),
        img_tok,
        Some(vid_tok),
        3,
    );
    let exp_logits = host_f32(ref_w.require("video.logits").unwrap());
    let exp_dec = host_f32(ref_w.require("video.decode_logits").unwrap());
    let exp_greedy = host_i32(ref_w.require("video.greedy_ids").unwrap());
    assert_rel_close(&got_logits, &exp_logits, 7e-2, "video.logits");
    assert_eq!(got_greedy, exp_greedy, "video greedy_ids");
    let flat_dec: Vec<f32> = got_dec.into_iter().flatten().collect();
    assert_rel_close(&flat_dec, &exp_dec, 4e-2, "video.decode_logits");

    // End-to-end production BF16 LlamaProvider video call
    let provider = load_bf16_tiny_31b_provider();
    let req = greedy_text_req(
        vec![Message {
            role: mlx_llm::core_llm::Role::User,
            content: vec![Content::Video(video), Content::text("What changes?")],
            thinking: None,
            tool_calls: Vec::new(),
        }],
        3,
    );
    let out = provider.generate(&req, &mut |_| {}).unwrap();
    assert!(out.usage.prompt_tokens > 200);
    assert_eq!(out.usage.generated_tokens, 3);

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma4_vision::video_frames_match_transformers");
}

/// AC1(4,5): Long context past the 1,024-token sliding window (1,040 tokens + 2 decode steps).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn long_context_past_sliding_window_matches_transformers() {
    let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();
    let (lm_f32, _tower_f32, desc) = load_f32_tiny_31b();

    let ids = host_i32(ref_w.require("long_context.input_ids").unwrap());
    assert_eq!(ids.len(), 1040);
    let exp_last = host_f32(ref_w.require("long_context.last_logits").unwrap());
    let exp_dec = host_f32(ref_w.require("long_context.decode_logits").unwrap());
    let exp_greedy = host_i32(ref_w.require("long_context.greedy_ids").unwrap());

    let (got_logits, got_dec, got_greedy) = splice_and_decode_steps(
        &lm_f32,
        &ids,
        None,
        desc.tokens.image_token_id.unwrap(),
        desc.tokens.video_token_id,
        2,
    );
    let vocab = lm_f32.config().vocab_size as usize;
    let got_last = &got_logits[got_logits.len() - vocab..];
    assert_rel_close(got_last, &exp_last, 2e-2, "long_context.last_logits");
    assert_eq!(got_greedy, exp_greedy, "long_context greedy_ids");
    let flat_dec: Vec<f32> = got_dec.into_iter().flatten().collect();
    assert_rel_close(&flat_dec, &exp_dec, 2e-2, "long_context.decode_logits");

    // Also verify BF16 weights (`CausalLm::from_weights`) produce identical greedy tokens.
    let weights = Weights::from_file(tiny_31b_dir().join("model.safetensors")).unwrap();
    let cfg = ModelConfig::from_json(&tiny_31b_config_value()).unwrap();
    let lm_bf16 = CausalLm::from_weights(&weights, "", cfg).unwrap();
    let (_, _, got_greedy_bf16) = splice_and_decode_steps(
        &lm_bf16,
        &ids,
        None,
        desc.tokens.image_token_id.unwrap(),
        desc.tokens.video_token_id,
        2,
    );
    assert_eq!(got_greedy_bf16, exp_greedy, "BF16 long_context greedy_ids");

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma4_vision::long_context_past_sliding_window_matches_transformers");
}

/// AC3: Mixed batch (`batch_pair`: image+text req0 + text-only req1) matches individual requests
/// in both left-padded split-mask forward and `LlamaProvider::generate_batch`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mixed_batch_pair_matches_single_requests() {
    let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();
    let (lm_f32, tower_f32, desc) = load_f32_tiny_31b();

    let raw0 = host_u8(ref_w.require("batch_pair.req0.raw_rgb").unwrap());
    let img0 = ImageRef::new(96, 64, raw0).unwrap();
    let (proj0, n0) = tower_f32
        .encode_image(&img0, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n0, 60);

    let ids0 = host_i32(ref_w.require("batch_pair.req0.input_ids").unwrap());
    let ids1 = host_i32(ref_w.require("batch_pair.req1.input_ids").unwrap());
    assert_eq!((ids0.len(), ids1.len()), (93, 29));
    let img_tok = desc.tokens.image_token_id.unwrap();
    let vid_tok = desc.tokens.video_token_id;

    // 1. Batched left-padded forward via `CausalLm::decode_logits_from_embeds_masked_split`
    let width = ids0.len().max(ids1.len());
    let pad0 = width - ids0.len();
    let pad1 = width - ids1.len();
    let mut padded0 = vec![0i32; pad0];
    padded0.extend_from_slice(&ids0);
    let mut padded1 = vec![0i32; pad1];
    padded1.extend_from_slice(&ids1);

    let batch_ids = input_ids_batch(&[&padded0, &padded1]).unwrap();
    let batch_embeds = lm_f32.embed_input_ids(&batch_ids).unwrap();
    // Splice req0 vision features into row 0 at `img_tok`, recombine [row0, row1].
    let row0 = batch_embeds.try_index(0..1).unwrap();
    let row0_spliced = lm_f32
        .splice_vision_features(&row0, &padded0, &proj0, &[img_tok])
        .unwrap();
    let row1 = batch_embeds.try_index(1..2).unwrap();
    let mut b_embeds = mlx_rs::ops::concatenate_axis(&[&row0_spliced, &row1], 0).unwrap();

    let blk0 = gemma4_vision_block_ids(&ids0, Some(img_tok), vid_tok);
    let blk1 = gemma4_vision_block_ids(&ids1, Some(img_tok), vid_tok);
    let (positions, full_mask, sliding_mask) = lm_f32
        .build_gemma4_batched_prefill_masks(&[ids0.len(), ids1.len()], &[blk0, blk1])
        .unwrap();

    let mut b_cache = lm_f32.new_cache();
    let b_last = lm_f32
        .decode_logits_from_embeds_masked_split(
            &b_embeds,
            &mut b_cache,
            &positions,
            &full_mask,
            &sliding_mask,
        )
        .unwrap();
    let b_last_host = host_f32(&b_last);
    let vocab = lm_f32.config().vocab_size as usize;
    let exp_last0 = host_f32(ref_w.require("batch_pair.req0.last_logits").unwrap());
    let exp_last1 = host_f32(ref_w.require("batch_pair.req1.last_logits").unwrap());
    assert_rel_close(
        &b_last_host[..vocab],
        &exp_last0,
        4e-2,
        "batch_pair.req0.last_logits",
    );
    assert_rel_close(
        &b_last_host[vocab..],
        &exp_last1,
        2e-2,
        "batch_pair.req1.last_logits",
    );

    let mut next_toks = [
        argmax_row(&b_last_host[..vocab]),
        argmax_row(&b_last_host[vocab..]),
    ];
    let mut greedy0 = Vec::with_capacity(3);
    let mut greedy1 = Vec::with_capacity(3);
    let exp_dec0 = host_f32(ref_w.require("batch_pair.req0.decode_logits").unwrap());
    let exp_dec1 = host_f32(ref_w.require("batch_pair.req1.decode_logits").unwrap());
    for step in 0..3 {
        greedy0.push(next_toks[0]);
        greedy1.push(next_toks[1]);
        let (f_step, s_step) = lm_f32
            .build_gemma4_batched_decode_masks(&[ids0.len(), ids1.len()], width, step)
            .unwrap();
        let step_pos = vec![(ids0.len() + step) as i32, (ids1.len() + step) as i32];
        b_embeds = lm_f32
            .embed_input_ids(&Array::from_slice(&next_toks, &[2, 1]))
            .unwrap();
        let step_logits = host_f32(
            &lm_f32
                .decode_logits_from_embeds_masked_split(
                    &b_embeds,
                    &mut b_cache,
                    &step_pos,
                    &f_step,
                    &s_step,
                )
                .unwrap(),
        );
        assert_rel_close(
            &step_logits[..vocab],
            &exp_dec0[step * vocab..(step + 1) * vocab],
            7e-2,
            "batch_pair.req0.decode_logits",
        );
        assert_rel_close(
            &step_logits[vocab..],
            &exp_dec1[step * vocab..(step + 1) * vocab],
            2e-2,
            "batch_pair.req1.decode_logits",
        );
        next_toks = [
            argmax_row(&step_logits[..vocab]),
            argmax_row(&step_logits[vocab..]),
        ];
    }
    assert_eq!(
        greedy0,
        host_i32(ref_w.require("batch_pair.req0.greedy_ids").unwrap())
    );
    assert_eq!(
        greedy1,
        host_i32(ref_w.require("batch_pair.req1.greedy_ids").unwrap())
    );

    // 2. End-to-end production BF16 `LlamaProvider::generate_batch` matches `generate` alone.
    let provider = load_bf16_tiny_31b_provider();
    let mut req0 = greedy_text_req(vec![user_with_images("Tag", vec![img0])], 3);
    req0.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let req1 = greedy_text_req(vec![Message::user("Hi!")], 3);

    let solo0 = provider.generate(&req0, &mut |_| {}).unwrap();
    let solo1 = provider.generate(&req1, &mut |_| {}).unwrap();
    let batched = provider.generate_batch(&[req0, req1], &mut |_, _| {});
    assert_eq!(batched.len(), 2);
    let b0 = batched[0].as_ref().unwrap();
    let b1 = batched[1].as_ref().unwrap();

    assert_eq!(b0.decode.as_ref().unwrap().path, "continuous");
    assert_eq!(b1.decode.as_ref().unwrap().path, "continuous");
    assert_eq!(b0.usage, solo0.usage);
    assert_eq!(b1.usage, solo1.usage);
    assert_eq!(b0.text, solo0.text);
    assert_eq!(b1.text, solo1.text);
    assert_eq!(b0.thinking, solo0.thinking);
    assert_eq!(b1.thinking, solo1.thinking);

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_vision::mixed_batch_pair_matches_single_requests"
    );
}
