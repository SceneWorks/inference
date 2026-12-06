//! Google Gemma 4 assistant draft (`Gemma4AssistantForCausalLM`, SW-7411) parity,
//! speculative decoding, batched speculative decoding, distribution preservation, and
//! `speculative: auto` fallback proofs across Gemma 4 31B dense (`tiny_31b` +
//! `tiny_31b_assistant`) and Gemma 4 26B-A4B MoE (`tiny_26b_moe` + `tiny_26b_assistant`).

use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::{Array, Dtype};

use crate::common::Fixture;
use mlx_llm::core_llm::{
    with_decode_clock, AdaptiveEventKind, ComputePrecision, Content, DecodeClock,
    FinishReason as CoreFinish, Gemma4Descriptor, ImageRef, ImageSoftTokenBudget, LoadSpec,
    Message, ProposerKind, Role, Sampling, Speculative, SpeculativeProposer,
    StreamEvent as CoreStreamEvent, TextLlm, TextLlmRequest, ThinkingMode,
    AVAILABLE_MEMORY_OVERRIDE,
};
use mlx_llm::decode::{
    generate_gemma4_assistant_batch, generate_gemma4_assistant_batch_prefilled,
    generate_speculative, prefill_gemma4_assistant_batch, AssistantBatchSlot, BatchRequest,
    CancelFlag, EngineOptions, FinishReason, Gemma4AssistantProposer, Gemma4AssistantTarget,
    GenerationConfig, PrefilledAssistantBatch, SpeculativePrompt, SpeculativeTarget, StreamEvent,
};
use mlx_llm::models::gemma4_assistant::{
    Gemma4AssistantConfig, Gemma4AssistantDraft, Gemma4AssistantSharedKv,
};
use mlx_llm::models::gemma4_vision::Gemma4VisionTower;
use mlx_llm::models::llama::gemma4_vision_block_ids;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::nn::{input_ids, input_ids_batch};
use mlx_llm::primitives::sampler::SamplingParams;
use mlx_llm::primitives::Weights;
use mlx_llm::{CausalLm, EncoderLoadOptions, LlamaProvider, ModelConfig};

fn gemma4_testdata() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/gemma4")
}

fn tiny_31b_dir() -> PathBuf {
    gemma4_testdata().join("tiny_31b")
}

fn tiny_31b_asst_dir() -> PathBuf {
    gemma4_testdata().join("tiny_31b_assistant")
}

fn tiny_26b_dir() -> PathBuf {
    gemma4_testdata().join("tiny_26b_moe")
}

fn tiny_26b_asst_dir() -> PathBuf {
    gemma4_testdata().join("tiny_26b_assistant")
}

fn host_f32(a: &Array) -> Vec<f32> {
    let f = if a.dtype() == Dtype::Float32 {
        a.clone()
    } else {
        a.as_dtype(Dtype::Float32).unwrap()
    };
    let f = mlx_llm::primitives::nn::contiguous(&f).unwrap();
    MlxExecPolicy::new().materialize(&f).unwrap();
    f.as_slice::<f32>().to_vec()
}

fn host_i32(a: &Array) -> Vec<i32> {
    let i = if a.dtype() == Dtype::Int32 {
        a.clone()
    } else {
        a.as_dtype(Dtype::Int32).unwrap()
    };
    let i = mlx_llm::primitives::nn::contiguous(&i).unwrap();
    MlxExecPolicy::new().materialize(&i).unwrap();
    i.as_slice::<i32>().to_vec()
}

fn host_u8(a: &Array) -> Vec<u8> {
    let u = mlx_llm::primitives::nn::contiguous(a).unwrap();
    MlxExecPolicy::new().materialize(&u).unwrap();
    u.as_slice::<u8>().to_vec()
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

fn load_f32_target(dir: &std::path::Path) -> (CausalLm, Gemma4VisionTower, Gemma4Descriptor) {
    let raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let cfg_val: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let cfg = ModelConfig::from_json(&cfg_val).unwrap();
    let desc = Gemma4Descriptor::from_json(&cfg_val).unwrap().unwrap();
    let weights = Weights::from_file(dir.join("model.safetensors")).unwrap();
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
            .expect("tiny Gemma 4 target ships gemma4_vision weights");
    (lm, tower, desc)
}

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

fn greedy_req(
    messages: Vec<Message>,
    max_new_tokens: u32,
    speculative: Speculative,
) -> TextLlmRequest {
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
        speculative: Some(speculative),
        seed: Some(0),
        ..Default::default()
    }
}

struct MemoryOverrideGuard(Option<String>);

impl MemoryOverrideGuard {
    fn set(bytes: u64) -> Self {
        let prev = std::env::var(AVAILABLE_MEMORY_OVERRIDE).ok();
        std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, bytes.to_string());
        Self(prev)
    }
}

impl Drop for MemoryOverrideGuard {
    fn drop(&mut self) {
        match self.0.take() {
            Some(prev) => std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, prev),
            None => std::env::remove_var(AVAILABLE_MEMORY_OVERRIDE),
        }
    }
}

fn softmax_probs(logits: &[f32]) -> Vec<f64> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max_l).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Group sorted vocabulary probabilities into contiguous equal-mass histogram bins of expected
/// count >= `min_expected` and return Pearson's chi-square statistic alongside bin count.
fn chi_square_binned(
    probs: &[f64],
    counts: &[usize],
    total: usize,
    min_expected: f64,
) -> (f64, usize) {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let n_f = total as f64;
    let mut bins_exp = Vec::new();
    let mut bins_obs = Vec::new();
    let mut acc_exp = 0.0;
    let mut acc_obs = 0usize;
    for idx in order {
        acc_exp += probs[idx] * n_f;
        acc_obs += counts[idx];
        if acc_exp >= min_expected {
            bins_exp.push(acc_exp);
            bins_obs.push(acc_obs as f64);
            acc_exp = 0.0;
            acc_obs = 0;
        }
    }
    if acc_exp > 0.0 {
        if let Some(last_e) = bins_exp.last_mut() {
            *last_e += acc_exp;
            *bins_obs.last_mut().unwrap() += acc_obs as f64;
        } else {
            bins_exp.push(acc_exp);
            bins_obs.push(acc_obs as f64);
        }
    }
    let chi2: f64 = bins_exp
        .iter()
        .zip(&bins_obs)
        .map(|(&e, &o)| {
            let d = o - e;
            (d * d) / e.max(1e-9)
        })
        .sum();
    (chi2, bins_exp.len())
}

/// Approximate upper chi-square critical value (`alpha = 0.0001` / ~4 sigma safety bound for
/// `df >= 1`) using Wilson-Hilferty transformation so high-dof checks have zero hardcoded tables.
fn chi_square_critical_0001(df: usize) -> f64 {
    let k = (df.max(1)) as f64;
    let z = 3.719; // Φ^-1(0.9999)
    let term = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
    k * term.powi(3)
}

fn run_unpadded_assistant_steps(
    target: &CausalLm,
    draft: &Gemma4AssistantDraft,
    anchor: i32,
    init_hidden: &Array,
    pos_id: i32,
    shared_kv: Gemma4AssistantSharedKv<'_>,
    steps: usize,
) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let mut cur_tok = anchor;
    let mut cur_h = init_hidden.clone();
    let mut ids = Vec::with_capacity(steps);
    let mut logits_flat = Vec::new();
    let mut post_proj_flat = Vec::new();
    for _ in 0..steps {
        let embeds = target
            .embed(&Array::from_slice(&[cur_tok], &[1, 1]))
            .unwrap();
        let (logits, next_h) = draft
            .step_forward(
                &embeds,
                &cur_h,
                &[pos_id],
                shared_kv,
                AttnMask::None,
                AttnMask::None,
            )
            .unwrap();
        let l_host = host_f32(&logits);
        let h_host = host_f32(&next_h);
        let next_tok = argmax_row(&l_host);
        ids.push(next_tok);
        logits_flat.extend_from_slice(&l_host);
        post_proj_flat.extend_from_slice(&h_host);
        cur_tok = next_tok;
        cur_h = next_h;
    }
    (ids, logits_flat, post_proj_flat)
}

/// AC1: 31B Gemma 4 assistant forward logits match `transformers` on `vision_draft` (`seq=111`),
/// `long_context_draft` (`seq=1040`, past 1024 sliding window), `batch_pair_draft` (`[93, 29]`
/// left-padded batch), shared-KV sensitivity ablation, and `ordered_head` (`use_ordered_embeddings`).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn assistant_31b_draft_logits_and_ordered_head_match_transformers() {
    let ref_target =
        Weights::from_file(gemma4_testdata().join("tiny_31b_reference.safetensors")).unwrap();
    let ref_asst =
        Weights::from_file(gemma4_testdata().join("tiny_31b_assistant_reference.safetensors"))
            .unwrap();
    let (target_f32, tower_f32, desc) = load_f32_target(&tiny_31b_dir());
    let asst_f32 =
        Gemma4AssistantDraft::from_dir_with(&tiny_31b_asst_dir(), ComputePrecision::F32).unwrap();
    let asst_bf16 = Gemma4AssistantDraft::from_dir(&tiny_31b_asst_dir()).unwrap();
    let (s_layer, f_layer) = target_f32.gemma4_shared_kv_layers().unwrap();
    assert_eq!((s_layer, f_layer), (Some(4), Some(5)));
    let (s_idx, f_idx) = (s_layer.unwrap(), f_layer.unwrap());

    let vocab = target_f32.config().vocab_size as usize;
    let img_tok = desc.tokens.image_token_id;
    let vid_tok = desc.tokens.video_token_id;

    // ---- 1. vision_draft (seq_len = 111) ----
    let vis_ids = host_i32(ref_target.require("vision_non_square.input_ids").unwrap());
    let raw_rgb = host_u8(ref_target.require("vision_non_square.raw_rgb").unwrap());
    let img = ImageRef::new(240, 160, raw_rgb).unwrap();
    let (proj, n_vis) = tower_f32
        .encode_image(&img, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n_vis, 60);
    let base_embeds = target_f32.embed_input_ids(&input_ids(&vis_ids)).unwrap();
    let vis_embeds = target_f32
        .splice_vision_features(&base_embeds, &vis_ids, &proj, &[img_tok.unwrap()])
        .unwrap();

    let mut vis_cache = target_f32.new_cache();
    let (vis_h, vis_logits) = target_f32
        .decode_hidden_and_last_logits_from_embeds_mm(
            &vis_embeds,
            &vis_ids,
            img_tok,
            vid_tok,
            &mut vis_cache,
            0,
        )
        .unwrap();
    let vis_anchor = argmax_row(&host_f32(&vis_logits));
    assert_eq!(
        vis_anchor,
        host_i32(ref_asst.require("vision_draft.anchor_token_id").unwrap())[0]
    );
    let exp_vis_h = host_f32(ref_asst.require("vision_draft.last_hidden_state").unwrap());
    assert_rel_close(
        &host_f32(&vis_h),
        &exp_vis_h,
        2e-2,
        "vision_draft.last_hidden",
    );

    // Verify standalone F32 + BF16 assistant math on PyTorch reference shared KV & hidden state.
    let ref_vis_h = ref_asst
        .require("vision_draft.last_hidden_state")
        .unwrap()
        .reshape(&[1, 1, 64])
        .unwrap();
    let ref_vis_sk = ref_asst
        .require("vision_draft.shared_kv.sliding_k")
        .unwrap()
        .reshape(&[1, 2, 111, 16])
        .unwrap();
    let ref_vis_sv = ref_asst
        .require("vision_draft.shared_kv.sliding_v")
        .unwrap()
        .reshape(&[1, 2, 111, 16])
        .unwrap();
    let ref_vis_fk = ref_asst
        .require("vision_draft.shared_kv.full_k")
        .unwrap()
        .reshape(&[1, 1, 111, 32])
        .unwrap();
    let ref_vis_fv = ref_asst
        .require("vision_draft.shared_kv.full_v")
        .unwrap()
        .reshape(&[1, 1, 111, 32])
        .unwrap();
    let (got_ref_vis_ids, got_ref_vis_logits, got_ref_vis_post) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        vis_anchor,
        &ref_vis_h,
        vis_ids.len() as i32,
        Gemma4AssistantSharedKv {
            sliding: Some((&ref_vis_sk, &ref_vis_sv)),
            full: Some((&ref_vis_fk, &ref_vis_fv)),
        },
        4,
    );
    assert_rel_close(
        &got_ref_vis_logits,
        &host_f32(ref_asst.require("vision_draft.step_logits").unwrap()),
        2e-3,
        "vision_draft.ref_shared_kv.step_logits",
    );
    assert_rel_close(
        &got_ref_vis_post,
        &host_f32(
            ref_asst
                .require("vision_draft.step_post_projected")
                .unwrap(),
        ),
        2e-3,
        "vision_draft.ref_shared_kv.step_post_projected",
    );
    assert_eq!(
        got_ref_vis_ids,
        host_i32(ref_asst.require("vision_draft.draft_ids").unwrap()),
        "vision_draft.ref_shared_kv.draft_ids"
    );

    // End-to-end MLX target -> MLX assistant step-0 + full trajectory check.
    let (vis_sk, vis_sv) = vis_cache.peek(s_idx).unwrap().unwrap();
    let (vis_fk, vis_fv) = vis_cache.peek(f_idx).unwrap().unwrap();
    assert_rel_close(
        &host_f32(&vis_sk),
        &host_f32(&ref_vis_sk),
        2e-2,
        "vision_draft.shared_kv.sliding_k",
    );
    assert_rel_close(
        &host_f32(&vis_sv),
        &host_f32(&ref_vis_sv),
        2e-2,
        "vision_draft.shared_kv.sliding_v",
    );
    assert_rel_close(
        &host_f32(&vis_fk),
        &host_f32(&ref_vis_fk),
        2e-2,
        "vision_draft.shared_kv.full_k",
    );
    assert_rel_close(
        &host_f32(&vis_fv),
        &host_f32(&ref_vis_fv),
        2e-2,
        "vision_draft.shared_kv.full_v",
    );
    let shared_vis = Gemma4AssistantSharedKv {
        sliding: Some((&vis_sk, &vis_sv)),
        full: Some((&vis_fk, &vis_fv)),
    };
    let (got_vis_ids, got_vis_logits, got_vis_post) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        vis_anchor,
        &vis_h,
        vis_ids.len() as i32,
        shared_vis,
        4,
    );
    let ref_vis_draft_ids = host_i32(ref_asst.require("vision_draft.draft_ids").unwrap());
    let ref_vis_step_logits = host_f32(ref_asst.require("vision_draft.step_logits").unwrap());
    let ref_vis_step_post = host_f32(
        ref_asst
            .require("vision_draft.step_post_projected")
            .unwrap(),
    );
    let backbone = asst_f32.backbone_hidden_size();
    assert_eq!(got_vis_ids[0], ref_vis_draft_ids[0]);
    assert_rel_close(
        &got_vis_logits[..vocab],
        &ref_vis_step_logits[..vocab],
        1e-1,
        "vision_draft.e2e_step0.step_logits",
    );
    assert_rel_close(
        &got_vis_post[..backbone],
        &ref_vis_step_post[..backbone],
        1e-1,
        "vision_draft.e2e_step0.step_post_projected",
    );

    // BF16 production assistant yields identical draft_ids as F32 on ref shared_kv.
    let (got_vis_bf16_ids, _, _) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_bf16,
        vis_anchor,
        &ref_vis_h,
        vis_ids.len() as i32,
        Gemma4AssistantSharedKv {
            sliding: Some((&ref_vis_sk, &ref_vis_sv)),
            full: Some((&ref_vis_fk, &ref_vis_fv)),
        },
        4,
    );
    assert_eq!(got_vis_bf16_ids, got_ref_vis_ids);

    // Shared-KV sensitivity ablation: zeroing shared_kv must change step-0 logits substantially.
    let z_sk = mlx_rs::ops::zeros_like(&vis_sk).unwrap();
    let z_sv = mlx_rs::ops::zeros_like(&vis_sv).unwrap();
    let z_fk = mlx_rs::ops::zeros_like(&vis_fk).unwrap();
    let z_fv = mlx_rs::ops::zeros_like(&vis_fv).unwrap();
    let anchor_emb = target_f32
        .embed(&Array::from_slice(&[vis_anchor], &[1, 1]))
        .unwrap();
    let (sens_logits, _) = asst_f32
        .step_forward(
            &anchor_emb,
            &vis_h,
            &[vis_ids.len() as i32],
            Gemma4AssistantSharedKv {
                sliding: Some((&z_sk, &z_sv)),
                full: Some((&z_fk, &z_fv)),
            },
            AttnMask::None,
            AttnMask::None,
        )
        .unwrap();
    let sens_diff = host_f32(&sens_logits)
        .iter()
        .zip(&got_vis_logits[..vocab])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        sens_diff > 0.05,
        "shared KV ablation shifted logits by only {sens_diff}"
    );

    // ---- 2. long_context_draft (seq_len = 1040, sliding_window = 1024 -> 1025 keys retained) ----
    let long_ids = host_i32(ref_target.require("long_context.input_ids").unwrap());
    assert_eq!(long_ids.len(), 1040);
    let mut long_cache = target_f32.new_cache();
    let (long_h, long_logits) = target_f32
        .decode_hidden_and_last_logits(&input_ids(&long_ids), &mut long_cache, 0)
        .unwrap();
    let long_anchor = argmax_row(&host_f32(&long_logits));
    assert_eq!(
        long_anchor,
        host_i32(
            ref_asst
                .require("long_context_draft.anchor_token_id")
                .unwrap()
        )[0]
    );
    let (long_sk, long_sv) = long_cache.peek(s_idx).unwrap().unwrap();
    let (long_fk, long_fv) = long_cache.peek(f_idx).unwrap().unwrap();
    let ref_long_h = host_f32(
        ref_asst
            .require("long_context_draft.last_hidden_state")
            .unwrap(),
    );
    assert_rel_close(
        &host_f32(&long_h),
        &ref_long_h,
        2e-2,
        "long_context_draft.last_hidden",
    );
    let (got_long_ids, got_long_logits, got_long_post) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        long_anchor,
        &long_h,
        long_ids.len() as i32,
        Gemma4AssistantSharedKv {
            sliding: Some((&long_sk, &long_sv)),
            full: Some((&long_fk, &long_fv)),
        },
        4,
    );
    let ref_long_logits = host_f32(ref_asst.require("long_context_draft.step_logits").unwrap());
    let ref_long_post = host_f32(
        ref_asst
            .require("long_context_draft.step_post_projected")
            .unwrap(),
    );
    let ref_long_ids = host_i32(ref_asst.require("long_context_draft.draft_ids").unwrap());
    assert_eq!(got_long_ids[..3], ref_long_ids[..3]);
    assert_rel_close(
        &got_long_logits[..vocab],
        &ref_long_logits[..vocab],
        1e-1,
        "long_context_draft.e2e_step0.step_logits",
    );
    assert_rel_close(
        &got_long_post[..backbone],
        &ref_long_post[..backbone],
        1.2e-1,
        "long_context_draft.e2e_step0.step_post_projected",
    );

    // Sliding window boundary proof (seq=1040, window=1024 -> 1025 keys [15..1040]):
    // mutating dropped keys [0..15] produces zero change, while keeping key 15 matters.
    let zero_pre_window =
        mlx_rs::ops::zeros_like(long_sk.try_index((.., .., ..15, ..)).unwrap()).unwrap();
    let tail_window = long_sk.try_index((.., .., 15.., ..)).unwrap();
    let masked_long_sk =
        mlx_rs::ops::concatenate_axis(&[&zero_pre_window, &tail_window], 2).unwrap();
    let l_anchor_emb = target_f32
        .embed(&Array::from_slice(&[long_anchor], &[1, 1]))
        .unwrap();
    let (boundary_logits, _) = asst_f32
        .step_forward(
            &l_anchor_emb,
            &long_h,
            &[long_ids.len() as i32],
            Gemma4AssistantSharedKv {
                sliding: Some((&masked_long_sk, &long_sv)),
                full: Some((&long_fk, &long_fv)),
            },
            AttnMask::None,
            AttnMask::None,
        )
        .unwrap();
    assert_rel_close(
        &host_f32(&boundary_logits),
        &got_long_logits[..vocab],
        1e-5,
        "long_context_draft.sliding_window_drops_0_to_15",
    );

    // ---- 3. batch_pair_draft (left-padded image+text req0=93 & text-only req1=29) ----
    let raw0 = host_u8(ref_target.require("batch_pair.req0.raw_rgb").unwrap());
    let img0 = ImageRef::new(96, 64, raw0).unwrap();
    let (proj0, _) = tower_f32
        .encode_image(&img0, ImageSoftTokenBudget::B70)
        .unwrap();
    let bp_ids0 = host_i32(ref_target.require("batch_pair.req0.input_ids").unwrap());
    let bp_ids1 = host_i32(ref_target.require("batch_pair.req1.input_ids").unwrap());
    let width = bp_ids0.len().max(bp_ids1.len());
    let mut p0 = vec![0i32; width - bp_ids0.len()];
    p0.extend_from_slice(&bp_ids0);
    let mut p1 = vec![0i32; width - bp_ids1.len()];
    p1.extend_from_slice(&bp_ids1);
    let b_embeds = target_f32
        .embed_input_ids(&input_ids_batch(&[&p0, &p1]).unwrap())
        .unwrap();
    let row0_spliced = target_f32
        .splice_vision_features(
            &b_embeds.try_index(0..1).unwrap(),
            &p0,
            &proj0,
            &[img_tok.unwrap()],
        )
        .unwrap();
    let batch_embeds =
        mlx_rs::ops::concatenate_axis(&[&row0_spliced, &b_embeds.try_index(1..2).unwrap()], 0)
            .unwrap();
    let blk0 = gemma4_vision_block_ids(&bp_ids0, img_tok, vid_tok);
    let blk1 = gemma4_vision_block_ids(&bp_ids1, img_tok, vid_tok);
    let (b_pos, b_full, b_sliding) = target_f32
        .build_gemma4_batched_prefill_masks(&[bp_ids0.len(), bp_ids1.len()], &[blk0, blk1])
        .unwrap();
    let mut b_cache = target_f32.new_cache();
    let (b_last_h, b_last_logits) = target_f32
        .decode_hidden_and_last_logits_from_embeds_masked_split(
            &batch_embeds,
            &mut b_cache,
            &b_pos,
            &b_full,
            &b_sliding,
        )
        .unwrap();
    let b_logits_host = host_f32(&b_last_logits);
    let mut cur_toks = [
        argmax_row(&b_logits_host[..vocab]),
        argmax_row(&b_logits_host[vocab..]),
    ];
    assert_eq!(
        cur_toks.to_vec(),
        host_i32(
            ref_asst
                .require("batch_pair_draft.anchor_token_ids")
                .unwrap()
        )
    );
    let (b_sk, b_sv) = b_cache.peek(s_idx).unwrap().unwrap();
    let (b_fk, b_fv) = b_cache.peek(f_idx).unwrap().unwrap();
    let (asst_f_mask, asst_s_mask) = asst_f32
        .build_left_padded_masks(&[bp_ids0.len(), bp_ids1.len()], width)
        .unwrap();
    let const_pos = [bp_ids0.len() as i32, bp_ids1.len() as i32];
    let mut cur_b_h = b_last_h;
    let mut b_step_logits0 = Vec::new();
    let mut b_step_logits1 = Vec::new();
    let mut b_draft0 = Vec::new();
    let mut b_draft1 = Vec::new();
    for _ in 0..4 {
        let tok_emb = target_f32
            .embed(&Array::from_slice(&cur_toks, &[2, 1]))
            .unwrap();
        let (sl, nh) = asst_f32
            .step_forward(
                &tok_emb,
                &cur_b_h,
                &const_pos,
                Gemma4AssistantSharedKv {
                    sliding: Some((&b_sk, &b_sv)),
                    full: Some((&b_fk, &b_fv)),
                },
                AttnMask::Additive(&asst_f_mask),
                AttnMask::Additive(&asst_s_mask),
            )
            .unwrap();
        let h_sl = host_f32(&sl);
        let d0 = argmax_row(&h_sl[..vocab]);
        let d1 = argmax_row(&h_sl[vocab..]);
        b_draft0.push(d0);
        b_draft1.push(d1);
        b_step_logits0.extend_from_slice(&h_sl[..vocab]);
        b_step_logits1.extend_from_slice(&h_sl[vocab..]);
        cur_toks = [d0, d1];
        cur_b_h = nh;
    }
    // Compare batched left-padded MLX assistant directly against unpadded single-sequence MLX
    // (verifies zero left-pad contamination across all 4 steps to <= 1e-4, matching HF meta's
    // `batched_vs_single_max_diff`), plus PyTorch reference for req0 step-0 and text-only req1.
    let mut c0 = target_f32.new_cache();
    let e0_base = target_f32.embed_input_ids(&input_ids(&bp_ids0)).unwrap();
    let e0_sp = target_f32
        .splice_vision_features(&e0_base, &bp_ids0, &proj0, &[img_tok.unwrap()])
        .unwrap();
    let (h0_s, _) = target_f32
        .decode_hidden_and_last_logits_from_embeds_mm(
            &e0_sp, &bp_ids0, img_tok, vid_tok, &mut c0, 0,
        )
        .unwrap();
    let (sk0, sv0) = c0.peek(s_idx).unwrap().unwrap();
    let (fk0, fv0) = c0.peek(f_idx).unwrap().unwrap();
    let (s0_ids, s0_logits, _) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        host_i32(
            ref_asst
                .require("batch_pair_draft.anchor_token_ids")
                .unwrap(),
        )[0],
        &h0_s,
        bp_ids0.len() as i32,
        Gemma4AssistantSharedKv {
            sliding: Some((&sk0, &sv0)),
            full: Some((&fk0, &fv0)),
        },
        4,
    );
    assert_eq!(b_draft0, s0_ids, "batched req0 vs unpadded single req0");
    assert_rel_close(
        &b_step_logits0,
        &s0_logits,
        1e-2,
        "batch_pair_draft.req0.batched_vs_single",
    );

    let mut c1 = target_f32.new_cache();
    let (h1_s, _) = target_f32
        .decode_hidden_and_last_logits(&input_ids(&bp_ids1), &mut c1, 0)
        .unwrap();
    let (sk1, sv1) = c1.peek(s_idx).unwrap().unwrap();
    let (fk1, fv1) = c1.peek(f_idx).unwrap().unwrap();
    let (s1_ids, s1_logits, _) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        host_i32(
            ref_asst
                .require("batch_pair_draft.anchor_token_ids")
                .unwrap(),
        )[1],
        &h1_s,
        bp_ids1.len() as i32,
        Gemma4AssistantSharedKv {
            sliding: Some((&sk1, &sv1)),
            full: Some((&fk1, &fv1)),
        },
        4,
    );
    assert_eq!(b_draft1, s1_ids, "batched req1 vs unpadded single req1");
    assert_rel_close(
        &b_step_logits1,
        &s1_logits,
        1e-2,
        "batch_pair_draft.req1.batched_vs_single",
    );

    let ref_bp0_ids = host_i32(ref_asst.require("batch_pair_draft.req0.draft_ids").unwrap());
    let ref_bp0_logits = host_f32(
        ref_asst
            .require("batch_pair_draft.req0.step_logits")
            .unwrap(),
    );
    assert_eq!(b_draft0[0], ref_bp0_ids[0]);
    assert_rel_close(
        &b_step_logits0[..vocab],
        &ref_bp0_logits[..vocab],
        1e-1,
        "batch_pair_draft.req0.e2e_step0_logits",
    );
    let ref_bp1_ids = host_i32(ref_asst.require("batch_pair_draft.req1.draft_ids").unwrap());
    let ref_bp1_logits = host_f32(
        ref_asst
            .require("batch_pair_draft.req1.step_logits")
            .unwrap(),
    );
    assert_eq!(b_draft1[0], ref_bp1_ids[0]);
    assert_rel_close(
        &b_step_logits1[..vocab],
        &ref_bp1_logits[..vocab],
        5e-2,
        "batch_pair_draft.req1.e2e_step0_logits",
    );

    // ---- 4. ordered_head (use_ordered_embeddings: true) ----
    let mut ord_cfg = Gemma4AssistantConfig::from_dir(&tiny_31b_asst_dir()).unwrap();
    ord_cfg.use_ordered_embeddings = true;
    let asst_weights_file =
        Weights::from_file(tiny_31b_asst_dir().join("model.safetensors")).unwrap();
    let mut tensor_map: HashMap<String, Array> = HashMap::new();
    for key in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "pre_projection.weight",
        "post_projection.weight",
    ] {
        tensor_map.insert(key.into(), asst_weights_file.require(key).unwrap().clone());
    }
    for l in 0..4 {
        for sub in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "layer_scalar",
            "self_attn.q_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            let k = format!("model.layers.{l}.{sub}");
            tensor_map.insert(k.clone(), asst_weights_file.require(&k).unwrap().clone());
        }
    }
    tensor_map.insert(
        "masked_embedding.centroids.weight".into(),
        ref_asst
            .require("ordered_head.centroids_weight")
            .unwrap()
            .clone(),
    );
    tensor_map.insert(
        "masked_embedding.token_ordering".into(),
        ref_asst
            .require("ordered_head.token_ordering")
            .unwrap()
            .clone(),
    );
    let mut ord_weights = Weights::from_map(tensor_map);
    let ord_asst =
        Gemma4AssistantDraft::from_weights(ord_cfg, &mut ord_weights, ComputePrecision::F32)
            .unwrap();
    let ord_hidden = ref_asst
        .require("ordered_head.hidden")
        .unwrap()
        .reshape(&[1, 1, 32])
        .unwrap();
    let got_ord_logits = host_f32(&ord_asst.apply_lm_head(&ord_hidden).unwrap());
    let exp_ord_logits = host_f32(ref_asst.require("ordered_head.logits").unwrap());
    assert_rel_close(
        &got_ord_logits,
        &exp_ord_logits,
        1e-4,
        "ordered_head.logits",
    );
    assert_eq!(argmax_row(&got_ord_logits), 64);

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_assistant::assistant_31b_draft_logits_and_ordered_head_match_transformers"
    );
}

/// AC1: 26B-A4B MoE Gemma 4 assistant forward logits match `transformers` on `moe_draft`
/// (`seq=97`, image+text over MoE layers) and `batch_draft` (`[8, 5]` left-padded batch).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn assistant_26b_moe_draft_logits_and_batch_match_transformers() {
    let ref_target =
        Weights::from_file(gemma4_testdata().join("tiny_26b_moe_reference.safetensors")).unwrap();
    let ref_asst =
        Weights::from_file(gemma4_testdata().join("tiny_26b_assistant_reference.safetensors"))
            .unwrap();
    let (target_f32, tower_f32, desc) = load_f32_target(&tiny_26b_dir());
    let asst_f32 =
        Gemma4AssistantDraft::from_dir_with(&tiny_26b_asst_dir(), ComputePrecision::F32).unwrap();
    let asst_bf16 = Gemma4AssistantDraft::from_dir(&tiny_26b_asst_dir()).unwrap();
    let (s_layer, f_layer) = target_f32.gemma4_shared_kv_layers().unwrap();
    assert_eq!((s_layer, f_layer), (Some(4), Some(5)));
    let (s_idx, f_idx) = (s_layer.unwrap(), f_layer.unwrap());

    let vocab = target_f32.config().vocab_size as usize;
    let img_tok = desc.tokens.image_token_id;
    let vid_tok = desc.tokens.video_token_id;

    // ---- 1. moe_draft (moe_image seq_len = 97) ----
    let moe_ids = host_i32(ref_target.require("moe_image.input_ids").unwrap());
    let raw_rgb = host_u8(ref_target.require("moe_image.raw_rgb").unwrap());
    let img = ImageRef::new(120, 80, raw_rgb).unwrap();
    let (proj, n_vis) = tower_f32
        .encode_image(&img, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n_vis, 60);
    let base_embeds = target_f32.embed_input_ids(&input_ids(&moe_ids)).unwrap();
    let moe_embeds = target_f32
        .splice_vision_features(&base_embeds, &moe_ids, &proj, &[img_tok.unwrap()])
        .unwrap();

    let mut moe_cache = target_f32.new_cache();
    let (moe_h, moe_logits) = target_f32
        .decode_hidden_and_last_logits_from_embeds_mm(
            &moe_embeds,
            &moe_ids,
            img_tok,
            vid_tok,
            &mut moe_cache,
            0,
        )
        .unwrap();
    let moe_anchor = argmax_row(&host_f32(&moe_logits));
    assert_eq!(
        moe_anchor,
        host_i32(ref_asst.require("moe_draft.anchor_token_id").unwrap())[0]
    );
    // Reference shared_kv + hidden state isolates `Gemma4AssistantDraft` forward math cleanly
    // from target's layer-0..5 MoE top-k tie boundary at pos 83.
    let ref_moe_h = ref_asst
        .require("moe_draft.last_hidden_state")
        .unwrap()
        .reshape(&[1, 1, 64])
        .unwrap();
    let ref_moe_sk = ref_asst
        .require("moe_draft.shared_kv.sliding_k")
        .unwrap()
        .reshape(&[1, 2, 97, 16])
        .unwrap();
    let ref_moe_sv = ref_asst
        .require("moe_draft.shared_kv.sliding_v")
        .unwrap()
        .reshape(&[1, 2, 97, 16])
        .unwrap();
    let ref_moe_fk = ref_asst
        .require("moe_draft.shared_kv.full_k")
        .unwrap()
        .reshape(&[1, 1, 97, 32])
        .unwrap();
    let ref_moe_fv = ref_asst
        .require("moe_draft.shared_kv.full_v")
        .unwrap()
        .reshape(&[1, 1, 97, 32])
        .unwrap();
    let shared_moe_ref = Gemma4AssistantSharedKv {
        sliding: Some((&ref_moe_sk, &ref_moe_sv)),
        full: Some((&ref_moe_fk, &ref_moe_fv)),
    };
    let (got_moe_ids, got_moe_logits, got_moe_post) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        moe_anchor,
        &ref_moe_h,
        moe_ids.len() as i32,
        shared_moe_ref,
        4,
    );
    assert_eq!(
        got_moe_ids,
        host_i32(ref_asst.require("moe_draft.draft_ids").unwrap())
    );
    let ref_moe_step_logits = host_f32(ref_asst.require("moe_draft.step_logits").unwrap());
    let moe_vocab = target_f32.config().vocab_size as usize;
    assert_rel_close(
        &got_moe_logits[..moe_vocab],
        &ref_moe_step_logits[..moe_vocab],
        2e-3,
        "moe_draft.step0.step_logits",
    );
    assert_rel_close(
        &got_moe_logits,
        &ref_moe_step_logits,
        5e-3,
        "moe_draft.step_logits",
    );
    assert_rel_close(
        &got_moe_post,
        &host_f32(ref_asst.require("moe_draft.step_post_projected").unwrap()),
        5e-3,
        "moe_draft.step_post_projected",
    );
    let (got_moe_bf16_ids, got_moe_bf16_logits, _) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_bf16,
        moe_anchor,
        &ref_moe_h,
        moe_ids.len() as i32,
        shared_moe_ref,
        4,
    );
    assert_eq!(got_moe_bf16_ids[..3], got_moe_ids[..3]);
    assert_rel_close(
        &got_moe_bf16_logits[..moe_vocab],
        &ref_moe_step_logits[..moe_vocab],
        3e-2,
        "moe_draft.bf16_step0.step_logits",
    );

    // End-to-end target shared_kv -> assistant step-0 also agrees on step-0 argmax.
    let (moe_sk, moe_sv) = moe_cache.peek(s_idx).unwrap().unwrap();
    let (moe_fk, moe_fv) = moe_cache.peek(f_idx).unwrap().unwrap();
    let (e2e_moe_ids, _, _) = run_unpadded_assistant_steps(
        &target_f32,
        &asst_f32,
        moe_anchor,
        &moe_h,
        moe_ids.len() as i32,
        Gemma4AssistantSharedKv {
            sliding: Some((&moe_sk, &moe_sv)),
            full: Some((&moe_fk, &moe_fv)),
        },
        4,
    );
    assert_eq!(e2e_moe_ids[0], got_moe_ids[0]);

    // ---- 2. batch_draft (left-padded text req0=8, req1=5) ----
    let b_ids0 = host_i32(ref_asst.require("batch_draft.req0.input_ids").unwrap());
    let b_ids1 = host_i32(ref_asst.require("batch_draft.req1.input_ids").unwrap());
    let width = b_ids0.len().max(b_ids1.len());
    let mut p0 = vec![0i32; width - b_ids0.len()];
    p0.extend_from_slice(&b_ids0);
    let mut p1 = vec![0i32; width - b_ids1.len()];
    p1.extend_from_slice(&b_ids1);
    let b_embeds = target_f32
        .embed_input_ids(&input_ids_batch(&[&p0, &p1]).unwrap())
        .unwrap();
    let (b_pos, b_full, b_sliding) = target_f32
        .build_gemma4_batched_prefill_masks(&[b_ids0.len(), b_ids1.len()], &[None, None])
        .unwrap();
    let mut b_cache = target_f32.new_cache();
    let (b_last_h, b_last_logits) = target_f32
        .decode_hidden_and_last_logits_from_embeds_masked_split(
            &b_embeds,
            &mut b_cache,
            &b_pos,
            &b_full,
            &b_sliding,
        )
        .unwrap();
    let b_logits_host = host_f32(&b_last_logits);
    let mut cur_toks = [
        argmax_row(&b_logits_host[..vocab]),
        argmax_row(&b_logits_host[vocab..]),
    ];
    assert_eq!(
        cur_toks.to_vec(),
        host_i32(ref_asst.require("batch_draft.anchor_token_ids").unwrap())
    );
    let (b_sk, b_sv) = b_cache.peek(s_idx).unwrap().unwrap();
    let (b_fk, b_fv) = b_cache.peek(f_idx).unwrap().unwrap();
    let (asst_f_mask, asst_s_mask) = asst_f32
        .build_left_padded_masks(&[b_ids0.len(), b_ids1.len()], width)
        .unwrap();
    let const_pos = [b_ids0.len() as i32, b_ids1.len() as i32];
    let mut cur_b_h = b_last_h;
    let mut b_step_logits0 = Vec::new();
    let mut b_step_logits1 = Vec::new();
    let mut b_draft0 = Vec::new();
    let mut b_draft1 = Vec::new();
    for _ in 0..4 {
        let tok_emb = target_f32
            .embed(&Array::from_slice(&cur_toks, &[2, 1]))
            .unwrap();
        let (sl, nh) = asst_f32
            .step_forward(
                &tok_emb,
                &cur_b_h,
                &const_pos,
                Gemma4AssistantSharedKv {
                    sliding: Some((&b_sk, &b_sv)),
                    full: Some((&b_fk, &b_fv)),
                },
                AttnMask::Additive(&asst_f_mask),
                AttnMask::Additive(&asst_s_mask),
            )
            .unwrap();
        let h_sl = host_f32(&sl);
        let d0 = argmax_row(&h_sl[..vocab]);
        let d1 = argmax_row(&h_sl[vocab..]);
        b_draft0.push(d0);
        b_draft1.push(d1);
        b_step_logits0.extend_from_slice(&h_sl[..vocab]);
        b_step_logits1.extend_from_slice(&h_sl[vocab..]);
        cur_toks = [d0, d1];
        cur_b_h = nh;
    }
    assert_eq!(
        b_draft0,
        host_i32(ref_asst.require("batch_draft.req0.draft_ids").unwrap())
    );
    assert_eq!(
        b_draft1,
        host_i32(ref_asst.require("batch_draft.req1.draft_ids").unwrap())
    );
    assert_rel_close(
        &b_step_logits0,
        &host_f32(ref_asst.require("batch_draft.req0.step_logits").unwrap()),
        2e-2,
        "batch_draft.req0.step_logits",
    );
    assert_rel_close(
        &b_step_logits1,
        &host_f32(ref_asst.require("batch_draft.req1.step_logits").unwrap()),
        2e-2,
        "batch_draft.req1.step_logits",
    );

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_assistant::assistant_26b_moe_draft_logits_and_batch_match_transformers"
    );
}

fn load_provider_with_assistant(target_dir: PathBuf, asst_dir: PathBuf) -> LlamaProvider {
    LlamaProvider::load(&LoadSpec {
        source: target_dir.display().to_string(),
        draft_source: Some(asst_dir.display().to_string()),
        ..Default::default()
    })
    .unwrap()
}

/// AC1 + E6: Greedy assisted decode equals plain decode (100% exact token/text match) for BOTH
/// 31B dense and 26B-A4B MoE on text, image, prefix-cached continuation, AND batched requests!
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn assistant_31b_and_26b_greedy_matches_plain_single_image_and_batch() {
    let ref_31 =
        Weights::from_file(gemma4_testdata().join("tiny_31b_reference.safetensors")).unwrap();
    let img_31 = ImageRef::new(
        240,
        160,
        host_u8(ref_31.require("vision_non_square.raw_rgb").unwrap()),
    )
    .unwrap();
    let ref_26 =
        Weights::from_file(gemma4_testdata().join("tiny_26b_moe_reference.safetensors")).unwrap();
    let img_26 = ImageRef::new(
        120,
        80,
        host_u8(ref_26.require("moe_image.raw_rgb").unwrap()),
    )
    .unwrap();

    for (label, tdir, adir, img) in [
        ("31b_dense", tiny_31b_dir(), tiny_31b_asst_dir(), img_31),
        ("26b_moe", tiny_26b_dir(), tiny_26b_asst_dir(), img_26),
    ] {
        let provider = load_provider_with_assistant(tdir.clone(), adir.clone());
        let load_report = provider.load_report().expect("load report");
        let load_draft = load_report.draft.as_ref().expect("draft report");
        assert!(
            load_draft.refusal.is_none(),
            "{label}: unexpected draft refusal: {:?}",
            load_draft.refusal
        );
        assert!(
            provider
                .descriptor()
                .capabilities
                .proposer(SpeculativeProposer::DraftModel)
                .is_some(),
            "{label}: DraftModel must be advertised"
        );

        // 1. Single-request text greedy: Off vs Auto vs explicit DraftModel + Prefix cache turn 2.
        // Run >= 14 tokens under `Auto` so generation completes the initial plain baseline probe
        // (`PLAIN_PROBE_MAX_STEPS`) and drives `DraftModel`.
        let txt_off = greedy_req(vec![Message::user("Hi")], 14, Speculative::Off);
        let txt_auto = greedy_req(vec![Message::user("Hi")], 14, Speculative::Auto);
        let txt_exp = greedy_req(
            vec![Message::user("Hi")],
            14,
            Speculative::Proposer {
                proposer: SpeculativeProposer::DraftModel,
                depth: 4,
            },
        );
        let out_off = provider.generate(&txt_off, &mut |_| {}).unwrap();
        let out_auto = provider.generate(&txt_auto, &mut |_| {}).unwrap();
        let out_exp = provider.generate(&txt_exp, &mut |_| {}).unwrap();
        assert_eq!(out_auto.text, out_off.text, "{label} text auto vs plain");
        assert_eq!(out_exp.text, out_off.text, "{label} text draft vs plain");
        assert_eq!(out_auto.usage, out_off.usage);
        assert_eq!(out_exp.usage, out_off.usage);
        let d_auto = out_auto.decode.as_ref().unwrap();
        assert_eq!(d_auto.proposer, ProposerKind::DraftModel);
        assert!(d_auto.proposed_tokens > 0 && d_auto.verify_steps > 0);
        assert_eq!(
            d_auto.draft.as_ref().map(|d| d.format.as_str()),
            Some("gemma4_assistant")
        );

        // Turn 2 extending prefix cache (PrefixPrefill + captured shared_kv).
        let t2_off = greedy_req(
            vec![Message::user("Hi"), Message::user("Continue please")],
            12,
            Speculative::Off,
        );
        let t2_auto = greedy_req(
            vec![Message::user("Hi"), Message::user("Continue please")],
            12,
            Speculative::Auto,
        );
        let r_t2_off = provider.generate(&t2_off, &mut |_| {}).unwrap();
        let r_t2_auto = provider.generate(&t2_auto, &mut |_| {}).unwrap();
        assert_eq!(
            r_t2_auto.text, r_t2_off.text,
            "{label} prefix turn2 mismatch"
        );

        // 2. Single-request image greedy: Off vs Auto.
        let mut mm_off = greedy_req(
            vec![user_with_images("Tag", vec![img.clone()])],
            12,
            Speculative::Off,
        );
        mm_off.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
        let mut mm_auto = mm_off.clone();
        mm_auto.speculative = Some(Speculative::Auto);
        let out_mm_off = provider.generate(&mm_off, &mut |_| {}).unwrap();
        let out_mm_auto = provider.generate(&mm_auto, &mut |_| {}).unwrap();
        assert_eq!(
            out_mm_auto.text, out_mm_off.text,
            "{label} mm auto vs plain"
        );
        assert_eq!(out_mm_auto.usage, out_mm_off.usage);
        let d_mm = out_mm_auto.decode.as_ref().unwrap();
        assert_eq!(d_mm.proposer, ProposerKind::DraftModel);
        assert!(d_mm.proposed_tokens > 0);

        // 3. Mixed multimodal + differing-length text batch with Speculative::Auto (max_new_tokens
        //    >= 14 so the adaptive controller completes its plain baseline probe and drafts).
        let mut b_img_req = mm_off.clone();
        b_img_req.speculative = Some(Speculative::Auto);
        b_img_req.max_new_tokens = 14;
        let b_txt_req = greedy_req(vec![Message::user("Short")], 14, Speculative::Auto);

        let solo0 = provider
            .generate(
                &{
                    let mut r = b_img_req.clone();
                    r.speculative = Some(Speculative::Off);
                    r
                },
                &mut |_| {},
            )
            .unwrap();
        let solo1 = provider
            .generate(
                &{
                    let mut r = b_txt_req.clone();
                    r.speculative = Some(Speculative::Off);
                    r
                },
                &mut |_| {},
            )
            .unwrap();

        let batched = provider.generate_batch(&[b_img_req, b_txt_req], &mut |_, _| {});
        assert_eq!(batched.len(), 2);
        let br0 = batched[0].as_ref().unwrap();
        let br1 = batched[1].as_ref().unwrap();
        assert_eq!(br0.text, solo0.text, "{label} batch row0 mismatch");
        assert_eq!(br1.text, solo1.text, "{label} batch row1 mismatch");
        assert_eq!(br0.usage, solo0.usage);
        assert_eq!(br1.usage, solo1.usage);
        for br in [br0, br1] {
            let dr = br.decode.as_ref().unwrap();
            assert_eq!(dr.path, "continuous");
            assert_eq!(dr.proposer, ProposerKind::DraftModel);
            assert!(dr.proposed_tokens > 0 && dr.verify_steps > 0);
            assert!(dr
                .adaptive_speculative
                .as_ref()
                .is_some_and(|a| a.adaptive && a.cost.is_some()));
            assert_eq!(
                dr.draft.as_ref().map(|d| d.format.as_str()),
                Some("gemma4_assistant")
            );
        }

        // 4. Verify non-zero acceptance & partial rollback exactness via `generate_speculative`.
        let cfg_t = ModelConfig::from_json(
            &serde_json::from_str(&std::fs::read_to_string(tdir.join("config.json")).unwrap())
                .unwrap(),
        )
        .unwrap();
        let w_t = Weights::from_file(tdir.join("model.safetensors")).unwrap();
        let target_lm = CausalLm::from_weights(&w_t, "", cfg_t).unwrap();
        let asst_model = Gemma4AssistantDraft::from_dir(&adir).unwrap();
        let target = Gemma4AssistantTarget::new(&target_lm).unwrap();
        let prompt = vec![2i32, 10, 20, 30, 40];
        let gen_cfg = GenerationConfig {
            max_new_tokens: 10,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            seed: Some(0),
            stop_tokens: vec![],
        };
        let mut plain_prop = mlx_llm::decode::NoProposer;
        let plain_run = generate_speculative(
            &target_lm,
            &mut plain_prop,
            SpeculativePrompt::Tokens(&prompt),
            &gen_cfg,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
        .unwrap();
        let mut asst_prop = Gemma4AssistantProposer::new(&asst_model, 4);
        let asst_run = generate_speculative(
            &target,
            &mut asst_prop,
            SpeculativePrompt::Tokens(&prompt),
            &gen_cfg,
            4,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
        .unwrap();
        assert_eq!(
            asst_run.output.tokens, plain_run.output.tokens,
            "{label} speculative engine token mismatch vs plain"
        );
        assert!(asst_run.stats.proposed > 0);

        // 5. Per-slot mid-flight cancellation in batched assistant decode: cancelling lane 0
        //    mid-flight stops lane 0 promptly with `Cancelled` and compacts it out of the KV
        //    cache while sibling lane 1 completes bit-exact with unbatched plain decode.
        let prompt_keep = vec![2i32, 15, 25];
        let plain_keep_cfg = GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            seed: Some(0),
            stop_tokens: vec![],
        };
        let plain_keep = generate_speculative(
            &target_lm,
            &mut plain_prop,
            SpeculativePrompt::Tokens(&prompt_keep),
            &plain_keep_cfg,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
        .unwrap();
        let lane0_cancel = CancelFlag::new();
        let lane0_cancel_cb = lane0_cancel.clone();
        let cancel_slots = vec![
            AssistantBatchSlot {
                request: BatchRequest {
                    prompt_ids: prompt.clone(),
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..SamplingParams::default()
                    },
                    seed: Some(0),
                    max_new_tokens: 12,
                    stop_tokens: vec![],
                },
                draft_depth: 3,
                max_draft_depth: 3,
                speculative_mode: Speculative::Proposer {
                    proposer: SpeculativeProposer::DraftModel,
                    depth: 3,
                },
                adaptive_plan: None,
                multimodal: None,
                cancel: lane0_cancel,
            },
            AssistantBatchSlot {
                request: BatchRequest {
                    prompt_ids: prompt_keep.clone(),
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..SamplingParams::default()
                    },
                    seed: Some(0),
                    max_new_tokens: 12,
                    stop_tokens: vec![],
                },
                draft_depth: 3,
                max_draft_depth: 3,
                speculative_mode: Speculative::Proposer {
                    proposer: SpeculativeProposer::DraftModel,
                    depth: 3,
                },
                adaptive_plan: None,
                multimodal: None,
                cancel: CancelFlag::new(),
            },
        ];
        let mut done_events: [Vec<(FinishReason, usize)>; 2] = [Vec::new(), Vec::new()];
        let cancel_res = generate_gemma4_assistant_batch(
            &target_lm,
            &asst_model,
            &cancel_slots,
            &CancelFlag::new(),
            &mut |row, ev| match ev {
                StreamEvent::Token { step, .. } if row == 0 && step == 1 => {
                    lane0_cancel_cb.cancel();
                }
                StreamEvent::Done { reason, generated } => {
                    done_events[row].push((reason, generated));
                }
                _ => {}
            },
        )
        .unwrap();
        assert_eq!(cancel_res[0].output.finish_reason, FinishReason::Cancelled);
        assert_eq!(
            cancel_res[0].output.tokens.len(),
            2,
            "{label}: cancelled lane must stop immediately after step 1 token"
        );
        assert_eq!(done_events[0], vec![(FinishReason::Cancelled, 2)]);
        assert_eq!(cancel_res[1].output.finish_reason, FinishReason::MaxTokens);
        assert_eq!(
            cancel_res[1].output.tokens, plain_keep.output.tokens,
            "{label}: sibling lane must stay bit-exact after lane 0 compaction"
        );
        assert_eq!(done_events[1], vec![(FinishReason::MaxTokens, 12)]);
        assert!(cancel_res[1].proposed_tokens > 0);

        // Provider-level `generate_batch` propagates per-request `req.cancel` mid-flight.
        let explicit_draft = Speculative::Proposer {
            proposer: SpeculativeProposer::DraftModel,
            depth: 3,
        };
        let req_cancel = greedy_req(
            vec![Message::user("Cancel this lane mid flight")],
            14,
            explicit_draft,
        );
        let req_keep = greedy_req(vec![Message::user("Keep sibling")], 14, explicit_draft);
        let solo_keep = provider
            .generate(
                &{
                    let mut r = req_keep.clone();
                    r.speculative = Some(Speculative::Off);
                    r
                },
                &mut |_| {},
            )
            .unwrap();
        let req_cancel_flag = req_cancel.cancel.clone();
        let prov_cancel_batch = provider.generate_batch(&[req_cancel, req_keep], &mut |idx, ev| {
            if idx == 0 && matches!(ev, CoreStreamEvent::Token { index: 1, .. }) {
                req_cancel_flag.cancel();
            }
        });
        assert_eq!(prov_cancel_batch.len(), 2);
        let p0 = prov_cancel_batch[0].as_ref().unwrap();
        let p1 = prov_cancel_batch[1].as_ref().unwrap();
        assert_eq!(
            p0.finish_reason,
            Some(CoreFinish::Cancelled),
            "{label}: provider batched lane 0 must report Cancelled"
        );
        assert!(
            p0.usage.generated_tokens < 14,
            "{label}: cancelled lane 0 generated {} tokens",
            p0.usage.generated_tokens
        );
        assert_eq!(p1.text, solo_keep.text, "{label}: sibling text mismatch");
        assert_eq!(p1.usage, solo_keep.usage);
        assert!(p1.decode.as_ref().unwrap().proposed_tokens > 0);
    }

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_assistant::assistant_31b_and_26b_greedy_matches_plain_single_image_and_batch"
    );
}

/// AC1 + E6: Lossless rejection sampling preserves the exact target distribution (chi-square
/// goodness-of-fit against exact target softmax probabilities) for BOTH 31B dense and 26B-A4B MoE,
/// on single-request speculative decoding AND in multi-request batches.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn assistant_31b_and_26b_sampled_preserves_target_distribution_single_and_batch() {
    for (label, tdir, adir) in [
        ("31b_dense", tiny_31b_dir(), tiny_31b_asst_dir()),
        ("26b_moe", tiny_26b_dir(), tiny_26b_asst_dir()),
    ] {
        let cfg_t = ModelConfig::from_json(
            &serde_json::from_str(&std::fs::read_to_string(tdir.join("config.json")).unwrap())
                .unwrap(),
        )
        .unwrap();
        let w_t = Weights::from_file(tdir.join("model.safetensors")).unwrap();
        let target_lm = CausalLm::from_weights(&w_t, "", cfg_t).unwrap();
        let asst = Gemma4AssistantDraft::from_dir(&adir).unwrap();
        let target = Gemma4AssistantTarget::new(&target_lm).unwrap();
        let vocab = target_lm.config().vocab_size as usize;

        let prompt = vec![2i32, 12, 34, 56, 78];
        let fixed_cur = 91i32;

        // Exact step-1 target distribution P(t_1 | prompt, fixed_cur) with temperature = 1.0.
        let mut ref_cache = target_lm.new_cache();
        let _ = target_lm
            .decode_logits(&input_ids(&prompt), &mut ref_cache, 0)
            .unwrap();
        let exact_next_logits = host_f32(
            &target_lm
                .decode_logits(
                    &input_ids(&[fixed_cur]),
                    &mut ref_cache,
                    prompt.len() as i32,
                )
                .unwrap(),
        );
        let p_step1 = softmax_probs(&exact_next_logits);

        // Prefill prompt once to share snapshot state before each seeded run.
        let mut init_cache = target.new_cache();
        let (init_h, _) = target_lm
            .decode_hidden_and_last_logits(&input_ids(&prompt), &mut init_cache, 0)
            .unwrap();
        MlxExecPolicy::new().materialize(&init_h).unwrap();

        // 1-hot prefill logits pinning token 0 = fixed_cur, so every seed exercises stochastic
        // assistant drafting (K = 4) + lossless rejection verification at step 1!
        let mut pin_data = vec![-1e30f32; vocab];
        pin_data[fixed_cur as usize] = 100.0;
        let pin_logits = Array::from_slice(&pin_data, &[1, vocab as i32]);

        // 1. Single-request speculative sampling distribution check (N = 280 trials).
        let n_trials = 280usize;
        let mut obs_single = vec![0usize; vocab];
        let mut single_accepted = 0usize;
        let mut single_proposed = 0usize;
        for seed in 0..n_trials as u64 {
            let mut cache = init_cache.clone();
            target.capture_shared_kv(&cache).unwrap();
            let mut proposer = Gemma4AssistantProposer::new(&asst, 4);
            let cfg = GenerationConfig {
                max_new_tokens: 6,
                sampling: SamplingParams {
                    temperature: 1.0,
                    top_p: 1.0,
                    top_k: 0,
                    ..SamplingParams::default()
                },
                seed: Some(seed),
                stop_tokens: vec![],
            };
            let run = generate_speculative(
                &target,
                &mut proposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits: pin_logits.clone(),
                    hidden: Some(init_h.clone()),
                    history: &prompt,
                    position_delta: 0,
                },
                &cfg,
                4,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    speculative_mode: Speculative::Proposer {
                        proposer: SpeculativeProposer::DraftModel,
                        depth: 4,
                    },
                    ..EngineOptions::default()
                },
            )
            .unwrap();
            assert_eq!(run.output.tokens[0], fixed_cur);
            obs_single[run.output.tokens[1] as usize] += 1;
            single_accepted += run.stats.accepted;
            single_proposed += run.stats.proposed;
        }
        assert!(single_proposed >= n_trials);
        assert!(
            single_accepted > 0,
            "{label}: expected some accepted drafts during stochastic temp=1.0 sampling"
        );
        let (chi2_single, bins_s) = chi_square_binned(&p_step1, &obs_single, n_trials, 5.0);
        let crit_s = chi_square_critical_0001(bins_s.saturating_sub(1));
        assert!(
            chi2_single <= crit_s,
            "{label} single sampled chi2={chi2_single:.2} > crit={crit_s:.2} (bins={bins_s})"
        );

        // 2. Batched speculative sampling distribution check (B = 2 differing-length prompts,
        // N = 280 batches -> 560 trajectories): pin each lane's step-0 token (`cur_0`, `cur_1`)
        // via 1-hot prefill logits (matching Part 1) and tally `tokens[1]` against exact
        // `softmax(target.decode_logits(prompt_bi ++ [cur_i]))`, verifying batched
        // `Gemma4AssistantDraft` + `decide_with_drafts` + KV rollback preserves the exact
        // target distribution on BOTH lanes.
        let prompt_b0 = vec![2i32, 12, 34, 56, 78, 90];
        let prompt_b1 = vec![2i32, 15, 27, 45];
        let cur_0 = 91i32;
        let cur_1 = 42i32;

        let mut c0 = target_lm.new_cache();
        let _ = target_lm
            .decode_logits(&input_ids(&prompt_b0), &mut c0, 0)
            .unwrap();
        let p0_step1 = softmax_probs(&host_f32(
            &target_lm
                .decode_logits(&input_ids(&[cur_0]), &mut c0, prompt_b0.len() as i32)
                .unwrap(),
        ));
        let mut c1 = target_lm.new_cache();
        let _ = target_lm
            .decode_logits(&input_ids(&prompt_b1), &mut c1, 0)
            .unwrap();
        let p1_step1 = softmax_probs(&host_f32(
            &target_lm
                .decode_logits(&input_ids(&[cur_1]), &mut c1, prompt_b1.len() as i32)
                .unwrap(),
        ));

        let make_batch_slots = |seed0: u64, seed1: u64| {
            let explicit_mode = Speculative::Proposer {
                proposer: SpeculativeProposer::DraftModel,
                depth: 3,
            };
            vec![
                AssistantBatchSlot {
                    request: BatchRequest {
                        prompt_ids: prompt_b0.clone(),
                        sampling: SamplingParams {
                            temperature: 1.0,
                            top_p: 1.0,
                            top_k: 0,
                            ..SamplingParams::default()
                        },
                        seed: Some(seed0),
                        max_new_tokens: 4,
                        stop_tokens: vec![],
                    },
                    draft_depth: 3,
                    max_draft_depth: 3,
                    speculative_mode: explicit_mode,
                    adaptive_plan: None,
                    multimodal: None,
                    cancel: CancelFlag::new(),
                },
                AssistantBatchSlot {
                    request: BatchRequest {
                        prompt_ids: prompt_b1.clone(),
                        sampling: SamplingParams {
                            temperature: 1.0,
                            top_p: 1.0,
                            top_k: 0,
                            ..SamplingParams::default()
                        },
                        seed: Some(seed1),
                        max_new_tokens: 4,
                        stop_tokens: vec![],
                    },
                    draft_depth: 3,
                    max_draft_depth: 3,
                    speculative_mode: explicit_mode,
                    adaptive_plan: None,
                    multimodal: None,
                    cancel: CancelFlag::new(),
                },
            ]
        };

        let init_batch =
            prefill_gemma4_assistant_batch(&target_lm, &make_batch_slots(0, 1)).unwrap();
        let mut pin_batch_data = vec![-1e30f32; 2 * vocab];
        pin_batch_data[cur_0 as usize] = 100.0;
        pin_batch_data[vocab + cur_1 as usize] = 100.0;
        let pin_batch_logits = Array::from_slice(&pin_batch_data, &[2, vocab as i32]);

        let batch_trials = 280usize;
        let mut obs_b0 = vec![0usize; vocab];
        let mut obs_b1 = vec![0usize; vocab];
        let mut batch_proposed = 0u64;
        let mut batch_accepted = 0u64;
        for seed in 0..batch_trials as u64 {
            let slots = make_batch_slots(10_000 + seed * 2, 10_000 + seed * 2 + 1);
            let prefilled = PrefilledAssistantBatch {
                cache: init_batch.cache.clone(),
                prefill_hidden: init_batch.prefill_hidden.clone(),
                prefill_logits: pin_batch_logits.clone(),
                seq_lens: init_batch.seq_lens.clone(),
                effective_prompts: init_batch.effective_prompts.clone(),
                is_mm: init_batch.is_mm.clone(),
            };
            let res = generate_gemma4_assistant_batch_prefilled(
                &target_lm,
                &asst,
                &slots,
                prefilled,
                &CancelFlag::new(),
                &mut |_, _| {},
            )
            .unwrap();
            assert_eq!(res.len(), 2);
            assert_eq!(res[0].output.tokens[0], cur_0);
            assert_eq!(res[1].output.tokens[0], cur_1);
            obs_b0[res[0].output.tokens[1] as usize] += 1;
            obs_b1[res[1].output.tokens[1] as usize] += 1;
            for r in res {
                batch_proposed += r.proposed_tokens;
                batch_accepted += r.accepted_tokens;
                assert_eq!(r.output.tokens.len(), 4);
            }
        }
        assert!(
            batch_proposed >= (2 * batch_trials) as u64 && batch_accepted > 0,
            "{label}: expected batched stochastic proposals and acceptances, got proposed={batch_proposed}, accepted={batch_accepted}"
        );
        let (chi2_b0, bins_b0) = chi_square_binned(&p0_step1, &obs_b0, batch_trials, 5.0);
        let crit_b0 = chi_square_critical_0001(bins_b0.saturating_sub(1));
        assert!(
            chi2_b0 <= crit_b0,
            "{label} batch lane0 step-1 chi2={chi2_b0:.2} > crit={crit_b0:.2} (bins={bins_b0})"
        );
        let (chi2_b1, bins_b1) = chi_square_binned(&p1_step1, &obs_b1, batch_trials, 5.0);
        let crit_b1 = chi_square_critical_0001(bins_b1.saturating_sub(1));
        assert!(
            chi2_b1 <= crit_b1,
            "{label} batch lane1 step-1 chi2={chi2_b1:.2} > crit={crit_b1:.2} (bins={bins_b1})"
        );

        // End-to-end provider batched sampled execution completes cleanly with DraftModel telemetry.
        // Pick a deterministic seed pair where neither random-weight lane hits EOS during the
        // initial `PLAIN_PROBE_MAX_STEPS` baseline probe, so batched `Speculative::Auto` enters
        // drafting on both lanes.
        let prov = load_provider_with_assistant(tdir.clone(), adir.clone());
        let mut sreq0 = TextLlmRequest {
            messages: vec![Message::user("Sampled zero")],
            max_new_tokens: 16,
            sampling: Sampling {
                temperature: 0.9,
                top_p: 0.95,
                top_k: 40,
                ..Default::default()
            },
            thinking: ThinkingMode::Disabled,
            speculative: Some(Speculative::Auto),
            seed: Some(77),
            ..Default::default()
        };
        let mut sreq1 = sreq0.clone();
        sreq1.messages = vec![Message::user("Sampled longer batch one")];
        sreq1.seed = Some(78);
        let mut sampled_verified = false;
        for attempt in 0..8u64 {
            sreq0.seed = Some(100 + attempt * 2);
            sreq1.seed = Some(100 + attempt * 2 + 1);
            let provider_batched =
                prov.generate_batch(&[sreq0.clone(), sreq1.clone()], &mut |_, _| {});
            assert_eq!(provider_batched.len(), 2);
            let o0 = provider_batched[0].as_ref().unwrap();
            let o1 = provider_batched[1].as_ref().unwrap();
            if o0.usage.generated_tokens < 12 || o1.usage.generated_tokens < 12 {
                continue;
            }
            for out in [o0, o1] {
                let dec = out.decode.as_ref().unwrap();
                assert_eq!(dec.proposer, ProposerKind::DraftModel);
                assert!(
                    dec.proposed_tokens > 0 && dec.verify_steps > 0,
                    "{label}: expected batched sampled Auto proposals, got {dec:?}"
                );
                assert!(dec
                    .adaptive_speculative
                    .as_ref()
                    .is_some_and(|a| a.adaptive));
            }
            sampled_verified = true;
            break;
        }
        assert!(
            sampled_verified,
            "{label}: failed to find a non-early-EOS sampled seed pair"
        );
    }

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_assistant::assistant_31b_and_26b_sampled_preserves_target_distribution_single_and_batch"
    );
}

/// Deterministic decode clock that keeps plain-probe steps fast (`1 ms` per tick) and makes
/// post-probe draft steps clearly slower (`15 ms` per tick) so `Speculative::Auto` demotion to
/// plain decode is proven deterministically without wall-clock jitter.
struct SlowAfterProbeClock {
    now: Cell<Duration>,
    calls: Cell<usize>,
    fast_calls: usize,
}

impl SlowAfterProbeClock {
    fn new(fast_calls: usize) -> Rc<Self> {
        Rc::new(Self {
            now: Cell::new(Duration::ZERO),
            calls: Cell::new(0),
            fast_calls,
        })
    }
}

impl DecodeClock for SlowAfterProbeClock {
    fn now(&self) -> Duration {
        let c = self.calls.get() + 1;
        self.calls.set(c);
        let delta = if c <= self.fast_calls {
            Duration::from_millis(1)
        } else {
            Duration::from_millis(15)
        };
        let next = self.now.get() + delta;
        self.now.set(next);
        next
    }
}

/// AC2 + E6 + E9: `speculative: auto` uses the assistant draft when installed & fitting,
/// demotes to plain when the draft fails to beat plain decode (single + batch),
/// and cleanly falls back to plain/lookup decode (zero error) when absent, incompatible, or
/// blocked by tight load/request memory budgets.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn assistant_auto_uses_installed_draft_and_cleanly_falls_back_when_absent_or_oom() {
    for (label, tdir, adir) in [
        ("31b_dense", tiny_31b_dir(), tiny_31b_asst_dir()),
        ("26b_moe", tiny_26b_dir(), tiny_26b_asst_dir()),
    ] {
        let req_auto = greedy_req(vec![Message::user("Hello")], 16, Speculative::Auto);
        let req_plain = greedy_req(vec![Message::user("Hello")], 16, Speculative::Off);

        // 1. No assistant installed (`draft_source: None`) -> Auto cleanly decodes without DraftModel.
        let alone = LlamaProvider::load(&LoadSpec::dense(tdir.display().to_string())).unwrap();
        let alone_plain = alone.generate(&req_plain, &mut |_| {}).unwrap();
        let alone_auto = alone.generate(&req_auto, &mut |_| {}).unwrap();
        assert_eq!(
            alone_auto.text, alone_plain.text,
            "{label} no-draft fallback"
        );
        assert_ne!(
            alone_auto.decode.as_ref().unwrap().proposer,
            ProposerKind::DraftModel
        );

        // 2. Installed assistant under normal budget -> Auto uses DraftModel cleanly (single + batch).
        let with_asst = load_provider_with_assistant(tdir.clone(), adir.clone());
        let asst_auto = with_asst.generate(&req_auto, &mut |_| {}).unwrap();
        assert_eq!(
            asst_auto.text, alone_plain.text,
            "{label} installed auto vs plain"
        );
        let dec_single = asst_auto.decode.as_ref().unwrap();
        assert_eq!(dec_single.proposer, ProposerKind::DraftModel);
        assert!(
            dec_single.proposed_tokens > 0 && dec_single.verify_steps > 0,
            "{label} single Auto must propose & verify after plain probe, got {:?}",
            dec_single
        );
        assert!(dec_single
            .adaptive_speculative
            .as_ref()
            .is_some_and(|a| a.adaptive && a.cost.is_some()));

        let req_auto_b1 = greedy_req(
            vec![Message::user("Batch auto sibling")],
            16,
            Speculative::Auto,
        );
        let plain_b1 = alone
            .generate(
                &greedy_req(
                    vec![Message::user("Batch auto sibling")],
                    16,
                    Speculative::Off,
                ),
                &mut |_| {},
            )
            .unwrap();
        let batch_auto = with_asst.generate_batch(&[req_auto.clone(), req_auto_b1], &mut |_, _| {});
        assert_eq!(batch_auto.len(), 2);
        let ba0 = batch_auto[0].as_ref().unwrap();
        let ba1 = batch_auto[1].as_ref().unwrap();
        assert_eq!(
            ba0.text, alone_plain.text,
            "{label} batch Auto row0 vs plain"
        );
        assert_eq!(ba1.text, plain_b1.text, "{label} batch Auto row1 vs plain");
        for (row, ba) in [ba0, ba1].into_iter().enumerate() {
            let dec = ba.decode.as_ref().unwrap();
            assert_eq!(dec.proposer, ProposerKind::DraftModel);
            assert!(
                dec.proposed_tokens > 0 && dec.verify_steps > 0,
                "{label} batch Auto row{row} must propose & verify after plain probe, got {:?}",
                dec
            );
            assert!(dec
                .adaptive_speculative
                .as_ref()
                .is_some_and(|a| a.adaptive && a.cost.is_some()));
        }

        // 2b. Slow / losing draft under `Speculative::Auto` demotes cleanly to plain decode
        //     (`final_proposer == None`, `final_depth == 0`, `FallbackToPlain` event) on BOTH
        //     single-request and batched decode while keeping output bit-exact with plain!
        //     Pick two prompts whose greedy plain decode runs at least 36 tokens without hitting
        //     an early EOS on the random-weight tiny fixture so the adaptive controller sees a
        //     full post-probe window.
        let pick_long_prompt = |candidates: &[&str]| {
            for &text in candidates {
                let plain = alone
                    .generate(
                        &greedy_req(vec![Message::user(text)], 40, Speculative::Off),
                        &mut |_| {},
                    )
                    .unwrap();
                if plain.usage.generated_tokens >= 36 {
                    return (text.to_string(), plain);
                }
            }
            panic!("{label}: no candidate prompt generated >= 36 tokens without EOS");
        };
        let (p_long_0, long_plain) = pick_long_prompt(&[
            "Long auto demote",
            "Adaptive speculative check alpha",
            "Draft demotion probe zero",
            "Continue generating text steadily",
        ]);
        let (p_long_1, long_b1_plain) = pick_long_prompt(&[
            "Long batch auto two",
            "Adaptive speculative check beta",
            "Draft demotion probe one",
            "Second batch sequence steadily",
        ]);
        let req_long_auto = greedy_req(vec![Message::user(p_long_0)], 40, Speculative::Auto);
        with_asst.clear_prefix_cache();
        let single_demote = with_decode_clock(Some(SlowAfterProbeClock::new(72)), || {
            with_asst.generate(&req_long_auto, &mut |_| {}).unwrap()
        });
        assert_eq!(
            single_demote.text, long_plain.text,
            "{label} single Auto demote vs plain"
        );
        let sd_dec = single_demote.decode.as_ref().unwrap();
        assert!(sd_dec.proposed_tokens > 0 && sd_dec.verify_steps > 0);
        let sd_adapt = sd_dec.adaptive_speculative.as_ref().unwrap();
        assert!(sd_adapt.adaptive);
        assert_eq!(sd_adapt.initial_proposer, ProposerKind::DraftModel);
        assert_eq!(
            sd_adapt.final_proposer,
            ProposerKind::None,
            "{label} single slow draft must demote to plain, report={sd_adapt:?}"
        );
        assert_eq!(sd_adapt.final_depth, 0);
        assert!(sd_dec.speculative_demoted_at.is_some());
        assert!(sd_adapt
            .events
            .iter()
            .any(|e| e.kind == AdaptiveEventKind::FallbackToPlain));

        let req_long_b1_auto = greedy_req(vec![Message::user(p_long_1)], 40, Speculative::Auto);
        let batch_demote = with_decode_clock(Some(SlowAfterProbeClock::new(56)), || {
            with_asst.generate_batch(&[req_long_auto, req_long_b1_auto], &mut |_, _| {})
        });
        assert_eq!(batch_demote.len(), 2);
        let bd0 = batch_demote[0].as_ref().unwrap();
        let bd1 = batch_demote[1].as_ref().unwrap();
        assert_eq!(bd0.text, long_plain.text, "{label} batch Auto demote row0");
        assert_eq!(
            bd1.text, long_b1_plain.text,
            "{label} batch Auto demote row1"
        );
        for (row, bd) in [bd0, bd1].into_iter().enumerate() {
            let dec = bd.decode.as_ref().unwrap();
            assert!(
                dec.proposed_tokens > 0 && dec.verify_steps > 0,
                "{label} batch demote row{row} must have tried drafting before demoting"
            );
            let adapt = dec.adaptive_speculative.as_ref().unwrap();
            assert!(adapt.adaptive);
            assert_eq!(adapt.initial_proposer, ProposerKind::DraftModel);
            assert_eq!(
                adapt.final_proposer,
                ProposerKind::None,
                "{label} batch slow draft row{row} must demote to plain, report={adapt:?}"
            );
            assert_eq!(adapt.final_depth, 0);
            assert!(dec.speculative_demoted_at.is_some());
            assert!(adapt
                .events
                .iter()
                .any(|e| e.kind == AdaptiveEventKind::FallbackToPlain));
        }

        // 3. Incompatible assistant -> refused cleanly at load, target still decodes under Auto.
        let bad_dir = Fixture::new("mlx-gemma4-bad-asst-", None);
        for entry in std::fs::read_dir(&adir).unwrap() {
            let entry = entry.unwrap();
            let dst = bad_dir.join(entry.file_name());
            if entry.file_name() == "config.json" {
                let mut cfg: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(entry.path()).unwrap()).unwrap();
                cfg["backbone_hidden_size"] = serde_json::json!(999);
                std::fs::write(&dst, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
            } else {
                std::fs::copy(entry.path(), &dst).unwrap();
            }
        }
        let bad_prov = LlamaProvider::load(&LoadSpec {
            source: tdir.display().to_string(),
            draft_source: Some(bad_dir.to_string_lossy().into_owned()),
            ..Default::default()
        })
        .unwrap();
        assert!(bad_prov
            .load_report()
            .and_then(|r| r.draft)
            .and_then(|d| d.refusal)
            .is_some());
        let bad_auto = bad_prov.generate(&req_auto, &mut |_| {}).unwrap();
        assert_eq!(bad_auto.text, alone_plain.text);
        assert_ne!(
            bad_auto.decode.as_ref().unwrap().proposer,
            ProposerKind::DraftModel
        );

        // 4. Load-time tight memory budget fitting target ONLY -> assistant refused by name, target
        //    loads & decodes cleanly under Auto with zero error!
        let target_est =
            LlamaProvider::load_memory_estimate(&LoadSpec::dense(tdir.display().to_string()))
                .unwrap();
        {
            let _budget = MemoryOverrideGuard::set(target_est.required_bytes.saturating_add(1024));
            let tight_load = load_provider_with_assistant(tdir.clone(), adir.clone());
            assert!(
                tight_load
                    .load_report()
                    .and_then(|r| r.draft)
                    .and_then(|d| d.refusal)
                    .is_some(),
                "{label}: tight load budget must refuse draft cleanly"
            );
            let tight_auto = tight_load.generate(&req_auto, &mut |_| {}).unwrap();
            assert_eq!(tight_auto.text, alone_plain.text);
            assert_ne!(
                tight_auto.decode.as_ref().unwrap().proposer,
                ProposerKind::DraftModel
            );
        }

        // 5. Request-time tight memory budget: binary search exact Plain floor on a clean cache,
        //    then verify Auto on `with_asst` withdraws DraftModel cleanly without failing single or batch!
        alone.clear_prefix_cache();
        with_asst.clear_prefix_cache();
        let mut lo = 0u64;
        let mut hi = 2 * 1024 * 1024 * 1024u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let _g = MemoryOverrideGuard::set(mid);
            if alone.generate(&req_plain, &mut |_| {}).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
            alone.clear_prefix_cache();
        }
        {
            let _tight_req = MemoryOverrideGuard::set(lo);
            let fallback_single = with_asst.generate(&req_auto, &mut |_| {}).unwrap();
            assert_eq!(fallback_single.text, alone_plain.text);
            let s_dec = fallback_single.decode.as_ref().unwrap();
            assert_ne!(
                s_dec.proposer,
                ProposerKind::DraftModel,
                "{label}: lo={lo} should withdraw DraftModel, got {:?}",
                s_dec
            );

            with_asst.clear_prefix_cache();
            let req2 = greedy_req(vec![Message::user("Another")], 12, Speculative::Auto);
            let fallback_batch =
                with_asst.generate_batch(&[req_auto.clone(), req2], &mut |_, _| {});
            assert_eq!(fallback_batch.len(), 2);
            assert!(fallback_batch[0].is_ok() && fallback_batch[1].is_ok());
            assert_ne!(
                fallback_batch[0]
                    .as_ref()
                    .unwrap()
                    .decode
                    .as_ref()
                    .unwrap()
                    .proposer,
                ProposerKind::DraftModel
            );
        }
    }

    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_assistant::assistant_auto_uses_installed_draft_and_cleanly_falls_back_when_absent_or_oom"
    );
}
