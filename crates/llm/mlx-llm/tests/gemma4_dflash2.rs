//! RedHatAI DFlash2 block draft (`DFlash2DraftModel`, SW-7413) parity, greedy text + image
//! exactness, sampled distribution preservation on drafted/verified `tokens[1]`, and dual-draft
//! `Speculative::Auto` selection (Assistant vs DFlash2) proofs on MLX Metal.

use std::path::PathBuf;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::multiply;
use mlx_rs::{Array, Dtype};

use mlx_llm::core_llm::{
    BlockDraftConfig, Content, Gemma4Descriptor, ImageRef, ImageSoftTokenBudget, LoadSpec, Message,
    ProposerKind, Quantize, Role, Sampling, Speculative, SpeculativeProposer, TextLlm,
    TextLlmRequest, ThinkingMode, AVAILABLE_MEMORY_OVERRIDE,
};
use mlx_llm::decode::{
    generate_speculative, BlockDraftProposer, CancelFlag, EngineOptions, GenerationConfig,
    SpeculativePrompt, TappedCausalLm,
};
use mlx_llm::models::dflash2::DFlash2Draft;
use mlx_llm::models::gemma4_vision::Gemma4VisionTower;
use mlx_llm::models::BlockDraft;
use mlx_llm::primitives::nn::input_ids;
use mlx_llm::primitives::sampler::{shaped_candidates, SamplingParams};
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

fn tiny_31b_dflash2_dir() -> PathBuf {
    gemma4_testdata().join("tiny_31b_dflash2")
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn best_path(candidates: &[i32], scores: &[f32], n: usize) -> Vec<i32> {
    let k = candidates.len() / n;
    let mut from = 0;
    let mut path = Vec::with_capacity(n);
    for row in 0..n {
        let row_scores = &scores[(row * k + from) * k..][..k];
        from = (0..k).fold(0, |best, i| {
            if row_scores[i] > row_scores[best] {
                i
            } else {
                best
            }
        });
        path.push(candidates[row * k + from]);
    }
    path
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
            .expect("tiny_31b ships gemma4_vision weights");
    (lm, tower, desc)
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

/// AC1: RedHatAI DFlash2 numerical parity against `tiny_31b_dflash2_reference.safetensors`
/// (verifying 1-based->0-based target layer outputs `[0, 2, 4]`, raw unscaled `embed_tokens`,
/// raw unsoftcapped `lm_head`, candidates, scores, and greedy path), PLUS end-to-end greedy text
/// and vision (`vision_non_square`) exactness vs plain decoding on MLX Metal.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn dflash2_31b_forward_parity_and_greedy_text_image_match_plain() {
    let ref_target =
        Weights::from_file(gemma4_testdata().join("tiny_31b_reference.safetensors")).unwrap();
    let ref_df =
        Weights::from_file(gemma4_testdata().join("tiny_31b_dflash2_reference.safetensors"))
            .unwrap();

    let (target_f32, tower_f32, desc) = load_f32_target(&tiny_31b_dir());
    let dcfg = BlockDraftConfig::read(&tiny_31b_dflash2_dir()).unwrap();
    assert_eq!(dcfg.target_layer_ids, [0, 2, 4]);
    assert_eq!(dcfg.context_rows(), Some(63));
    let mut dweights = Weights::from_dir(tiny_31b_dflash2_dir()).unwrap();
    let dflash2 = DFlash2Draft::from_weights(&mut dweights, dcfg.clone(), None).unwrap();
    let draft = BlockDraft::DFlash2(dflash2);
    let BlockDraft::DFlash2(dflash2_ref) = &draft else {
        unreachable!()
    };

    // 1. Run `vision_non_square` prefill collecting 0-based decoder layer outputs [0, 2, 4].
    let vis_ids = host_i32(ref_target.require("vision_non_square.input_ids").unwrap());
    let raw_rgb = host_u8(ref_target.require("vision_non_square.raw_rgb").unwrap());
    let img = ImageRef::new(240, 160, raw_rgb).unwrap();
    let (_e2e_proj, n_vis) = tower_f32
        .encode_image(&img, ImageSoftTokenBudget::B70)
        .unwrap();
    assert_eq!(n_vis, 60);
    // Use the exact reference projected vision features for tight taps numerical parity
    // (isolating decoder tap parity from Rust-vs-PIL resize differences).
    let ref_proj = ref_target
        .require("vision_non_square.projected")
        .unwrap()
        .as_dtype(Dtype::Float32)
        .unwrap();
    let base_embeds = target_f32.embed_input_ids(&input_ids(&vis_ids)).unwrap();
    let vis_embeds = target_f32
        .splice_vision_features(
            &base_embeds,
            &vis_ids,
            &ref_proj,
            &[desc.tokens.image_token_id.unwrap()],
        )
        .unwrap();

    let mut vis_cache = target_f32.new_cache();
    let (full_taps, _vis_logits) = target_f32
        .prefill_tapped_from_embeds_mm(
            &vis_embeds,
            &vis_ids,
            desc.tokens.image_token_id,
            desc.tokens.video_token_id,
            &mut vis_cache,
            0,
            &dcfg.target_layer_ids,
            None,
        )
        .unwrap();
    let exp_taps = host_f32(ref_df.require("taps").unwrap());
    let exp_taps_peak = exp_taps.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let taps_err = max_abs_diff(&host_f32(&full_taps), &exp_taps);
    let taps_rel = taps_err / exp_taps_peak.max(1.0);
    println!(
        "gemma4_31b_dflash2 taps max_abs_diff: {taps_err:e} (rel {taps_rel:e} vs peak {exp_taps_peak:.3})"
    );
    assert!(
        taps_rel < 2e-2 && taps_err < 0.12,
        "taps diff too high: abs={taps_err} rel={taps_rel}"
    );

    let kept = dcfg.context_rows().unwrap();
    let mut vis_cache_kept = target_f32.new_cache();
    let (kept_taps, _) = target_f32
        .prefill_tapped_from_embeds_mm(
            &vis_embeds,
            &vis_ids,
            desc.tokens.image_token_id,
            desc.tokens.video_token_id,
            &mut vis_cache_kept,
            0,
            &dcfg.target_layer_ids,
            Some(kept),
        )
        .unwrap();
    let tap_width = dcfg.tap_width();
    let exp_taps_tail = &exp_taps[exp_taps.len() - kept * tap_width..];
    let kept_err = max_abs_diff(&host_f32(&kept_taps), exp_taps_tail);
    assert!(
        kept_err / exp_taps_peak.max(1.0) < 2e-2 && kept_err < 0.12,
        "kept taps diff too high: {kept_err}"
    );

    // 2. Feed reference taps into DFlash2 and verify raw unscaled embed_tokens + raw unsoftcapped
    //    lm_head match `tiny_31b_dflash2_reference.safetensors`.
    let seq_len = vis_ids.len() as i32;
    let ref_taps_tail = Array::from_slice(exp_taps_tail, &[1, kept as i32, tap_width as i32]);
    let mut ctx = draft.new_context(seq_len - kept as i32);
    draft.append_context(&mut ctx, &ref_taps_tail).unwrap();

    let block_ids = host_i32(ref_df.require("block_ids").unwrap());
    let depth = block_ids.len() - 1;
    let raw_embeds = target_f32.embed_raw(&input_ids(&block_ids)).unwrap();
    let exp_block_embeds = host_f32(ref_df.require("block_embeds").unwrap());
    let embed_err = max_abs_diff(&host_f32(&raw_embeds), &exp_block_embeds);
    assert!(
        embed_err < 1e-5,
        "raw embed_tokens must match unscaled weight, got {embed_err}"
    );

    let block_rows = dflash2_ref.block(&ctx, &raw_embeds).unwrap();
    let exp_block = host_f32(ref_df.require("block").unwrap());
    let hidden = dcfg.hidden_size;
    let block_err = max_abs_diff(&host_f32(&block_rows), &exp_block[hidden..]);
    println!("gemma4_31b_dflash2 block max_abs_diff (BF16 vs F32 ref): {block_err:e}");
    assert!(block_err < 0.30, "block diff too high: {block_err}");

    // Sensitivity check: accidentally scaling block embeddings by sqrt(hidden) must diverge > 0.5!
    let scaled_embeds = multiply(&raw_embeds, Array::from_f32((hidden as f32).sqrt())).unwrap();
    let scaled_rows = dflash2_ref.block(&ctx, &scaled_embeds).unwrap();
    let scale_sens = max_abs_diff(&host_f32(&block_rows), &host_f32(&scaled_rows));
    println!("gemma4_31b_dflash2 sqrt(hidden) sensitivity: {scale_sens:.4}");
    assert!(
        scale_sens > 0.5,
        "expected large scaling sensitivity, got {scale_sens}"
    );

    // Raw unsoftcapped unary logits parity.
    let got_unary = host_f32(&target_f32.lm_head_raw(&block_rows).unwrap());
    let exp_unary = host_f32(ref_df.require("unary_logits").unwrap());
    let unary_err = max_abs_diff(&got_unary, &exp_unary);
    println!("gemma4_31b_dflash2 unary_logits max_abs_diff: {unary_err:e}");
    assert!(unary_err < 0.25, "unary_logits diff too high: {unary_err}");

    // Candidate sets, score table (over reference block rows), and greedy path parity.
    let (cand_arr, score_arr) = dflash2_ref
        .table(&block_rows, block_ids[0], &|r| target_f32.lm_head_raw(r))
        .unwrap();
    let (cand, scores) = (host_i32(&cand_arr), host_f32(&score_arr));
    let k = dcfg.head_topk;
    let exp_cands = host_i32(ref_df.require("candidates").unwrap());
    let exp_scores = host_f32(ref_df.require("scores").unwrap());
    let mut max_score_err = 0.0f32;
    for row in 0..depth {
        let col = |r: usize, id: i32| {
            let slice = &exp_cands[r * k..][..k];
            slice
                .iter()
                .position(|&x| x == id)
                .unwrap_or_else(|| panic!("row {r}: cand {id} missing from {slice:?}"))
        };
        for from in 0..k {
            let their_from = if row == 0 {
                from
            } else {
                col(row - 1, cand[(row - 1) * k + from])
            };
            for to in 0..k {
                let their_to = col(row, cand[row * k + to]);
                let got = scores[(row * k + from) * k + to];
                let want = exp_scores[(row * k + their_from) * k + their_to];
                max_score_err = max_score_err.max((got - want).abs());
            }
        }
    }
    println!("gemma4_31b_dflash2 selector scores max_abs_diff: {max_score_err:e}");
    assert!(
        max_score_err < 0.45,
        "scores diff too high: {max_score_err}"
    );
    assert_eq!(
        best_path(&cand, &scores, depth),
        host_i32(ref_df.require("path").unwrap()),
        "DFlash2 greedy selector path must match reference"
    );

    // 3. End-to-end provider greedy exactness: text + vision_non_square image + prefix reuse.
    let plain_provider = LlamaProvider::load(&LoadSpec::dense(
        tiny_31b_dir().to_string_lossy().into_owned(),
    ))
    .unwrap();
    let dflash2_provider = LlamaProvider::load(
        &LoadSpec::dense(tiny_31b_dir().to_string_lossy().into_owned())
            .with_block_draft(tiny_31b_dflash2_dir().to_string_lossy().into_owned()),
    )
    .unwrap();
    let lr = dflash2_provider.load_report().unwrap();
    assert!(
        lr.block_draft.as_ref().is_some_and(|d| d.refusal.is_none()),
        "DFlash2 block_draft must be resident: {lr:?}"
    );
    assert!(
        dflash2_provider
            .descriptor()
            .capabilities
            .speculative
            .iter()
            .any(|c| c.proposer == SpeculativeProposer::BlockDraft),
        "block_draft capability must be advertised"
    );

    // Keep turn-1 tokens inside `tiny_31b_dflash2`'s 63-row sliding window (47 + 14 = 61 <= 63)
    // so turn 2 exercises live `PrefixEntry::Kv` block_draft snapshot restoration.
    let text_prompt = vec![Message::user("Tag scene.")];
    let plain_text = plain_provider
        .generate(
            &greedy_req(text_prompt.clone(), 14, Speculative::Off),
            &mut |_| {},
        )
        .unwrap();
    let df_text = dflash2_provider
        .generate(
            &greedy_req(
                text_prompt.clone(),
                14,
                Speculative::proposer(SpeculativeProposer::BlockDraft, 7),
            ),
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(
        df_text.text, plain_text.text,
        "DFlash2 greedy text != plain"
    );
    let dec = df_text.decode.as_ref().unwrap();
    assert_eq!(dec.proposer, ProposerKind::BlockDraft);
    assert!(dec.proposed_tokens > 0, "DFlash2 must propose tokens");
    assert_eq!(
        dec.draft.as_ref().map(|d| d.format.as_str()),
        Some("dflash2")
    );

    // Warm prefix cache second turn restores co-cached `PrefixEntry::Kv` block_draft snapshot
    // and matches cold turn token-for-token.
    let df_text_warm = dflash2_provider
        .generate(
            &greedy_req(
                text_prompt,
                14,
                Speculative::proposer(SpeculativeProposer::BlockDraft, 7),
            ),
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(df_text_warm.text, plain_text.text);
    let warm_dec = df_text_warm.decode.as_ref().unwrap();
    assert_eq!(warm_dec.proposer, ProposerKind::BlockDraft);
    assert!(warm_dec.proposed_tokens > 0);
    assert!(
        warm_dec.prefix_hit_tokens > 0 && warm_dec.prefix_cache.path == "hit",
        "warm turn must hit prefix cache: {warm_dec:?}"
    );

    // Non-square vision image greedy exactness vs plain!
    let img_msg = Message {
        role: Role::User,
        content: vec![Content::Image(img), Content::text("What is shown?")],
        thinking: None,
        tool_calls: Vec::new(),
    };
    let mut plain_img_req = greedy_req(vec![img_msg.clone()], 12, Speculative::Off);
    plain_img_req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);
    let mut df_img_req = greedy_req(
        vec![img_msg],
        12,
        Speculative::proposer(SpeculativeProposer::BlockDraft, 7),
    );
    df_img_req.image_soft_token_budget = Some(ImageSoftTokenBudget::B70);

    let plain_img = plain_provider
        .generate(&plain_img_req, &mut |_| {})
        .unwrap();
    let df_img = dflash2_provider.generate(&df_img_req, &mut |_| {}).unwrap();
    assert_eq!(
        df_img.text, plain_img.text,
        "DFlash2 greedy vision != plain"
    );
    let img_dec = df_img.decode.as_ref().unwrap();
    assert_eq!(img_dec.proposer, ProposerKind::BlockDraft);
    assert!(
        img_dec.proposed_tokens > 0,
        "DFlash2 vision must propose tokens"
    );

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_dflash2::dflash2_31b_forward_parity_and_greedy_text_image_match_plain"
    );
}

/// AC1 + AC2 + E9: DFlash2 sampled distribution preservation on drafted/verified `tokens[1]`
/// (Pearson chi-square against exact 2-step target marginal) AND dual-draft `Speculative::Auto`
/// selection between Google's assistant (`DraftModel`) and RedHat's DFlash2 (`BlockDraft`) per
/// tier (BF16 -> BlockDraft, Q8 -> DraftModel), single-draft fallback, explicit override, E9
/// vendor neutrality (huihui copy), and OOM admission fallback on MLX Metal.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn dflash2_31b_sampled_distribution_and_dual_draft_auto_selection() {
    // 1. Sampled distribution preservation on drafted/verified `tokens[1]` (NOT prefill `tokens[0]`).
    let (target, _, _) = load_f32_target(&tiny_31b_dir());
    let dcfg = BlockDraftConfig::read(&tiny_31b_dflash2_dir()).unwrap();
    let mut dweights = Weights::from_dir(tiny_31b_dflash2_dir()).unwrap();
    let draft = BlockDraft::DFlash2(DFlash2Draft::from_weights(&mut dweights, dcfg, None).unwrap());
    let tapped = TappedCausalLm::for_draft(&target, &draft);

    let ref_target =
        Weights::from_file(gemma4_testdata().join("tiny_31b_reference.safetensors")).unwrap();
    let prompt_ids = host_i32(ref_target.require("batch_pair.req1.input_ids").unwrap());
    let vocab = target.config().vocab_size as usize;
    let mc_params = SamplingParams {
        temperature: 0.9,
        top_p: 1.0,
        top_k: 4,
        ..Default::default()
    };

    // Exact 2-step target marginal P_target(tokens[1] = v | prompt_ids).
    let mut base_cache = target.new_cache();
    let first_logits = target
        .decode_logits(&input_ids(&prompt_ids), &mut base_cache, 0)
        .unwrap();
    let p0_raw = shaped_candidates(&first_logits, &prompt_ids, &mc_params, None).unwrap();
    let p0_sum: f64 = p0_raw.iter().map(|&(_, w)| f64::from(w)).sum();
    let mut p1_exact = vec![0.0f64; vocab];
    for &(tok0, w0) in &p0_raw {
        let p0_i = f64::from(w0) / p0_sum;
        let mut seq_i = prompt_ids.clone();
        seq_i.push(tok0);
        let mut c = target.new_cache();
        let l1 = target.decode_logits(&input_ids(&seq_i), &mut c, 0).unwrap();
        let p1_cond = shaped_candidates(&l1, &seq_i, &mc_params, None).unwrap();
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
    assert!(expected_prob.len() >= 2, "need >= 2 chi-square bins");
    let df = expected_prob.len() - 1;
    let k_df = (df.max(1)) as f64;
    let term = 1.0 - 2.0 / (9.0 * k_df) + 3.719 * (2.0 / (9.0 * k_df)).sqrt();
    let crit = k_df * term.powi(3);

    let n_draws = 240usize;
    let mut counts = vec![0usize; expected_prob.len()];
    for s in 0..n_draws {
        let mut prop = BlockDraftProposer::new(&draft);
        let cfg = GenerationConfig {
            max_new_tokens: 4,
            sampling: mc_params,
            seed: Some(30_000 + s as u64),
            stop_tokens: Vec::new(),
        };
        let run = generate_speculative(
            &tapped,
            &mut prop,
            SpeculativePrompt::Tokens(&prompt_ids),
            &cfg,
            7,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
        .unwrap();
        assert_eq!(run.output.tokens.len(), 4);
        assert!(
            run.report.proposed_tokens > 0,
            "sampled DFlash2 run must propose tokens"
        );
        let tok1 = run.output.tokens[1] as usize;
        let bucket = token_to_bucket[tok1];
        assert_ne!(
            bucket,
            usize::MAX,
            "sampled token {tok1} has zero target prob"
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
    println!(
        "gemma4_31b_dflash2 sampled tokens[1] chi2={chi2:.3} crit={crit:.3} counts={counts:?}"
    );
    assert!(chi2 < crit, "chi2={chi2} >= {crit}; counts={counts:?}");

    // 2. Dual-draft `Speculative::Auto` selection (BF16 -> BlockDraft, Q8 -> DraftModel),
    //    explicit overrides, single-draft fallback, E9 huihui parity, and OOM withdrawal.
    let target_str = tiny_31b_dir().to_string_lossy().into_owned();
    let asst_str = tiny_31b_asst_dir().to_string_lossy().into_owned();
    let df_str = tiny_31b_dflash2_dir().to_string_lossy().into_owned();
    let probe = vec![Message::user("Compare dense and sparse layers.")];
    let req_off = greedy_req(probe.clone(), 10, Speculative::Off);
    let req_auto = greedy_req(probe.clone(), 10, Speculative::Auto);
    let req_block = greedy_req(
        probe.clone(),
        10,
        Speculative::proposer(SpeculativeProposer::BlockDraft, 7),
    );
    let req_asst = greedy_req(
        probe.clone(),
        10,
        Speculative::proposer(SpeculativeProposer::DraftModel, 4),
    );

    let dual_bf16 = LlamaProvider::load(
        &LoadSpec::dense(&target_str)
            .with_draft(&asst_str)
            .with_block_draft(&df_str),
    )
    .unwrap();
    let lr = dual_bf16.load_report().unwrap();
    assert!(lr.draft.as_ref().is_some_and(|d| d.refusal.is_none()));
    assert!(lr.block_draft.as_ref().is_some_and(|d| d.refusal.is_none()));
    assert!(dual_bf16
        .descriptor()
        .capabilities
        .speculative
        .iter()
        .any(|c| c.proposer == SpeculativeProposer::DraftModel));
    assert!(dual_bf16
        .descriptor()
        .capabilities
        .speculative
        .iter()
        .any(|c| c.proposer == SpeculativeProposer::BlockDraft));

    let plain_out = dual_bf16.generate(&req_off, &mut |_| {}).unwrap();
    // MLX BF16 prefers BlockDraft under Auto.
    let auto_bf16 = dual_bf16.generate(&req_auto, &mut |_| {}).unwrap();
    assert_eq!(auto_bf16.text, plain_out.text);
    assert_eq!(
        auto_bf16.decode.as_ref().unwrap().proposer,
        ProposerKind::BlockDraft
    );
    assert!(auto_bf16.decode.as_ref().unwrap().proposed_tokens > 0);
    // Explicit DraftModel override runs Assistant.
    let force_asst = dual_bf16.generate(&req_asst, &mut |_| {}).unwrap();
    assert_eq!(force_asst.text, plain_out.text);
    assert_eq!(
        force_asst.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );
    // Explicit BlockDraft override runs DFlash2.
    let force_block = dual_bf16.generate(&req_block, &mut |_| {}).unwrap();
    assert_eq!(force_block.text, plain_out.text);
    assert_eq!(
        force_block.decode.as_ref().unwrap().proposer,
        ProposerKind::BlockDraft
    );

    // MLX Q8 prefers DraftModel under Auto when both drafts are installed!
    let mut q8_dual_spec = LoadSpec::dense(&target_str)
        .with_draft(&asst_str)
        .with_block_draft(&df_str);
    q8_dual_spec.quantize = Some(Quantize::Q8);
    let dual_q8 = LlamaProvider::load(&q8_dual_spec).unwrap();
    let plain_q8 = dual_q8.generate(&req_off, &mut |_| {}).unwrap();
    let auto_q8 = dual_q8.generate(&req_auto, &mut |_| {}).unwrap();
    assert_eq!(auto_q8.text, plain_q8.text);
    assert_eq!(
        auto_q8.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );

    // Single-draft installs: Q8 with ONLY DFlash2 still runs BlockDraft under Auto;
    // BF16 with ONLY Assistant still runs DraftModel under Auto.
    let mut q8_only_df_spec = LoadSpec::dense(&target_str).with_block_draft(&df_str);
    q8_only_df_spec.quantize = Some(Quantize::Q8);
    let q8_only_df = LlamaProvider::load(&q8_only_df_spec).unwrap();
    let q8_only_df_out = q8_only_df.generate(&req_auto, &mut |_| {}).unwrap();
    assert_eq!(q8_only_df_out.text, plain_q8.text);
    assert_eq!(
        q8_only_df_out.decode.as_ref().unwrap().proposer,
        ProposerKind::BlockDraft
    );

    let bf16_only_asst =
        LlamaProvider::load(&LoadSpec::dense(&target_str).with_draft(&asst_str)).unwrap();
    let bf16_only_asst_out = bf16_only_asst.generate(&req_auto, &mut |_| {}).unwrap();
    assert_eq!(bf16_only_asst_out.text, plain_out.text);
    assert_eq!(
        bf16_only_asst_out.decode.as_ref().unwrap().proposer,
        ProposerKind::DraftModel
    );

    // E9 neutrality: huihui-labeled target copy selects identically.
    let h_dir = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(tiny_31b_dir()).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), h_dir.path().join(entry.file_name())).unwrap();
        }
    }
    let mut h_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(h_dir.path().join("config.json")).unwrap())
            .unwrap();
    h_cfg["_name_or_path"] = serde_json::json!("huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2");
    std::fs::write(h_dir.path().join("config.json"), h_cfg.to_string()).unwrap();
    let huihui_dual = LlamaProvider::load(
        &LoadSpec::dense(h_dir.path().to_string_lossy().into_owned())
            .with_draft(&asst_str)
            .with_block_draft(&df_str),
    )
    .unwrap();
    let huihui_auto = huihui_dual.generate(&req_auto, &mut |_| {}).unwrap();
    assert_eq!(huihui_auto.text, plain_out.text);
    assert_eq!(
        huihui_auto.decode.as_ref().unwrap().proposer,
        ProposerKind::BlockDraft
    );

    // Tight request memory OOM fallback: binary search plain floor on clean cache, verify Auto
    // withdraws BlockDraft without failing and matches plain text.
    let alone = LlamaProvider::load(&LoadSpec::dense(&target_str)).unwrap();
    let mut lo = 0u64;
    let mut hi = 2 * 1024 * 1024 * 1024u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let _g = MemoryOverrideGuard::set(mid);
        if alone.generate(&req_off, &mut |_| {}).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
        alone.clear_prefix_cache();
    }
    dual_bf16.clear_prefix_cache();
    {
        let _tight = MemoryOverrideGuard::set(lo);
        let oom_out = dual_bf16.generate(&req_auto, &mut |_| {}).unwrap();
        assert_eq!(oom_out.text, plain_out.text);
        assert_ne!(
            oom_out.decode.as_ref().unwrap().proposer,
            ProposerKind::BlockDraft,
            "tight request memory floor lo={lo} should withdraw BlockDraft"
        );
    }

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemma4_dflash2::dflash2_31b_sampled_distribution_and_dual_draft_auto_selection"
    );
}
