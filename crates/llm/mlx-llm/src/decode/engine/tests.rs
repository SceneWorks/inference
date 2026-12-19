use std::collections::HashMap;

use mlx_rs::Dtype;

use super::*;
use crate::config::{Architecture, ModelConfig};
use crate::decode::proposers::{DraftModelProposer, MtpProposer, NgramProposer};
use crate::decode::stream::generate_with;
use crate::models::qwen35::tests::{cfg_json, cfg_json_mtp, synthetic_weights};
use crate::models::Qwen35Config;
use crate::primitives::sampler::{host_transfers, HostTransfers};
use crate::primitives::Weights;

// ---- Fixtures: a tiny random llama-family decoder and the synthetic Qwen35 hybrid. ----

/// A tiny random llama-family decoder (vocab 24) whose greedy continuation of [`PROMPT`]
/// repeats its context, so prompt lookup proposes, accepts and rejects.
pub(crate) fn causal() -> CausalLm {
    tiny_llama(24)
}

/// The tiny random llama-family decoder over a `vocab`-entry vocabulary (hidden 16, two
/// layers), drawn from one fixed seed.
pub(crate) fn tiny_llama(vocab: i32) -> CausalLm {
    causal_model(vocab, 2)
}

/// The tiny llama-family decoder over `vocab` ids with its first `layers` layers. The weights
/// are drawn in a fixed order (embedding, output projection, then layer by layer), so a
/// shallower model is the deeper one with its later layers skipped — a draft that shares the
/// target's embedding, output projection and first layer (sc-24436).
pub(crate) fn causal_model(vocab: i32, layers: usize) -> CausalLm {
    synthetic_llama(16, layers, vocab)
}

/// A random llama-family decoder of width `hidden` (four query heads, two KV heads, a 2x MLP)
/// and `layers` layers over a `vocab`-entry vocabulary, drawn from one fixed seed in
/// [`causal_model`]'s order.
fn synthetic_llama(hidden: i32, layers: usize, vocab: i32) -> CausalLm {
    synthetic_llama_with(hidden, layers, vocab, None)
}

/// A Qwen3-VL-style llama-family decoder over `vocab` ids (SW-7209): width 32 (head dim 8),
/// three layers, interleaved M-RoPE sections `[2, 1, 1]` — the Causal multimodal decoder's
/// position geometry at toy size.
pub(crate) fn tiny_mrope_llama(vocab: i32) -> CausalLm {
    synthetic_llama_with(32, 3, vocab, Some([2, 1, 1]))
}

/// [`synthetic_llama`] with interleaved M-RoPE sections `mrope_section` (`None`: 1-D RoPE).
fn synthetic_llama_with(
    hidden: i32,
    layers: usize,
    vocab: i32,
    mrope_section: Option<[i32; 3]>,
) -> CausalLm {
    let cfg = ModelConfig {
        hidden_size: hidden,
        intermediate_size: 2 * hidden,
        num_layers: layers,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: hidden / 4,
        vocab_size: vocab,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: None,
        tie_word_embeddings: false,
        architecture: Architecture::Llama,
        max_position_embeddings: 0,
        quantization: None,
        quantization_overrides: Default::default(),
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: None,
        partial_rotary_factor: 1.0,
        mla: None,
        yarn: None,
        mrope_section,
        uniform_sliding: None,
        gemma4: None,
        activation_role: Default::default(),
    };
    let mut rng = SplitMix64::new(0x5EED_24434);
    let mut randn = |shape: &[i32]| {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.8).collect();
        Array::from_slice(&data, shape)
    };
    let (h, v, inter) = (cfg.hidden_size, cfg.vocab_size, cfg.intermediate_size);
    let (qd, kvd) = (
        cfg.num_heads * cfg.head_dim,
        cfg.num_kv_heads * cfg.head_dim,
    );
    let ones = |n: i32| Array::ones::<f32>(&[n]).unwrap();
    let mut m: HashMap<String, Array> = HashMap::new();
    m.insert("model.embed_tokens.weight".into(), randn(&[v, h]));
    m.insert("model.norm.weight".into(), ones(h));
    m.insert("lm_head.weight".into(), randn(&[v, h]));
    for i in 0..cfg.num_layers {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        m.insert(p("input_layernorm.weight"), ones(h));
        m.insert(p("post_attention_layernorm.weight"), ones(h));
        m.insert(p("self_attn.q_proj.weight"), randn(&[qd, h]));
        m.insert(p("self_attn.k_proj.weight"), randn(&[kvd, h]));
        m.insert(p("self_attn.v_proj.weight"), randn(&[kvd, h]));
        m.insert(p("self_attn.o_proj.weight"), randn(&[h, qd]));
        m.insert(p("mlp.gate_proj.weight"), randn(&[inter, h]));
        m.insert(p("mlp.up_proj.weight"), randn(&[inter, h]));
        m.insert(p("mlp.down_proj.weight"), randn(&[h, inter]));
    }
    CausalLm::from_weights(&Weights::from_map(m), "", cfg).unwrap()
}

/// The synthetic Qwen35 hybrid (vocab 50; three DeltaNet layers, one full-attention layer),
/// with or without its MTP head.
pub(crate) fn qwen35(mtp: bool) -> Qwen35Model {
    let cfg = Qwen35Config::from_json(&if mtp { cfg_json_mtp() } else { cfg_json() }).unwrap();
    Qwen35Model::from_weights(&synthetic_weights(&cfg), "model.language_model", cfg).unwrap()
}

fn greedy(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        sampling: SamplingParams::default(),
        seed: Some(7),
        stop_tokens: Vec::new(),
    }
}

#[test]
fn a_reused_sampler_resets_its_generated_only_presence_boundary() {
    let mut config = greedy(4);
    config.sampling.presence_penalty = 1.5;
    config.sampling.presence_penalty_generated_only = true;
    let mut sampler = MlxSampler::from_config(&config);
    let logits = Array::from_slice(&[2.0f32, 1.0, 0.0], &[1, 3]);
    for prompt_len in [3, 1, 3] {
        sampler.begin_generation(prompt_len).unwrap();
        let mut history = vec![0; prompt_len];
        assert_eq!(
            sampler
                .sample(&logits, &history, None)
                .unwrap()
                .resolve()
                .unwrap(),
            0
        );
        history.push(0);
        assert_eq!(
            sampler
                .sample(&logits, &history, None)
                .unwrap()
                .resolve()
                .unwrap(),
            1
        );
        assert_eq!(sampler.params().presence_penalty_prompt_len, prompt_len);
    }
    assert_eq!(config.sampling.presence_penalty_prompt_len, 0);
}

#[test]
fn device_greedy_drafts_combine_readback_and_stop_counting_at_stop_token() {
    let mut cfg = greedy(8);
    cfg.stop_tokens = vec![2];
    let mut sampler = MlxSampler::from_config(&cfg);
    // 4 rows (`[1, 4, 4]`), argmaxes are `[1, 2, 3, 0]`.
    let logits = Array::from_slice(
        &[
            0.0f32, 9.0, 0.0, 0.0, // row 0 -> 1
            0.0, 0.0, 9.0, 0.0, // row 1 -> 2 (stop)
            0.0, 0.0, 0.0, 9.0, // row 2 -> 3
            9.0, 0.0, 0.0, 0.0, // row 3 -> 0
        ],
        &[1, 4, 4],
    );
    // Device draft chain contains stop token `2` at index 1 followed by `3` (which must be trimmed).
    let dev_drafts = Drafts::Device(Array::from_slice(&[1i32, 2, 3], &[1, 3]));
    let before = host_transfers();
    let (ids, decision) = decide_with_drafts(
        &logits,
        &dev_drafts,
        &[],
        &[],
        &[],
        &cfg,
        &mut sampler,
        None,
    )
    .unwrap();
    let xfer = host_transfers().since(before);
    assert_eq!(
        xfer.reads, 1,
        "argmax_rows + Drafts::Device share one combined host read"
    );
    assert_eq!(xfer.elements, 4 + 3);
    assert_eq!(ids, vec![1, 2], "device drafts stop at first stop token");
    assert_eq!(decision.accepted, 2);
    assert_eq!(
        decision.committed,
        vec![1, 2],
        "no bonus token is committed past a stop token"
    );

    // Compare against Drafts::Host on a mismatch case (`target=[1, 0, ...]`, `drafts=[1, 2, 3]`).
    let logits_mismatch = Array::from_slice(
        &[
            0.0f32, 9.0, 0.0, 0.0, // row 0 -> 1 (accepts draft[0]=1)
            9.0, 0.0, 0.0, 0.0, // row 1 -> 0 (rejects draft[1]=2, corrects to 0)
            0.0, 0.0, 0.0, 9.0, // row 2 -> 3
            9.0, 0.0, 0.0, 0.0, // row 3 -> 0
        ],
        &[1, 4, 4],
    );
    let host_drafts = Drafts::Host(vec![1, 2]);
    let dev_no_stop = Drafts::Device(Array::from_slice(&[1i32, 2, 3], &[1, 3]));
    let host_logits = seq_rows(&logits_mismatch, 0, 3).unwrap();
    let (_, want) = decide_with_drafts(
        &host_logits,
        &host_drafts,
        &[],
        &[],
        &[],
        &cfg,
        &mut sampler,
        None,
    )
    .unwrap();
    let (got_ids, got) = decide_with_drafts(
        &logits_mismatch,
        &dev_no_stop,
        &[],
        &[],
        &[],
        &cfg,
        &mut sampler,
        None,
    )
    .unwrap();
    assert_eq!(got_ids, vec![1, 2]);
    assert_eq!(got.accepted, want.accepted);
    assert_eq!(got.committed, want.committed);
}

fn penalized(max_new_tokens: usize) -> GenerationConfig {
    let mut config = greedy(max_new_tokens);
    config.sampling.repetition_penalty = 1.3;
    config.sampling.repetition_context = 16;
    config.sampling.presence_penalty = 0.2;
    config
}

fn stochastic(max_new_tokens: usize) -> GenerationConfig {
    let mut config = greedy(max_new_tokens);
    config.sampling.temperature = 0.8;
    config.sampling.top_p = 0.9;
    config.sampling.top_k = 6;
    config
}

/// A deterministic constraint forbidding a fixed set of ids, with the checkpoint / rewind
/// the engine needs; records every accepted token and counts the engine's rewinds — all of
/// them, and those that actually moved the state back.
struct Forbid {
    allow: Vec<bool>,
    accepted: Vec<i32>,
    rewinds: usize,
    state_changing_rewinds: usize,
}

impl Forbid {
    fn new(vocab: usize, forbidden: &[usize]) -> Self {
        let mut allow = vec![true; vocab];
        for &f in forbidden {
            allow[f] = false;
        }
        Self {
            allow,
            accepted: Vec::new(),
            rewinds: 0,
            state_changing_rewinds: 0,
        }
    }
}

impl ConstraintMask for Forbid {
    fn allowed(&mut self) -> &[bool] {
        &self.allow
    }
    fn accept(&mut self, token: i32) {
        self.accepted.push(token);
    }
}

impl RewindableConstraintMask for Forbid {
    fn checkpoint(&self) -> usize {
        self.accepted.len()
    }
    fn rewind(&mut self, checkpoint: usize) {
        self.rewinds += 1;
        if checkpoint == self.accepted.len() {
            return;
        }
        self.state_changing_rewinds += 1;
        self.accepted.truncate(checkpoint);
    }
}

/// The plain, non-engine token-at-a-time loop ([`generate_with`]) — the reference every
/// engine route is held to.
fn plain<D: crate::decode::Decode>(
    model: &D,
    prompt: &[i32],
    config: &GenerationConfig,
    constraint: Option<&mut Forbid>,
) -> GenerationOutput {
    generate_with(
        model,
        prompt,
        config,
        &CancelFlag::new(),
        &mut |_| {},
        constraint.map(|c| c as &mut dyn ConstraintMask),
        None,
    )
    .unwrap()
}

fn engine<T, P>(
    target: &T,
    proposer: &mut P,
    prompt: &[i32],
    config: &GenerationConfig,
    drafts: usize,
    constraint: Option<&mut Forbid>,
) -> SpeculativeRun
where
    T: SpeculativeTarget,
    P: Proposer<T>,
{
    let mut events = Vec::new();
    let run = generate_speculative(
        target,
        proposer,
        SpeculativePrompt::Tokens(prompt),
        config,
        drafts,
        &CancelFlag::new(),
        &mut |e| events.push(e),
        EngineOptions {
            constraint: constraint.map(|c| c as &mut dyn RewindableConstraintMask),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    // The event stream is the output: one Token per generated id, in order, then Done.
    let ids: Vec<i32> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Token { id, .. } => Some(*id),
            StreamEvent::Done { .. } => None,
        })
        .collect();
    assert_eq!(ids, run.output.tokens, "streamed ids == returned tokens");
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
    run
}

/// A prompt whose continuation repeats context, so prompt lookup proposes.
const PROMPT: [i32; 12] = [3, 9, 4, 11, 3, 9, 4, 11, 3, 9, 4, 11];

/// The absolute accounting of a budget-bound run with no stop tokens: the first token comes
/// from the prefill, every verify step commits its accepted drafts plus exactly one bonus or
/// correction token, and every forward is the prefill, a verify step or a recovery replay.
fn assert_accounting(label: &str, run: &SpeculativeRun, config: &GenerationConfig) {
    assert!(
        config.stop_tokens.is_empty(),
        "{label}: accounting needs no stop tokens"
    );
    assert_eq!(run.output.finish_reason, FinishReason::MaxTokens, "{label}");
    let r = &run.report;
    assert_eq!(
        run.output.tokens.len() as u64,
        1 + r.verify_steps + r.accepted_tokens,
        "{label}: tokens = first + one per verify step + accepted drafts: {r:?}"
    );
    assert_eq!(r.prefill_forwards, 1, "{label}: one prefill forward: {r:?}");
    assert_eq!(
        r.target_forwards,
        r.prefill_forwards + r.verify_steps + r.replay_forwards + r.discarded_forwards,
        "{label}: forwards = prefill + verify steps + replays + discarded: {r:?}"
    );
}

/// Every sampler configuration the engine must honour exactly, with the sampler path the
/// report must name for it.
fn configs() -> Vec<(&'static str, GenerationConfig, bool, &'static str)> {
    vec![
        ("greedy", greedy(20), false, "device"),
        ("penalized", penalized(20), false, "device"),
        ("constrained", greedy(20), true, "device"),
        ("stochastic", stochastic(20), false, "device"),
        ("constrained stochastic", stochastic(20), true, "device"),
    ]
}

/// `off` — the engine with [`NoProposer`] — against the plain, non-engine loop on one target:
/// identical tokens and finish reason for greedy, penalized, constrained and seeded stochastic
/// sampling, and a report naming the token-at-a-time path.
fn off_matches_plain<T: SpeculativeTarget + crate::decode::Decode>(target: &T, vocab: usize) {
    for (name, config, constrained, sampler) in configs() {
        let forbid = || Forbid::new(vocab, &[1, 9]);
        let (mut a, mut b) = (forbid(), forbid());
        let expected = plain(target, &PROMPT, &config, constrained.then_some(&mut a));
        let run = engine(
            target,
            &mut NoProposer,
            &PROMPT,
            &config,
            4,
            constrained.then_some(&mut b),
        );
        assert_eq!(
            run.output.tokens, expected.tokens,
            "{name}: off != plain loop"
        );
        assert_eq!(run.output.finish_reason, expected.finish_reason, "{name}");
        assert_eq!(run.output.tokens.len(), 20, "{name}: runs to the budget");
        if constrained {
            assert_eq!(
                b.accepted, a.accepted,
                "{name}: constraint advanced identically"
            );
            assert!(!run.output.tokens.iter().any(|t| *t == 1 || *t == 9));
        }
        let report = &run.report;
        assert_eq!(report.path, "step_model", "{name}");
        assert_eq!(report.proposer, ProposerKind::None, "{name}");
        assert_eq!(report.draft_tokens, None, "{name}: no proposer, no depth");
        assert_eq!(
            report.verify_steps, 19,
            "{name}: one verify per token after the first"
        );
        assert_eq!(report.target_forwards, 20, "{name}: prefill + one per step");
        assert_eq!((report.proposed_tokens, report.accepted_tokens), (0, 0));
        assert_eq!(report.mean_accepted_length(), None, "{name}");
        assert_eq!(report.sampler, sampler, "{name}");
        // Unconstrained, unpenalized device draws pipeline every step after step 1 (token 0 is read
        // back before step 1 is enqueued, sc-24446); constrained or penalized draws still run on
        // the device without pipelining so host history/grammar stay in lockstep.
        let pipelined = if sampler == "device" && !constrained && !config.sampling.is_penalized() {
            18
        } else {
            0
        };
        assert_eq!(run.stats.pipelined, pipelined, "{name}");
        assert_eq!(
            run.stats.discarded, 0,
            "{name}: a budget end enqueues nothing past it"
        );
    }
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn off_is_the_plain_loop_on_the_causal_and_hybrid_targets() {
    off_matches_plain(&causal(), 24);
    off_matches_plain(&qwen35(false), 50);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::off_is_the_plain_loop_on_the_causal_and_hybrid_targets");
}

/// AC1: greedy prompt lookup emits exactly the plain loop's tokens — plain, penalized and
/// constrained — on the Causal target (direct truncation) and the Qwen35 hybrid (its DeltaNet
/// checkpoint ring, sc-24435: direct, never a replay forward), while actually proposing,
/// accepting and rejecting.
/// The production decode records no cache ownership events (sc-20669 evidence is opt-in): a
/// run past a block growth — the engine's pipelined loop, then prompt lookup's verify and
/// rollback — leaves the caller's cache with none, while the same run on a cache asked to
/// record ([`KvCache::record_events`], what only a campaign observer does) records them.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_production_decode_records_no_cache_events() {
    let model = causal();
    let run = |record: bool, drafts: usize| {
        let mut cache = model.new_cache();
        if record {
            cache.record_events();
        }
        let logits = SpeculativeTarget::forward(
            &model,
            &mut cache,
            &input_ids(&PROMPT),
            0,
            LogitsScope::Last,
            false,
        )
        .unwrap()
        .logits;
        let mut proposer = NgramProposer::default();
        let mut plain = NoProposer;
        let proposer: &mut dyn Proposer<CausalLm> = if drafts > 0 {
            &mut proposer
        } else {
            &mut plain
        };
        generate_speculative(
            &model,
            proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: None,
                history: &PROMPT,
                position_delta: 0,
            },
            &greedy(300),
            drafts,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
        .unwrap();
        assert!(cache.offset() > 256, "the run crosses a block growth");
        cache.events().len()
    };
    for drafts in [0, 3] {
        assert_eq!(run(false, drafts), 0, "drafts {drafts}");
        assert!(run(true, drafts) > 0, "drafts {drafts}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_production_decode_records_no_cache_events");
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn greedy_prompt_lookup_is_the_plain_loop_and_recovers_both_ways() {
    let causal = causal();
    let hybrid = qwen35(false);
    for (name, config, constrained, _) in configs()
        .into_iter()
        .filter(|c| !c.0.contains("stochastic"))
    {
        let forbid = |vocab| Forbid::new(vocab, &[1, 9]);

        let (mut a, mut b) = (forbid(24), forbid(24));
        let expected = plain(&causal, &PROMPT, &config, constrained.then_some(&mut a));
        let run = engine(
            &causal,
            &mut NgramProposer::default(),
            &PROMPT,
            &config,
            4,
            constrained.then_some(&mut b),
        );
        assert_eq!(run.output.tokens, expected.tokens, "causal {name}");
        assert_eq!(b.accepted, a.accepted, "causal {name}: constraint");
        assert_accounting(&format!("causal {name}"), &run, &config);
        let s = run.stats;
        assert!(
            s.proposed > 0 && s.accepted > 0,
            "causal {name}: lookup ran: {s:?}"
        );
        assert_eq!(s.replays, 0, "causal {name}: truncation never replays");
        assert_eq!(run.report.proposer, ProposerKind::PromptLookup);

        let (mut a, mut b) = (forbid(50), forbid(50));
        let expected = plain(&hybrid, &PROMPT, &config, constrained.then_some(&mut a));
        let run = engine(
            &hybrid,
            &mut NgramProposer::default(),
            &PROMPT,
            &config,
            4,
            constrained.then_some(&mut b),
        );
        assert_eq!(run.output.tokens, expected.tokens, "hybrid {name}");
        assert_eq!(b.accepted, a.accepted, "hybrid {name}: constraint");
        assert_accounting(&format!("hybrid {name}"), &run, &config);
        let s = run.stats;
        // The penalized hybrid continuation never repeats its context, so it proposes nothing
        // (its exactness with drafts is the Causal run's above).
        if name != "penalized" {
            assert!(
                s.proposed > 0 && s.accepted > 0,
                "hybrid {name}: lookup ran: {s:?}"
            );
        }
        assert_eq!(s.replays, 0, "hybrid {name}: the ring never replays");
        assert_eq!(run.report.replay_forwards, 0, "hybrid {name}");
    }
    // The plain greedy fixture exercises every recovery kind at least once.
    let run = engine(
        &causal,
        &mut NgramProposer::default(),
        &PROMPT,
        &greedy(24),
        4,
        None,
    );
    assert!(run.stats.direct_rollbacks > 0, "{:?}", run.stats);
    let run = engine(
        &hybrid,
        &mut NgramProposer::default(),
        &PROMPT,
        &greedy(24),
        4,
        None,
    );
    assert!(
        run.stats.direct_rollbacks > 0 && run.stats.replays == 0,
        "{:?}",
        run.stats
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::greedy_prompt_lookup_is_the_plain_loop_and_recovers_both_ways");
}

/// AC1: greedy MTP emits exactly the plain loop's tokens (plain, penalized, constrained) on
/// the Qwen35 MTP fixture, whose adversarial drafts force a partial rejection — recovered
/// through the checkpoint ring, with zero replay forwards (sc-24435).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn greedy_mtp_is_the_plain_loop() {
    let model = qwen35(true);
    for (name, config, constrained, _) in configs()
        .into_iter()
        .filter(|c| !c.0.contains("stochastic"))
    {
        let (mut a, mut b) = (Forbid::new(50, &[1, 9]), Forbid::new(50, &[1, 9]));
        let expected = plain(&model, &PROMPT, &config, constrained.then_some(&mut a));
        let run = engine(
            &model,
            &mut MtpProposer::new(),
            &PROMPT,
            &config,
            3,
            constrained.then_some(&mut b),
        );
        assert_eq!(run.output.tokens, expected.tokens, "{name}");
        assert_eq!(b.accepted, a.accepted, "{name}: constraint");
        assert_accounting(&format!("mtp {name}"), &run, &config);
        assert!(
            run.stats.proposed > 0 && run.stats.direct_rollbacks > 0,
            "{name}: {:?}",
            run.stats
        );
        assert_eq!(run.stats.replays, 0, "{name}: the ring never replays");
        assert_eq!(run.report.replay_forwards, 0, "{name}");
        assert_eq!(run.report.path, "mtp");
        assert_eq!(run.report.proposer, ProposerKind::Mtp);
        assert_eq!(run.report.draft_tokens, Some(3));
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::greedy_mtp_is_the_plain_loop");
}

/// The Qwen35 target under test: every forward is delegated to the model, then the attention
/// KV's block-buffer addresses are recorded (the in-place probe) — rolled back by `R`, the
/// checkpoint ring the target ships with or the step-start snapshot it replaced. A
/// [`LogitsScope::Last`] forward (the prefill, a no-draft step, a replay) runs outside any
/// checkpoint window: it must leave the cache recording nothing.
struct Observed<'m, R> {
    model: &'m Qwen35Model,
    addresses: std::cell::RefCell<Vec<Vec<usize>>>,
    rollback: fn(usize) -> R,
}

impl<'m, R> Observed<'m, R> {
    fn new(model: &'m Qwen35Model, rollback: fn(usize) -> R) -> Self {
        Self {
            model,
            addresses: Default::default(),
            rollback,
        }
    }
}

impl<R: CacheRollback<Qwen35Cache>> SpeculativeTarget for Observed<'_, R> {
    type Cache = Qwen35Cache;
    type Rollback = R;

    fn new_cache(&self) -> Qwen35Cache {
        self.model.new_cache()
    }

    fn cache_len(&self, cache: &Qwen35Cache) -> i32 {
        cache.offset()
    }

    fn rollback(&self, width: usize) -> R {
        (self.rollback)(width)
    }

    fn forward(
        &self,
        cache: &mut Qwen35Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        let out =
            SpeculativeTarget::forward(self.model, cache, ids, rope_offset, scope, want_hidden)?;
        if scope == LogitsScope::Last {
            assert_eq!(
                cache.checkpointed_tokens(),
                0,
                "a forward outside a verify step recorded checkpoints"
            );
        }
        self.addresses
            .borrow_mut()
            .push(cache.attn_buffer_addresses());
        Ok(out)
    }

    fn attention_label(&self) -> &'static str {
        "gqa"
    }
}

/// A proposer wrapper recording each step's `(proposed, accepted)` draft counts.
struct Tally<P> {
    inner: P,
    proposed: usize,
    steps: Vec<(usize, usize)>,
}

impl<P> Tally<P> {
    fn new(inner: P) -> Self {
        Self {
            inner,
            proposed: 0,
            steps: Vec::new(),
        }
    }

    /// Steps whose every proposed draft was accepted.
    fn full_acceptances(&self) -> usize {
        self.steps.iter().filter(|&&(p, a)| p > 0 && a == p).count()
    }

    /// Steps that rejected a proposed draft.
    fn partial_rejections(&self) -> usize {
        self.steps.iter().filter(|&&(p, a)| a < p).count()
    }
}

/// A Qwen35 proposer run against the observed target: the model is what it proposes from.
impl<'m, R, P> Proposer<Observed<'m, R>> for Tally<P>
where
    R: CacheRollback<Qwen35Cache>,
    P: Proposer<Qwen35Model>,
{
    fn kind(&self) -> ProposerKind {
        self.inner.kind()
    }

    fn wants_hidden(&self) -> bool {
        self.inner.wants_hidden()
    }

    fn warm(
        &mut self,
        target: &Observed<'m, R>,
        prompt: &[i32],
        hidden: Option<&Array>,
    ) -> Result<Option<Array>> {
        self.inner.warm(target.model, prompt, hidden)
    }

    fn propose(
        &mut self,
        target: &Observed<'m, R>,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        let proposal = self.inner.propose(target.model, ctx, sampler)?;
        self.proposed = proposal.drafts.len();
        Ok(proposal)
    }

    fn commit(
        &mut self,
        target: &Observed<'m, R>,
        cur: i32,
        accepted: &[i32],
        kept_hidden: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        self.steps
            .push((std::mem::take(&mut self.proposed), accepted.len()));
        self.inner
            .commit(target.model, cur, accepted, kept_hidden, position)
    }
}

/// AC1 + AC2 (sc-24435): on the Qwen35 hybrid, prompt lookup and MTP recover every partial
/// rejection through the DeltaNet checkpoint ring — zero replay forwards, the greedy tokens
/// of the plain loop — and no step clones the target cache: across every forward after the
/// prefill (full-acceptance steps included) the attention KV block buffers keep their
/// addresses, i.e. every forward wrote them in place. The recurrence routes show the ring's
/// cost is confined to the verify steps: prefill and no-draft steps run the final-state
/// kernel, each verify step with drafts the checkpoint kernel.
///
/// The probe is shown to see a copy: under the step-start snapshot the ring replaced, the same
/// run clones the cache every verify step, the in-place write then lands in a fresh block,
/// and a partial rejection costs a replay forward — with the same tokens.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_hybrid_rolls_back_through_its_checkpoint_ring_without_replay_or_clone() {
    use crate::models::qwen35::counting_cache_clones;
    use crate::primitives::gated_delta::{recording_routes, Route};
    mlx_rs::with_new_default_stream(mlx_rs::Stream::gpu(), || {
        let linear_layers = 3;
        for (label, model, mtp) in [
            ("prompt lookup", qwen35(false), false),
            ("mtp", qwen35(true), true),
        ] {
            let config = greedy(24);
            let expected = plain(&model, &PROMPT, &config, None);
            let ring = Observed::new(&model, CheckpointRingRollback::new);
            let run_with = |proposer: &mut dyn FnMut() -> SpeculativeRun| {
                crate::model_inference_device::record_model_inference_device();
                let ((run, clones), routes) = recording_routes(|| counting_cache_clones(proposer));
                (run, clones, routes)
            };
            let mut lookup = Tally::new(NgramProposer::default());
            let mut head = Tally::new(MtpProposer::new());
            let (run, clones, routes) = run_with(&mut || {
                crate::model_inference_device::record_model_inference_device();
                if mtp {
                    engine(&ring, &mut head, &PROMPT, &config, 3, None)
                } else {
                    engine(&ring, &mut lookup, &PROMPT, &config, 4, None)
                }
            });
            let (full, partial, steps) = if mtp {
                (
                    head.full_acceptances(),
                    head.partial_rejections(),
                    head.steps.clone(),
                )
            } else {
                (
                    lookup.full_acceptances(),
                    lookup.partial_rejections(),
                    lookup.steps.clone(),
                )
            };
            assert_eq!(run.output.tokens, expected.tokens, "{label}: != plain loop");
            assert_accounting(label, &run, &config);
            assert!(partial > 0, "{label}: a partial rejection ran: {steps:?}");
            assert_eq!(run.report.replay_forwards, 0, "{label}: {:?}", run.report);
            assert_eq!(run.stats.direct_rollbacks, partial, "{label}");
            assert_eq!(clones, 0, "{label}: the target cache is never cloned");
            let addresses = ring.addresses.borrow();
            assert_eq!(addresses.len() as u64, run.report.target_forwards);
            assert!(
                addresses.windows(2).all(|w| w[0] == w[1]),
                "{label}: the attention KV moved: {addresses:?}"
            );
            if !mtp {
                // The adversarial MTP head never has a draft accepted; the lookup fixture
                // covers the full-acceptance steps.
                assert!(full > 0, "{label}: a full acceptance ran: {steps:?}");
            }
            let drafted = steps.iter().filter(|&&(p, _)| p > 0).count();
            let count = |r: Route| routes.iter().filter(|&&x| x == r).count();
            assert_eq!(
                count(Route::CheckpointKernel),
                linear_layers * drafted,
                "{label}: {routes:?}"
            );
            assert_eq!(
                count(Route::Kernel),
                linear_layers * (1 + steps.len() - drafted),
                "{label}: prefill and no-draft steps keep the final-state kernel"
            );
            assert_eq!(count(Route::Ops) + count(Route::Chunked), 0, "{label}");
        }

        // A full acceptance closes the window: an oracle proposing the plain loop's own next
        // token (always accepted) every other step, so each full acceptance is followed by a
        // no-draft step, whose forward the observed target checks records nothing.
        struct Oracle {
            expected: Vec<i32>,
            steps: usize,
        }
        impl<T: SpeculativeTarget + ?Sized> Proposer<T> for Oracle {
            fn kind(&self) -> ProposerKind {
                ProposerKind::PromptLookup
            }
            fn warm(&mut self, _: &T, _: &[i32], _: Option<&Array>) -> Result<Option<Array>> {
                Ok(None)
            }
            fn propose(
                &mut self,
                _: &T,
                ctx: &ProposeContext<'_>,
                _: &mut DraftSampler<'_, '_>,
            ) -> Result<Proposal> {
                self.steps += 1;
                let next = self.expected.get(ctx.history.len() - PROMPT.len());
                Ok(Proposal {
                    drafts: Drafts::Host(
                        next.filter(|_| self.steps % 2 == 1)
                            .copied()
                            .into_iter()
                            .collect(),
                    ),
                    dists: Vec::new(),
                    ..Proposal::default()
                })
            }
            fn commit(
                &mut self,
                _: &T,
                _: i32,
                _: &[i32],
                _: Option<&Array>,
                _: i32,
            ) -> Result<()> {
                Ok(())
            }
        }
        let model = qwen35(false);
        let config = greedy(12);
        let expected = plain(&model, &PROMPT, &config, None).tokens;
        let ring = Observed::new(&model, CheckpointRingRollback::new);
        let mut oracle = Tally::new(Oracle {
            expected: expected.clone(),
            steps: 0,
        });
        let run = engine(&ring, &mut oracle, &PROMPT, &config, 4, None);
        assert_eq!(run.output.tokens, expected, "oracle: != plain loop");
        let followed = oracle
            .steps
            .windows(2)
            .filter(|w| w[0] == (1, 1) && w[1].0 == 0)
            .count();
        assert!(
            followed > 0,
            "a no-draft step followed a full acceptance: {:?}",
            oracle.steps
        );

        // The contrast: the same lookup run on the step-start snapshot.
        let model = qwen35(false);
        let config = greedy(24);
        let snapshot = Observed::new(&model, |_| SnapshotRollback::<Qwen35Cache>::default());
        let (run, clones) = counting_cache_clones(|| {
            engine(
                &snapshot,
                &mut Tally::new(NgramProposer::default()),
                &PROMPT,
                &config,
                4,
                None,
            )
        });
        assert_eq!(
            run.output.tokens,
            plain(&model, &PROMPT, &config, None).tokens,
            "replay recovers the same tokens"
        );
        assert!(run.stats.replays > 0, "{:?}", run.stats);
        assert!(clones > 0, "the snapshot clones every verify step");
        let addresses = snapshot.addresses.borrow();
        assert!(
            addresses.windows(2).any(|w| w[0] != w[1]),
            "a held snapshot makes the in-place write copy its block"
        );
    });

    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_hybrid_rolls_back_through_its_checkpoint_ring_without_replay_or_clone");
}

/// The draft-model window through the [`CacheRollback`] seam (sc-24435; the shape a draft
/// proposer drives on its own cache): one `begin`, three separate single-token forwards, then
/// `recover` to each position from the step start (nothing kept) to all three kept. The
/// window is armed for `width + 1` tokens, so width 2 fits exactly these three forwards and
/// refuses a fourth (typed, the cache untouched). Every
/// recovery is direct, its DeltaNet state is bit-exact that of a cache that only ever saw the
/// kept tokens, the next forward's logits are too (the attention KV was truncated by offset),
/// and that forward records nothing — full acceptance included.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_ring_recovers_a_draft_window_of_single_token_forwards() {
    let model = qwen35(false);
    let step = |cache: &mut Qwen35Cache, ids: &[i32]| -> Vec<f32> {
        let offset = cache.offset();
        let out = SpeculativeTarget::forward(
            &model,
            cache,
            &input_ids(ids),
            offset,
            LogitsScope::Last,
            false,
        )
        .unwrap();
        out.logits
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec()
    };
    let prefilled = || {
        let mut cache = model.new_cache();
        step(&mut cache, &PROMPT);
        cache
    };
    let start = PROMPT.len() as i32;
    let drafts = [4, 11, 7];
    for kept in 0..=drafts.len() {
        let mut cache = prefilled();
        let mut rollback = SpeculativeTarget::rollback(&model, 2);
        rollback.begin(&mut cache).unwrap();
        for &d in &drafts {
            step(&mut cache, &[d]);
        }
        // A fourth forward would outgrow what width 2 prices: refused, cache untouched.
        let before = cache.delta_states();
        let offset = cache.offset();
        let err = SpeculativeTarget::forward(
            &model,
            &mut cache,
            &input_ids(&[20]),
            offset,
            LogitsScope::Last,
            false,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::CheckpointWindowFull { max_tokens: 3, .. }),
            "{err}"
        );
        assert_eq!((cache.offset(), cache.delta_states()), (offset, before));
        let keep = start + kept as i32;
        assert_eq!(
            rollback.recover(&mut cache, keep).unwrap(),
            Rollback::Direct
        );
        assert_eq!(cache.offset(), keep);
        let mut reference = prefilled();
        for &d in &drafts[..kept] {
            step(&mut reference, &[d]);
        }
        assert_eq!(
            cache.delta_states(),
            reference.delta_states(),
            "kept {kept}: restored state"
        );
        assert_eq!(
            step(&mut cache, &[13]),
            step(&mut reference, &[13]),
            "kept {kept}: next logits"
        );
        assert_eq!(cache.checkpointed_tokens(), 0, "kept {kept}: window closed");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_ring_recovers_a_draft_window_of_single_token_forwards");
}

/// AC2 (engine half): the report names the proposer, its depth, the verify steps and accepted
/// drafts behind the mean accepted length, the recovery replays and the measured sampler.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_report_carries_the_measured_speculation() {
    let run = engine(
        &causal(),
        &mut NgramProposer::default(),
        &PROMPT,
        &greedy(24),
        4,
        None,
    );
    assert_accounting("causal lookup", &run, &greedy(24));
    assert!(run.report.accepted_tokens > 0, "{:?}", run.report);
    let (r, s) = (&run.report, run.stats);
    assert_eq!(r.path, "prompt_lookup");
    assert_eq!(r.proposer, ProposerKind::PromptLookup);
    assert_eq!(r.draft_tokens, Some(4));
    assert_eq!(
        r.sampler, "device",
        "plain greedy draws are device argmaxes"
    );
    assert_eq!(
        (r.kv_cache.as_str(), r.attention.as_str()),
        ("growing", "gqa")
    );
    assert_eq!(r.target_forwards, s.forwards as u64);
    assert_eq!(r.proposed_tokens, s.proposed as u64);
    assert_eq!(r.accepted_tokens, s.accepted as u64);
    assert_eq!(r.verify_steps, s.verify_steps as u64);
    assert!(
        r.verify_steps < 23,
        "speculation took fewer verify steps than tokens"
    );
    assert_eq!(
        r.mean_accepted_length(),
        Some(s.accepted as f64 / s.verify_steps as f64)
    );
    assert!(!r.cuda_graphs.enabled);
    assert_eq!(r.cuda_graphs.path, "none");
    // E3: MLX has no graph runner, so no step went through one — `none`, never `eager`.
    assert_eq!(r.graph_path, "none");
    // A speculative run never looks ahead, and the causal fixture runs no fused primitive.
    assert_eq!(r.discarded_forwards, 0);
    assert_eq!(r.fused_primitives.path, "none");
    assert!(
        r.fallbacks.is_empty(),
        "fallbacks are the provider's to add"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_report_carries_the_measured_speculation");
}

/// A stop token inside an accepted draft run ends the run exactly where the plain loop does,
/// and nothing past it is emitted.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_stop_token_inside_a_draft_run_ends_like_the_plain_loop() {
    let model = causal();
    let base = plain(&model, &PROMPT, &greedy(24), None).tokens;
    let mut config = greedy(24);
    config.stop_tokens = vec![base[7]];
    let expected = plain(&model, &PROMPT, &config, None);
    let run = engine(
        &model,
        &mut NgramProposer::default(),
        &PROMPT,
        &config,
        4,
        None,
    );
    assert_eq!(run.output.tokens, expected.tokens);
    assert_eq!(run.output.finish_reason, FinishReason::StopToken);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_stop_token_inside_a_draft_run_ends_like_the_plain_loop");
}

/// Seeded stochastic speculation is reproducible and stays within its budget; acceptance is
/// `core_llm`'s distribution-preserving rule (proven there).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn stochastic_speculation_is_seeded() {
    let model = causal();
    let a = engine(
        &model,
        &mut NgramProposer::default(),
        &PROMPT,
        &stochastic(20),
        4,
        None,
    );
    let b = engine(
        &model,
        &mut NgramProposer::default(),
        &PROMPT,
        &stochastic(20),
        4,
        None,
    );
    assert_eq!(a.output.tokens, b.output.tokens);
    assert_eq!(a.output.tokens.len(), 20);
    assert_accounting("stochastic lookup", &a, &stochastic(20));
    assert!(a.stats.accepted <= a.stats.proposed);
    assert_eq!(a.report.sampler, "device");
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::stochastic_speculation_is_seeded"
    );
}

/// The sampler is a seam: a caller-supplied [`TokenSampler`] draws every token.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_caller_sampler_draws_every_token() {
    struct Counting(MlxSampler, usize);
    impl TokenSampler for Counting {
        fn params(&self) -> &SamplingParams {
            self.0.params()
        }
        fn sample(&mut self, l: &Array, h: &[i32], m: Option<&[bool]>) -> Result<SampledToken> {
            self.1 += 1;
            self.0.sample(l, h, m)
        }
        fn argmax_rows(&mut self, l: &Array) -> Result<Vec<i32>> {
            self.1 += 1;
            self.0.argmax_rows(l)
        }
        fn distribution(
            &mut self,
            l: &Array,
            h: &[i32],
            m: Option<&[bool]>,
        ) -> Result<Vec<(i32, f32)>> {
            self.0.distribution(l, h, m)
        }
        fn uniform(&mut self) -> f32 {
            self.0.uniform()
        }
        fn path(&self) -> Option<SamplerPath> {
            self.0.path()
        }
    }
    let model = causal();
    let config = greedy(16);
    let mut sampler = Counting(MlxSampler::from_config(&config), 0);
    let run = generate_speculative(
        &model,
        &mut NgramProposer::default(),
        SpeculativePrompt::Tokens(&PROMPT),
        &config,
        4,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            sampler: Some(&mut sampler),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        run.output.tokens,
        plain(&model, &PROMPT, &config, None).tokens
    );
    assert_eq!(
        sampler.1 as u64,
        run.report.verify_steps + 1,
        "one decision per step"
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_caller_sampler_draws_every_token"
    );
}

// ---- Draft-model speculation on the engine (epic sc-24432, story sc-24436). ----

/// Every greedy configuration through [`DraftModelProposer`] over `draft` against the plain
/// loop on `target`: identical tokens and constraint advance, a report naming `draft_model`.
/// Returns each configuration's counters.
fn draft_matches_plain<T, D>(
    label: &str,
    target: &T,
    draft: &D,
    vocab: usize,
) -> Vec<SpeculativeStats>
where
    T: SpeculativeTarget + crate::decode::Decode,
    D: SpeculativeTarget,
{
    let mut all = Vec::new();
    for (name, config, constrained, _) in configs()
        .into_iter()
        .filter(|c| !c.0.contains("stochastic"))
    {
        let (mut a, mut b) = (Forbid::new(vocab, &[1, 9]), Forbid::new(vocab, &[1, 9]));
        let expected = plain(target, &PROMPT, &config, constrained.then_some(&mut a));
        let mut proposer = DraftModelProposer::new(draft, 4);
        let run = engine(
            target,
            &mut proposer,
            &PROMPT,
            &config,
            4,
            constrained.then_some(&mut b),
        );
        assert_eq!(run.output.tokens, expected.tokens, "{label} {name}");
        assert_eq!(b.accepted, a.accepted, "{label} {name}: constraint");
        assert_eq!(run.report.path, "draft_model", "{label} {name}");
        assert_eq!(
            run.report.proposer,
            ProposerKind::DraftModel,
            "{label} {name}"
        );
        assert_eq!(run.report.draft_tokens, Some(4), "{label} {name}");
        assert!(run.stats.proposed > 0, "{label} {name}: the draft proposed");
        assert!(proposer.draft_forwards > 0, "{label} {name}");
        all.push(run.stats);
    }
    all
}

/// sc-24436 AC1 (engine half): a draft model proposes through the one engine loop and every
/// greedy configuration emits exactly the plain loop's tokens, whichever way each cache rolls
/// back — a truncating target with a truncating layer-skip draft (accepted and rejected
/// drafts), the hybrid target (its DeltaNet checkpoint ring, sc-24435: direct, never a
/// replay) with a softmax draft, a softmax target with the hybrid as its draft (the draft
/// recovers its own proposal window through its ring), and the hybrid drafting for an
/// identical hybrid (every draft accepted).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn greedy_draft_model_is_the_plain_loop_on_every_cache_pairing() {
    let stats = draft_matches_plain("causal/causal", &causal(), &causal_model(24, 1), 24);
    let (accepted, proposed) = stats
        .iter()
        .fold((0, 0), |(a, p), s| (a + s.accepted, p + s.proposed));
    assert!(
        accepted > 0 && accepted < proposed,
        "the layer-skip draft is accepted and rejected: {accepted} of {proposed}"
    );
    assert!(stats.iter().any(|s| s.direct_rollbacks > 0), "{stats:?}");

    let stats = draft_matches_plain("hybrid/causal", &qwen35(false), &causal_model(50, 1), 50);
    assert!(
        stats
            .iter()
            .all(|s| s.replays == 0 && s.direct_rollbacks > 0),
        "the hybrid target recovers through its ring: {stats:?}"
    );

    draft_matches_plain("causal/hybrid", &causal_model(50, 2), &qwen35(false), 50);

    let stats = draft_matches_plain("hybrid/hybrid", &qwen35(false), &qwen35(false), 50);
    assert!(
        stats.iter().all(|s| s.accepted == s.proposed),
        "a draft identical to its target is always accepted: {stats:?}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::greedy_draft_model_is_the_plain_loop_on_every_cache_pairing");
}

/// The distribution each host draft of `proposal` was drawn from after `history`: shaped from the
/// draft's own logits, which stay on the device.
fn draft_distributions(
    proposal: &Proposal,
    history: &[i32],
    config: &GenerationConfig,
) -> Vec<(i32, Vec<(i32, f32)>)> {
    let Drafts::Host(drafts) = &proposal.drafts else {
        panic!("a stochastic proposal returns host drafts");
    };
    assert_eq!(
        proposal.device_draft_logits.len(),
        drafts.len(),
        "one row of logits per draft"
    );
    let mut before = history.to_vec();
    drafts
        .iter()
        .zip(&proposal.device_draft_logits)
        .map(|(&token, logits)| {
            let q = MlxSampler::from_config(config)
                .distribution(logits, &before, None)
                .unwrap();
            before.push(token);
            (token, q)
        })
        .collect()
}

/// sc-24436 E1: a stochastic draft hands the engine the proposal distribution `q` each draft
/// was drawn from — one per draft, each containing its draft — so the exact rejection rule
/// compares the target's `p` against the draft's own `q`; seeded runs reproduce.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_stochastic_draft_model_reports_one_q_per_draft_and_is_seeded() {
    let target = causal();
    let draft = causal_model(24, 1);
    let config = stochastic(20);
    let mut proposer = DraftModelProposer::new(&draft, 4);
    Proposer::<CausalLm>::warm(&mut proposer, &target, &PROMPT, None).unwrap();
    let mut history = PROMPT.to_vec();
    history.push(5);
    let mut sampler = MlxSampler::from_config(&config);
    let mut draft_sampler = DraftSampler {
        config: &config,
        sampler: &mut sampler,
        constraint: None,
        advanced: false,
    };
    let ctx = ProposeContext {
        cur: 5,
        history: &history,
        previous_hidden: None,
        position: PROMPT.len() as i32,
        max_drafts: 4,
        budget_drafts: 4,
        max_rows: 4,
    };
    let proposal = proposer.propose(&target, &ctx, &mut draft_sampler).unwrap();
    assert_eq!(proposal.drafts.len(), 4);
    let drawn = draft_distributions(&proposal, &history, &config);
    let mut before = history.clone();
    for (i, (token, q)) in drawn.iter().enumerate() {
        assert!(
            q.iter().any(|&(t, w)| t == *token && w > 0.0),
            "{token} in {q:?}"
        );
        // Each `q` is the draft model's own shaped distribution at its position: the
        // sampler's distribution over a fresh draft prefill of everything before the draft.
        let expected = MlxSampler::from_config(&config)
            .distribution(&last_logits(&draft, &before), &before, None)
            .unwrap();
        assert_distribution_eq(q, &expected, &format!("q of draft {i}"));
        before.push(*token);
    }
    assert!(
        drawn.iter().any(|(_, q)| q.len() > 1),
        "a stochastic draft is not a point mass: {drawn:?}"
    );
    // The prompt, `cur` and all but the last draft are in the draft cache.
    assert_eq!(proposer.draft_forwards, 1 + 4);

    let run = |seed| {
        let mut config = stochastic(20);
        config.seed = Some(seed);
        engine(
            &target,
            &mut DraftModelProposer::new(&draft, 3),
            &PROMPT,
            &config,
            3,
            None,
        )
    };
    let (a, b) = (run(11), run(11));
    assert_eq!(a.output.tokens, b.output.tokens);
    assert_eq!(a.output.tokens.len(), 20);
    assert_eq!(a.report.proposer, ProposerKind::DraftModel);
    assert!(a.stats.proposed > 0 && a.stats.accepted <= a.stats.proposed);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_stochastic_draft_model_reports_one_q_per_draft_and_is_seeded");
}

/// The last-position logits of a fresh prefill of `ids` through `model`, `[1, vocab]`.
fn last_logits<M: SpeculativeTarget>(model: &M, ids: &[i32]) -> Array {
    let mut cache = model.new_cache();
    model
        .forward(&mut cache, &input_ids(ids), 0, LogitsScope::Last, false)
        .unwrap()
        .logits
}

fn host_row(logits: &Array) -> Vec<f32> {
    logits
        .as_dtype(Dtype::Float32)
        .unwrap()
        .reshape(&[-1])
        .unwrap()
        .as_slice::<f32>()
        .to_vec()
}

/// Two `(token, weight)` sets name the same tokens with weights equal to within `1e-4`
/// (after normalizing each: `accept_token` normalizes, so only the shape matters).
fn assert_distribution_eq(got: &[(i32, f32)], want: &[(i32, f32)], label: &str) {
    let norm = |d: &[(i32, f32)]| {
        let total: f32 = d.iter().map(|&(_, w)| w).sum();
        let mut d: Vec<(i32, f32)> = d.iter().map(|&(t, w)| (t, w / total)).collect();
        d.sort_by_key(|&(t, _)| t);
        d
    };
    let (got, want) = (norm(got), norm(want));
    assert_eq!(
        got.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
        want.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
        "{label}: tokens {got:?} vs {want:?}"
    );
    for (&(t, a), &(_, b)) in got.iter().zip(&want) {
        assert!((a - b).abs() < 1e-4, "{label}: token {t}: {a} vs {b}");
    }
}

/// A [`DraftModelProposer`] that, after every commit, holds the draft's state against the
/// committed sequence: the draft cache plus the queued committed tokens are exactly the
/// committed history, the queue is that history's tail, and the draft's logits for the next
/// position equal a fresh draft prefill of the history — whatever rollback strategy the
/// draft's cache recovers through. Counts the commits that kept some but not all of the
/// drafts the proposal fed (a partial acceptance past the step start) and those that kept
/// every fed draft.
struct CheckedDraft<'d, D: SpeculativeTarget> {
    inner: DraftModelProposer<'d, D>,
    draft: &'d D,
    history: Vec<i32>,
    partial: usize,
    full: usize,
}

impl<'d, D: SpeculativeTarget> CheckedDraft<'d, D>
where
    D::Cache: Clone,
{
    fn new(draft: &'d D, drafts: usize) -> Self {
        Self {
            inner: DraftModelProposer::new(draft, drafts),
            draft,
            history: Vec::new(),
            partial: 0,
            full: 0,
        }
    }

    fn check(&self) {
        let (cache, pending, _) = self.inner.state();
        let cache = cache.expect("warmed");
        let held = self.draft.cache_len(cache) as usize;
        assert_eq!(
            held + pending.len(),
            self.history.len(),
            "draft cache {held} + queued {pending:?} != committed {}",
            self.history.len()
        );
        assert_eq!(
            pending,
            &self.history[held..],
            "the queue is the history's tail"
        );
        let probe = 5;
        let mut tail = pending.to_vec();
        tail.push(probe);
        let mut resumed = cache.clone();
        let got = self
            .draft
            .forward(
                &mut resumed,
                &input_ids(&tail),
                held as i32,
                LogitsScope::Last,
                false,
            )
            .unwrap()
            .logits;
        let mut all = self.history.clone();
        all.push(probe);
        let (got, want) = (host_row(&got), host_row(&last_logits(self.draft, &all)));
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-3,
            "draft logits after commit drift from a fresh prefill by {worst}"
        );
        crate::model_inference_device::record_model_inference_device();
        crate::model_inference_device::record_model_inference_device();
        crate::model_inference_device::record_model_inference_device();
    }
}

impl<T, D> Proposer<T> for CheckedDraft<'_, D>
where
    T: SpeculativeTarget,
    D: SpeculativeTarget,
    D::Cache: Clone,
{
    fn kind(&self) -> ProposerKind {
        ProposerKind::DraftModel
    }
    fn warm(&mut self, t: &T, prompt: &[i32], h: Option<&Array>) -> Result<Option<Array>> {
        self.history = prompt.to_vec();
        self.inner.warm(t, prompt, h)
    }
    fn propose(
        &mut self,
        t: &T,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        self.inner.propose(t, ctx, sampler)
    }
    fn commit(
        &mut self,
        t: &T,
        cur: i32,
        accepted: &[i32],
        h: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        let (_, _, fed) = self.inner.state();
        match fed {
            Some(fed) if fed > 0 && accepted.len() >= fed => self.full += 1,
            Some(fed) if !accepted.is_empty() && accepted.len() < fed => self.partial += 1,
            _ => {}
        }
        self.inner.commit(t, cur, accepted, h, position)?;
        self.history.push(cur);
        self.history.extend_from_slice(accepted);
        self.check();
        Ok(())
    }
}

/// sc-24436: after every commit the draft's cache is the committed sequence — its length
/// plus the queued tokens is the history, and its next logits are a fresh prefill's — for a
/// draft that restores its step start (the Qwen35 hybrid) and one that truncates, under
/// greedy, penalized and constrained targets whose verify accepts some fed drafts and
/// rejects the rest, and ones that accept every fed draft. Generic over the draft's own
/// rollback strategy, so a strategy that keeps K − 1 single-token draft forwards between one
/// `begin` and `recover` (the DeltaNet checkpoint ring) is held to the same invariant.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_draft_cache_is_the_committed_sequence_after_every_commit() {
    fn run_checked<T, D>(label: &str, target: &T, draft: &D, vocab: usize) -> (usize, usize)
    where
        T: SpeculativeTarget + crate::decode::Decode,
        D: SpeculativeTarget,
        D::Cache: Clone,
    {
        let (mut partial, mut full) = (0, 0);
        for (name, config, constrained, _) in configs()
            .into_iter()
            .filter(|c| !c.0.contains("stochastic"))
        {
            let (mut a, mut b) = (Forbid::new(vocab, &[1, 9]), Forbid::new(vocab, &[1, 9]));
            let expected = plain(target, &PROMPT, &config, constrained.then_some(&mut a));
            let mut proposer = CheckedDraft::new(draft, 4);
            let run = engine(
                target,
                &mut proposer,
                &PROMPT,
                &config,
                4,
                constrained.then_some(&mut b),
            );
            assert_eq!(run.output.tokens, expected.tokens, "{label} {name}");
            partial += proposer.partial;
            full += proposer.full;
        }
        (partial, full)
    }
    // The hybrid draft (its checkpoint ring) for a softmax target that disagrees with it, and
    // for an identical hybrid target that keeps every fed draft.
    let (partial, _) = run_checked("causal/hybrid", &causal_model(50, 2), &qwen35(false), 50);
    let (_, full) = run_checked("hybrid/hybrid", &qwen35(false), &qwen35(false), 50);
    assert!(
        partial > 0 && full > 0,
        "hybrid draft: {partial} partial and {full} full keeps"
    );
    // A truncating draft (layer skip) for its deeper target.
    let (partial, full) = run_checked("causal/causal", &causal(), &causal_model(24, 1), 24);
    assert!(
        partial > 0 && full > 0,
        "causal draft: {partial} partial and {full} full keeps"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_draft_cache_is_the_committed_sequence_after_every_commit");
}

/// sc-24436: a stop token the draft proposes and the target accepts ends the run exactly as
/// the plain loop does, on the host draft path (a penalty, a near-zero temperature) and the
/// greedy one, for a truncating and a checkpoint-ring draft — and the draft's cache is
/// still the committed sequence after that commit (the proposal stopped drafting at the
/// stop without feeding it).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_draft_proposed_stop_token_accepted_by_the_target_ends_the_run() {
    fn check<T>(label: &str, target: &T)
    where
        T: SpeculativeTarget + crate::decode::Decode,
        T::Cache: Clone,
    {
        let mut cold = greedy(24);
        cold.sampling.temperature = 0.01;
        let mut light = greedy(24);
        light.sampling.presence_penalty = 0.01;
        for (name, mut config) in [("greedy", greedy(24)), ("penalized", light), ("cold", cold)] {
            // The draft is the target itself, so every draft — the stop included — is
            // accepted. The stream the stop is cut from: the plain loop's for a greedy
            // decision, the same seeded draft run's for a sampled one (speculation consumes
            // the seeded stream differently from the plain loop).
            // The draft's state is checked against the committed sequence after every commit,
            // the one that accepts the stop included.
            let draft_run = |config: &GenerationConfig| {
                engine(
                    target,
                    &mut CheckedDraft::new(target, 4),
                    &PROMPT,
                    config,
                    4,
                    None,
                )
            };
            let stream = if name == "cold" {
                draft_run(&config).output.tokens
            } else {
                plain(target, &PROMPT, &config, None).tokens
            };
            // A stop first appearing a few tokens in, so drafts carry it; it is not emitted.
            let end = (4..stream.len())
                .find(|&i| !stream[..i].contains(&stream[i]))
                .unwrap();
            config.stop_tokens = vec![stream[end]];
            let run = draft_run(&config);
            assert_eq!(run.output.tokens, stream[..end], "{label} {name}");
            assert_eq!(
                run.output.finish_reason,
                FinishReason::StopToken,
                "{label} {name}"
            );
            assert_eq!(run.stats.accepted, run.stats.proposed, "{label} {name}");
        }
    }
    check("causal", &causal());
    check("hybrid", &qwen35(false));
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_draft_proposed_stop_token_accepted_by_the_target_ends_the_run");
}

/// sc-24436: a draft whose padding differs from its target's proposes only its tokenizer's
/// ids, over logits the target's width, and greedy output is still the target's own.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_draft_padded_differently_proposes_only_tokenizer_ids() {
    let draft = causal_model(24, 1);
    let proposer = DraftModelProposer::new(&draft, 4).with_vocab(20, 28);
    let mut row = vec![0f32; 24];
    row[22] = 10.0;
    row[3] = 1.0;
    let shaped = host_row(&proposer.shaped(Array::from_slice(&row, &[1, 24])).unwrap());
    assert_eq!(shaped.len(), 28);
    assert_eq!(&shaped[..20], &row[..20]);
    assert!(shaped[20..].iter().all(|x| *x == f32::NEG_INFINITY));
    // Same width, proposable = the whole width: untouched.
    let untouched = DraftModelProposer::new(&draft, 4).with_vocab(24, 24);
    assert_eq!(
        host_row(&untouched.shaped(Array::from_slice(&row, &[1, 24])).unwrap()),
        row
    );
    // Through the engine: the target scores 24 ids, the draft proposes from its first 20.
    let target = causal();
    for config in [greedy(20), penalized(20)] {
        let expected = plain(&target, &PROMPT, &config, None);
        let mut proposer = DraftModelProposer::new(&draft, 4).with_vocab(20, 24);
        let run = engine(&target, &mut proposer, &PROMPT, &config, 4, None);
        assert_eq!(run.output.tokens, expected.tokens);
        assert!(run.stats.proposed > 0);
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_draft_padded_differently_proposes_only_tokenizer_ids");
}

/// The constraint is rewound only when something advanced it: never on the `off` loop, and on
/// a speculative run only after a proposal that sampled drafts (MTP) and after a decision over
/// drafts — so every rewind the engine issues moves the state back. (A `JsonMask` rewind
/// rebuilds and replays the grammar, so a redundant one per step made every constrained MLX
/// request quadratic.)
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_constraint_is_rewound_only_when_something_advanced_it() {
    let causal = causal();
    let mut forbid = Forbid::new(24, &[1, 9]);
    let run = engine(
        &causal,
        &mut NoProposer,
        &PROMPT,
        &greedy(20),
        4,
        Some(&mut forbid),
    );
    assert_eq!(run.output.tokens.len(), 20);
    assert_eq!(
        (forbid.rewinds, forbid.state_changing_rewinds),
        (0, 0),
        "off never rewinds"
    );

    // Prompt lookup never samples its drafts: only the decision over drafts rewinds.
    let mut forbid = Forbid::new(24, &[1, 9]);
    let run = engine(
        &causal,
        &mut NgramProposer::default(),
        &PROMPT,
        &greedy(20),
        4,
        Some(&mut forbid),
    );
    assert!(run.stats.proposed > 0, "{:?}", run.stats);
    assert!(forbid.rewinds > 0, "lookup rewinds its decisions");
    assert!(
        (forbid.rewinds as u64) < run.report.verify_steps,
        "no rewind on a step without drafts: {} rewinds over {} steps",
        forbid.rewinds,
        run.report.verify_steps
    );
    assert_eq!(
        forbid.rewinds, forbid.state_changing_rewinds,
        "lookup: every rewind moves the state"
    );

    // MTP samples its drafts: the proposal and the decision each rewind what they advanced.
    let mut forbid = Forbid::new(50, &[1, 9]);
    let run = engine(
        &qwen35(true),
        &mut MtpProposer::new(),
        &PROMPT,
        &greedy(20),
        3,
        Some(&mut forbid),
    );
    assert!(run.stats.proposed > 0, "{:?}", run.stats);
    assert!(forbid.rewinds > 0);
    assert_eq!(
        forbid.rewinds, forbid.state_changing_rewinds,
        "mtp: every rewind moves the state"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_constraint_is_rewound_only_when_something_advanced_it");
}

/// A cancel that trips during the prefill (here: while the proposer warms) ends the run before
/// its first draw — zero tokens, `Cancelled` — as the plain loop's per-step check does.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_cancel_during_prefill_emits_no_token() {
    struct CancelOnWarm(CancelFlag);
    impl<T: SpeculativeTarget + ?Sized> Proposer<T> for CancelOnWarm {
        fn kind(&self) -> ProposerKind {
            ProposerKind::None
        }
        fn warm(&mut self, _: &T, _: &[i32], _: Option<&Array>) -> Result<Option<Array>> {
            self.0.cancel();
            Ok(None)
        }
        fn propose(
            &mut self,
            _: &T,
            _: &ProposeContext<'_>,
            _: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            Ok(Proposal::default())
        }
        fn commit(&mut self, _: &T, _: i32, _: &[i32], _: Option<&Array>, _: i32) -> Result<()> {
            Ok(())
        }
    }
    let cancel = CancelFlag::new();
    let mut events = Vec::new();
    let run = generate_speculative(
        &causal(),
        &mut CancelOnWarm(cancel.clone()),
        SpeculativePrompt::Tokens(&PROMPT),
        &greedy(8),
        0,
        &cancel,
        &mut |e| events.push(e),
        EngineOptions::default(),
    )
    .unwrap();
    assert!(run.output.tokens.is_empty(), "{:?}", run.output.tokens);
    assert_eq!(run.output.finish_reason, FinishReason::Cancelled);
    assert_eq!(
        events,
        vec![StreamEvent::Done {
            reason: FinishReason::Cancelled,
            generated: 0
        }]
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_cancel_during_prefill_emits_no_token");
}

/// The sampler seam carries device-resident tokens: a sampler returning every plain-greedy draw
/// as an unevaluated on-device argmax drives the `off` loop and prompt lookup to exactly the
/// plain loop's tokens (the next forward consumes the array; the host id serves the rest).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_device_resident_sampler_drives_the_loop() {
    struct DeviceGreedy(MlxSampler, usize);
    impl TokenSampler for DeviceGreedy {
        fn params(&self) -> &SamplingParams {
            self.0.params()
        }
        fn sample(&mut self, l: &Array, h: &[i32], m: Option<&[bool]>) -> Result<SampledToken> {
            if m.is_some() || !self.0.params().is_plain_greedy() {
                return self.0.sample(l, h, m);
            }
            self.1 += 1;
            let id = mlx_rs::ops::indexing::argmax(&l.reshape(&[-1])?, None)?;
            Ok(SampledToken::Device(id))
        }
        fn argmax_rows(&mut self, l: &Array) -> Result<Vec<i32>> {
            self.0.argmax_rows(l)
        }
        fn distribution(
            &mut self,
            l: &Array,
            h: &[i32],
            m: Option<&[bool]>,
        ) -> Result<Vec<(i32, f32)>> {
            self.0.distribution(l, h, m)
        }
        fn uniform(&mut self) -> f32 {
            self.0.uniform()
        }
        fn path(&self) -> Option<SamplerPath> {
            Some(SamplerPath::Device)
        }
    }
    let model = causal();
    let config = greedy(16);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    for (label, drafts) in [("off", 0usize), ("prompt lookup", 4)] {
        let mut sampler = DeviceGreedy(MlxSampler::from_config(&config), 0);
        let mut proposer = NgramProposer::default();
        let run = generate_speculative(
            &model,
            &mut proposer,
            SpeculativePrompt::Tokens(&PROMPT),
            &config,
            drafts,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                sampler: Some(&mut sampler),
                ..EngineOptions::default()
            },
        )
        .unwrap();
        assert_eq!(run.output.tokens, expected, "{label}");
        assert!(sampler.1 > 0, "{label}: device tokens were drawn");
        assert_eq!(run.report.sampler, "device", "{label}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_device_resident_sampler_drives_the_loop");
}

/// Hand-built `[1, n, vocab]` logits, one row per slice.
fn rows(rows: &[&[f32]]) -> Array {
    let vocab = rows[0].len() as i32;
    let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    Array::from_slice(&flat, &[1, rows.len() as i32, vocab])
}

/// The decision's bonus row sees the accepted drafts through the constraint: a stateful
/// constraint forbidding the last accepted token keeps the bonus off draft 0 even though draft
/// 0 is row 1's argmax.
#[test]
fn the_bonus_row_sees_accepted_drafts_through_the_constraint() {
    struct ForbidLast(Vec<bool>, Vec<i32>);
    impl ConstraintMask for ForbidLast {
        fn allowed(&mut self) -> &[bool] {
            self.0.iter_mut().for_each(|a| *a = true);
            if let Some(&last) = self.1.last() {
                self.0[last as usize] = false;
            }
            &self.0
        }
        fn accept(&mut self, token: i32) {
            self.1.push(token);
        }
    }
    impl RewindableConstraintMask for ForbidLast {
        fn checkpoint(&self) -> usize {
            self.1.len()
        }
        fn rewind(&mut self, checkpoint: usize) {
            self.1.truncate(checkpoint);
        }
    }
    let logits = rows(&[&[0.0, 0.0, 5.0, 0.0, 0.0], &[0.0, 0.0, 5.0, 4.0, 0.0]]);
    let config = greedy(4);
    let mut sampler = MlxSampler::from_config(&config);
    let mut constraint = ForbidLast(vec![true; 5], Vec::new());
    let decision = decide(
        &logits,
        &[2],
        &[],
        &[],
        &[0, 1],
        &config,
        &mut sampler,
        Some(&mut constraint),
    )
    .unwrap();
    assert_eq!(decision.accepted, 1);
    assert_eq!(decision.committed, vec![2, 3], "the bonus avoids draft 0");
}

/// The decision's bonus row sees the accepted drafts through the penalty window: a presence
/// penalty on draft 0 — absent from the history — flips row 1's argmax only when the running
/// history carries the accepted draft.
#[test]
fn the_bonus_row_sees_accepted_drafts_through_the_penalty() {
    let logits = rows(&[&[0.0, 0.0, 5.0, 0.0, 0.0], &[0.0, 0.0, 5.0, 4.5, 0.0]]);
    let mut config = greedy(4);
    config.sampling.presence_penalty = 1.0;
    let mut sampler = MlxSampler::from_config(&config);
    let decision = decide(
        &logits,
        &[2],
        &[],
        &[],
        &[0, 1],
        &config,
        &mut sampler,
        None,
    )
    .unwrap();
    assert_eq!(decision.accepted, 1);
    assert_eq!(
        decision.committed,
        vec![2, 3],
        "the penalty sees the accepted draft"
    );
}

/// E1 through the engine's own `decide`: over many seeds, the first committed token of a
/// stochastic verify step is distributed as the target's shaped distribution `p`, whether the
/// draft came with a point mass (n-gram) or the non-degenerate `q` it was drawn from (a draft
/// model / MTP head) — a chi-square test (ported from Candle's engine).
///
/// The rejection rule preserves `p` under *either* proposal distribution (a point mass is
/// exact conditionally on the draft), so the chi-square alone cannot tell whether `decide`
/// used the draft's real `q`. The acceptance rate can: with `q` it is `Σ min(p, q)`, with a
/// point mass `Σ q·p` — both pinned here, so dropping the reported `q` turns this red.
#[test]
fn stochastic_decision_preserves_the_target_distribution_chi_square() {
    let vocab = 5usize;
    let p_logits = [1.0f32, 2.2, 0.3, 1.7, -0.5];
    let config = GenerationConfig {
        max_new_tokens: 2,
        sampling: SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            ..SamplingParams::default()
        },
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    // Rows: position 0 (the draft's) and the bonus row (uniform, irrelevant to token 0).
    let logits = rows(&[&p_logits, &[0.0; 5]]);
    MlxExecPolicy::new().materialize(&logits).unwrap();
    let q: Vec<(i32, f32)> = vec![(0, 0.4), (1, 0.1), (2, 0.2), (3, 0.1), (4, 0.2)];
    let draw = |u: f32| {
        let mut target = u;
        for &(t, w) in &q {
            target -= w;
            if target <= 0.0 {
                return t;
            }
        }
        q[q.len() - 1].0
    };
    let max = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = p_logits.iter().map(|&x| f64::from(x - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    let n = 20_000usize;
    let p: Vec<f64> = weights.iter().map(|w| w / total).collect();
    let q_of = |t: usize| f64::from(q[t].1);
    let rate_with_q: f64 = (0..vocab).map(|t| p[t].min(q_of(t))).sum();
    let rate_point_mass: f64 = (0..vocab).map(|t| p[t] * q_of(t)).sum();
    let point_mass = |t: i32| vec![(t, 1.0f32)];
    let draft_q = |_: i32| q.clone();
    type DistOf<'a> = &'a dyn Fn(i32) -> Vec<(i32, f32)>;
    let cases: [(&str, DistOf<'_>, f64); 2] = [
        ("point mass", &point_mass, rate_point_mass),
        ("draft q", &draft_q, rate_with_q),
    ];
    for (name, dist_of, expected_rate) in cases {
        let mut proposals = SplitMix64::new(0x5eed);
        let mut sampler = MlxSampler::new(config.sampling, 0x24434);
        let mut counts = vec![0u64; vocab];
        let mut accepted = 0usize;
        for _ in 0..n {
            let proposed = draw(proposals.next_f32());
            let decision = decide(
                &logits,
                &[proposed],
                &[dist_of(proposed)],
                &[],
                &[],
                &config,
                &mut sampler,
                None,
            )
            .unwrap();
            counts[decision.committed[0] as usize] += 1;
            accepted += decision.accepted;
        }
        let mut chi2 = 0.0f64;
        for (t, &c) in counts.iter().enumerate() {
            let expected = n as f64 * weights[t] / total;
            chi2 += (c as f64 - expected).powi(2) / expected;
        }
        // 4 degrees of freedom: chi-square 99.9 % critical value 18.47.
        assert!(
            chi2 < 18.47,
            "{name}: chi-square {chi2:.2} over counts {counts:?}"
        );
        // Binomial acceptance count within 5 standard deviations of its expectation.
        let mean = n as f64 * expected_rate;
        let sd = (n as f64 * expected_rate * (1.0 - expected_rate)).sqrt();
        assert!(
            (accepted as f64 - mean).abs() < 5.0 * sd,
            "{name}: {accepted} accepted of {n}, expected {mean:.0} ± {sd:.0}"
        );
    }
    assert!(
        rate_with_q - rate_point_mass > 0.2,
        "the rates are distinguishable"
    );
}

/// `StepTarget` runs any `Decode` model through the engine's `off` loop from a caller-prefilled
/// cache, token-for-token the plain `generate_from_prefill` loop, and refuses a draft verify.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_step_target_is_the_plain_prefilled_loop() {
    let model = causal();
    for (name, config, _, _) in configs()
        .into_iter()
        .filter(|c| !c.0.contains("constrained"))
    {
        let prefill = || {
            let mut cache = crate::decode::Decode::make_cache(&model);
            let logits =
                crate::decode::Decode::step(&model, &input_ids(&PROMPT), cache.as_mut(), 0)
                    .unwrap();
            (cache, logits)
        };
        let (mut cache, logits) = prefill();
        let expected = crate::decode::generate_from_prefill(
            &model,
            cache.as_mut(),
            logits,
            PROMPT.to_vec(),
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
        )
        .unwrap();
        let (mut cache, logits) = prefill();
        let run = generate_speculative(
            &StepTarget(&model),
            &mut NoProposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: None,
                history: &PROMPT,
                position_delta: 0,
            },
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
        .unwrap();
        assert_eq!(run.output.tokens, expected.tokens, "{name}");
        assert_eq!(run.output.finish_reason, expected.finish_reason, "{name}");
        assert_eq!(run.report.path, "step_model", "{name}");
        assert_accounting(name, &run, &config);
    }
    let mut cache = crate::decode::Decode::make_cache(&model);
    let err = StepTarget(&model)
        .forward(&mut cache, &input_ids(&[1, 2]), 0, LogitsScope::All, false)
        .unwrap_err();
    assert!(err.to_string().contains("cannot verify drafts"), "{err}");
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_step_target_is_the_plain_prefilled_loop");
}

// ---- Pipelining and the device sampler (story sc-24439). ----

/// Temperature 0.7 / top-p 0.9 — the device sampler's request.
fn top_p(max_new_tokens: usize) -> GenerationConfig {
    let mut config = greedy(max_new_tokens);
    config.sampling.temperature = 0.7;
    config.sampling.top_p = 0.9;
    config
}

/// Stop the caller's way after this many tokens: `false` through the stop predicate, `true` by
/// tripping the cancel flag from the event sink.
type StopAfter = Option<(usize, bool)>;

/// An `off` run with `pipelining`, stopping the caller's way when asked ([`StopAfter`]).
fn off_run<T: SpeculativeTarget>(
    target: &T,
    config: &GenerationConfig,
    pipelining: Pipelining,
    stop_after: StopAfter,
) -> SpeculativeRun {
    off_run_from(
        target,
        SpeculativePrompt::Tokens(&PROMPT),
        config,
        pipelining,
        stop_after,
    )
}

/// [`off_run`] from `prompt` (a caller-prefilled cache, say).
fn off_run_from<T: SpeculativeTarget>(
    target: &T,
    prompt: SpeculativePrompt<'_, T::Cache>,
    config: &GenerationConfig,
    pipelining: Pipelining,
    stop_after: StopAfter,
) -> SpeculativeRun {
    let cancel = CancelFlag::new();
    let emitted = std::cell::Cell::new(0usize);
    let predicate = || matches!(stop_after, Some((n, false)) if emitted.get() >= n);
    let mut events = Vec::new();
    let run = generate_speculative(
        target,
        &mut NoProposer,
        prompt,
        config,
        0,
        &cancel,
        &mut |e| {
            if matches!(e, StreamEvent::Token { .. }) {
                emitted.set(emitted.get() + 1);
                if matches!(stop_after, Some((n, true)) if emitted.get() >= n) {
                    cancel.cancel();
                }
            }
            events.push(e);
        },
        EngineOptions {
            should_stop: Some(&predicate),
            pipelining,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let ids: Vec<i32> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Token { id, .. } => Some(*id),
            StreamEvent::Done { .. } => None,
        })
        .collect();
    assert_eq!(ids, run.output.tokens, "nothing past the end is emitted");
    run
}

/// AC1: pipelining is invisible in the output. On the Causal and Qwen35 targets, greedy and
/// seeded device-sampled runs emit exactly the unpipelined run's tokens — to the budget, and
/// ending on a stop token, the caller's stop predicate and a cancel, where the enqueued
/// look-ahead is discarded unread (one forward, never emitted).
fn pipelining_is_invisible_on<T: SpeculativeTarget + crate::decode::Decode>(target: &T) {
    for (name, config) in [("greedy", greedy(20)), ("top-p", top_p(20))] {
        let off = off_run(target, &config, Pipelining::Off, None);
        let on = off_run(target, &config, Pipelining::Auto, None);
        assert_eq!(on.output.tokens, off.output.tokens, "{name}");
        assert_eq!(on.output.tokens.len(), 20, "{name}");
        assert_eq!((on.stats.pipelined, off.stats.pipelined), (18, 0), "{name}");
        assert_eq!(on.stats.discarded, 0, "{name}");
        assert_eq!(
            on.report.target_forwards, off.report.target_forwards,
            "{name}"
        );
        if name == "greedy" {
            assert_eq!(
                on.output.tokens,
                plain(target, &PROMPT, &config, None).tokens
            );
        }

        let mut stopping = config.clone();
        stopping.stop_tokens = vec![on.output.tokens[7]];
        let first_stop = on
            .output
            .tokens
            .iter()
            .position(|t| *t == on.output.tokens[7]);
        let ends: [(&str, &GenerationConfig, StopAfter); 3] = [
            ("stop token", &stopping, None),
            ("stop predicate", &config, Some((5, false))),
            ("cancel", &config, Some((5, true))),
        ];
        for (end, config, stop_after) in ends {
            let off = off_run(target, config, Pipelining::Off, stop_after);
            let on = off_run(target, config, Pipelining::Auto, stop_after);
            let label = format!("{name} / {end}");
            assert_eq!(on.output.tokens, off.output.tokens, "{label}");
            assert_eq!(on.output.finish_reason, off.output.finish_reason, "{label}");
            let (len, reason) = match end {
                "stop token" => (first_stop.unwrap(), FinishReason::StopToken),
                "stop predicate" => (5, FinishReason::Stopped),
                _ => (5, FinishReason::Cancelled),
            };
            assert_eq!(
                (on.output.tokens.len(), on.output.finish_reason),
                (len, reason),
                "{label}"
            );
            assert_eq!(
                on.stats.discarded, 1,
                "{label}: the look-ahead is discarded"
            );
            // E3: the report counts the discarded look-ahead, so the documented forward
            // invariant holds on every end — pipelined or not.
            assert_eq!(on.report.discarded_forwards, 1, "{label}");
            assert_eq!(off.report.discarded_forwards, 0, "{label}");
            for (run, which) in [(&on, "pipelined"), (&off, "unpipelined")] {
                let r = &run.report;
                assert_eq!(
                    r.target_forwards,
                    r.prefill_forwards + r.verify_steps + r.replay_forwards + r.discarded_forwards,
                    "{label} ({which}): forwards = prefill + verify + replay + discarded: {r:?}"
                );
            }
            assert_eq!(
                on.report.target_forwards,
                off.report.target_forwards + 1,
                "{label}: the discarded look-ahead is a forward that ran"
            );
            assert_eq!(on.report.verify_steps, off.report.verify_steps, "{label}");
        }
    }
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn pipelining_is_invisible_on_the_causal_and_hybrid_targets() {
    pipelining_is_invisible_on(&causal());
    pipelining_is_invisible_on(&qwen35(false));
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::pipelining_is_invisible_on_the_causal_and_hybrid_targets");
}

/// sc-24446 (E5): the process switches the campaign isolates pipelining and the device sampler
/// with (`MLX_LLM_PIPELINING`, `MLX_LLM_DEVICE_SAMPLER`; here their thread-scoped layer) turn
/// each off for a request that would otherwise take it, and the greedy tokens do not move.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_pipelining_and_device_sampler_switches_turn_each_path_off() {
    use crate::switches::{DEVICE_SAMPLER, PIPELINING};
    fn check<T: SpeculativeTarget>(label: &str, model: &T) {
        let run = || off_run(model, &greedy(12), Pipelining::Auto, None);
        let on = run();
        assert_eq!(on.stats.pipelined, 10, "{label}: pipelined when allowed");
        assert_eq!(on.report.sampler, "device", "{label}");
        let unpipelined = PIPELINING.scoped(false, run);
        assert_eq!(unpipelined.stats.pipelined, 0, "{label}: the switch is off");
        assert_eq!(unpipelined.output.tokens, on.output.tokens, "{label}");
        let host = DEVICE_SAMPLER.scoped(false, run);
        assert_eq!(host.report.sampler, "host:reference", "{label}");
        assert_eq!(host.stats.pipelined, 0, "{label}: a host draw is read back");
        assert_eq!(host.output.tokens, on.output.tokens, "{label}");
    }
    check("causal", &causal());
    check("qwen35", &qwen35(false));
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_pipelining_and_device_sampler_switches_turn_each_path_off");
}

/// AC1 (speculative half): a run with a proposer is never pipelined — the proposer reads the
/// committed token on the host before it drafts — so prompt lookup and MTP report no pipelined
/// steps while the greedy output stays the plain loop's.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn speculative_runs_are_not_pipelined() {
    let causal = causal();
    let lookup = engine(
        &causal,
        &mut NgramProposer::default(),
        &PROMPT,
        &greedy(20),
        4,
        None,
    );
    let hybrid = qwen35(true);
    let mtp = engine(
        &hybrid,
        &mut MtpProposer::new(),
        &PROMPT,
        &greedy(20),
        2,
        None,
    );
    for (label, run) in [("prompt lookup", &lookup), ("mtp", &mtp)] {
        assert_eq!(run.stats.pipelined, 0, "{label}");
        assert!(run.stats.verify_steps > 0, "{label}");
    }
    assert_eq!(
        lookup.output.tokens,
        plain(&causal, &PROMPT, &greedy(20), None).tokens
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::speculative_runs_are_not_pipelined"
    );
}

/// AC2: a temperature 0.7 / top-p 0.9 request draws on the device (`sampler = device`) and
/// moves exactly one token id per step to the host — counted — pipelined or not; a greedy
/// request likewise; a penalized request copies the whole row every step.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_top_p_request_samples_on_the_device_one_id_per_step() {
    let model = causal();
    for pipelining in [Pipelining::Auto, Pipelining::Off] {
        for (name, config) in [("top-p", top_p(16)), ("greedy", greedy(16))] {
            let before = host_transfers();
            let run = off_run(&model, &config, pipelining, None);
            let moved = host_transfers().since(before);
            assert_eq!(run.report.sampler, "device", "{name} {pipelining:?}");
            assert_eq!(run.output.tokens.len(), 16);
            assert_eq!(
                moved,
                HostTransfers {
                    reads: 16,
                    elements: 16
                },
                "{name} {pipelining:?}: one id per step"
            );
        }
    }
    let before = host_transfers();
    let run = off_run(&model, &penalized(16), Pipelining::Auto, None);
    let moved = host_transfers().since(before);
    assert_eq!(run.report.sampler, "device");
    assert_eq!(
        moved.elements, 16,
        "an on-device penalized draw transfers only 1 id per step"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_top_p_request_samples_on_the_device_one_id_per_step");
}

/// SW-7356 AC1: a repetition-penalty or constrained request runs on the device without
/// pipelining (its draw advances host history/grammar synchronously per step).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_penalized_or_constrained_request_reports_the_host_path_and_is_not_pipelined() {
    let model = causal();
    let mut repetition = top_p(12);
    repetition.sampling.repetition_penalty = 1.2;
    repetition.sampling.repetition_context = 16;
    let run = off_run(&model, &repetition, Pipelining::Auto, None);
    assert_eq!(run.report.sampler, "device");
    assert_eq!(run.stats.pipelined, 0);
    let mut forbid = Forbid::new(24, &[1, 9]);
    let run = engine(
        &model,
        &mut NoProposer,
        &PROMPT,
        &top_p(12),
        0,
        Some(&mut forbid),
    );
    assert_eq!(run.report.sampler, "device");
    assert_eq!(run.stats.pipelined, 0);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_penalized_or_constrained_request_reports_the_host_path_and_is_not_pipelined");
}

/// A target that records, at each forward, how many host reads the sampling seam had made
/// since the run began — when each step was enqueued relative to the token reads.
struct ReadsAtForward<'a, T> {
    inner: &'a T,
    start: HostTransfers,
    reads: std::cell::RefCell<Vec<u64>>,
}

impl<T: SpeculativeTarget> SpeculativeTarget for ReadsAtForward<'_, T> {
    type Cache = T::Cache;
    type Rollback = T::Rollback;

    fn new_cache(&self) -> T::Cache {
        self.inner.new_cache()
    }

    fn cache_len(&self, cache: &T::Cache) -> i32 {
        self.inner.cache_len(cache)
    }

    fn rollback(&self, width: usize) -> T::Rollback {
        self.inner.rollback(width)
    }

    fn forward(
        &self,
        cache: &mut T::Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        let reads = host_transfers().since(self.start).reads;
        self.reads.borrow_mut().push(reads);
        self.inner
            .forward(cache, ids, rope_offset, scope, want_hidden)
    }

    fn attention_label(&self) -> &'static str {
        self.inner.attention_label()
    }
}

/// The pipelining is real: step `t + 1`'s forward is enqueued before token `t` is read back.
/// With the prefill first, the `k`-th forward (`k >= 2`) runs after `k - 1` token reads under
/// `Auto` — one behind the unpipelined loop, whose `k`-th forward follows `k` reads. Step 1 is
/// the exception (sc-24446): token 0 is read back before it is enqueued, as unpipelined.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_pipelined_step_is_enqueued_before_the_previous_token_is_read() {
    let model = causal();
    for (pipelining, expected) in [
        (Pipelining::Auto, vec![0, 1, 1, 2, 3, 4, 5, 6]),
        (Pipelining::Off, vec![0, 1, 2, 3, 4, 5, 6, 7]),
    ] {
        let target = ReadsAtForward {
            inner: &model,
            start: host_transfers(),
            reads: Default::default(),
        };
        let run = off_run(&target, &top_p(8), pipelining, None);
        assert_eq!(run.output.tokens.len(), 8);
        assert_eq!(target.reads.into_inner(), expected, "{pipelining:?}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_pipelined_step_is_enqueued_before_the_previous_token_is_read");
}

/// `src` without its `#[cfg(...test...)] mod` blocks — the production code, wherever a test
/// module sits in the file (a `cfg(test)` module can precede production items).
fn without_test_modules(src: &str) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim_start();
        if line.starts_with("#[cfg(") && line.contains("test") {
            // The item the attribute gates: past any further attributes and doc comments.
            let mut j = i + 1;
            while j < lines.len() {
                let next = lines[j].trim_start();
                if next.starts_with("#[") || next.starts_with("///") || next.starts_with("//!") {
                    j += 1;
                } else {
                    break;
                }
            }
            let item = lines.get(j).map_or("", |l| l.trim_start());
            let is_mod =
                item.starts_with("mod ") || (item.starts_with("pub") && item.contains(" mod "));
            if is_mod && item.trim_end().ends_with('{') {
                let mut depth = 0i64;
                let mut k = j;
                loop {
                    depth += lines[k].matches('{').count() as i64;
                    depth -= lines[k].matches('}').count() as i64;
                    k += 1;
                    if depth <= 0 || k >= lines.len() {
                        break;
                    }
                }
                i = k;
                continue;
            }
        }
        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

/// Every device-to-host read a decode loop makes goes through the counted sampling seam
/// ([`SampledToken::resolve`], the sampler's row copy), so the AC2 counter sees them all: no
/// loop in `decode/` reads an array back itself. A source scan of the non-test code — every
/// line outside a `cfg(test)` module, before and after one.
#[test]
fn decode_loops_make_no_uncounted_host_read() {
    let sources = [
        ("engine.rs", include_str!("../engine.rs")),
        ("stream.rs", include_str!("../stream.rs")),
        ("prefix.rs", include_str!("../prefix.rs")),
        ("batch.rs", include_str!("../batch.rs")),
        ("continuous.rs", include_str!("../continuous.rs")),
        ("speculative.rs", include_str!("../speculative.rs")),
        ("proposers.rs", include_str!("../proposers.rs")),
    ];
    let host_reads = [
        ".item::<",
        ".item(",
        ".try_item",
        "as_slice::<",
        "try_as_slice",
        "as_slice_unchecked",
    ];
    for (name, src) in sources {
        let code = without_test_modules(src);
        // The scan covers the production code past the first `cfg(test)` item — the pipelined
        // loop after engine.rs's test counters, the MTP proposer after proposers.rs's test
        // accessor — and drops the test modules.
        let sentinel = match name {
            "engine.rs" => Some("fn pipelined_steps<"),
            "proposers.rs" => Some("pub struct MtpProposer<"),
            _ => None,
        };
        if let Some(sentinel) = sentinel {
            assert!(code.contains(sentinel), "{name}: {sentinel} not scanned");
        }
        assert!(!code.contains("fn decode_loops_make_no_uncounted_host_read"));
        for read in host_reads {
            assert!(
                !code.contains(read),
                "decode/{name} reads an array back outside the counted seam (`{read}`)"
            );
        }
    }
}

/// A pipelined run that ends with a discarded look-ahead reports the committed cache length —
/// the unpipelined run's — and a caller continuing its prefilled cache from there (truncating
/// the look-ahead row) gets a cold forward's logits.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_pipelined_end_reports_the_committed_cache_length() {
    let model = causal();
    let prefilled_run = |config: &GenerationConfig, pipelining, stop_after| {
        let mut cache = model.new_cache();
        let logits = SpeculativeTarget::forward(
            &model,
            &mut cache,
            &input_ids(&PROMPT),
            0,
            LogitsScope::Last,
            false,
        )
        .unwrap()
        .logits;
        let run = off_run_from(
            &model,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: None,
                history: &PROMPT,
                position_delta: 0,
            },
            config,
            pipelining,
            stop_after,
        );
        (run, cache)
    };
    let free = off_run(&model, &top_p(20), Pipelining::Off, None)
        .output
        .tokens;
    let mut stopping = top_p(20);
    stopping.stop_tokens = vec![free[7]];
    let ends: [(&str, &GenerationConfig, StopAfter); 4] = [
        ("stop token", &stopping, None),
        ("stop predicate", &top_p(20), Some((5, false))),
        ("cancel", &top_p(20), Some((5, true))),
        ("budget", &top_p(6), None),
    ];
    for (end, config, stop_after) in ends {
        let (off, off_cache) = prefilled_run(config, Pipelining::Off, stop_after);
        let (on, mut on_cache) = prefilled_run(config, Pipelining::Auto, stop_after);
        assert_eq!(on.output.tokens, off.output.tokens, "{end}");
        let tokens = &on.output.tokens;
        let fed = if on.output.finish_reason == FinishReason::StopToken {
            tokens.len()
        } else {
            tokens.len() - 1
        };
        let committed = PROMPT.len() as i32 + fed as i32;
        assert_eq!(off.committed_cache_len, committed, "{end}");
        assert_eq!(
            off_cache.offset(),
            committed,
            "{end}: off leaves the committed rows"
        );
        assert_eq!(on.committed_cache_len, committed, "{end}");
        let discarded = if end == "budget" { 0 } else { 1 };
        assert_eq!(on.stats.discarded, discarded, "{end}");
        assert_eq!(on_cache.offset(), committed + discarded as i32, "{end}");

        // Continue from the committed length with the next input: the last emitted token, or
        // the stop token that ended the run.
        let next = if fed == tokens.len() {
            stopping.stop_tokens[0]
        } else {
            tokens[fed]
        };
        on_cache.truncate(on.committed_cache_len).unwrap();
        let warm = model
            .decode_logits(&input_ids(&[next]), &mut on_cache, on.committed_cache_len)
            .unwrap();
        let mut sequence = PROMPT.to_vec();
        sequence.extend_from_slice(&tokens[..fed]);
        sequence.push(next);
        let mut cold_cache = model.new_cache();
        let cold = model
            .decode_logits(&input_ids(&sequence), &mut cold_cache, 0)
            .unwrap();
        let host = crate::primitives::kv_cache::testing::host;
        let (warm, cold) = (host(&warm), host(&cold));
        let drift = warm
            .iter()
            .zip(&cold)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(drift < 1e-4, "{end}: continuation drift {drift}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_pipelined_end_reports_the_committed_cache_length");
}

/// A seeded device-sampled run is reproducible, and a different seed draws differently: the
/// seed still drives the device draws (the documented change is only that they are not the
/// host sampler's per-seed draws).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn seeded_device_sampling_is_reproducible() {
    let model = causal();
    let a = off_run(&model, &top_p(24), Pipelining::Auto, None);
    let b = off_run(&model, &top_p(24), Pipelining::Auto, None);
    assert_eq!(a.output.tokens, b.output.tokens);
    let mut other = top_p(24);
    other.seed = Some(8);
    let c = off_run(&model, &other, Pipelining::Auto, None);
    assert_ne!(a.output.tokens, c.output.tokens);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::seeded_device_sampling_is_reproducible");
}

/// Pipelining overlap microbenchmark (manual, `--ignored`; prints, asserts nothing timed): a
/// synthetic ~0.25 GB decoder (hidden 1024, 6 layers, vocab 32k), 128 tokens, pipelining off
/// and on alternated seven times each, greedy and top-p; the median decode rate of each. The
/// output is identical either way (asserted); the rate shows the host work the look-ahead
/// hides behind the device. Run it with `--release` for representative host overhead.
#[test]
#[ignore = "manual timing microbenchmark"]
fn pipelining_overlap_microbench() {
    let model = synthetic_llama(1024, 6, 32_000);
    for (name, config) in [("greedy", greedy(128)), ("top-p", top_p(128))] {
        let mut tokens = None;
        let mut rates = [Vec::new(), Vec::new()];
        off_run(&model, &config, Pipelining::Auto, None); // warm the kernels
        for _ in 0..7 {
            for (slot, pipelining) in [Pipelining::Off, Pipelining::Auto].into_iter().enumerate() {
                let started = Instant::now();
                let run = off_run(&model, &config, pipelining, None);
                let secs = started.elapsed().as_secs_f64();
                rates[slot].push(run.output.tokens.len() as f64 / secs);
                let first = tokens.get_or_insert_with(|| run.output.tokens.clone());
                assert_eq!(first, &run.output.tokens, "{name}");
            }
        }
        for rates in &mut rates {
            rates.sort_by(f64::total_cmp);
        }
        eprintln!(
            "{name:>6}: off {:.1} tok/s, pipelined {:.1} tok/s (medians of 7)",
            rates[0][3], rates[1][3]
        );
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::pipelining_overlap_microbench");
}

// ---- `auto`'s acceptance monitor and the first-token dispatch (sc-24446). ----

/// A target that records, at each forward, how many drawn tokens the decode loops had handed
/// to the device ([`dispatch_token`]) since the run began, and whether it asked for hidden
/// rows.
struct DispatchesAtForward<'a, T> {
    inner: &'a T,
    start: u64,
    dispatched: std::cell::RefCell<Vec<u64>>,
    hidden: std::cell::RefCell<Vec<bool>>,
}

impl<'a, T> DispatchesAtForward<'a, T> {
    fn new(inner: &'a T) -> Self {
        Self {
            inner,
            start: token_dispatches(),
            dispatched: Default::default(),
            hidden: Default::default(),
        }
    }
}

impl<T: SpeculativeTarget> SpeculativeTarget for DispatchesAtForward<'_, T> {
    type Cache = T::Cache;
    type Rollback = T::Rollback;

    fn new_cache(&self) -> T::Cache {
        self.inner.new_cache()
    }

    fn cache_len(&self, cache: &T::Cache) -> i32 {
        self.inner.cache_len(cache)
    }

    fn rollback(&self, width: usize) -> T::Rollback {
        self.inner.rollback(width)
    }

    fn forward(
        &self,
        cache: &mut T::Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        self.dispatched
            .borrow_mut()
            .push(token_dispatches() - self.start);
        self.hidden.borrow_mut().push(want_hidden);
        self.inner
            .forward(cache, ids, rope_offset, scope, want_hidden)
    }

    fn attention_label(&self) -> &'static str {
        self.inner.attention_label()
    }
}

/// Token 0 is handed to the device before step 1 is enqueued behind it, so its read-back
/// waits for the prefill and its draw only: at the `k`-th forward (`k >= 1`) `k` tokens have
/// been dispatched — token 0 included — where the pre-fix loop had dispatched `k - 1` (token
/// 0 then waited for step 1's whole forward). Every later step is still enqueued before the
/// previous token is read back ([`a_pipelined_step_is_enqueued_before_the_previous_token_is_read`]),
/// so the overlap is kept; the unpipelined loop dispatches nothing ahead of its reads.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_first_token_is_dispatched_before_step_one_is_enqueued() {
    let model = causal();
    for (pipelining, expected) in [
        (Pipelining::Auto, vec![0, 1, 2, 3, 4, 5, 6, 7]),
        (Pipelining::Off, vec![0; 8]),
    ] {
        let target = DispatchesAtForward::new(&model);
        let run = off_run(&target, &top_p(8), pipelining, None);
        assert_eq!(run.output.tokens.len(), 8);
        assert_eq!(target.dispatched.into_inner(), expected, "{pipelining:?}");
        let again = off_run(&model, &top_p(8), pipelining, None);
        assert_eq!(again.output.tokens, run.output.tokens, "{pipelining:?}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_first_token_is_dispatched_before_step_one_is_enqueued");
}

/// A target that records, at each forward, how many tokens the run had delivered to its event
/// sink (`emitted`, which the sink advances) — when each step was enqueued relative to the
/// stream.
struct EmittedAtForward<'a, T> {
    inner: &'a T,
    emitted: &'a std::cell::Cell<usize>,
    at: std::cell::RefCell<Vec<usize>>,
}

impl<T: SpeculativeTarget> SpeculativeTarget for EmittedAtForward<'_, T> {
    type Cache = T::Cache;
    type Rollback = T::Rollback;

    fn new_cache(&self) -> T::Cache {
        self.inner.new_cache()
    }

    fn cache_len(&self, cache: &T::Cache) -> i32 {
        self.inner.cache_len(cache)
    }

    fn rollback(&self, width: usize) -> T::Rollback {
        self.inner.rollback(width)
    }

    fn forward(
        &self,
        cache: &mut T::Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        self.at.borrow_mut().push(self.emitted.get());
        self.inner
            .forward(cache, ids, rope_offset, scope, want_hidden)
    }

    fn attention_label(&self) -> &'static str {
        self.inner.attention_label()
    }
}

/// sc-24446 (pipelined TTFT): the first token reaches the stream before step 1 is built or
/// enqueued — its delivery never waits for step 1's host-side graph build and dispatch — and
/// from step 2 on every step is still enqueued before the previous token is delivered (the
/// overlap). Greedy and seeded output is the unpipelined run's.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_first_token_is_delivered_before_step_one_is_enqueued() {
    for (name, config) in [("greedy", greedy(8)), ("top_p", top_p(8))] {
        for (pipelining, expected) in [
            (Pipelining::Auto, vec![0, 1, 1, 2, 3, 4, 5, 6]),
            (Pipelining::Off, vec![0, 1, 2, 3, 4, 5, 6, 7]),
        ] {
            let model = causal();
            let emitted = std::cell::Cell::new(0usize);
            let target = EmittedAtForward {
                inner: &model,
                emitted: &emitted,
                at: Default::default(),
            };
            let mut tokens = Vec::new();
            let run = generate_speculative(
                &target,
                &mut NoProposer,
                SpeculativePrompt::Tokens(&PROMPT),
                &config,
                0,
                &CancelFlag::new(),
                &mut |e| {
                    if let StreamEvent::Token { id, .. } = e {
                        emitted.set(emitted.get() + 1);
                        tokens.push(id);
                    }
                },
                EngineOptions {
                    pipelining,
                    ..EngineOptions::default()
                },
            )
            .unwrap();
            assert_eq!(tokens, run.output.tokens, "{name} {pipelining:?}");
            assert_eq!(
                target.at.into_inner(),
                expected,
                "{name} {pipelining:?}: tokens delivered at each forward"
            );
            let off = off_run(&model, &config, Pipelining::Off, None);
            assert_eq!(
                run.output.tokens, off.output.tokens,
                "{name} {pipelining:?}"
            );
        }
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_first_token_is_delivered_before_step_one_is_enqueued");
}

/// sc-24446 (pipelined TTFT behind held tokens): when the caller holds its first tokens back
/// ([`EngineOptions::delivered`] — Qwen3's opening `<think>` emits nothing), its first
/// *delivered* token is read back before the step after it is enqueued, as token 0 is; the
/// look-ahead resumes once the caller has delivered, or after [`FIRST_DELIVERY_HOLD_STEPS`]
/// held tokens. Greedy and seeded output is the unpipelined run's.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_first_delivered_token_is_read_before_a_look_ahead_is_enqueued() {
    assert_eq!(
        FIRST_DELIVERY_HOLD_STEPS, 8,
        "the never-delivered row below assumes 8"
    );
    // (tokens the caller holds back before its first delivery, tokens delivered at each
    // forward of a 12-token run). The prefill is forward 0.
    let never = usize::MAX;
    let cases: [(Option<usize>, Pipelining, Vec<usize>); 6] = [
        (
            None,
            Pipelining::Auto,
            vec![0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ),
        (
            Some(0),
            Pipelining::Auto,
            vec![0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ),
        (
            Some(1),
            Pipelining::Auto,
            vec![0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ),
        (
            Some(3),
            Pipelining::Auto,
            vec![0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10],
        ),
        (
            Some(never),
            Pipelining::Auto,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 10],
        ),
        (
            Some(1),
            Pipelining::Off,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ),
    ];
    for (name, config) in [("greedy", greedy(12)), ("top_p", top_p(12))] {
        let model = causal();
        let off = off_run(&model, &config, Pipelining::Off, None);
        for (held, pipelining, expected) in &cases {
            let emitted = std::cell::Cell::new(0usize);
            let target = EmittedAtForward {
                inner: &model,
                emitted: &emitted,
                at: Default::default(),
            };
            let delivered = || held.is_some_and(|held| emitted.get() > held);
            let run = generate_speculative(
                &target,
                &mut NoProposer,
                SpeculativePrompt::Tokens(&PROMPT),
                &config,
                0,
                &CancelFlag::new(),
                &mut |e| {
                    if let StreamEvent::Token { .. } = e {
                        emitted.set(emitted.get() + 1);
                    }
                },
                EngineOptions {
                    pipelining: *pipelining,
                    delivered: held.map(|_| &delivered as &dyn Fn() -> bool),
                    ..EngineOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                target.at.into_inner(),
                *expected,
                "{name} held {held:?} {pipelining:?}: tokens emitted at each forward"
            );
            assert_eq!(
                run.output.tokens, off.output.tokens,
                "{name} held {held:?} {pipelining:?}"
            );
        }
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_first_delivered_token_is_read_before_a_look_ahead_is_enqueued");
}

/// sc-24446: a pipelined run never enqueues a forward past its budget, and a run that ends
/// where the loop could not foresee it (a stop token, a caller stop, a cancel) waits for its
/// discarded look-ahead before returning — no forward it enqueued is left in flight to be
/// charged to the next request's prefill. Every draw past the first is one forward, plus the
/// discarded look-ahead.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_pipelined_run_returns_with_no_look_ahead_in_flight() {
    let model = causal();
    let free = off_run(&model, &top_p(20), Pipelining::Off, None)
        .output
        .tokens;
    let mut stopping = top_p(20);
    stopping.stop_tokens = vec![free[7]];
    let ends: [(&str, GenerationConfig, StopAfter); 4] = [
        ("budget", top_p(6), None),
        ("stop token", stopping, None),
        ("stop predicate", top_p(20), Some((5, false))),
        ("cancel", top_p(20), Some((5, true))),
    ];
    for (end, config, stop_after) in ends {
        let target = DispatchesAtForward::new(&model);
        let drained = drained_tokens();
        let run = off_run(&target, &config, Pipelining::Auto, stop_after);
        let forwards = target.dispatched.into_inner().len();
        let draws = run.output.tokens.len()
            + usize::from(run.output.finish_reason == FinishReason::StopToken);
        let discarded = usize::from(end != "budget");
        assert_eq!(run.stats.discarded, discarded, "{end}");
        assert_eq!(
            forwards,
            draws + discarded,
            "{end}: no forward past the end"
        );
        assert_eq!(run.stats.forwards, forwards, "{end}");
        assert_eq!(
            drained_tokens() - drained,
            discarded as u64,
            "{end}: the discarded look-ahead was waited for before returning"
        );
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_pipelined_run_returns_with_no_look_ahead_in_flight");
}

/// What a [`Scripted`] proposer drafts every step.
#[derive(Clone, Copy, Debug)]
enum Script {
    /// The plain loop's own continuation: always accepted.
    Right,
    /// A token the greedy target never picks: always rejected.
    Wrong,
    /// Nothing: every step is an ordinary single-token draw.
    Empty,
    /// [`Script::Right`] for the first `n` proposals, [`Script::Wrong`] after: a late loser.
    RightFor(usize),
    /// The `n`-th proposal's (1-based) first `f(n)` drafts are right, the rest wrong.
    Pattern(fn(usize) -> usize),
}

/// A test proposer of a chosen kind drafting up to `max_drafts` tokens every step by its
/// [`Script`] against `expected` (the plain loop's tokens after `prompt_len` prompt ids).
/// Counts its proposals and commits.
struct Scripted {
    expected: Vec<i32>,
    prompt_len: usize,
    script: Script,
    kind: ProposerKind,
    vocab: i32,
    wants_hidden: bool,
    proposals: usize,
    commits: usize,
    /// Every [`Proposer::catch_up`]: the tokens, the preceding rows' count and the position.
    caught_up: Vec<(Vec<i32>, Option<i32>, i32)>,
}

impl Scripted {
    fn new(expected: &[i32], script: Script, kind: ProposerKind, vocab: i32) -> Self {
        Self {
            expected: expected.to_vec(),
            prompt_len: PROMPT.len(),
            script,
            kind,
            vocab,
            wants_hidden: false,
            proposals: 0,
            commits: 0,
            caught_up: Vec::new(),
        }
    }
}

impl<T: SpeculativeTarget + ?Sized> Proposer<T> for Scripted {
    fn kind(&self) -> ProposerKind {
        self.kind
    }
    fn wants_hidden(&self) -> bool {
        self.wants_hidden
    }
    fn warm(&mut self, _: &T, _: &[i32], _: Option<&Array>) -> Result<Option<Array>> {
        Ok(None)
    }
    fn propose(
        &mut self,
        _: &T,
        ctx: &ProposeContext<'_>,
        _: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        self.proposals += 1;
        let at = ctx.history.len() - self.prompt_len;
        let drafts = match self.script {
            Script::Empty => Vec::new(),
            script => self.expected[at.min(self.expected.len())..]
                .iter()
                .take(ctx.max_drafts)
                .enumerate()
                .map(|(i, &t)| match script {
                    Script::Right => t,
                    Script::RightFor(n) if self.proposals <= n => t,
                    Script::Pattern(f) if i < f(self.proposals) => t,
                    _ => (t + 1) % self.vocab,
                })
                .collect(),
        };
        Ok(Proposal {
            drafts: Drafts::Host(drafts),
            dists: Vec::new(),
            ..Proposal::default()
        })
    }
    fn commit(&mut self, _: &T, _: i32, _: &[i32], _: Option<&Array>, _: i32) -> Result<()> {
        self.commits += 1;
        Ok(())
    }
    fn catch_up(
        &mut self,
        _: &T,
        tokens: &[i32],
        preceding_hidden: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        let rows = preceding_hidden.map(|h| h.shape()[1]);
        self.caught_up.push((tokens.to_vec(), rows, position));
        Ok(())
    }
}

/// One engine run from `prompt` requesting `mode`, with `pipelining`.
fn monitored_from<T, P>(
    target: &T,
    proposer: &mut P,
    prompt: &[i32],
    config: &GenerationConfig,
    drafts: usize,
    mode: core_llm::Speculative,
    pipelining: Pipelining,
) -> SpeculativeRun
where
    T: SpeculativeTarget,
    P: Proposer<T> + ?Sized,
{
    // Untimed: the static thresholds decide, no plain probe (the timed monitor has its own
    // tests below, on a deterministic clock).
    core_llm::with_decode_clock(None, || {
        run_streamed(target, proposer, prompt, config, drafts, mode, pipelining)
    })
}

/// One engine run, its streamed ids checked against the returned tokens.
fn run_streamed<T, P>(
    target: &T,
    proposer: &mut P,
    prompt: &[i32],
    config: &GenerationConfig,
    drafts: usize,
    mode: core_llm::Speculative,
    pipelining: Pipelining,
) -> SpeculativeRun
where
    T: SpeculativeTarget,
    P: Proposer<T> + ?Sized,
{
    let mut ids = Vec::new();
    let run = generate_speculative(
        target,
        proposer,
        SpeculativePrompt::Tokens(prompt),
        config,
        drafts,
        &CancelFlag::new(),
        &mut |e| {
            if let StreamEvent::Token { id, .. } = e {
                ids.push(id);
            }
        },
        EngineOptions {
            speculative_mode: mode,
            pipelining,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(ids, run.output.tokens, "streamed ids == returned tokens");
    assert_demotion_agrees(&run);
    run
}

/// The report's two demotion fields agree: `speculative_demoted_at` is set exactly when the
/// monitor's last decision demoted (sc-24446).
fn assert_demotion_agrees(run: &SpeculativeRun) {
    let r = &run.report;
    assert_eq!(
        r.speculative_demoted_at.is_some(),
        r.speculative_monitor.is_some_and(|d| d.demoted),
        "demoted_at vs monitor: {r:?}"
    );
}

/// sc-24446: a run whose budget, or a stop token, ends it on the very step that closes the
/// demoting window still reports where it was demoted — `speculative_demoted_at` agrees with
/// the monitor's demoting decision — pipelined (lookup) or not (MTP kind).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_demotion_on_the_runs_last_step_is_reported() {
    let model = causal();
    for (pipelining, kind) in [
        (Pipelining::Auto, ProposerKind::PromptLookup),
        (Pipelining::Off, ProposerKind::Mtp),
    ] {
        let label = format!("{pipelining:?} {kind:?}");
        let config = greedy(DEMOTED_AT as usize);
        let expected = plain(&model, &PROMPT, &config, None).tokens;
        let mut wrong = Scripted::new(&expected, Script::Wrong, kind, 24);
        let run = monitored(&model, &mut wrong, &config, 4, AUTO, pipelining);
        assert_eq!(run.output.tokens, expected, "{label}");
        assert_eq!(run.output.finish_reason, FinishReason::MaxTokens, "{label}");
        assert!(
            run.report.speculative_monitor.is_some_and(|d| d.demoted),
            "{label}: the last window demoted"
        );
        assert_eq!(
            run.report.speculative_demoted_at,
            Some(DEMOTED_AT),
            "{label}"
        );
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_demotion_on_the_runs_last_step_is_reported");
}

/// A deterministic decode clock (sc-24446): time moves only when [`Timed`] runs a forward.
#[derive(Default)]
pub(crate) struct StepClock(std::cell::Cell<std::time::Duration>);

impl core_llm::DecodeClock for StepClock {
    fn now(&self) -> std::time::Duration {
        self.0.get()
    }
}

/// A target whose every forward advances `clock`: a single-token forward by `plain`, a wider
/// one by `ratio × plain` — a verify cost `r = ratio`.
pub(crate) struct Timed<'a, T> {
    inner: &'a T,
    clock: std::rc::Rc<StepClock>,
    plain: std::time::Duration,
    ratio: f64,
}

impl<T: SpeculativeTarget> SpeculativeTarget for Timed<'_, T> {
    type Cache = T::Cache;
    type Rollback = T::Rollback;

    fn new_cache(&self) -> T::Cache {
        self.inner.new_cache()
    }

    fn cache_len(&self, cache: &T::Cache) -> i32 {
        self.inner.cache_len(cache)
    }

    fn rollback(&self, width: usize) -> T::Rollback {
        self.inner.rollback(width)
    }

    fn forward(
        &self,
        cache: &mut T::Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        let cost = if ids.size() == 1 {
            self.plain
        } else {
            self.plain.mul_f64(self.ratio)
        };
        self.clock.0.set(self.clock.0.get() + cost);
        self.inner
            .forward(cache, ids, rope_offset, scope, want_hidden)
    }

    fn attention_label(&self) -> &'static str {
        self.inner.attention_label()
    }
}

/// One `auto` engine run of `target` timed by a [`StepClock`] at verify cost `ratio`.
fn timed_run<T, P>(
    target: &T,
    proposer: &mut P,
    config: &GenerationConfig,
    drafts: usize,
    ratio: f64,
    pipelining: Pipelining,
) -> SpeculativeRun
where
    T: SpeculativeTarget,
    P: for<'t> Proposer<Timed<'t, T>> + ?Sized,
{
    timed_run_as(
        AUTO, target, proposer, &PROMPT, config, drafts, ratio, pipelining,
    )
}

/// [`timed_run`] from `prompt`, requesting `mode`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn timed_run_as<T, P>(
    mode: core_llm::Speculative,
    target: &T,
    proposer: &mut P,
    prompt: &[i32],
    config: &GenerationConfig,
    drafts: usize,
    ratio: f64,
    pipelining: Pipelining,
) -> SpeculativeRun
where
    T: SpeculativeTarget,
    P: for<'t> Proposer<Timed<'t, T>> + ?Sized,
{
    let clock = std::rc::Rc::new(StepClock::default());
    let timed = Timed {
        inner: target,
        clock: clock.clone(),
        plain: std::time::Duration::from_millis(10),
        ratio,
    };
    core_llm::with_decode_clock(Some(clock), || {
        run_streamed(&timed, proposer, prompt, config, drafts, mode, pipelining)
    })
}

/// [`monitored_from`] from [`PROMPT`].
fn monitored<T, P>(
    target: &T,
    proposer: &mut P,
    config: &GenerationConfig,
    drafts: usize,
    mode: core_llm::Speculative,
    pipelining: Pipelining,
) -> SpeculativeRun
where
    T: SpeculativeTarget,
    P: Proposer<T> + ?Sized,
{
    monitored_from(target, proposer, &PROMPT, config, drafts, mode, pipelining)
}

const AUTO: core_llm::Speculative = core_llm::Speculative::Auto;
const WINDOW: usize = core_llm::ACCEPTANCE_PROBE_VERIFIES as usize;

/// The token count at which a never-accepting proposer is demoted: the first token plus one
/// committed token per probe-window verify step.
const DEMOTED_AT: u64 = 1 + WINDOW as u64;

/// Plain tokens too few for a paused lookup to return (SW-7386): it compares eight steps of its own
/// with the text first.
const UNWATCHED: usize = 7;

/// sc-24446: under `auto`, prompt lookup below its break-even on the pipelinable MLX path is
/// demoted at the end of its first window — never proposed to or committed to again — and the
/// rest of the run is the pipelined plain loop (one handoff step, then every remaining token
/// pipelined); the output is the plain greedy loop's, the report records the demotion, and
/// the forward accounting holds — on the causal and the hybrid (checkpoint-ring) targets.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn auto_demotes_a_losing_proposer_to_the_pipelined_plain_loop() {
    fn check<T: SpeculativeTarget + crate::decode::Decode>(label: &str, target: &T, vocab: i32) {
        let config = greedy(40);
        let expected = plain(target, &PROMPT, &config, None).tokens;
        let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, vocab);
        let run = monitored(target, &mut wrong, &config, 4, AUTO, Pipelining::Auto);
        assert_eq!(
            run.output.tokens, expected,
            "{label}: demotion changed the output"
        );
        assert_eq!(
            run.report.speculative_demoted_at,
            Some(DEMOTED_AT),
            "{label}"
        );
        assert_eq!(
            (wrong.proposals, wrong.commits),
            (WINDOW, WINDOW),
            "{label}: the proposer is not driven after the demotion"
        );
        // After the handoff step, every remaining token but the last is a pipelined
        // look-ahead.
        assert_eq!(
            run.stats.pipelined,
            40 - DEMOTED_AT as usize - 1,
            "{label}: the rest is pipelined"
        );
        assert_eq!(run.report.proposer, ProposerKind::PromptLookup, "{label}");
        assert_eq!(run.report.accepted_tokens, 0, "{label}");
        assert_eq!(run.report.proposed_tokens, 4 * WINDOW as u64, "{label}");
        assert_accounting(label, &run, &config);
    }
    check("causal", &causal(), 24);
    check("qwen35", &qwen35(false), 50);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::auto_demotes_a_losing_proposer_to_the_pipelined_plain_loop");
}

/// E5 (sc-24446 review): prompt lookup is demoted only where the demoted request would run
/// MLX's pipelined loop — the regime its break-even was measured in. Where the plain loop is
/// unpipelined anyway (`Pipelining::Off`, the pipelining switch off, a history-reading
/// sampler) the same losing lookup runs to the end; an MTP-kind proposer is demoted there
/// all the same (its cost is its own forwards) and the rest is single-token verify steps.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn lookup_is_demoted_only_where_the_plain_loop_is_pipelined() {
    let model = causal();
    let config = greedy(40);
    let mut penalized = penalized(40);
    penalized.sampling.temperature = 0.0;
    type Run<'a> = Box<dyn Fn(&mut Scripted) -> SpeculativeRun + 'a>;
    let unpipelined: [(&str, &GenerationConfig, Run<'_>); 3] = [
        (
            "pipelining off",
            &config,
            Box::new(|p| monitored(&model, p, &config, 4, AUTO, Pipelining::Off)),
        ),
        (
            "switch off",
            &config,
            Box::new(|p| {
                crate::switches::PIPELINING.scoped(false, || {
                    monitored(&model, p, &config, 4, AUTO, Pipelining::Auto)
                })
            }),
        ),
        (
            "penalized",
            &penalized,
            Box::new(|p| monitored(&model, p, &penalized, 4, AUTO, Pipelining::Auto)),
        ),
    ];
    for (label, config, run) in unpipelined {
        let expected = plain(&model, &PROMPT, config, None).tokens;
        let mut lookup = Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, 24);
        let kept = run(&mut lookup);
        assert_eq!(kept.output.tokens, expected, "{label}");
        assert_eq!(
            kept.report.speculative_demoted_at, None,
            "{label}: lookup kept"
        );
        assert_eq!(
            lookup.proposals as u64,
            kept.report.verify_steps - 1,
            "{label}"
        );
        let mut head = Scripted::new(&expected, Script::Wrong, ProposerKind::Mtp, 24);
        let demoted = run(&mut head);
        assert_eq!(demoted.output.tokens, expected, "{label}");
        assert_eq!(
            demoted.report.speculative_demoted_at,
            Some(DEMOTED_AT),
            "{label}"
        );
        assert_eq!(
            demoted.stats.pipelined, 0,
            "{label}: nothing to pipeline into"
        );
        assert_eq!((head.proposals, head.commits), (WINDOW, WINDOW), "{label}");
        assert_accounting(label, &demoted, config);
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::lookup_is_demoted_only_where_the_plain_loop_is_pipelined");
}

/// A paused run goes on asking the target for the hidden rows a later try needs (SW-7386) —
/// pipelined or not — and the pipelined steps still enqueue one step ahead of every read-back.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_paused_run_keeps_the_hidden_rows() {
    let model = qwen35(false);
    let config = greedy(40);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    for pipelining in [Pipelining::Auto, Pipelining::Off] {
        let target = DispatchesAtForward::new(&model);
        let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::Mtp, 50);
        wrong.wants_hidden = true;
        let run = monitored(&target, &mut wrong, &config, 2, AUTO, pipelining);
        assert_eq!(run.output.tokens, expected, "{pipelining:?}");
        assert_eq!(run.report.speculative_demoted_at, Some(DEMOTED_AT));
        let hidden = target.hidden.into_inner();
        assert!(hidden.iter().all(|&h| h), "{pipelining:?}: {hidden:?}");
        assert_eq!(hidden.len() as u64, run.report.target_forwards);
        let pipelined = match pipelining {
            Pipelining::Auto => 40 - DEMOTED_AT as usize - 1,
            Pipelining::Off => 0,
        };
        assert_eq!(run.stats.pipelined, pipelined, "{pipelining:?}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_paused_run_keeps_the_hidden_rows"
    );
}

/// The edges of the handoff: a budget one token past the demotion point (the handoff step
/// draws the last token, nothing is enqueued after it), and a stop token drawn by the handoff
/// step itself (the run ends there; on the pipelined path the look-ahead enqueued behind it
/// is discarded unread) — pipelined (lookup) and unpipelined (MTP kind), each the plain
/// loop's output.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_handoff_honours_the_budget_and_a_stop_token_it_draws() {
    let model = causal();
    for (pipelining, kind) in [
        (Pipelining::Auto, ProposerKind::PromptLookup),
        (Pipelining::Off, ProposerKind::Mtp),
    ] {
        let label = format!("{pipelining:?} {kind:?}");
        // Budget = demotion point + 1.
        let config = greedy(DEMOTED_AT as usize + 1);
        let expected = plain(&model, &PROMPT, &config, None).tokens;
        let mut wrong = Scripted::new(&expected, Script::Wrong, kind, 24);
        let run = monitored(&model, &mut wrong, &config, 4, AUTO, pipelining);
        assert_eq!(run.output.tokens, expected, "{label}");
        assert_eq!(run.output.finish_reason, FinishReason::MaxTokens, "{label}");
        assert_eq!(
            run.report.speculative_demoted_at,
            Some(DEMOTED_AT),
            "{label}"
        );
        assert_eq!(run.stats.pipelined, 0, "{label}: nothing past the budget");
        assert_eq!(run.stats.discarded, 0, "{label}");
        assert_accounting(&label, &run, &config);

        // A stop token first drawn by the handoff step (token index `DEMOTED_AT`): a prompt
        // whose plain continuation draws a fresh token there.
        let (prompt, stop) = handoff_stop_prompt(&model);
        let mut stopping = greedy(40);
        stopping.stop_tokens = vec![stop];
        let expected = plain(&model, &prompt, &stopping, None);
        assert_eq!(
            expected.tokens.len(),
            DEMOTED_AT as usize,
            "{label}: fixture premise"
        );
        let mut wrong = Scripted::new(&expected.tokens, Script::Wrong, kind, 24);
        wrong.prompt_len = prompt.len();
        let run = monitored_from(&model, &mut wrong, &prompt, &stopping, 4, AUTO, pipelining);
        assert_eq!(run.output.tokens, expected.tokens, "{label}");
        assert_eq!(run.output.finish_reason, FinishReason::StopToken, "{label}");
        assert_eq!(
            run.report.speculative_demoted_at,
            Some(DEMOTED_AT),
            "{label}"
        );
        let discarded = usize::from(pipelining == Pipelining::Auto);
        assert_eq!(run.stats.discarded, discarded, "{label}: the look-ahead");
        let r = &run.report;
        assert_eq!(
            r.target_forwards,
            r.prefill_forwards + r.verify_steps + r.replay_forwards + r.discarded_forwards,
            "{label}: {r:?}"
        );
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_handoff_honours_the_budget_and_a_stop_token_it_draws");
}

/// A prompt (and the token) whose plain greedy continuation on `model` first draws that token
/// at index [`DEMOTED_AT`] — the handoff step's draw.
fn handoff_stop_prompt(model: &CausalLm) -> (Vec<i32>, i32) {
    let config = greedy(DEMOTED_AT as usize + 1);
    for seed in 0..64i32 {
        let prompt: Vec<i32> = (0..12)
            .map(|i| (i * 7 + seed * 5 + i * i * seed) % 24)
            .collect();
        let tokens = plain(model, &prompt, &config, None).tokens;
        let at = DEMOTED_AT as usize;
        if !tokens[..at].contains(&tokens[at]) {
            return (prompt, tokens[at]);
        }
    }
    panic!("no fixture prompt draws a fresh token at the handoff step");
}

/// A seeded stochastic run across a demotion draws exactly the plain seeded run's tokens: a
/// proposer that never drafts makes every verify step the ordinary draw, the demotion hands
/// the same sampler (and its stream) to the plain loop — pipelined (lookup) or not (MTP kind).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_seeded_stochastic_run_across_a_demotion_is_the_plain_seeded_run() {
    let model = causal();
    for (pipelining, kind) in [
        (Pipelining::Auto, ProposerKind::PromptLookup),
        (Pipelining::Off, ProposerKind::Mtp),
    ] {
        let config = top_p(40);
        let reference = off_run(&model, &config, pipelining, None).output.tokens;
        let mut empty = Scripted::new(&[], Script::Empty, kind, 24);
        let run = monitored(&model, &mut empty, &config, 4, AUTO, pipelining);
        assert_eq!(run.output.tokens, reference, "{pipelining:?} {kind:?}");
        assert_eq!(run.report.speculative_demoted_at, Some(DEMOTED_AT));
        assert_eq!(run.report.sampler, "device");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_seeded_stochastic_run_across_a_demotion_is_the_plain_seeded_run");
}

/// A proposer at or above its break-even is never demoted under `auto`: it proposes to the
/// end, nothing is pipelined, and the output is still the plain loop's.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn auto_keeps_a_proposer_that_pays_for_itself() {
    let model = causal();
    let config = greedy(120);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    let mut right = Scripted::new(&expected, Script::Right, ProposerKind::PromptLookup, 24);
    let run = monitored(&model, &mut right, &config, 4, AUTO, Pipelining::Auto);
    assert_eq!(run.output.tokens, expected);
    assert_eq!(run.report.speculative_demoted_at, None);
    assert_eq!(run.stats.pipelined, 0);
    assert!(
        run.report.verify_steps > WINDOW as u64,
        "the run outlasts the first window: {:?}",
        run.report
    );
    // Every step proposes but one the budget clamped to no drafts.
    assert!(right.proposals as u64 + 1 >= run.report.verify_steps);
    assert_accounting("paying", &run, &config);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::auto_keeps_a_proposer_that_pays_for_itself");
}

/// sc-24446 (rolling windows): a lookup that pays for its first window and then stops
/// accepting is demoted at the end of its first failing window — not at the first window (it
/// passed), and not never (the one-shot decision kept it) — the rest handed to the pipelined
/// plain loop, and the output still the plain greedy loop's.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_late_loser_is_demoted_at_its_first_failing_window() {
    let model = causal();
    // The first window commits 5 tokens per step (4 accepted + the bonus), the failing one 1.
    let demoted_at = 1 + 5 * WINDOW + WINDOW;
    let config = greedy(demoted_at + UNWATCHED);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    let script = Script::RightFor(WINDOW);
    let mut late = Scripted::new(&expected, script, ProposerKind::PromptLookup, 24);
    let run = monitored(&model, &mut late, &config, 4, AUTO, Pipelining::Auto);
    assert_eq!(run.output.tokens, expected, "demotion changed the output");
    assert_eq!(run.report.speculative_demoted_at, Some(demoted_at as u64));
    assert_eq!((late.proposals, late.commits), (2 * WINDOW, 2 * WINDOW));
    assert_eq!(run.report.accepted_tokens, 4 * WINDOW as u64);
    // After the handoff step, every remaining token but the last is a pipelined look-ahead.
    assert_eq!(run.stats.pipelined, UNWATCHED - 1);
    assert_accounting("late loser", &run, &config);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_late_loser_is_demoted_at_its_first_failing_window");
}

/// The plain probe's length: its steps run without a proposal before the first window.
const PROBE: usize = core_llm::PLAIN_PROBE_MAX_STEPS as usize;

/// sc-24446 (cost-aware) on MLX's unpipelined path: at the same scale of acceptance, a
/// request whose verify steps are dear (r = 2.0, mal 0.75: gain 0.875, a loser but not a
/// clear one) is demoted on its measured gain at the end of its first window, one whose verify steps are cheap
/// (Qwen3.8-like: r = 1.5, mal 1.25) keeps its proposer — both after the plain probe, the
/// proposer caught up on the probed tokens, the plain loop's tokens throughout. Prompt lookup
/// (no static threshold here) is judged the same way.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_timed_auto_weighs_the_requests_own_verify_cost() {
    let model = qwen35(false);
    let config = greedy(96);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    let bonsai = Script::Pattern(|n| if n % 4 == 1 { 3 } else { 0 });
    let mut dear = Scripted::new(&expected, bonsai, ProposerKind::Mtp, 50);
    dear.wants_hidden = true;
    let demoted_at = 1 + PROBE + WINDOW + 12;
    // The run ends before the next try (SW-7386).
    let short = greedy(demoted_at + 40);
    let run = timed_run(&model, &mut dear, &short, 3, 2.0, Pipelining::Off);
    assert_eq!(
        run.output.tokens,
        expected[..demoted_at + 40],
        "the probe and the demotion are output-neutral"
    );
    assert_eq!(run.report.speculative_demoted_at, Some(demoted_at as u64));
    assert_eq!((dear.proposals, dear.commits), (WINDOW, PROBE + WINDOW));
    let d = run.report.speculative_monitor.expect("a judged window");
    assert_eq!(
        (d.basis, d.demoted, d.window),
        (core_llm::DemotionBasis::Measured, true, 1)
    );
    assert!((d.verify_cost_ratio().unwrap() - 2.0).abs() < 1e-9, "{d:?}");
    assert_eq!(
        dear.caught_up,
        vec![(
            expected[..PROBE].to_vec(),
            Some(PROBE as i32),
            PROMPT.len() as i32
        )]
    );
    assert_accounting("dear", &run, &config);

    let qwen = Script::Pattern(|n| if n % 4 == 1 { 2 } else { 1 });
    let mut cheap = Scripted::new(&expected, qwen, ProposerKind::Mtp, 50);
    cheap.wants_hidden = true;
    let run = timed_run(&model, &mut cheap, &config, 3, 1.5, Pipelining::Off);
    assert_eq!(run.output.tokens, expected);
    assert_eq!(run.report.speculative_demoted_at, None);
    let d = run.report.speculative_monitor.expect("a judged window");
    assert_eq!(
        (d.basis, d.demoted),
        (core_llm::DemotionBasis::Measured, false)
    );

    // Unpipelined lookup, never demoted by a static threshold, is demoted by its cost (gain
    // 1 / 1.15 = 0.87: at its window's end).
    let causal = causal();
    let config = greedy(1 + PROBE + WINDOW + UNWATCHED);
    let expected = plain(&causal, &PROMPT, &config, None).tokens;
    let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, 24);
    let run = timed_run(&causal, &mut wrong, &config, 4, 1.15, Pipelining::Off);
    assert_eq!(run.output.tokens, expected);
    assert_eq!(
        run.report.speculative_demoted_at,
        Some((1 + PROBE + WINDOW) as u64)
    );
    assert_eq!(
        run.report.speculative_monitor.unwrap().basis,
        core_llm::DemotionBasis::Measured
    );
    assert!(wrong.caught_up.is_empty(), "lookup reads the history");
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_auto_weighs_the_requests_own_verify_cost");
}

/// sc-24446 (cuda-campaign-b4): on the deterministic decode clock a clear loser — measured
/// gain below [`core_llm::CLEAR_LOSS_GAIN`] (a lookup accepting nothing at r = 2.4, gain
/// 0.42; an MTP-kind proposer at mal 0.75, r = 2.6, gain 0.67) — is demoted by the end of the
/// probe and its first window: at the first step its measurement holds
/// [`core_llm::CLEAR_LOSS_MIN_TIMED_STEPS`] timed steps past its shape's warm-up, or — the
/// MTP-kind one, too lumpy (3 drafts every fourth step) for the optimistic gain to call
/// early — at its first window's end. A winner (every
/// draft accepted, r = 1.5) is never demoted. Pipelined and not, the plain loop's tokens.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_timed_clear_loser_is_demoted_within_its_first_window_and_a_winner_never() {
    let first =
        core_llm::SHAPE_WARMUP_STEPS as usize + core_llm::CLEAR_LOSS_MIN_TIMED_STEPS as usize;
    let model = causal();
    let config = greedy(1 + PROBE + first + UNWATCHED);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    for pipelining in [Pipelining::Auto, Pipelining::Off] {
        let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, 24);
        let run = timed_run(&model, &mut wrong, &config, 4, 2.4, pipelining);
        assert_eq!(run.output.tokens, expected, "{pipelining:?}");
        let at = run.report.speculative_demoted_at.expect("demoted") as usize;
        assert_eq!(at, 1 + PROBE + first, "{pipelining:?}");
        assert!(
            at <= 1 + PROBE + WINDOW,
            "{pipelining:?}: within the first window"
        );
        let d = run.report.speculative_monitor.unwrap();
        assert_eq!(
            (d.basis, d.demoted, d.window),
            (core_llm::DemotionBasis::Measured, true, 1),
            "{pipelining:?}"
        );
        assert!(d.gain().unwrap() < core_llm::CLEAR_LOSS_GAIN, "{d:?}");
        assert_eq!(wrong.proposals, first, "{pipelining:?}");
    }

    let hybrid = qwen35(false);
    let config = greedy(96);
    let expected = plain(&hybrid, &PROMPT, &config, None).tokens;
    let mut head = Scripted::new(
        &expected,
        Script::Pattern(|n| if n % 4 == 1 { 3 } else { 0 }),
        ProposerKind::Mtp,
        50,
    );
    head.wants_hidden = true;
    // Too short for another try after the pause (SW-7386).
    let short = greedy(1 + PROBE + WINDOW + 52);
    let run = timed_run(&hybrid, &mut head, &short, 3, 2.6, Pipelining::Off);
    assert_eq!(run.output.tokens, expected[..short.max_new_tokens]);
    let at = run.report.speculative_demoted_at.expect("demoted") as usize;
    assert!(
        at <= 1 + PROBE + WINDOW + 12,
        "within the first window: {at}"
    );
    assert_eq!(head.proposals, WINDOW);

    // Qwen3.8-like: mal 1.0 at r = 1.71 (the dearest measured depth-3 MTP verify), gain 1.17.
    let mut right = Scripted::new(
        &expected,
        Script::Pattern(|n| if n % 2 == 1 { 2 } else { 0 }),
        ProposerKind::Mtp,
        50,
    );
    right.wants_hidden = true;
    let run = timed_run(&hybrid, &mut right, &config, 3, 1.71, Pipelining::Off);
    assert_eq!(run.output.tokens, expected);
    assert_eq!(run.report.speculative_demoted_at, None);
    let d = run.report.speculative_monitor.expect("a judged window");
    assert_eq!(
        (d.basis, d.demoted),
        (core_llm::DemotionBasis::Measured, false)
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_clear_loser_is_demoted_within_its_first_window_and_a_winner_never");
}

/// On MLX's pipelined path a measured loss demotes and hands the rest to the pipelined loop
/// (a lookup accepting one draft per step at r = 2.4 — above the static 0.4 — once a depth of one
/// draft, which would accept as many, has measured as dear on this clock), while the static
/// threshold still demotes where the measured gain does not (accepting nothing at r = 1.0) —
/// the plain loop's tokens either way.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_timed_pipelined_run_demotes_on_a_measured_loss_or_its_static_threshold() {
    let model = causal();
    for (script, ratio, basis, demoted_at) in [
        (
            Script::Pattern(|_| 1),
            2.4,
            core_llm::DemotionBasis::Measured,
            1 + PROBE + 2 * (WINDOW + core_llm::ADAPTIVE_PROBE_STEPS as usize),
        ),
        (
            Script::Wrong,
            1.0,
            core_llm::DemotionBasis::Static,
            1 + PROBE + WINDOW,
        ),
    ] {
        let config = greedy(demoted_at + UNWATCHED);
        let expected = plain(&model, &PROMPT, &config, None).tokens;
        let mut lookup = Scripted::new(&expected, script, ProposerKind::PromptLookup, 24);
        let run = timed_run(&model, &mut lookup, &config, 4, ratio, Pipelining::Auto);
        assert_eq!(run.output.tokens, expected, "{ratio}");
        assert_eq!(
            run.report.speculative_demoted_at,
            Some(demoted_at as u64),
            "{ratio}"
        );
        let d = run.report.speculative_monitor.unwrap();
        assert_eq!((d.basis, d.demoted), (basis, true), "{ratio}");
        assert_eq!(
            run.stats.pipelined,
            UNWATCHED - 1,
            "{ratio}: the rest is pipelined"
        );
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_pipelined_run_demotes_on_a_measured_loss_or_its_static_threshold");
}

/// A proposer that logs what it drafts at each position, and proposes the plain continuation
/// `expected` instead once `right_from` tokens are generated.
struct Logged<P> {
    inner: P,
    expected: Vec<i32>,
    right_from: usize,
    drafted: std::collections::BTreeMap<usize, Vec<i32>>,
}

impl<T: SpeculativeTarget, P: Proposer<T>> Proposer<Timed<'_, T>> for Logged<P> {
    fn kind(&self) -> ProposerKind {
        self.inner.kind()
    }
    fn wants_hidden(&self) -> bool {
        self.inner.wants_hidden()
    }
    fn warm(
        &mut self,
        target: &Timed<'_, T>,
        prompt: &[i32],
        hidden: Option<&Array>,
    ) -> Result<Option<Array>> {
        self.inner.warm(target.inner, prompt, hidden)
    }
    fn propose(
        &mut self,
        target: &Timed<'_, T>,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        let proposal = self.inner.propose(target.inner, ctx, sampler)?;
        let drafts = match &proposal.drafts {
            Drafts::Host(drafts) => drafts.clone(),
            Drafts::Device(ids) => read_i32_array(ids)?,
        };
        let at = ctx.history.len() - PROMPT.len();
        self.drafted.insert(at, drafts);
        if at < self.right_from {
            return Ok(proposal);
        }
        let right = self.expected[at..].iter().copied().take(ctx.max_drafts);
        Ok(Proposal {
            drafts: Drafts::Host(right.collect()),
            ..Proposal::default()
        })
    }
    fn commit(
        &mut self,
        target: &Timed<'_, T>,
        cur: i32,
        accepted: &[i32],
        hidden: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        self.inner
            .commit(target.inner, cur, accepted, hidden, position)
    }
    fn catch_up(
        &mut self,
        target: &Timed<'_, T>,
        tokens: &[i32],
        rows: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        self.inner.catch_up(target.inner, tokens, rows, position)
    }
}

/// SW-7386: `proposer` losing, paused and tried again under `auto` drafts at every position what it
/// drafts there when it proposes at each step — its state missed nothing — and the output is the
/// plain loop's, whether the plain stretches are pipelined or not. With `right_from` the drafts are
/// right from there on: the run then ends drafting.
fn assert_state_survives_a_pause<T: SpeculativeTarget, P: Proposer<T>>(
    case: &str,
    target: &T,
    proposer: impl Fn() -> P,
    right_from: Option<usize>,
) {
    let config = greedy(112);
    // At 3.5 a step costs more than its tokens could ever gain.
    let ratio = if right_from.is_some() { 1.5 } else { 3.5 };
    let off = core_llm::Speculative::Off;
    let plain = timed_run_as(
        off,
        target,
        &mut NoProposer,
        &PROMPT,
        &config,
        0,
        ratio,
        Pipelining::Off,
    );
    let expected = plain.output.tokens;
    let logged = |right_from| Logged {
        inner: proposer(),
        expected: expected.clone(),
        right_from,
        drafted: Default::default(),
    };
    let mut always = logged(usize::MAX);
    let explicit = core_llm::Speculative::proposer(core_llm::SpeculativeProposer::Mtp, 2);
    let fixed = timed_run_as(
        explicit,
        target,
        &mut always,
        &PROMPT,
        &config,
        2,
        ratio,
        Pipelining::Off,
    );
    assert_eq!(fixed.output.tokens, expected, "{case}");
    for pipelining in [Pipelining::Auto, Pipelining::Off] {
        let case = format!("{case}, {pipelining:?}");
        let mut paused = logged(right_from.unwrap_or(usize::MAX));
        let auto = timed_run(target, &mut paused, &config, 2, ratio, pipelining);
        assert_eq!(auto.output.tokens, expected, "{case}");
        assert_eq!(
            auto.report.speculative_demoted_at.is_none(),
            right_from.is_some(),
            "{case}"
        );
        let positions: Vec<usize> = paused.drafted.keys().copied().collect();
        let pause = positions
            .windows(2)
            .find(|w| w[1] > w[0] + 40)
            .unwrap_or_else(|| panic!("{case}: no pause in {positions:?}"))[1];
        match pipelining {
            Pipelining::Auto => assert!(auto.stats.pipelined >= 40, "{case}: {:?}", auto.stats),
            Pipelining::Off => assert_eq!(auto.stats.pipelined, 0, "{case}"),
        }
        let compared: Vec<bool> = paused
            .drafted
            .range(pause..107)
            .filter_map(|(at, drafts)| Some(always.drafted.get(at)? == drafts))
            .collect();
        // Rows handed over together round differently from rows fed one by one, which can flip a
        // draft between two tokens the random head scores almost alike.
        let same = compared.iter().filter(|&&same| same).count();
        assert!(
            compared.len() >= 2 && 4 * same >= 3 * compared.len(),
            "{case}: {compared:?} at {positions:?}"
        );
    }
    let mut drafts = always.drafted.range(50..107).map(|(_, drafts)| drafts);
    let first = drafts.next();
    assert!(
        drafts.any(|drafts| Some(drafts) != first),
        "{case}: fixture premise: the drafts depend on the state"
    );
}

/// SW-7386: the real proposers come out of a pause with the state they would have had.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn real_proposers_keep_their_state_across_a_pause() {
    use crate::decode::block_draft::{BlockDraftProposer, TappedQwen35};
    use crate::models::{block_draft::BlockDraft, dspine};

    let hybrid = qwen35(true);
    assert_state_survives_a_pause("mtp", &hybrid, MtpProposer::new, Some(60));

    let (target, draft) = (qwen35(false), tiny_llama(50));
    let draft_model = || DraftModelProposer::new(&draft, 2);
    assert_state_survives_a_pause("draft model", &target, draft_model, None);

    let model = dspine::tests::tiny_random_target();
    // Both formats write their context with the same code.
    let draft = BlockDraft::DSpine(dspine::tests::tiny_draft(None));
    let target = TappedQwen35::for_draft(&model, &draft);
    let block = || BlockDraftProposer::new(&draft);
    assert_state_survives_a_pause("block draft", &target, block, Some(60));
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::real_proposers_keep_their_state_across_a_pause");
}

/// A proposer that drafts for its own target, on that target [`Timed`].
pub(crate) struct TimedHead<P>(pub(crate) P);

impl<T: SpeculativeTarget, P: Proposer<T>> Proposer<Timed<'_, T>> for TimedHead<P> {
    fn kind(&self) -> ProposerKind {
        self.0.kind()
    }
    fn wants_hidden(&self) -> bool {
        self.0.wants_hidden()
    }
    fn warm(
        &mut self,
        target: &Timed<'_, T>,
        prompt: &[i32],
        hidden: Option<&Array>,
    ) -> Result<Option<Array>> {
        self.0.warm(target.inner, prompt, hidden)
    }
    fn propose(
        &mut self,
        target: &Timed<'_, T>,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        self.0.propose(target.inner, ctx, sampler)
    }
    fn commit(
        &mut self,
        target: &Timed<'_, T>,
        anchor: i32,
        accepted: &[i32],
        hidden: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        self.0
            .commit(target.inner, anchor, accepted, hidden, position)
    }
    fn catch_up(
        &mut self,
        target: &Timed<'_, T>,
        tokens: &[i32],
        preceding_hidden: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        self.0
            .catch_up(target.inner, tokens, preceding_hidden, position)
    }
}

/// The real MTP head through a timed run where every step costs the same (`r = 1`): the plain
/// probe, the head caught up on the probed tokens, its proposals — the plain loop's tokens
/// throughout. Accepting nothing at `r = 1` breaks even (measured gain 1.0), so on the unpipelined
/// path the measured gain keeps the head where the static 0.725 would have demoted it.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_timed_mtp_head_catches_up_after_the_probe() {
    let model = qwen35(true);
    let config = greedy(48);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    let mut head = TimedHead(MtpProposer::new());
    let run = timed_run(&model, &mut head, &config, 2, 1.0, Pipelining::Off);
    assert_eq!(run.output.tokens, expected);
    assert_eq!(
        run.report.accepted_tokens, 0,
        "fixture premise: the random head never pays"
    );
    assert_eq!(run.report.speculative_demoted_at, None);
    let d = run.report.speculative_monitor.unwrap();
    assert_eq!(
        (d.basis, d.demoted),
        (core_llm::DemotionBasis::Measured, false)
    );
    assert!(d.mean_accepted_length() < 0.725);
    // Every step after the probe proposed its two drafts (but the budget-clamped last two).
    let speculative = run.report.verify_steps - PROBE as u64;
    assert_eq!(
        run.report.proposed_tokens,
        2 * (speculative - 2) + 1,
        "{:?}",
        run.report
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_mtp_head_catches_up_after_the_probe");
}

/// `MtpProposer::catch_up` leaves the head where proposing on each probed token would have
/// (its draft step for `cur`, then a commit without accepted drafts): the next proposal draws
/// the same drafts from the same distributions.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_mtp_head_caught_up_on_plain_steps_matches_one_stepped_through_them() {
    let model = qwen35(true);
    let config = top_p(8);
    let mut cache = model.new_cache();
    let out = SpeculativeTarget::forward(
        &model,
        &mut cache,
        &input_ids(&PROMPT),
        0,
        LogitsScope::Last,
        true,
    )
    .unwrap();
    let prompt_hidden = out.hidden.unwrap();
    let start = PROMPT.len() as i32;
    let heads = || {
        let mut head = MtpProposer::new();
        head.warm(&model, &PROMPT, Some(&prompt_hidden)).unwrap();
        head
    };
    let (mut caught, mut stepped, mut skipped) = (heads(), heads(), heads());
    let mut previous = last_row(&prompt_hidden).unwrap();
    let (mut tokens, mut rows) = (Vec::new(), Vec::new());
    let mut history = PROMPT.to_vec();
    let mut draw = MlxSampler::from_config(&config);
    for (i, token) in [5, 9, 2, 7].into_iter().enumerate() {
        let position = start + i as i32;
        let ctx = ProposeContext {
            cur: token,
            history: &history,
            previous_hidden: Some(&previous),
            position,
            max_drafts: 1,
            budget_drafts: 1,
            max_rows: 1,
        };
        let mut sampler = DraftSampler {
            config: &config,
            sampler: &mut draw,
            constraint: None,
            advanced: false,
        };
        stepped.propose(&model, &ctx, &mut sampler).unwrap();
        let step = SpeculativeTarget::forward(
            &model,
            &mut cache,
            &input_ids(&[token]),
            position,
            LogitsScope::Last,
            true,
        )
        .unwrap();
        let hidden = step.hidden.unwrap();
        stepped
            .commit(&model, token, &[], Some(&hidden), position + 1)
            .unwrap();
        tokens.push(token);
        rows.push(previous.clone());
        previous = last_row(&hidden).unwrap();
        history.push(token);
    }
    let rows: Vec<&Array> = rows.iter().collect();
    let preceding = mlx_rs::ops::concatenate_axis(&rows, 1).unwrap();
    caught
        .catch_up(&model, &tokens, Some(&preceding), start)
        .unwrap();
    let next = |head: &mut MtpProposer<'_>| {
        let ctx = ProposeContext {
            cur: 4,
            history: &history,
            previous_hidden: Some(&previous),
            position: start + tokens.len() as i32,
            max_drafts: 3,
            budget_drafts: 3,
            max_rows: 3,
        };
        let mut draw = MlxSampler::from_config(&config);
        let mut sampler = DraftSampler {
            config: &config,
            sampler: &mut draw,
            constraint: None,
            advanced: false,
        };
        head.propose(&model, &ctx, &mut sampler).unwrap()
    };
    let (a, b, c) = (next(&mut caught), next(&mut stepped), next(&mut skipped));
    let close = |x: &Proposal, y: &Proposal| {
        let (x, y) = (
            draft_distributions(x, &history, &config),
            draft_distributions(y, &history, &config),
        );
        x.len() == y.len()
            && x.iter().zip(&y).all(|((a, p), (b, q))| {
                a == b
                    && p.len() == q.len()
                    && p.iter()
                        .zip(q)
                        .all(|(&(t, w), &(u, v))| t == u && (w - v).abs() < 1e-4)
            })
    };
    assert!(
        close(&a, &b),
        "caught-up head drifts: {:?} vs {:?}",
        a.drafts,
        b.drafts
    );
    assert!(
        !close(&c, &b),
        "fixture premise: the probed tokens change the head's state"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_mtp_head_caught_up_on_plain_steps_matches_one_stepped_through_them");
}

/// An explicit `{proposer, depth}` is the caller's choice: no monitor, so a losing proposer
/// runs to the end of the request — every step proposes — and nothing is demoted.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn an_explicit_proposer_request_is_never_demoted() {
    use core_llm::{Speculative, SpeculativeProposer};
    let model = causal();
    let config = greedy(40);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    for (kind, proposer) in [
        (
            ProposerKind::PromptLookup,
            SpeculativeProposer::PromptLookup,
        ),
        (ProposerKind::Mtp, SpeculativeProposer::Mtp),
    ] {
        let explicit = Speculative::proposer(proposer, 4);
        let mut wrong = Scripted::new(&expected, Script::Wrong, kind, 24);
        let run = monitored(&model, &mut wrong, &config, 4, explicit, Pipelining::Auto);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.report.speculative_demoted_at, None, "{kind:?}");
        assert_eq!(run.stats.pipelined, 0);
        // Every step but the budget-clamped last one proposes.
        assert_eq!(wrong.proposals as u64, run.report.verify_steps - 1);
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::an_explicit_proposer_request_is_never_demoted");
}

/// The MTP head (a proposer that wants the target's hidden rows) demotes the same way on the
/// hybrid: the head is not committed to after the demotion and the rest is the pipelined
/// plain loop, with the plain greedy output.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn a_demoted_mtp_head_hands_the_hybrid_to_the_pipelined_loop() {
    let model = qwen35(true);
    let config = greedy(40);
    let expected = plain(&model, &PROMPT, &config, None).tokens;
    let run = monitored(
        &model,
        &mut MtpProposer::new(),
        &config,
        2,
        AUTO,
        Pipelining::Auto,
    );
    assert_eq!(run.output.tokens, expected);
    assert_eq!(
        run.report.accepted_tokens, 0,
        "fixture premise: the random head never pays"
    );
    assert_eq!(run.report.speculative_demoted_at, Some(DEMOTED_AT));
    assert_eq!(run.stats.pipelined, 40 - DEMOTED_AT as usize - 1);
    assert_eq!(run.report.proposer, ProposerKind::Mtp);
    assert_accounting("mtp", &run, &config);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_demoted_mtp_head_hands_the_hybrid_to_the_pipelined_loop");
}

#[test]
fn draft_sampler_sparse_candidates_match_dense_host_without_vocab_transfers() {
    use crate::primitives::sampler::shaped_candidates;

    struct OddForbidden(Vec<bool>);
    impl ConstraintMask for OddForbidden {
        fn allowed(&mut self) -> &[bool] {
            &self.0
        }
        fn accept(&mut self, _: i32) {}
    }
    impl RewindableConstraintMask for OddForbidden {
        fn checkpoint(&self) -> usize {
            0
        }
        fn rewind(&mut self, _: usize) {}
    }

    const WIDTH: usize = 248_320;
    let candidates = [248_319i32, 7, 99_999, 1_024];
    let scores = [0.5f32, 2.4, 2.4, -1.2];
    let history = [7i32, 99_999, 7, 12];
    let mut allowed_vec = vec![true; WIDTH];
    allowed_vec[99_999] = false;

    let dense_logits = {
        let mut row = vec![f32::NEG_INFINITY; WIDTH];
        for (&t, &s) in candidates.iter().zip(&scores) {
            row[t as usize] = s;
        }
        Array::from_slice(&row, &[1, WIDTH as i32])
    };

    let configs = [
        greedy(4),
        GenerationConfig {
            max_new_tokens: 4,
            sampling: SamplingParams {
                temperature: 0.0,
                repetition_penalty: 1.5,
                repetition_context: 16,
                presence_penalty: 0.6,
                ..Default::default()
            },
            seed: Some(11),
            stop_tokens: Vec::new(),
        },
        GenerationConfig {
            max_new_tokens: 4,
            sampling: SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 3,
                repetition_penalty: 1.35,
                repetition_context: 16,
                presence_penalty: 0.4,
                ..Default::default()
            },
            seed: Some(77),
            stop_tokens: Vec::new(),
        },
    ];

    for cfg in &configs {
        for constrained in [false, true] {
            let mut mask = OddForbidden(allowed_vec.clone());
            let mut ts = MlxSampler::new(cfg.sampling, cfg.seed.unwrap_or(0));
            let mut ds = DraftSampler {
                config: cfg,
                sampler: &mut ts,
                constraint: constrained.then_some(&mut mask as &mut dyn RewindableConstraintMask),
                advanced: false,
            };
            let before = host_transfers();
            if cfg.sampling.temperature > 0.0 {
                let sparse_q = ds
                    .among_distribution(&candidates, &scores, WIDTH, &history)
                    .unwrap()
                    .unwrap();
                assert_eq!(host_transfers().since(before).elements, 0);
                let dense_q: Vec<(i32, f32)> = shaped_candidates(
                    &dense_logits,
                    &history,
                    &cfg.sampling,
                    constrained.then_some(allowed_vec.as_slice()),
                )
                .unwrap()
                .into_iter()
                .filter(|x| x.1 > 0.0)
                .collect();
                assert_eq!(sparse_q, dense_q, "{cfg:?} constrained={constrained}");
            }
            let before_draw = host_transfers();
            let sparse_draw = ds
                .sample_among(&candidates, &scores, WIDTH, &history)
                .unwrap()
                .unwrap();
            assert_eq!(host_transfers().since(before_draw).elements, 0);

            // Compare against dense distribution + draw_from (same index order as shaped_candidates).
            let mut ref_sampler = MlxSampler::new(cfg.sampling, cfg.seed.unwrap_or(0));
            let ref_id = if cfg.sampling.temperature <= 0.0 {
                ref_sampler
                    .sample(
                        &dense_logits,
                        &history,
                        constrained.then_some(allowed_vec.as_slice()),
                    )
                    .unwrap()
                    .resolve()
                    .unwrap()
            } else {
                let q = shaped_candidates(
                    &dense_logits,
                    &history,
                    &cfg.sampling,
                    constrained.then_some(allowed_vec.as_slice()),
                )
                .unwrap();
                draw_from(&q, ref_sampler.uniform())
            };
            assert_eq!(sparse_draw.0, ref_id, "{cfg:?} constrained={constrained}");
        }
    }

    let mut none_allowed = OddForbidden(vec![false; WIDTH]);
    let mut ts = MlxSampler::new(configs[2].sampling, 1);
    let mut ds = DraftSampler {
        config: &configs[2],
        sampler: &mut ts,
        constraint: Some(&mut none_allowed),
        advanced: false,
    };
    assert!(ds
        .among_distribution(&candidates, &scores, WIDTH, &history)
        .unwrap()
        .is_none());
    assert!(ds
        .sample_among(&candidates, &scores, WIDTH, &history)
        .unwrap()
        .is_none());
}

/// A JSON constraint the engine can rewind.
pub(super) struct RewindableJson<'a> {
    inner: core_llm::JsonConstraint<'a>,
    accepted: Vec<i32>,
    packed: Vec<u32>,
}
impl<'a> RewindableJson<'a> {
    pub(super) fn new(
        constraint: &core_llm::Constraint,
        table: &'a core_llm::ConstraintDecodeTable,
        stop: u32,
    ) -> Self {
        Self {
            inner: core_llm::JsonConstraint::for_constraint(constraint, table, [stop]),
            accepted: Vec::new(),
            packed: vec![0u32; table.pieces.len().div_ceil(32)],
        }
    }
}
impl ConstraintMask for RewindableJson<'_> {
    fn allowed(&mut self) -> &[bool] {
        self.inner.allowed()
    }
    fn allowed_packed_cached(&mut self, vocab: usize) -> (Cow<'_, [u32]>, Option<u64>, bool) {
        let (p, id, any) = self.inner.allowed_packed_with_id();
        let need = vocab.div_ceil(32);
        if p.len() == need {
            return (Cow::Borrowed(p), Some(id), any);
        }
        self.packed.clear();
        self.packed.extend_from_slice(&p[..p.len().min(need)]);
        self.packed.resize(need, 0);
        let any = core_llm::mask_has_any_allowed(&self.packed, vocab);
        (Cow::Borrowed(&self.packed), Some(id), any)
    }
    fn accept(&mut self, token: i32) {
        self.inner.accept(token as u32);
        self.accepted.push(token);
    }
}
impl RewindableConstraintMask for RewindableJson<'_> {
    fn checkpoint(&self) -> usize {
        self.accepted.len()
    }
    fn rewind(&mut self, checkpoint: usize) {
        if checkpoint == self.accepted.len() {
            return;
        }
        self.accepted.truncate(checkpoint);
        self.inner.restart();
        for &t in &self.accepted {
            self.inner.accept(t as u32);
        }
    }
    fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        self.inner.forced_tokens(max_len)
    }
}

#[test]
fn forced_tokens_jump_forward_preserves_exact_distribution_and_cuts_forwards() {
    use core_llm::{Constraint, ConstraintDecodeTable, JsonSchema};
    use std::cell::Cell;
    use std::collections::HashSet;

    #[derive(Clone, Default)]
    struct MockCache {
        len: i32,
    }
    #[derive(Clone, Default)]
    struct MockRollback;
    impl CacheRollback<MockCache> for MockRollback {
        fn label(&self) -> &'static str {
            "truncate"
        }
        fn begin(&mut self, _: &mut MockCache) -> Result<()> {
            Ok(())
        }
        fn recover(&mut self, cache: &mut MockCache, keep: i32) -> Result<Rollback> {
            cache.len = keep.min(cache.len);
            Ok(Rollback::Direct)
        }
    }
    struct FixedJsonTarget {
        logits_row: Vec<f32>,
        forwards: Cell<usize>,
    }
    impl SpeculativeTarget for FixedJsonTarget {
        type Cache = MockCache;
        type Rollback = MockRollback;
        fn new_cache(&self) -> MockCache {
            MockCache::default()
        }
        fn cache_len(&self, cache: &MockCache) -> i32 {
            cache.len
        }
        fn rollback(&self, _: usize) -> MockRollback {
            MockRollback
        }
        fn forward(
            &self,
            cache: &mut MockCache,
            ids: &Array,
            _: i32,
            scope: LogitsScope,
            want_hidden: bool,
        ) -> Result<TargetOutput> {
            self.forwards.set(self.forwards.get() + 1);
            let n = ids.shape()[1] as usize;
            let start = cache.len;
            cache.len += n as i32;
            let mut rows = Vec::with_capacity(n * 9);
            for _ in 0..n {
                rows.extend_from_slice(&self.logits_row);
            }
            let logits = match scope {
                LogitsScope::Last => Array::from_slice(&self.logits_row, &[1, 9]),
                LogitsScope::All => Array::from_slice(&rows, &[1, n as i32, 9]),
            };
            let hidden = want_hidden.then(|| {
                let h: Vec<f32> = (0..n).map(|i| (start + i as i32) as f32).collect();
                Array::from_slice(&h, &[1, n as i32, 1])
            });
            Ok(TargetOutput { logits, hidden })
        }
        fn attention_label(&self) -> &'static str {
            "gqa"
        }
    }

    struct StatefulMtpMock {
        positions: Vec<i32>,
        propose_calls: usize,
        catchup_calls: usize,
    }
    impl Proposer<FixedJsonTarget> for StatefulMtpMock {
        fn kind(&self) -> ProposerKind {
            ProposerKind::Mtp
        }
        fn wants_hidden(&self) -> bool {
            true
        }
        fn warm(
            &mut self,
            _: &FixedJsonTarget,
            prompt: &[i32],
            _: Option<&Array>,
        ) -> Result<Option<Array>> {
            for pos in 1..prompt.len() {
                self.positions.push(pos as i32);
            }
            Ok(None)
        }
        fn propose(
            &mut self,
            _: &FixedJsonTarget,
            ctx: &ProposeContext<'_>,
            sampler: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            assert_eq!(
                self.positions.last().map(|p| p + 1),
                Some(ctx.position),
                "stateful proposer caught up before propose"
            );
            self.propose_calls += 1;
            let drafts = vec![5; 1.min(ctx.max_drafts)];
            let dists = if sampler.greedy() {
                Vec::new()
            } else {
                vec![vec![(5, 1.0)]]
            };
            Ok(Proposal {
                drafts: Drafts::Host(drafts),
                dists,
                ..Proposal::default()
            })
        }
        fn commit(
            &mut self,
            _: &FixedJsonTarget,
            _: i32,
            _: &[i32],
            kept_hidden: Option<&Array>,
            position: i32,
        ) -> Result<()> {
            let kept = kept_hidden.unwrap();
            MlxExecPolicy::new().materialize(kept)?;
            let n = kept.shape()[1];
            for i in 0..n {
                self.positions.push(position - 1 + i);
            }
            Ok(())
        }
        fn catch_up(
            &mut self,
            _: &FixedJsonTarget,
            tokens: &[i32],
            preceding: Option<&Array>,
            position: i32,
        ) -> Result<()> {
            self.catchup_calls += 1;
            let prec = preceding.unwrap();
            MlxExecPolicy::new().materialize(prec)?;
            assert_eq!(prec.shape()[1] as usize, tokens.len());
            for i in 0..tokens.len() as i32 {
                self.positions.push(position + i);
            }
            Ok(())
        }
    }

    let schema = JsonSchema::compile(&serde_json::json!({
        "type": "object",
        "properties": {
            "a": {"type": "string", "const": "yes"},
            "b": {"type": "string", "enum": ["px", "py", "qx", "qy"]}
        },
        "required": ["a", "b"],
        "additionalProperties": false
    }))
    .unwrap();
    let pieces = [
        "{\"a\":\"",
        "yes\"",
        ",\"b\":\"",
        "p",
        "q",
        "x\"",
        "y\"",
        "}",
        "",
    ];
    let table = ConstraintDecodeTable::new(
        pieces.iter().map(|s| (*s).to_string()).collect(),
        HashSet::from([8u32]),
    );
    let constraint_spec = Constraint::JsonSchema(schema);
    let target = FixedJsonTarget {
        logits_row: vec![0.0, 0.0, 0.0, 1.4, 2.2, 1.4, 2.2, 0.0, 0.0],
        forwards: Cell::new(0),
    };
    let prompt = [8i32];

    let mut greedy_cfg = greedy(12);
    greedy_cfg.stop_tokens = vec![8];
    let mut mp = RewindableJson::new(&constraint_spec, &table, 8);
    target.forwards.set(0);
    let plain = generate_speculative(
        &target,
        &mut NoProposer,
        SpeculativePrompt::Tokens(&prompt),
        &greedy_cfg,
        0,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            constraint: Some(&mut mp),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let plain_fwds = target.forwards.get();
    assert_eq!(plain.output.tokens, vec![0, 1, 2, 4, 6, 7]);
    assert_eq!(plain.output.finish_reason, FinishReason::StopToken);
    assert_eq!(plain.report.sampler, "device");

    let mut mj = RewindableJson::new(&constraint_spec, &table, 8);
    let mut mtp = StatefulMtpMock {
        positions: Vec::new(),
        propose_calls: 0,
        catchup_calls: 0,
    };
    target.forwards.set(0);
    let jumped = generate_speculative(
        &target,
        &mut mtp,
        SpeculativePrompt::Tokens(&prompt),
        &greedy_cfg,
        4,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            constraint: Some(&mut mj),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let jumped_fwds = target.forwards.get();
    assert_eq!(jumped.output.tokens, plain.output.tokens);
    assert_eq!(jumped.output.finish_reason, FinishReason::StopToken);
    assert_eq!(jumped.report.sampler, "device");
    assert!(jumped_fwds < plain_fwds);
    assert!(mtp.catchup_calls > 0 && mtp.propose_calls > 0);
    assert_eq!(mtp.positions, vec![1, 2, 3, 4]);

    let mut clamped_cfg = greedy(3);
    clamped_cfg.stop_tokens = vec![8];
    let mut mc = RewindableJson::new(&constraint_spec, &table, 8);
    let clamped = generate_speculative(
        &target,
        &mut NgramProposer::default(),
        SpeculativePrompt::Tokens(&prompt),
        &clamped_cfg,
        4,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            constraint: Some(&mut mc),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(clamped.output.tokens, vec![0, 1, 2]);
    assert_eq!(clamped.output.finish_reason, FinishReason::MaxTokens);

    let mut stoch_cfg = GenerationConfig {
        max_new_tokens: 12,
        sampling: SamplingParams {
            temperature: 0.4,
            top_p: 0.9,
            ..Default::default()
        },
        seed: Some(0),
        stop_tokens: vec![8],
    };
    let p_diff = (2.2f64 - 1.4f64) / 0.4f64;
    let expected_p_ok = p_diff.exp() / (1.0 + p_diff.exp());
    let trials = 600usize;
    let mut ok_jump = 0usize;
    for seed in 0..trials {
        stoch_cfg.seed = Some(10_000 + seed as u64);
        let mut mj = RewindableJson::new(&constraint_spec, &table, 8);
        target.forwards.set(0);
        let rj = generate_speculative(
            &target,
            &mut NgramProposer::default(),
            SpeculativePrompt::Tokens(&prompt),
            &stoch_cfg,
            4,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                constraint: Some(&mut mj),
                ..EngineOptions::default()
            },
        )
        .unwrap();
        assert_eq!(rj.report.sampler, "device");
        assert!(
            rj.output.tokens.len() == 6
                && rj.output.tokens[..3] == [0, 1, 2]
                && (rj.output.tokens[3] == 3 || rj.output.tokens[3] == 4)
                && (rj.output.tokens[4] == 5 || rj.output.tokens[4] == 6)
                && rj.output.tokens[5] == 7,
            "unexpected jump JSON tokens: {:?}",
            rj.output.tokens
        );
        assert!(target.forwards.get() <= 4);
        if rj.output.tokens[3] == 4 {
            ok_jump += 1;
        }
    }
    let exp = trials as f64 * expected_p_ok;
    let chi2 = ((ok_jump as f64 - exp).powi(2) / exp)
        + (((trials - ok_jump) as f64 - (trials as f64 - exp)).powi(2) / (trials as f64 - exp));
    assert!(
        chi2 < 10.83,
        "stochastic jump chi2={chi2:.2} ok_jump={ok_jump} exp={exp:.1}"
    );
}
