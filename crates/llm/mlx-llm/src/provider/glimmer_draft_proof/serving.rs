use super::super::glimmer_proof::glimmer_native::plain_reason;
use super::super::glimmer_proof::{
    check_stream, decodes_by_row, media_batch_with, request, timed, MEDIA_BATCH,
};
use super::*;
pub(super) mod exact;
pub(super) mod pieces;
pub(crate) mod q8_parity;
pub(super) mod speed;
use core_llm::{Content, Sampling, Speculative, SpeculativeVerify};
use std::time::Instant;

#[derive(Default)]
struct Events {
    tokens: Vec<i32>,
    prompt: Vec<i32>,
    key: Vec<i32>,
    adapter: Option<String>,
    draft_forwards: u64,
    restore: Option<(i32, i32, i32)>,
    committed: Option<(i32, i32, i32)>,
    incompatible_prefix: bool,
    verify: Option<Vec<f32>>,
    sampling: Option<Sampling>,
    target_probs: Option<Vec<f32>>,
    decisions: Vec<Value>,
    cached_ids: Vec<i32>,
    draft_range: Option<(i32, i32)>,
    rejection: Option<Value>,
}
thread_local! {static EVENTS:RefCell<Option<Events>>=const{RefCell::new(None)};}
fn active(f: impl FnOnce(&mut Events)) {
    EVENTS.with_borrow_mut(|state| {
        if let Some(s) = state {
            f(s)
        }
    });
}
pub(crate) fn raw_tokens(tokens: &[i32]) {
    active(|s| s.tokens.extend_from_slice(tokens));
}
pub(crate) fn prompt(ids: &[i32], key: &[i32], adapter: Option<&str>) {
    active(|s| {
        assert!(s.prompt.is_empty());
        s.prompt.extend_from_slice(ids);
        s.key.extend_from_slice(key);
        s.adapter = adapter.map(str::to_owned);
    });
}
pub(crate) fn restore(target: i32, draft: i32, rows: i32) {
    active(|s| s.restore = Some((target, draft, rows)));
}
pub(crate) fn committed(target: i32, draft: i32, rows: i32, forwards: u64) {
    active(|s| {
        s.committed = Some((target, draft, rows));
        s.draft_forwards = forwards;
    });
}
pub(crate) fn draft_commit(before: i32, after: i32) {
    active(|s| assert!(s.draft_range.replace((before, after)).is_none()));
}
pub(crate) fn target_commit(
    before: i32,
    after: i32,
    anchor: i32,
    accepted: &[i32],
    proposed: usize,
) {
    active(|s| {
        let (draft_before, draft_after) = s.draft_range.take().unwrap();
        assert_eq!((draft_before, draft_after), (before, after));
        q8_parity::commit(before, after, draft_before, draft_after);
        assert_eq!(before as usize, s.prompt.len() + s.cached_ids.len());
        let start = s.cached_ids.len();
        s.cached_ids.push(anchor);
        s.cached_ids.extend_from_slice(accepted);
        assert_eq!(after as usize, s.prompt.len() + s.cached_ids.len());
        if accepted.len() < proposed && s.rejection.is_none() {
            s.rejection = Some(
                json!({"target_before":before,"target_after":after,"draft_before":draft_before,"draft_after":draft_after,
                "proposed":proposed,"accepted":accepted.len(),"committed_ids":s.cached_ids[start..]}),
            );
        }
    });
}
pub(crate) fn target_probabilities(probs: &Array, history: &[i32]) {
    active(|s| {
        if s.verify.is_some() {
            assert_eq!(history.len(), s.prompt.len() + s.decisions.len());
            assert!(s
                .target_probs
                .replace(to_f32_host(probs).unwrap())
                .is_none());
        }
    });
}
/// The log probability of `token` under the rule MLX's device sampler draws `row` with. It keeps
/// every token tied with the last kept one. The host rule does not, so a row that the host draws
/// is refused here.
fn drawn_logprob(row: &[f32], token: i32, sampling: &Sampling) -> f64 {
    use crate::primitives::sampler::{sampler_path, shape_probs_rows_device, SamplingParams};
    let params = SamplingParams::from(sampling);
    assert_eq!(
        sampler_path(&params, false),
        core_llm::SamplerPath::Device,
        "a sampled proof row was drawn on the host"
    );
    assert!(!params.is_penalized());
    let row = Array::from_slice(row, &[1, row.len() as i32]);
    let probs = to_f32_host(&shape_probs_rows_device(&row, &params).unwrap()).unwrap();
    f64::from(probs[token as usize]).ln()
}
fn decision_row(position: usize, history: &[i32], token: i32, logprob: f64, source: &str) -> Value {
    assert!(logprob.is_finite());
    json!({"position":position,"history":history,"token_id":token,"processed_logprob":logprob,"source":source})
}
pub(crate) fn verify_rows(
    logits: &Array,
    history: &[i32],
    tokens: &[i32],
    position: i32,
    proposals: bool,
) {
    active(|s| {
        if let Some(rows) = &mut s.verify {
            assert!(history.starts_with(&s.prompt));
            assert_eq!(history.len(), s.prompt.len() + s.decisions.len());
            assert_eq!(position as usize + 1, history.len());
            let values = to_f32_host(logits).unwrap();
            rows.extend_from_slice(&values[..tokens.len() * g::VOCAB_SIZE]);
            let mut prior = history.to_vec();
            let target = s.target_probs.take();
            assert_eq!(target.is_some(), proposals);
            for (i, &token) in tokens.iter().enumerate() {
                let offset = i * g::VOCAB_SIZE;
                let (lp, source) = if let Some(p) = &target {
                    (f64::from(p[offset + token as usize]).ln(), "actual_verify")
                } else {
                    let row = &values[offset..offset + g::VOCAB_SIZE];
                    let lp = drawn_logprob(row, token, s.sampling.as_ref().unwrap());
                    (
                        lp,
                        if s.decisions.is_empty() {
                            "initial_target"
                        } else {
                            "ordinary"
                        },
                    )
                };
                s.decisions.push(decision_row(
                    position as usize + i,
                    &prior[s.prompt.len()..],
                    token,
                    lp,
                    source,
                ));
                prior.push(token);
            }
        }
    });
}
fn block(provider: &LlamaProvider) -> Speculative {
    // The packed verifier's two rows include the anchor.
    let depth = if provider.glimmer_mode() == Some(Mode::Bf16) {
        3
    } else {
        1
    };
    Speculative::proposer(SpeculativeProposer::BlockDraft, depth)
}
fn observe(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    verify: bool,
) -> (TextLlmOutput, Events, usize, u64) {
    assert!(EVENTS
        .replace(Some(Events {
            verify: verify.then(Vec::new),
            sampling: verify.then_some(req.sampling),
            ..Default::default()
        }))
        .is_none());
    let mut events = Vec::new();
    let stream = mlx_rs::Stream::task_local_or_default();
    crate::primitives::synchronize_stream(&stream).unwrap();
    let start = Instant::now();
    let run =
        || provider.generate_with_strict_tool_completion(req, &mut |event| events.push(event));
    let out = timed(run, |r| r.iter().map(|r| &r.output).collect())
        .unwrap()
        .output;
    crate::primitives::synchronize_stream(&stream).unwrap();
    let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap();
    let mut observed = EVENTS.take().unwrap();
    if out.finish_reason == Some(CoreFinish::Stop) {
        check_stream(&out, &events);
    } else {
        assert_eq!(out.finish_reason, Some(CoreFinish::Length));
    }
    assert_eq!(out.usage.generated_tokens as usize, observed.tokens.len());
    let report = out.decode.as_ref().unwrap();
    observed.incompatible_prefix = report.prefix_checkpoints.as_ref().is_some_and(|r| {
        r.fallbacks
            .iter()
            .any(|f| f == PREFIX_PROPOSER_INCOMPATIBLE)
    });
    assert_eq!(observed.prompt.len(), out.usage.prompt_tokens as usize);
    assert_eq!(observed.key.len(), observed.prompt.len());
    assert_eq!(
        observed.adapter.as_deref(),
        provider
            .adapter_identity()
            .map(|a| a.adapter_digest.as_str())
    );
    let done = events
        .iter()
        .filter(|e| matches!(e, CoreEvent::Done { .. }))
        .count();
    (out, observed, done, elapsed)
}

fn run(provider: &LlamaProvider, req: &TextLlmRequest, verify: bool) -> (Value, Events) {
    let (out, observed, done, elapsed) = observe(provider, req, verify);
    let report = out.decode.as_ref().unwrap();
    let requested_depth = match req.speculative {
        Some(Speculative::Proposer {
            proposer: SpeculativeProposer::BlockDraft,
            depth,
        }) => Some(depth),
        Some(Speculative::Off) => None,
        _ => panic!("proof requires an explicit proposal mode"),
    };
    let requested_verify = match req.speculative_verify {
        SpeculativeVerify::Linear => "linear",
        SpeculativeVerify::Tree { .. } => "tree",
    };
    let effective_verify = if report.tree_verify.is_some() {
        "tree"
    } else {
        "linear"
    };
    if requested_depth.is_some() {
        assert_eq!(
            report.proposer.label(),
            "block_draft",
            "{:?}",
            report.fallbacks
        );
        assert!(
            observed.draft_forwards > 0 && report.proposed_tokens > 0 && report.verify_steps > 0
        );
        assert_eq!(report.draft.as_ref().unwrap().format, "dflash2");
        assert_eq!(report.draft_tokens, requested_depth);
    } else {
        assert_eq!(report.proposer.label(), "none");
        assert!(report.draft.is_none() && report.draft_tokens.is_none());
    }
    assert_eq!(effective_verify, "linear");
    assert!(report.speculative_demoted_at.is_none());
    let result = json!({"prompt_token_ids":observed.prompt,"adapter_digest":observed.adapter,"token_ids":observed.tokens,"text":out.text,"finish_reason":out.finish_reason,
        "done_events":done,
        "prompt_tokens":out.usage.prompt_tokens,"generated_tokens":out.usage.generated_tokens,
        "target_forwards":report.target_forwards,"elapsed_ns":elapsed,"proposer":report.proposer.label(),
        "requested_depth":requested_depth,"effective_depth":report.draft_tokens,"demoted_at":report.speculative_demoted_at,
        "requested_verify":requested_verify,"effective_verify":effective_verify,"draft_forwards":observed.draft_forwards,
        "draft_format":report.draft.as_ref().map(|d|&d.format),"draft_precision":report.draft.as_ref().map(|d|&d.precision),
        "proposed_tokens":report.proposed_tokens,"accepted_tokens":report.accepted_tokens,
        "verify_steps":report.verify_steps,"prefix_hit_tokens":report.prefix_hit_tokens,
        "fallbacks":report.fallbacks,"tool_calls":out.tool_calls.iter().map(|call|json!({"name":call.name,"arguments":call.arguments})).collect::<Vec<_>>()});
    (result, observed)
}

/// Supply the exact selected history to an ordinary fresh target. Capture the
/// actual linear verification rows, excluding uncommitted draft continuations.
fn sampled(provider: &LlamaProvider, proof: &NativeProof, mode: Speculative) -> Value {
    let mut req = request(&proof.reference, "short");
    req.sampling = Sampling {
        temperature: 1.,
        top_k: 64,
        top_p: 0.95,
        presence_penalty: 0.,
        presence_penalty_generated_only: false,
        repetition_penalty: 1.,
        repetition_context: 0,
    };
    req.max_new_tokens = 64;
    provider.clear_prefix_cache();
    let baseline = run(provider, &req, false).0;
    provider.clear_prefix_cache();
    req.speculative = Some(mode);
    let (selected, observed) = run(provider, &req, mode != Speculative::Off);
    let prompt = glimmer::render(&req, &provider.tokenizer).unwrap().1.ids;
    let ids: Vec<_> = observed.tokens.iter().map(|&x| x as u32).collect();
    let n = ids.len();
    assert!((1..=64).contains(&n));
    let shape = [n, g::VOCAB_SIZE];
    let replay = |file: &str| {
        let mut i = 0;
        let mut values = Vec::with_capacity(n * g::VOCAB_SIZE);
        let mut rows = Vec::new();
        let mut history = observed.prompt.clone();
        let inputs = provider
            .sequence_logits(&req, &ids[..n - 1], &mut |row| {
                i += 1;
                if i >= prompt.len() {
                    let token = ids[i - prompt.len()];
                    let lp = drawn_logprob(row, token as i32, &req.sampling);
                    rows.push(decision_row(
                        i - 1,
                        &history[prompt.len()..],
                        token as i32,
                        lp,
                        "ordinary_replay",
                    ));
                    history.push(token as i32);
                    values.extend_from_slice(row);
                }
            })
            .unwrap();
        assert!(inputs
            .ids
            .iter()
            .map(|&id| id as u32)
            .eq(prompt.iter().chain(&ids[..n - 1]).copied()));
        assert_eq!(rows.len(), n);
        proof.write_f32(file, shape, &values).unwrap();
        rows
    };
    let baseline_rows = replay("sampled.baseline.f32le");
    let (path, decision_rows) = if let Some(values) = observed.verify {
        assert_eq!(values.len(), n * g::VOCAB_SIZE);
        proof
            .write_f32("sampled.selected.f32le", shape, &values)
            .unwrap();
        assert_eq!(observed.decisions.len(), n);
        assert!(observed
            .decisions
            .iter()
            .any(|row| row["source"] == "actual_verify"));
        ("actual_verify", observed.decisions)
    } else {
        (
            "same_history_target_replay",
            replay("sampled.selected.f32le"),
        )
    };
    let s = req.sampling;
    // Preserve the shortest round-tripping f32 decimal through Value's f64 representation.
    let policy = json!({"temperature":s.temperature,"top_k":s.top_k,"top_p":s.top_p.to_string().parse::<f64>().unwrap(),
        "presence_penalty":s.presence_penalty,"presence_penalty_generated_only":s.presence_penalty_generated_only,
        "repetition_penalty":s.repetition_penalty,"repetition_context":s.repetition_context});
    json!({"baseline":baseline,"selected":selected,"policy":policy,
    "prompt_token_ids":prompt,"committed_token_ids":ids,"rows":n,"distribution_path":path,"decision_rows":decision_rows,"baseline_rows":baseline_rows})
}

fn prefix(
    provider: &LlamaProvider,
    proof: &NativeProof,
    mode: Speculative,
) -> (Value, Option<(i32, i32, i32)>) {
    use sha2::{Digest, Sha256};
    let mut req = request(&proof.reference, "video");
    provider.clear_prefix_cache();
    // An Off request writes only target KV. A subsequent draft must reject
    // that exact key until it has stored the matching projected tap rows.
    let target_only = (mode != Speculative::Off).then(|| {
        let (plain, events) = run(provider, &req, false);
        let active = core_llm::prefix::prefix_adapter_key(provider.adapter_identity());
        assert!(
            provider
                .prefix
                .borrow()
                .peek_reused_for_adapter::<ContiguousKvCache>(
                    active.as_deref(),
                    &events.key,
                    false
                )
                > 0
        );
        (plain, events)
    });
    req.speculative = Some(mode);
    let (cold, cold_events) = run(provider, &req, false);
    if let Some((plain, events)) = target_only {
        assert_eq!(events.key, cold_events.key);
        assert!(cold_events.incompatible_prefix && cold_events.restore.is_none());
        assert_eq!(cold["prefix_hit_tokens"], 0);
        assert_eq!(plain["token_ids"], cold["token_ids"]);
    }
    let (_, prompt) = glimmer::render(&req, &provider.tokenizer).unwrap();
    let ids = prompt.ids.iter().map(|&x| x as i32).collect::<Vec<_>>();
    let key =
        glimmer::draft::media_key(&ids, &prompt.media, &collect_videos(&req.messages)).unwrap();
    assert_eq!(cold_events.key, key);
    assert_eq!(cold_events.prompt, ids);
    let active = core_llm::prefix::prefix_adapter_key(provider.adapter_identity());
    assert_eq!(provider.prefix.borrow().active_adapter(), active.as_deref());
    assert!(provider
        .prefix
        .borrow()
        .peek_match_for_adapter::<ContiguousKvCache>(active.as_deref(), &key, false)
        .is_some());
    let foreign_key = if active.is_some() {
        None
    } else {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/peft/bf16");
        Some(
            core_llm::adapter::canonical_adapter_digest(
                &core_llm::sha256_file_hex(&dir.join("adapter_config.json")).unwrap(),
                &core_llm::sha256_file_hex(&dir.join("adapter_model.safetensors")).unwrap(),
            )
            .unwrap(),
        )
    };
    let foreign_hit = provider
        .prefix
        .borrow()
        .peek_reused_for_adapter::<ContiguousKvCache>(foreign_key.as_deref(), &key, false);
    assert_eq!(foreign_hit, 0);
    let (warm, state) = run(provider, &req, false);
    assert!(warm["prefix_hit_tokens"].as_u64().unwrap() > 0);
    let mut changed = req.clone();
    let video = changed
        .messages
        .iter_mut()
        .flat_map(|m| &mut m.content)
        .find_map(|c| match c {
            Content::Video(v) => Some(v),
            _ => None,
        })
        .unwrap();
    video.frames[0].pixels[0] ^= 1;
    let (_, other) = glimmer::render(&changed, &provider.tokenizer).unwrap();
    assert_eq!(prompt.ids, other.ids);
    let different =
        glimmer::draft::media_key(&ids, &other.media, &collect_videos(&changed.messages)).unwrap();
    assert_ne!(key, different);
    let mut hash = Sha256::new();
    for token in &different {
        hash.update(token.to_le_bytes());
    }
    let foreign_identity = format!("sha256:{:x}", hash.finalize());
    let (foreign, changed_events) = run(provider, &changed, false);
    assert_eq!(foreign["prefix_hit_tokens"], 0);
    provider.clear_prefix_cache();
    let (foreign_fresh, changed_fresh_events) = run(provider, &changed, false);
    provider.clear_prefix_cache();
    let (fresh, fresh_events) = run(provider, &req, false);
    for e in [
        &state,
        &changed_events,
        &changed_fresh_events,
        &fresh_events,
    ] {
        assert_eq!(e.prompt, cold_events.prompt);
        assert_eq!(e.adapter, cold_events.adapter);
    }
    assert_eq!(state.key, cold_events.key);
    assert_eq!(fresh_events.key, cold_events.key);
    assert_eq!(changed_events.key, different);
    assert_eq!(changed_fresh_events.key, different);
    let common = cold_events
        .key
        .iter()
        .zip(&changed_events.key)
        .take_while(|(a, b)| a == b)
        .count();
    assert_eq!(foreign["token_ids"], foreign_fresh["token_ids"]);
    if let Some((target, draft, rows)) = state.restore {
        assert_eq!(warm["prefix_hit_tokens"], target);
        assert_eq!(target, draft);
        assert_eq!(rows, draft.min(g::SLIDING_WINDOW as i32 - 1));
    }
    (
        json!({"cold":cold,"warm":warm,"fresh":fresh,"foreign":foreign,"foreign_fresh":foreign_fresh,
            "cold_key":cold_events.key,"warm_key":state.key,"fresh_key":fresh_events.key,"foreign_key":changed_events.key,
            "foreign_fresh_key":changed_fresh_events.key,"case":"video",
            "active_adapter_key":active,"foreign_adapter_key":foreign_key,"foreign_adapter_hit_tokens":foreign_hit,
            "foreign_identity":foreign_identity,"foreign_max_hit_tokens":common}),
        state.restore,
    )
}

/// A second turn gives the same tokens from the stored prefix as from an empty cache: plain, in a
/// group and, with a draft, drafted. The prefix ends past the 2,047 keys of a local layer.
fn second_turn(provider: &LlamaProvider, proof: &NativeProof, mode: Speculative) {
    const STORED: i32 = 2048;
    let mut first = request(&proof.reference, "window");
    let mut next = first.clone();
    provider.clear_prefix_cache();
    let answer = observe(provider, &first, false).0;
    next.messages.extend(answer.assistant_messages);
    next.messages
        .push(Message::user("Give the code for record 0001."));
    let warm = run(provider, &next, false).0;
    assert_eq!(warm["prefix_hit_tokens"], STORED);
    let group = [next.clone(), request(&proof.reference, "short")];
    let batch = || provider.generate_batch(&group, &mut |_, _| {});
    let grouped = timed(batch, |r| r.iter().flatten().collect());
    provider.clear_prefix_cache();
    let cold = run(provider, &next, false).0;
    assert_eq!(cold["prefix_hit_tokens"], 0);
    assert_eq!(warm["token_ids"], cold["token_ids"]);
    assert_eq!(cold["text"], grouped[0].as_ref().unwrap().text);
    if mode != Speculative::Off {
        provider.clear_prefix_cache();
        first.speculative = Some(mode);
        next.speculative = Some(mode);
        run(provider, &first, false);
        let drafted = run(provider, &next, false).0;
        assert_eq!(drafted["prefix_hit_tokens"], STORED);
        assert_eq!(drafted["token_ids"], cold["token_ids"]);
    }
}

/// Each proposer at its largest depth, and prompt lookup asked for one draft more, gives the tokens
/// of plain decoding. The `window` prompt holds the record that the answer repeats.
fn largest_depth(provider: &LlamaProvider, proof: &NativeProof, mode: Speculative) {
    let mut req = request(&proof.reference, "window");
    provider.clear_prefix_cache();
    let plain = run(provider, &req, false).0;
    let most = core_llm::verify_depth_bound(&provider.descriptor.capabilities);
    assert_eq!(most, core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH);
    for depth in [most, most + 1] {
        provider.clear_prefix_cache();
        req.speculative = Some(Speculative::proposer(
            SpeculativeProposer::PromptLookup,
            depth,
        ));
        let (out, observed, _, _) = observe(provider, &req, false);
        let report = out.decode.as_ref().unwrap();
        println!(
            "prompt lookup depth {depth}: {} verified, {} of {} drafts kept",
            report.verify_steps, report.accepted_tokens, report.proposed_tokens
        );
        assert_eq!(plain["token_ids"], json!(observed.tokens));
        assert_eq!(report.proposer, ProposerKind::PromptLookup);
        assert_eq!(report.draft_tokens, Some(most));
        assert!(report.proposed_tokens > 0 && report.verify_steps > 0);
        let clamped = report.fallbacks.iter().any(|f| f.contains("clamped"));
        assert_eq!(clamped, depth > most, "{:?}", report.fallbacks);
    }
    if mode != Speculative::Off {
        provider.clear_prefix_cache();
        req.speculative = Some(Speculative::proposer(SpeculativeProposer::BlockDraft, most));
        let drafted = run(provider, &req, false).0;
        assert_eq!(drafted["token_ids"], plain["token_ids"]);
    }
}

fn fallback(provider: &LlamaProvider, proof: &NativeProof, mode: Speculative) -> Value {
    let mut req = request(&proof.reference, "short");
    req.speculative = Some(block(provider));
    if mode != Speculative::Off {
        req.speculative_verify = SpeculativeVerify::Tree { max_rows: 4 };
        let report = run(provider, &req, false).0;
        let reason = report["fallbacks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v.as_str().unwrap().contains("tree"))
            .unwrap();
        json!({"requested":"tree","actual":"linear","reason":reason})
    } else {
        assert!(provider.block_draft.is_none());
        let expected = core_llm::resolve_speculative(
            req.speculative_mode(),
            &provider.descriptor.capabilities,
        );
        assert_eq!(expected.plan, SpeculativePlan::Off);
        let mut off = req.clone();
        off.speculative = Some(Speculative::Off);
        provider.clear_prefix_cache();
        let (plain, baseline, plain_done, _) = observe(provider, &off, false);
        provider.clear_prefix_cache();
        let (out, actual, done, _) = observe(provider, &req, false);
        assert_eq!((plain_done, done), (1, 1));
        assert_eq!(plain.finish_reason, Some(CoreFinish::Stop));
        assert_eq!(out.finish_reason, plain.finish_reason);
        assert_eq!(out.text, plain.text);
        assert_eq!(out.assistant_messages, plain.assistant_messages);
        assert_eq!(actual.prompt, baseline.prompt);
        assert_eq!(actual.key, baseline.key);
        assert_eq!(actual.adapter, baseline.adapter);
        assert_eq!(actual.tokens, baseline.tokens);
        assert_eq!((baseline.draft_forwards, actual.draft_forwards), (0, 0));
        let report = out.decode.as_ref().unwrap();
        let baseline_report = plain.decode.unwrap();
        assert_eq!(baseline_report.proposer, ProposerKind::None);
        assert_eq!(baseline_report.prefix_hit_tokens, 0);
        assert_eq!(report.prefix_hit_tokens, 0);
        let reason = plain_reason(
            report,
            &baseline_report,
            expected.fallback.as_deref().unwrap(),
        )
        .expect("missing attributed plain block_draft fallback");
        json!({"requested":"block_draft","actual":report.proposer.label(),"reason":reason})
    }
}

fn cancel(provider: &LlamaProvider, proof: &NativeProof, mode: Speculative) -> Value {
    let mut req = request(&proof.reference, "short");
    req.speculative = Some(mode);
    let mut done = 0;
    let out = provider
        .generate(&req, &mut |event| match event {
            CoreEvent::Token { .. } => req.cancel.cancel(),
            CoreEvent::Done { .. } => done += 1,
        })
        .unwrap();
    assert_eq!(out.finish_reason, Some(CoreFinish::Cancelled));
    let mut recovered = request(&proof.reference, "short");
    recovered.speculative = Some(mode);
    let (after, a) = run(provider, &recovered, false);
    provider.clear_prefix_cache();
    let (fresh, b) = run(provider, &recovered, false);
    assert_eq!(a.prompt, b.prompt);
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.key, b.key);
    json!({"status":"cancelled","done_events":done,"recovered":after,"recovered_fresh":fresh})
}

pub(super) fn generation(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let mode = if provider.block_draft.is_some() {
        block(provider)
    } else {
        Speculative::Off
    };
    let mut greedy = Vec::new();
    let mut rejected = None;
    for case in ["short", "image", "video", "tool", "schema", "long"] {
        let mut req = request(&proof.reference, case);
        if case == "tool" {
            req.messages = vec![Message::user(
                "Use the lookup tool once to look up record 7.",
            )];
        }
        provider.clear_prefix_cache();
        let baseline = run(provider, &req, false).0;
        provider.clear_prefix_cache();
        req.speculative = Some(mode);
        let (selected, events) = run(provider, &req, false);
        if case == "tool" {
            assert_eq!(selected["tool_calls"][0]["name"], "lookup");
        }
        if mode != Speculative::Off {
            let (target, draft, rows) = events.committed.unwrap();
            assert_eq!(target, draft);
            let committed = (selected["prompt_tokens"].as_i64().unwrap()
                + selected["generated_tokens"].as_i64().unwrap())
                as i32;
            assert!((committed - 1..=committed).contains(&target));
            assert_eq!(rows, draft.min(g::SLIDING_WINDOW as i32 - 1));
            let proposed = selected["proposed_tokens"].as_u64().unwrap();
            let accepted = selected["accepted_tokens"].as_u64().unwrap();
            assert_eq!(
                events.cached_ids.len() + events.prompt.len(),
                target as usize
            );
            assert!(events.tokens.starts_with(&events.cached_ids));
            if let Some(step) = events.rejection {
                assert!(proposed > accepted);
                rejected = Some((
                    case,
                    proposed,
                    accepted,
                    target,
                    draft,
                    rows,
                    events.cached_ids,
                    step,
                ));
            }
        }
        greedy.push(json!({"case":case,"baseline":baseline,"selected":selected}));
    }
    let sampled = sampled(provider, proof, mode);
    let (prefix, restored) = prefix(provider, proof, mode);
    let rollback = if mode != Speculative::Off {
        let (case, proposed, accepted, target, draft, rows, cached, step) =
            rejected.expect("no rejected draft");
        let (rt, rd, rr) = restored.unwrap();
        json!({"case":case,"cached_generated_ids":cached,"rejected_step":step,"restored_draft_rows":rr,"proposed":proposed,"accepted":accepted,"rejected":proposed-accepted,"target_end":target,"draft_end":draft,
            "draft_rows":rows,"restored_target_end":rt,"restored_draft_end":rd})
    } else {
        Value::Null
    };
    let fallback = fallback(provider, proof, mode);
    let cancellation = cancel(provider, proof, mode);
    let alone = MEDIA_BATCH.map(|name| {
        let row = greedy.iter().find(|row| row["case"] == name).unwrap();
        row["baseline"]["text"].as_str().unwrap().to_owned()
    });
    media_batch_with(
        provider,
        &proof.reference,
        (mode != Speculative::Off).then_some(mode),
        decodes_by_row(provider).then_some(alone),
    );
    if decodes_by_row(provider) {
        second_turn(provider, proof, mode);
        largest_depth(provider, proof, mode);
    }
    let mut req = request(&proof.reference, "short");
    provider.clear_prefix_cache();
    let baseline = run(provider, &req, false).0;
    req.speculative = Some(mode);
    provider.clear_prefix_cache();
    let selected = run(provider, &req, false).0;
    json!({"greedy":greedy,"sampled":sampled,"prefix":prefix,"rollback":rollback,
        "cancellation":cancellation,"fallback":fallback,"speed":{"baseline":baseline,"selected":selected}})
}

#[test]
fn glimmer_rejected_step_witness_records_anchor_and_only_accepted_rows() {
    assert!(EVENTS.replace(Some(Events::default())).is_none());
    prompt(&[11, 22], &[11, 22], None);
    draft_commit(2, 4);
    target_commit(2, 4, 33, &[44], 3);
    draft_commit(4, 5);
    target_commit(4, 5, 55, &[], 1);
    let state = EVENTS.take().unwrap();
    assert_eq!(state.cached_ids, [33, 44, 55]);
    assert_eq!(
        state.rejection.unwrap(),
        json!({"target_before":2,"draft_before":2,"target_after":4,"draft_after":4,
        "accepted":1,"proposed":3,"committed_ids":[33,44]})
    );
}

#[test]
fn glimmer_explicit_absent_draft_requires_plain_report_and_shared_reason() {
    let capabilities = provider_descriptor().capabilities;
    let expected = core_llm::resolve_speculative(
        Speculative::proposer(SpeculativeProposer::BlockDraft, 3),
        &capabilities,
    );
    assert_eq!(expected.plan, SpeculativePlan::Off);
    let reason = expected.fallback.unwrap();
    assert!(reason.contains("block_draft"));
    let off = core_llm::DecodeReport {
        target_forwards: 3,
        prefill_forwards: 1,
        verify_steps: 2,
        ..Default::default()
    };
    let mut report = off.clone();
    assert!(plain_reason(&report, &off, &reason).is_none());
    report.fallbacks.push(format!("unexpected {reason}"));
    assert!(plain_reason(&report, &off, &reason).is_none());
    report.fallbacks.push(reason.clone());
    assert_eq!(plain_reason(&report, &off, &reason), Some(reason.as_str()));
    let reject = |update: fn(&mut core_llm::DecodeReport)| {
        let mut invalid = report.clone();
        update(&mut invalid);
        assert!(plain_reason(&invalid, &off, &reason).is_none());
    };
    reject(|r| r.proposer = ProposerKind::BlockDraft);
    reject(|r| r.draft_tokens = Some(3));
    reject(|r| r.draft = Some(Default::default()));
    reject(|r| r.proposed_tokens = 1);
    reject(|r| r.accepted_tokens = 1);
    reject(|r| r.verify_steps = 1);
    reject(|r| r.replay_forwards = 1);
    reject(|r| r.tree_verify = Some(Default::default()));
    reject(|r| r.speculative_demoted_at = Some(0));
    reject(|r| r.target_forwards = 0);
}
