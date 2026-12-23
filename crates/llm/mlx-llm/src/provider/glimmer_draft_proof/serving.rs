use super::super::glimmer_proof::{check_stream, media_batch, request};
use super::*;
use core_llm::{Content, Sampling, Speculative, SpeculativeVerify};
use std::time::Instant;

#[derive(Default)]
struct Events {
    tokens: Vec<i32>,
    restore: Option<(i32, i32)>,
    committed: Option<(i32, i32, i32)>,
    verify: Option<Vec<f32>>,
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
pub(crate) fn restore(target: i32, draft: i32) {
    active(|s| s.restore = Some((target, draft)));
}
pub(crate) fn committed(target: i32, draft: i32, rows: i32) {
    active(|s| s.committed = Some((target, draft, rows)));
}
pub(crate) fn verify_rows(logits: &Array, n: usize) {
    active(|s| {
        if let Some(rows) = &mut s.verify {
            let values = to_f32_host(logits).unwrap();
            rows.extend_from_slice(&values[..n * g::VOCAB_SIZE]);
        }
    });
}
const BLOCK: Speculative = Speculative::proposer(SpeculativeProposer::BlockDraft, 3);
fn run(provider: &LlamaProvider, req: &TextLlmRequest, verify: bool) -> (Value, Events) {
    assert!(EVENTS
        .replace(Some(Events {
            verify: verify.then(Vec::new),
            ..Default::default()
        }))
        .is_none());
    let mut events = Vec::new();
    let stream = mlx_rs::Stream::task_local_or_default();
    crate::primitives::synchronize_stream(&stream).unwrap();
    let start = Instant::now();
    let out = provider
        .generate_with_strict_tool_completion(req, &mut |event| events.push(event))
        .unwrap()
        .output;
    crate::primitives::synchronize_stream(&stream).unwrap();
    let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap();
    let observed = EVENTS.take().unwrap();
    if out.finish_reason == Some(CoreFinish::Stop) {
        check_stream(&out, &events);
    } else {
        assert_eq!(out.finish_reason, Some(CoreFinish::Length));
    }
    assert_eq!(out.usage.generated_tokens as usize, observed.tokens.len());
    let report = out.decode.as_ref().unwrap();
    let expected = if req.speculative == Some(BLOCK) {
        "block_draft"
    } else {
        "none"
    };
    assert_eq!(report.proposer.label(), expected, "{:?}", report.fallbacks);
    let result = json!({"token_ids":observed.tokens,"text":out.text,"finish_reason":out.finish_reason,
        "done_events":events.iter().filter(|e|matches!(e,CoreEvent::Done{..})).count(),
        "prompt_tokens":out.usage.prompt_tokens,"generated_tokens":out.usage.generated_tokens,
        "target_forwards":report.target_forwards,"elapsed_ns":elapsed,"proposer":report.proposer.label(),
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
    let (selected, observed) = run(provider, &req, mode == BLOCK);
    let prompt = glimmer::render(&req, &provider.tokenizer).unwrap().1.ids;
    let ids: Vec<_> = observed.tokens.iter().map(|&x| x as u32).collect();
    let n = ids.len();
    assert!((1..=64).contains(&n));
    let shape = [n, g::VOCAB_SIZE];
    let replay = |file: &str| {
        let mut i = 0;
        let mut values = Vec::with_capacity(n * g::VOCAB_SIZE);
        let inputs = provider
            .sequence_logits(&req, &ids[..n - 1], &mut |row| {
                i += 1;
                if i >= prompt.len() {
                    values.extend_from_slice(row);
                }
            })
            .unwrap();
        assert!(inputs
            .ids
            .iter()
            .map(|&id| id as u32)
            .eq(prompt.iter().chain(&ids[..n - 1]).copied()));
        proof.write_f32(file, shape, &values).unwrap();
    };
    replay("sampled.baseline.f32le");
    let path = if let Some(values) = observed.verify {
        assert_eq!(values.len(), n * g::VOCAB_SIZE);
        proof
            .write_f32("sampled.selected.f32le", shape, &values)
            .unwrap();
        "actual_verify"
    } else {
        replay("sampled.selected.f32le");
        "same_history_target_replay"
    };
    json!({"baseline":baseline,"selected":selected,"policy":{"temperature":1.0,"top_k":64,"top_p":0.95},
    "prompt_token_ids":prompt,"committed_token_ids":ids,"rows":n,"distribution_path":path})
}

fn prefix(
    provider: &LlamaProvider,
    proof: &NativeProof,
    mode: Speculative,
) -> (Value, Option<(i32, i32)>) {
    use sha2::{Digest, Sha256};
    let mut req = request(&proof.reference, "video");
    req.speculative = Some(mode);
    provider.clear_prefix_cache();
    let cold = run(provider, &req, false).0;
    let (_, prompt) = glimmer::render(&req, &provider.tokenizer).unwrap();
    let ids = prompt.ids.iter().map(|&x| x as i32).collect::<Vec<_>>();
    let key =
        glimmer::draft::media_key(&ids, &prompt.media, &collect_videos(&req.messages)).unwrap();
    let active = core_llm::prefix::prefix_adapter_key(provider.adapter_identity.as_ref());
    assert_eq!(provider.prefix.borrow().active_adapter(), active.as_deref());
    assert!(provider
        .prefix
        .borrow()
        .peek_match_for_adapter::<ContiguousKvCache>(active.as_deref(), &key, false)
        .is_some());
    let foreign_key = if provider.adapter_identity.is_some() {
        None
    } else {
        Some("different-digest")
    };
    assert!(provider
        .prefix
        .borrow()
        .peek_match_for_adapter::<ContiguousKvCache>(foreign_key, &key, false)
        .is_none());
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
    for token in different {
        hash.update(token.to_le_bytes());
    }
    let foreign_identity = format!("sha256:{:x}", hash.finalize());
    let foreign = run(provider, &changed, false).0;
    assert_eq!(foreign["prefix_hit_tokens"], 0);
    provider.clear_prefix_cache();
    let fresh = run(provider, &req, false).0;
    (
        json!({"cold":cold,"warm":warm,"fresh":fresh,"foreign":foreign,"foreign_identity":foreign_identity,"foreign_max_hit_tokens":other.media[0].tokens.start}),
        state.restore,
    )
}

fn fallback(provider: &LlamaProvider, proof: &NativeProof, mode: Speculative) -> Value {
    let mut req = request(&proof.reference, "short");
    req.speculative = Some(BLOCK);
    if mode == BLOCK {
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
        let reason = provider
            .generate(&req, &mut |_| panic!("unavailable draft emitted tokens"))
            .unwrap_err();
        json!({"requested":"block_draft","actual":"refused","reason":reason.to_string()})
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
    json!({"status":"cancelled","done_events":done,"recovered":run(provider,&recovered,false).0})
}

pub(super) fn generation(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let mode = if provider.block_draft.is_some() {
        BLOCK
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
        if mode == BLOCK {
            let (target, draft, rows) = events.committed.unwrap();
            assert_eq!(target, draft);
            let committed = (selected["prompt_tokens"].as_i64().unwrap()
                + selected["generated_tokens"].as_i64().unwrap())
                as i32;
            assert!((committed - 1..=committed).contains(&target));
            assert_eq!(rows, draft.min(g::SLIDING_WINDOW as i32 - 1));
            let proposed = selected["proposed_tokens"].as_u64().unwrap();
            let accepted = selected["accepted_tokens"].as_u64().unwrap();
            if proposed > accepted {
                rejected = Some((proposed, accepted, target, draft, rows));
            }
        }
        greedy.push(json!({"case":case,"baseline":baseline,"selected":selected}));
    }
    let sampled = sampled(provider, proof, mode);
    let (prefix, restored) = prefix(provider, proof, mode);
    let rollback = if mode == BLOCK {
        let (proposed, accepted, target, draft, rows) = rejected.expect("no rejected draft");
        let (rt, rd) = restored.unwrap();
        json!({"proposed":proposed,"accepted":accepted,"rejected":proposed-accepted,"target_end":target,"draft_end":draft,
            "draft_rows":rows,"restored_target_end":rt,"restored_draft_end":rd})
    } else {
        Value::Null
    };
    let fallback = fallback(provider, proof, mode);
    let cancellation = cancel(provider, proof, mode);
    media_batch(provider, &proof.reference);
    let mut req = request(&proof.reference, "short");
    provider.clear_prefix_cache();
    let baseline = run(provider, &req, false).0;
    req.speculative = Some(mode);
    provider.clear_prefix_cache();
    let selected = run(provider, &req, false).0;
    json!({"greedy":greedy,"sampled":sampled,"prefix":prefix,"rollback":rollback,
        "cancellation":cancellation,"fallback":fallback,"speed":{"baseline":baseline,"selected":selected}})
}
