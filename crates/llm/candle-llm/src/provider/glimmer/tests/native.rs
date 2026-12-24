//! Ignored, controller-selected native proof bodies. The controller compares
//! the observed matrices independently and owns the device and memory guards.
use super::*;
use crate::glimmer_witness::{capture, update, Capture, DraftArithmetic};
use glimmer_native::{plain_reason, NativeProof};
use serde_json::json;

#[cfg(feature = "model-inference-proof")]
mod parity;

pub(super) enum Rows<'a> {
    Quant(&'a quant_native::NativeProof),
    Component(&'a NativeProof),
}

impl Rows<'_> {
    pub(super) fn record_inputs(
        &self,
        case: &Case,
        ids: &[u32],
        positions: &[u32],
        ranges: &[[usize; 2]],
    ) -> Result<(), String> {
        match self {
            Self::Quant(p) => p.record_inputs(case, ids, positions, ranges),
            Self::Component(p) => p.record_inputs(case, ids, positions, ranges),
        }
    }

    pub(super) fn write_rows(&self, case: &Case, key: &str, values: &[f32]) -> Result<(), String> {
        match self {
            Self::Quant(p) => p.write_rows(case, key, values),
            Self::Component(p) => {
                if p.request["build"] == "bf16"
                    && p.adapter_path.is_none()
                    && key.starts_with("tap")
                {
                    return Ok(());
                }
                let width = if key == "logits" {
                    g::VOCAB_SIZE
                } else {
                    g::HIDDEN_SIZE
                };
                p.write_f32(
                    &format!("target.{}.{key}.native.f32le", case.name),
                    [values.len() / width, width],
                    values,
                )
            }
        }
    }
}

fn write(proof: &NativeProof, name: &str, t: &Tensor) {
    assert!(t.device().is_cuda());
    let n = t.dim(0).unwrap();
    let values = sequence_logits::values(t).unwrap();
    proof
        .write_f32(name, [n, values.len() / n], &values)
        .unwrap();
}

/// The operands a draft capture keeps beside the ordinary planes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DraftInputs {
    Stock,
    /// The first two layers of the short case.
    Short,
    /// All five layers and the full context of every case (SW-7679).
    Full,
}

// The frozen independent tap fixture exercises a full block, a shortened
// final block and a rolled window. No reference activations enter the body.
fn draft_rows(
    proof: &NativeProof,
    draft: &crate::models::BlockDraft,
    target: &CausalLm,
    inputs: DraftInputs,
    prefix: &str,
    arm: DraftArithmetic,
) -> Vec<usize> {
    let mut counts = Vec::new();
    let root = proof.draft_reference_path.as_ref().unwrap();
    let device = target.device();
    for (name, end, t, anchor) in [
        ("short", 11usize, 16usize, 2391i32),
        ("budget", 37, 5, 51),
        ("window", 2060, 16, 200008),
    ] {
        if inputs == DraftInputs::Short && name != "short" {
            continue;
        }
        let cfg = draft.config();
        let kept = end.min(cfg.context_rows().unwrap());
        let start = end - kept;
        let mut taps = Vec::with_capacity(kept * cfg.tap_width());
        for p in start..end {
            for l in [1, 13, 25, 37, 49] {
                for f in 0..g::HIDDEN_SIZE {
                    let code = (17 * p + 31 * l + 13 * f + (p * f) % 97) % 257;
                    taps.push((code as f32 - 128.) / 128.);
                }
            }
        }
        let taps = Tensor::from_vec(taps, (1, kept, cfg.tap_width()), device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let mut ids = vec![cfg.mask_token_id as u32; t];
        ids[0] = anchor as u32;
        let embeddings = target
            .embed_raw(&Tensor::from_vec(ids, (1, t), device).unwrap())
            .unwrap();
        let mut ctx = draft.checked_context(start as i32).unwrap();
        let (block, observed) = capture(|| {
            update(|c| {
                c.draft = true;
                c.draft_same_input = inputs == DraftInputs::Short;
                c.draft_sensitivity = inputs == DraftInputs::Full;
                c.draft_arithmetic = arm;
            });
            draft.append_context(&mut ctx, &taps).unwrap();
            assert_eq!(ctx.next_position(), end as i32);
            draft.test_dflash2_block_rows(&ctx, &embeddings).unwrap()
        });
        assert_eq!(observed.draft_arithmetic_count, arm.count());
        counts.push(observed.draft_arithmetic_count);
        for (key, value) in observed.rows {
            write(proof, &format!("{prefix}{name}.{key}.f32le"), &value);
        }
        let raw = target.lm_head_raw(&block).unwrap();
        // Forced axes use only the pinned oracle IDs. The actual path
        // independently selects its own IDs, senders and scores.
        let filename = format!("{name}.candidate_ids.i32le");
        let bytes = std::fs::read(root.join(&filename)).unwrap();
        let n = t - 1;
        assert_eq!(bytes.len(), n * 16 * 4);
        let forced = bytes
            .chunks_exact(4)
            .map(|word| {
                let id = u32::from_le_bytes(word.try_into().unwrap());
                assert!((id as usize) < g::VOCAB_SIZE);
                id
            })
            .collect::<Vec<_>>();
        let forced = Tensor::from_vec(forced, (n, 16), device).unwrap();
        let (selector, scores, ids, senders, actual) = draft
            .selector_witness(&block, anchor, target, &forced)
            .unwrap();
        let host_ids = |a: &Tensor| {
            a.to_vec2::<u32>()
                .unwrap()
                .into_iter()
                .map(|r| r.into_iter().map(|id| id as i32).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let ids = host_ids(&ids);
        proof
            .write_axes(
                &format!("{prefix}{name}.actual_selector_axes.json"),
                &host_ids(&senders),
                &ids,
            )
            .unwrap();
        proof
            .write_i32(&format!("{prefix}{filename}"), [n, 16], &ids.concat())
            .unwrap();
        for (key, value) in [
            ("raw_embeddings", embeddings.squeeze(0).unwrap()),
            ("block_hidden", block),
            ("raw_logits", raw),
            ("selector_hidden", selector),
            ("selector_scores", scores),
            ("actual_selector_scores", actual),
        ] {
            write(proof, &format!("{prefix}{name}.{key}.f32le"), &value);
        }
    }
    counts
}

fn softmax_diagnostic(proof: &NativeProof) -> bool {
    proof.request["policy"] == "glimmer-adapter-native-softmax-gpu0-v1"
}

#[cfg(feature = "model-inference-proof")]
fn w8_window(proof: &NativeProof, provider: &LlamaProvider, adapted: bool) {
    use crate::glimmer_witness::w8_adapter;
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    assert_eq!(model.glimmer_mode(), GlimmerMode::CandleQ8W8A16);
    assert_eq!(provider.adapter_identity.is_some(), adapted);
    assert_eq!(
        provider.glimmer_residency().unwrap(),
        (
            core_llm::LayerResidency::Resident,
            core_llm::OffloadPolicy::Resident
        )
    );
    let case = proof.reference.case("window").unwrap();
    let req = case.request().unwrap();
    provider.validate(&req).unwrap();
    let prompt = g::Chat::for_request(&req)
        .unwrap()
        .encode(&req, &provider.tokenizer)
        .unwrap();
    let encoder = provider
        .glimmer_vision
        .as_ref()
        .unwrap()
        .get_glimmer()
        .unwrap();
    let arms: &[&str] = if adapted {
        &w8_adapter::ARMS
    } else {
        &["plain"]
    };
    for &arm in arms {
        w8_adapter::run(proof.output_dir(), arm, || {
            verify_rows(case, model, &encoder, &prompt, Some(Rows::Component(proof)))
        });
    }
}

fn target_rows(proof: &NativeProof, provider: &LlamaProvider, model: &CausalLm) {
    let tower = provider.glimmer_vision.as_ref().unwrap();
    for case in &proof.reference.cases {
        if softmax_diagnostic(proof) && !matches!(case.name.as_str(), "short" | "tool") {
            continue;
        }
        let req = case.request().unwrap();
        provider.validate(&req).unwrap();
        let prompt = g::Chat::for_request(&req)
            .unwrap()
            .encode(&req, &provider.tokenizer)
            .unwrap();
        let _guard = provider
            .offload_policy
            .is_sequential()
            .then(|| tower.release_guard(model.device()));
        let encoder = tower.get_glimmer().unwrap();
        #[cfg(feature = "model-inference-proof")]
        if softmax_diagnostic(proof) {
            super::softmax::run(proof.output_dir(), case, || {
                verify_rows(case, model, &encoder, &prompt, Some(Rows::Component(proof)))
            });
            continue;
        }
        let (_, observed) = capture(|| {
            update(|c| c.peft = proof.adapter_path.is_some() && case.name == "short");
            verify_rows(case, model, &encoder, &prompt, Some(Rows::Component(proof)));
        });
        for (name, tensor) in observed.rows {
            write(proof, &name, &tensor);
        }
    }
}

fn selected(draft: bool) -> core_llm::Speculative {
    if draft {
        core_llm::Speculative::proposer(SpeculativeProposer::BlockDraft, 3)
    } else {
        core_llm::Speculative::Off
    }
}

#[test]
fn glimmer_mixed_batch_unavailable_requires_the_resolved_candle_reason_and_off_steps() {
    let caps = descriptor_for(&config(), &Device::Cpu).capabilities;
    let expected = core_llm::resolve_speculative(selected(true), &caps);
    assert_eq!(expected.plan, SpeculativePlan::Off);
    let reason = expected.fallback.unwrap();
    assert!(reason.contains("block_draft"));
    let off = core_llm::DecodeReport {
        target_forwards: 4,
        verify_steps: 3,
        ..Default::default()
    };
    let mut actual = off.clone();
    actual.fallbacks.push(format!("unrelated: {reason}"));
    assert!(plain_reason(&actual, &off, &reason).is_none());
    actual.fallbacks = vec![reason.clone()];
    assert_eq!(plain_reason(&actual, &off, &reason), Some(reason.as_str()));
    actual.proposer = ProposerKind::PromptLookup;
    assert!(plain_reason(&actual, &off, &reason).is_none());
    actual.proposer = ProposerKind::None;
    actual.verify_steps = 0;
    assert!(plain_reason(&actual, &off, &reason).is_none());
    actual.verify_steps = off.verify_steps;
    actual.target_forwards += 1;
    assert!(plain_reason(&actual, &off, &reason).is_none());
}

fn check_stream(out: &TextLlmOutput, stream: &[CoreEvent]) {
    assert!(
        matches!(stream.last(), Some(CoreEvent::Done { usage, finish_reason: CoreFinish::Stop }) if *usage == out.usage)
    );
    let mut channels = [String::new(), String::new(), String::new()];
    for (i, event) in stream[..stream.len() - 1].iter().enumerate() {
        let CoreEvent::Token {
            channel,
            text,
            index,
            ..
        } = event
        else {
            panic!("premature Done")
        };
        assert_eq!(i, *index);
        channels[match channel {
            Channel::Content => 0,
            Channel::Thinking => 1,
            Channel::Commentary => 2,
        }]
        .push_str(text);
    }
    assert_eq!(channels[0], out.text);
    assert_eq!(channels[1], out.thinking.as_deref().unwrap_or_default());
    assert_eq!(channels[2], out.commentary.as_deref().unwrap_or_default());
    assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
    assert!(!out.text.trim().is_empty() && !out.assistant_messages.is_empty());
}

/// Keep the same lane order, padding and reductions when testing whether
/// adding the explicit single changes any Off lane. Across B=3 and B=1
/// even greedy CUDA reductions can flip a near-tie (decode/batch.rs).
/// Glimmer always reasons and applies the schema only to the final answer.
fn check_off_lane(
    mixed: (&TextLlmOutput, &[CoreEvent]),
    plain: (&TextLlmOutput, &[CoreEvent]),
    single: &TextLlmOutput,
) {
    assert_eq!(mixed, plain, "matched Off wave changed");
    let out = mixed.0;
    assert_eq!(out.usage.prompt_tokens, single.usage.prompt_tokens);
    assert_eq!(out.commentary, single.commentary);
    assert_eq!(out.tool_calls, single.tool_calls);
    assert!(out.usage.generated_tokens > 1 && single.usage.generated_tokens > 1);
    // The schema permits insignificant whitespace across batch sizes.
    for answer in [&out.text, &single.text] {
        assert_eq!(
            serde_json::from_str::<Value>(answer).unwrap(),
            json!({"value":"OK"})
        );
    }
}

#[test]
fn glimmer_mixed_batch_compares_reasoning_at_matched_shape() {
    // The same constrained answer after different valid reasoning lengths.
    let lane = |reason: &str, generated_tokens, text: &str| {
        let usage = Usage {
            prompt_tokens: 210,
            generated_tokens,
        };
        let output = TextLlmOutput {
            text: text.into(),
            thinking: Some(reason.into()),
            assistant_messages: vec![
                Message::assistant("").with_thinking(reason),
                Message::assistant(text),
            ],
            usage,
            finish_reason: Some(CoreFinish::Stop),
            ..Default::default()
        };
        let stream = vec![
            CoreEvent::Token {
                id: 1,
                text: reason.into(),
                index: 0,
                channel: Channel::Thinking,
            },
            CoreEvent::Token {
                id: 2,
                text: text.into(),
                index: 1,
                channel: Channel::Content,
            },
            CoreEvent::Done {
                usage,
                finish_reason: CoreFinish::Stop,
            },
        ];
        check_stream(&output, &stream);
        (output, stream)
    };
    let (batch, events) = lane("So", 71, r#"{"value": "OK"}"#);
    let (single, other) = lane("Probably", 69, r#"{"value":"OK"}"#);
    let mixed = (&batch, events.as_slice());
    check_off_lane(mixed, mixed, &single);
    let rejects = |plain, cold: &TextLlmOutput| {
        std::panic::catch_unwind(|| check_off_lane(mixed, plain, cold)).is_err()
    };
    assert!(rejects((&single, &other), &single));
    assert!(rejects((&batch, &other), &single));
    let (formatted, stream) = lane("So", 71, r#"{"value":"OK"}"#);
    assert!(rejects((&formatted, &stream), &single));
    for wrong in [r#"{"value": "NO"}"#, r#"{"value": "OK""#] {
        let mut changed = single.clone();
        changed.text = wrong.into();
        assert!(rejects(mixed, &changed));
    }
    let mut changed = single.clone();
    changed.usage.prompt_tokens += 1;
    assert!(rejects(mixed, &changed));
}

/// The media lanes use the published schema instruction for a deterministic
/// multi-token comparison. The original open-ended media checks run separately.
/// Only the explicit proposer uses single decoding inside the ordinary batch.
fn mixed_batch(provider: &LlamaProvider, proof: &NativeProof) -> Option<Value> {
    let mut requests = ["image", "video", "schema", "short"]
        .map(|name| request(proof.reference.case(name).unwrap()));
    let schema = requests[2].clone();
    for req in &mut requests[..2] {
        req.messages[0].content[1] = schema.messages[0].content[0].clone();
        req.constraint.clone_from(&schema.constraint);
    }
    requests[3].speculative = Some(selected(true));
    // Only the first three requests are eligible for a Glimmer batch.
    let mut plain_streams = [Vec::new(), Vec::new(), Vec::new()];
    provider.clear_prefix_cache();
    let (plain, wave) = capture(|| {
        provider.generate_batch_with_execution_report(&requests[..3], &mut |i, e| {
            plain_streams[i].push(e)
        })
    });
    assert_eq!(plain.len(), 3);
    assert_eq!(wave.batch.len(), 3);
    let mut streams = requests.each_ref().map(|_| Vec::new());
    provider.clear_prefix_cache();
    let (rows, explicit) = capture(|| {
        provider
            .generate_batch_with_execution_report(&requests, &mut |i, event| streams[i].push(event))
    });
    assert_eq!(rows.len(), requests.len());
    assert_eq!(explicit.batch, wave.batch);
    let adapter = provider
        .adapter_identity
        .as_ref()
        .map(|id| id.adapter_digest.as_str());
    let mut unavailable = None;
    for (i, ((row, mut req), stream)) in rows.into_iter().zip(requests).zip(streams).enumerate() {
        let row = row.unwrap();
        let requested = req.speculative.unwrap() == selected(true);
        assert_eq!(requested, i == 3);
        let draft = requested && provider.block_draft.is_some();
        req.speculative = Some(selected(draft));
        provider.clear_prefix_cache();
        let mut events = Vec::new();
        let (single, seen) = capture(|| {
            provider
                .generate_with_execution_report(&req, &mut |e| events.push(e))
                .unwrap()
        });
        for execution in [&row.execution, &single.execution] {
            let identity = execution.resolved().expect("measured lane execution");
            assert_eq!(identity.adapter_digest.as_deref(), adapter);
        }
        let out = row.output;
        let cold = single.output;
        check_stream(&out, &stream);
        check_stream(&cold, &events);
        assert_eq!(seen.adapter_key.as_deref(), adapter);
        assert_eq!(seen.prompt.len(), cold.usage.prompt_tokens as usize);
        assert_eq!(seen.tokens.len(), cold.usage.generated_tokens as usize);
        let report = out.decode.as_ref().unwrap();
        let control = cold.decode.as_ref().unwrap();
        assert_eq!(report.proposer, control.proposer);
        assert_eq!(report.draft_tokens, control.draft_tokens);
        assert_eq!(report.draft, control.draft);
        assert_eq!(
            (report.prefix_hit_tokens, control.prefix_hit_tokens),
            (0, 0)
        );
        assert!(
            report.target_forwards > 0
                && report.tree_verify.is_none()
                && report.speculative_demoted_at.is_none()
        );
        if !requested {
            assert_eq!(report.path, "batched");
            assert_eq!(report.kv_cache, "static");
            assert!(report.fallbacks.is_empty());
            assert_eq!(report.proposer, ProposerKind::None);
            assert!(report.draft_tokens.is_none() && report.draft.is_none());
            assert_eq!(
                (
                    report.proposed_tokens,
                    report.accepted_tokens,
                    report.replay_forwards
                ),
                (0, 0, 0)
            );
            let plain = plain[i].as_ref().unwrap();
            assert_eq!(
                plain
                    .execution
                    .resolved()
                    .unwrap()
                    .adapter_digest
                    .as_deref(),
                adapter
            );
            let (prompt, tokens) = &wave.batch[i];
            assert_eq!(prompt, &seen.prompt);
            assert_eq!(tokens.len(), out.usage.generated_tokens as usize);
            check_off_lane((&out, &stream), (&plain.output, &plain_streams[i]), &cold);
            continue;
        }
        // Explicit BlockDraft always goes through a single decode.
        assert_eq!(stream, events);
        assert_eq!(out.usage, cold.usage);
        assert_eq!(out.assistant_messages, cold.assistant_messages);
        assert_eq!(out.text, cold.text);
        assert_eq!(out.thinking, cold.thinking);
        assert_eq!(out.commentary, cold.commentary);
        assert_eq!(out.tool_calls, cold.tool_calls);
        assert_eq!(report.path, control.path);
        assert_ne!(report.path, "batched");
        assert_eq!(seen.prompt, explicit.prompt);
        assert_eq!(seen.prefix_key, explicit.prefix_key);
        assert_eq!(seen.adapter_key, explicit.adapter_key);
        assert_eq!(seen.tokens, explicit.tokens);
        if draft {
            assert_eq!(report.proposer, ProposerKind::BlockDraft);
            assert_eq!(report.draft_tokens, Some(3));
            assert!(
                report.draft.is_some()
                    && explicit.draft_forwards > 0
                    && report.proposed_tokens > 0
                    && report.verify_steps > 0
            );
        } else {
            assert_eq!((seen.draft_forwards, explicit.draft_forwards), (0, 0));
            let expected =
                core_llm::resolve_speculative(selected(true), &provider.descriptor.capabilities);
            assert_eq!(expected.plan, SpeculativePlan::Off);
            let reason = plain_reason(report, control, expected.fallback.as_deref().unwrap())
                .expect("missing attributed plain block_draft fallback");
            unavailable = Some(
                json!({"requested":"block_draft","actual":report.proposer.label(),"reason":reason}),
            );
        }
    }
    println!("Glimmer mixed batch matched cold Off wave for image/video/schema and single explicit block_draft");
    unavailable
}

fn generate(provider: &LlamaProvider, req: &TextLlmRequest, draft: bool) -> (Value, Capture) {
    let mut req = req.clone();
    req.speculative = Some(selected(draft));
    let mut done = 0;
    provider.synchronize_before_release().unwrap();
    let start = std::time::Instant::now();
    let (output, seen) = capture(|| {
        update(|c| c.sampled = req.sampling.temperature > 0.);
        provider
            .generate(&req, &mut |event| {
                if matches!(event, CoreEvent::Done { .. }) {
                    done += 1;
                }
            })
            .unwrap()
    });
    provider.synchronize_before_release().unwrap();
    let elapsed = start.elapsed().as_nanos() as u64;
    let report = output.decode.unwrap();
    assert_eq!(
        report.proposer,
        if draft {
            ProposerKind::BlockDraft
        } else {
            ProposerKind::None
        }
    );
    let requested_depth = match req.speculative.unwrap() {
        core_llm::Speculative::Proposer {
            proposer: SpeculativeProposer::BlockDraft,
            depth,
        } => Some(depth),
        core_llm::Speculative::Off => None,
        _ => panic!("unexpected native proof proposer"),
    };
    let requested_verify = match req.speculative_verify {
        core_llm::SpeculativeVerify::Linear => "linear",
        core_llm::SpeculativeVerify::Tree { .. } => "tree",
    };
    assert_eq!(
        seen.adapter_key.as_deref(),
        provider
            .adapter_identity
            .as_ref()
            .map(|id| id.adapter_digest.as_str())
    );
    assert_eq!(report.draft.is_some(), draft);
    assert_eq!(report.draft_tokens, requested_depth);
    assert!(report.tree_verify.is_none() && report.speculative_demoted_at.is_none());
    assert_eq!(seen.prompt.len(), output.usage.prompt_tokens as usize);
    if draft {
        assert_eq!(seen.projected_tiles, 1);
        assert!(report.proposed_tokens > 0 && report.verify_steps > 0 && seen.draft_forwards > 0);
    }
    assert_eq!(seen.tokens.len(), output.usage.generated_tokens as usize);
    assert_eq!(done, 1);
    let finish = match output.finish_reason.unwrap() {
        CoreFinish::Stop => "stop",
        CoreFinish::Length => "length",
        other => panic!("unexpected finish: {other:?}"),
    };
    let tools = output
        .tool_calls
        .iter()
        .map(|call| json!({"name":call.name,"arguments":call.arguments}))
        .collect::<Vec<_>>();
    (
        json!({"token_ids":seen.tokens,"text":output.text,"finish_reason":finish,"done_events":done,
        "prompt_tokens":output.usage.prompt_tokens,"generated_tokens":output.usage.generated_tokens,
        "prompt_token_ids":seen.prompt, "adapter_digest":seen.adapter_key,
        "requested_depth":requested_depth, "effective_depth":report.draft_tokens,
        "requested_verify":requested_verify,"effective_verify": if report.tree_verify.is_some(){"tree"}else{"linear"},
        "draft_format":report.draft.as_ref().map(|d|&d.format), "draft_precision":report.draft.as_ref().map(|d|&d.precision),
        "draft_forwards":seen.draft_forwards, "demoted_at":report.speculative_demoted_at,
        "target_forwards":report.target_forwards,"elapsed_ns":elapsed,"proposer":report.proposer.label(),
        "proposed_tokens":report.proposed_tokens,"accepted_tokens":report.accepted_tokens,
        "verify_steps":report.verify_steps,"prefix_hit_tokens":report.prefix_hit_tokens,
        "fallbacks":report.fallbacks,"tool_calls":tools}),
        seen,
    )
}

fn paired(provider: &LlamaProvider, req: &TextLlmRequest, draft: bool) -> (Value, Value, Capture) {
    provider.clear_prefix_cache();
    let (baseline, _) = generate(provider, req, false);
    provider.clear_prefix_cache();
    let (selected, observed) = generate(provider, req, draft);
    (baseline, selected, observed)
}

// Compare the selected engine's actual decision rows against ordinary
// single-token decoding conditioned on exactly the same sampled history.
fn sampled(provider: &LlamaProvider, model: &CausalLm, proof: &NativeProof, short: &Case) -> Value {
    let mut req = request(short);
    req.max_new_tokens = 64;
    req.prefix_checkpoints = Some(core_llm::PrefixCheckpointPolicy::off());
    req.sampling = core_llm::Sampling {
        temperature: 1.,
        top_k: 64,
        top_p: 0.95,
        ..Default::default()
    };
    let (baseline, selected, observed) = paired(provider, &req, provider.block_draft.is_some());
    let prompt = &observed.prompt;
    let n = observed.tokens.len();
    assert!(n > 0);
    let mut cache = model
        .new_static_cache(prompt.len() + req.max_new_tokens as usize)
        .unwrap();
    let split = core_llm::prefix::render_prefix_boundary(
        &g::Chat::for_request(&req).unwrap(),
        &provider.tokenizer,
        &req.messages,
        &req,
        prompt,
        None,
    )
    .unwrap();
    model
        .forward_step(&mut cache, StepRequest::last(&prompt[..split]).as_prefill())
        .unwrap();
    let mut history = prompt.clone();
    let mut values = Vec::with_capacity(n * g::VOCAB_SIZE);
    let mut baseline_rows = Vec::with_capacity(n);
    for (i, &token) in observed.tokens.iter().enumerate() {
        let request = if i == 0 {
            StepRequest::last(&history[split..]).as_prefill()
        } else {
            StepRequest::last(&history[history.len() - 1..])
        };
        let step = model.forward_step(&mut cache, request).unwrap();
        assert_eq!(cache.offset() as usize, history.len());
        let row = sequence_logits::values(&step.logits).unwrap();
        baseline_rows.push(crate::glimmer_witness::decision(
            &row,
            token,
            &history,
            prompt.len(),
            &req.sampling,
            "ordinary_replay",
        ));
        values.extend(row);
        history.push(token);
    }
    proof
        .write_f32("sampled.baseline.f32le", [n, g::VOCAB_SIZE], &values)
        .unwrap();
    // The reply stream can stop inside an accepted block. Keep only rows
    // that predicted emitted IDs, in exact emission order.
    proof
        .write_f32(
            "sampled.selected.f32le",
            [n, g::VOCAB_SIZE],
            &observed.decisions[..n * g::VOCAB_SIZE],
        )
        .unwrap();
    // Keep the request's shortest round-tripping f32 spelling for JSON
    // instead of widening the top-p threshold to an unrelated f64 literal.
    let policy = req.sampling;
    let top_p = policy.top_p.to_string().parse::<f64>().unwrap();
    json!({"baseline":baseline,"selected":selected,"policy":{
        "temperature":policy.temperature,"top_k":policy.top_k,"top_p":top_p,
        "presence_penalty":policy.presence_penalty,"presence_penalty_generated_only":policy.presence_penalty_generated_only,
        "repetition_penalty":policy.repetition_penalty,"repetition_context":policy.repetition_context
    },
        "prompt_token_ids":prompt,"committed_token_ids":observed.tokens,"rows":n,
        "distribution_path":if provider.block_draft.is_some() {"actual_verify"} else {"actual_ordinary"},
        "decision_rows":&observed.decision_rows[..n],"baseline_rows":baseline_rows})
}

fn generation(proof: &NativeProof, provider: &LlamaProvider, model: &CausalLm) -> Value {
    let draft = provider.block_draft.is_some();
    let case = |name| proof.reference.case(name).unwrap();
    let mut greedy = Vec::new();
    let mut rollback = Value::Null;
    for name in ["short", "image", "video", "tool", "schema", "long"] {
        let mut req = request(case(name));
        if name == "tool" {
            req.messages.truncate(1);
        }
        let (baseline, selected, observed) = paired(provider, &req, draft);
        assert_eq!(baseline["token_ids"], selected["token_ids"], "{name}");
        if name == "tool" {
            assert!(!selected["tool_calls"].as_array().unwrap().is_empty());
        }
        if name == "schema" {
            let _: Value = serde_json::from_str(selected["text"].as_str().unwrap()).unwrap();
        }
        let proposed = selected["proposed_tokens"].as_u64().unwrap();
        let accepted = selected["accepted_tokens"].as_u64().unwrap();
        if draft && proposed > accepted {
            let rejected_step = observed.rejected_step.expect("actual rejection");
            let (target_end, draft_end, draft_rows) =
                observed.settled.expect("final cache positions");
            // A terminal token in the middle of the last accepted block rolls
            // back that entire step and drops the proposer. Use a run that
            // finished with its whole final step committed for the final witness.
            if target_end == draft_end {
                let end = observed.prompt.len() + observed.tokens.len();
                assert!((end - 1..=end).contains(&(target_end as usize)));
                assert!(observed.tokens.starts_with(&observed.cached_ids));
                assert_eq!(
                    observed.cached_ids.len() + observed.prompt.len(),
                    target_end as usize
                );
                rollback = json!({"case":name,"proposed":proposed,"accepted":accepted,"rejected":proposed-accepted,
                    "target_end":target_end,"draft_end":draft_end,"draft_rows":draft_rows,
                    "rejected_step":rejected_step,"cached_generated_ids":observed.cached_ids});
            }
        }
        greedy.push(json!({"case":name,"baseline":baseline,"selected":selected}));
    }
    let sampled = sampled(provider, model, proof, case("short"));
    provider.clear_prefix_cache();
    let req = request(case("image"));
    let (cold, original) = generate(provider, &req, draft);
    let (warm, restored) = generate(provider, &req, draft);
    assert!(warm["prefix_hit_tokens"].as_u64().unwrap() > 0);
    if draft {
        assert!(!rollback.is_null(), "no rejected proposal");
        assert_eq!(restored.restored.0, restored.restored.1);
        assert_eq!(
            restored.restored.0 as u64,
            warm["prefix_hit_tokens"].as_u64().unwrap()
        );
        rollback["restored_target_end"] = json!(restored.restored.0);
        rollback["restored_draft_end"] = json!(restored.restored.1);
        rollback["restored_draft_rows"] = json!(restored.restored.2);
    }
    let active = &restored.adapter_key;
    let other = active.is_none().then(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/peft/bf16");
        core_llm::adapter::canonical_adapter_digest(
            &core_llm::sha256_file_hex(&dir.join("adapter_config.json")).unwrap(),
            &core_llm::sha256_file_hex(&dir.join("adapter_model.safetensors")).unwrap(),
        )
        .unwrap()
    });
    let foreign_hit = provider.prefix_cache().peek_reused_for_adapter(
        other.as_deref(),
        &restored.prefix_key,
        false,
    );
    assert_eq!(foreign_hit, 0);
    let foreign_run = || {
        core_llm::template::with_template_clock(1788307200 + 86400, || {
            generate(provider, &req, draft)
        })
    };
    let (foreign, changed) = foreign_run();
    let bound = changed
        .prefix_key
        .iter()
        .zip(&restored.prefix_key)
        .take_while(|(a, b)| a == b)
        .count();
    assert!(bound < changed.prefix_key.len());
    use sha2::{Digest, Sha256};
    let mut sha = Sha256::new();
    for id in &changed.prefix_key {
        sha.update(id.to_le_bytes());
    }
    let identity = format!("sha256:{:x}", sha.finalize());
    provider.clear_prefix_cache();
    let (foreign_fresh, changed_fresh) = foreign_run();
    provider.clear_prefix_cache();
    let (fresh, reset) = generate(provider, &req, draft);
    assert_eq!(fresh["token_ids"], warm["token_ids"]);
    assert_eq!(foreign["token_ids"], foreign_fresh["token_ids"]);
    let prefix = json!({"case":"image","cold":cold,"warm":warm,"fresh":fresh,"foreign":foreign,"foreign_fresh":foreign_fresh,
        "cold_key":original.prefix_key,"warm_key":restored.prefix_key,"fresh_key":reset.prefix_key,
        "foreign_key":changed.prefix_key,"foreign_fresh_key":changed_fresh.prefix_key,
        "active_adapter_key":active,"foreign_adapter_key":other,"foreign_adapter_hit_tokens":foreign_hit,
        "foreign_identity":identity,"foreign_max_hit_tokens":bound});

    let mut cancel = request(case("short"));
    cancel.speculative = Some(selected(draft));
    cancel.messages = vec![Message::user(
        "Write the numbers one through one hundred, one per line.",
    )];
    let mut done = 0;
    let result = provider.generate_with_execution_report(&cancel, &mut |event| match event {
        CoreEvent::Token { .. } => cancel.cancel.cancel(),
        CoreEvent::Done { .. } => done += 1,
    });
    assert!(matches!(result, Err(CoreError::Canceled)));
    let short = request(case("short"));
    let recovered = generate(provider, &short, draft).0;
    provider.clear_prefix_cache();
    let recovered_fresh = generate(provider, &short, draft).0;
    assert_eq!(recovered["token_ids"], recovered_fresh["token_ids"]);
    let cancellation = json!({"status":"cancelled","done_events":done,"recovered":recovered,"recovered_fresh":recovered_fresh});
    let unavailable = mixed_batch(provider, proof);
    let fallback = if draft {
        let mut refused = short.clone();
        refused.speculative = Some(selected(true));
        refused.speculative_verify = core_llm::SpeculativeVerify::Tree { max_rows: 3 };
        match provider.generate(&refused, &mut |_| {}) {
            Err(e @ CoreError::InvalidRequest(_)) | Err(e @ CoreError::Unsupported(_)) => {
                assert!(e.to_string().contains("tree"), "{e}");
                json!({"requested":"tree","actual":"refused","reason":e.to_string()})
            }
            Ok(out) => {
                let report = out.decode.unwrap();
                let reason = report
                    .fallbacks
                    .iter()
                    .find(|s| s.contains("tree"))
                    .unwrap();
                assert_eq!(report.proposer, ProposerKind::BlockDraft);
                assert!(report.tree_verify.is_none());
                assert!(report.proposed_tokens > 0 && report.verify_steps > 0);
                json!({"requested":"tree","actual":"linear","reason":reason})
            }
            Err(e) => panic!("unexpected fallback: {e}"),
        }
    } else {
        unavailable.expect("missing explicit block_draft control")
    };
    let (baseline, selected, _) = paired(provider, &short, draft);
    json!({"greedy":greedy,"sampled":sampled,"prefix":prefix,"rollback":rollback,"cancellation":cancellation,
        "fallback":fallback,"speed":{"baseline":baseline,"selected":selected}})
}

pub(super) fn run(selection: &str) {
    core_llm::template::with_template_clock(1788307200, || {
        let proof = NativeProof::load("candle-cuda", selection).unwrap();
        let req = &proof.request;
        assert!(!softmax_diagnostic(&proof) || cfg!(feature = "model-inference-proof"));
        if softmax_diagnostic(&proof) {
            assert!(proof.adapter_path.is_some() && proof.draft_path.is_none());
            assert_eq!(req["build"], "bf16");
            assert_eq!(req["mode"], "native-bf16kv");
            assert_eq!(req["layer_residency"], "resident");
            assert_eq!(req["offload_policy"], "resident");
        }
        let same_input_diagnostic = proof.plan.get("nvfp4_draft_same_input").is_some();
        let arithmetic_diagnostic = proof.plan.get("nvfp4_draft_arithmetic").is_some();
        let sensitivity_diagnostic = proof.plan.get("draft_sensitivity").is_some();
        let body_diagnostic = proof.plan.get("nvfp4_draft_body_components").is_some();
        let components_diagnostic = proof.plan.get("nvfp4_draft_components").is_some();
        let parity_diagnostic = proof.plan.get("nvfp4_draft_parity").is_some()
            || proof.plan.get("w8a16_draft_parity").is_some()
            || components_diagnostic;
        assert!(!parity_diagnostic || !softmax_diagnostic(&proof));
        assert!(!body_diagnostic || (!parity_diagnostic && !softmax_diagnostic(&proof)));
        #[cfg(not(feature = "model-inference-proof"))]
        assert!(
            !parity_diagnostic
                && !body_diagnostic
                && !same_input_diagnostic
                && !arithmetic_diagnostic
                && !sensitivity_diagnostic
        );
        if sensitivity_diagnostic {
            assert!(
                !parity_diagnostic
                    && !body_diagnostic
                    && !same_input_diagnostic
                    && !arithmetic_diagnostic
                    && !softmax_diagnostic(&proof)
            );
            let tier = req["draft_tier"].as_str().unwrap();
            let mode = match tier {
                "bf16" => "native-bf16kv",
                "nvfp4" => "mixed-nvfp4kv",
                _ => panic!("unexpected draft sensitivity tier"),
            };
            assert_eq!(selection, "glimmer-draft-native");
            assert_eq!((&req["build"], &req["mode"]), (&json!(tier), &json!(mode)));
            let policy = req["policy"].as_str().unwrap();
            assert!([0, 1].iter().any(|card| {
                policy == format!("glimmer-draft-native-{tier}-sensitivity-gpu{card}-v1")
            }));
            assert_eq!(req["layer_residency"], "resident");
            assert_eq!(req["offload_policy"], "resident");
            assert!(proof.draft_path.is_some() && proof.adapter_path.is_none());
            assert_eq!(
                proof.plan["draft_sensitivity"],
                json!({"draft":tier,"mode":mode,"cases":["short","budget","window"],"layers":[0,1,2,3,4],
                    "seeds":[1,2,3,4,5,6,7,8],"native_arms":["stock","workspace","restored"],
                    "raw_bytes":640usize << 20,"extra_bytes":1usize << 30})
            );
        }
        if arithmetic_diagnostic {
            assert!(
                !parity_diagnostic
                    && !body_diagnostic
                    && !same_input_diagnostic
                    && !softmax_diagnostic(&proof)
            );
            assert_eq!(selection, "glimmer-draft-native");
            assert_eq!(req["build"], "nvfp4");
            assert_eq!(req["mode"], "mixed-nvfp4kv");
            assert_eq!(
                req["policy"],
                "glimmer-draft-native-nvfp4-arithmetic-gpu1-v1"
            );
            assert_eq!(req["draft_tier"], "nvfp4");
            assert_eq!(req["layer_residency"], "resident");
            assert_eq!(req["offload_policy"], "resident");
            assert!(proof.draft_path.is_some() && proof.adapter_path.is_none());
            assert_eq!(
                proof.plan["nvfp4_draft_arithmetic"],
                json!({"mode":"mixed-nvfp4kv","cases":["short","budget","window"],
                    "arms":["stock","dense","packed","attention"],"raw_bytes":256usize << 20,
                    "extra_bytes":1usize << 30,
                    "stock_digest":"4b3c6d44b402b473d35249f658d5db227689cf04b8975507fda2f9e4412ec7cf"})
            );
        }
        if body_diagnostic {
            assert_eq!(selection, "glimmer-draft-native");
            assert_eq!(req["build"], "nvfp4");
            assert_eq!(req["mode"], "mixed-nvfp4kv");
            assert_eq!(
                req["policy"],
                "glimmer-draft-native-nvfp4-body-components-gpu1-v1"
            );
            assert!(proof.draft_path.is_some() && proof.adapter_path.is_none());
            assert_eq!(
                proof.plan["nvfp4_draft_body_components"],
                json!({"mode":"mixed-nvfp4kv","cases":["short","budget","window"],"raw_bytes":64usize << 20})
            );
        }
        if same_input_diagnostic {
            assert!(!parity_diagnostic && !body_diagnostic && !softmax_diagnostic(&proof));
            assert_eq!(selection, "glimmer-draft-native");
            assert_eq!(req["build"], "nvfp4");
            assert_eq!(req["mode"], "mixed-nvfp4kv");
            assert_eq!(
                req["policy"],
                "glimmer-draft-native-nvfp4-same-input-gpu1-v1"
            );
            assert!(proof.draft_path.is_some() && proof.adapter_path.is_none());
            assert_eq!(
                proof.plan["nvfp4_draft_same_input"],
                json!({"mode":"mixed-nvfp4kv","case":"short","context_rows":11,"block_rows":16,"layers":[0,1],"raw_bytes":64usize << 20})
            );
        }
        if parity_diagnostic {
            assert_eq!(selection, "glimmer-draft-native");
            #[cfg(feature = "model-inference-proof")]
            parity::validate(&proof);
        }
        let mut modes = native_modes().to_vec();
        modes.push(("bf16", "native-bf16kv", GlimmerMode::Bf16, "native"));
        let (_, _, requested, _) = modes
            .iter()
            .copied()
            .find(|(build, mode, _, _)| req["build"] == *build && req["mode"] == *mode)
            .unwrap();
        let mut spec =
            LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(&proof.model_path));
        spec.layer_residency = match req["layer_residency"].as_str() {
            Some("resident") => core_llm::LayerResidency::Resident,
            Some("sequential") => core_llm::LayerResidency::Sequential,
            _ => panic!("unexpected layer policy"),
        };
        spec.offload_policy = match req["offload_policy"].as_str() {
            Some("resident") => core_llm::OffloadPolicy::Resident,
            Some("sequential") => core_llm::OffloadPolicy::Sequential,
            _ => panic!("unexpected offload policy"),
        };
        spec.prefix_cache_bytes = Some(1 << 30);
        let window = req["policy"] == "glimmer-adapter-native-w8a16-window-gpu0-v1";
        assert_eq!(window, proof.plan.get("w8a16_adapter_window").is_some());
        if window {
            assert_eq!(selection, "glimmer-adapter-native");
            assert_eq!(req["adapter_origin"], "bf16");
            assert!(
                !softmax_diagnostic(&proof)
                    && !parity_diagnostic
                    && !same_input_diagnostic
                    && !arithmetic_diagnostic
                    && !body_diagnostic
            );
            assert!(
                cfg!(feature = "model-inference-proof")
                    && proof.draft_path.is_none()
                    && proof.adapter_path.is_some()
            );
            assert_eq!(requested, GlimmerMode::CandleQ8W8A16);
            assert_eq!(
                proof.plan["w8a16_adapter_window"],
                json!({"case":"window","rows":2367,"raw_bytes":416usize<<20,"extra_bytes":512usize<<20})
            );
        }
        #[cfg(feature = "model-inference-proof")]
        let plain = window.then(|| spec.clone());
        if let Some(dir) = &proof.adapter_path {
            spec = spec.with_adapter(dir.to_str().unwrap());
        }
        if let Some(dir) = &proof.draft_path {
            spec = spec.with_block_draft(dir.to_str().unwrap());
        }
        let visibility = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
        let policy = &proof.plan["policy"];
        assert_eq!(policy["cudaDeviceUuid"], visibility);
        let estimate = LlamaProvider::glimmer_load_memory_estimate(&spec, requested, true).unwrap();
        let host = estimate.host_required_bytes;
        let device = estimate.device_required_bytes.unwrap();
        #[cfg(feature = "model-inference-proof")]
        let extra = if window {
            512u64 << 20
        } else if parity_diagnostic {
            crate::glimmer_parity::EXTRA_BYTES as u64
        } else if same_input_diagnostic {
            64u64 << 20
        } else if arithmetic_diagnostic || sensitivity_diagnostic {
            1u64 << 30
        } else {
            0
        };
        #[cfg(not(feature = "model-inference-proof"))]
        let extra = 0;
        assert!(
            host.checked_add(extra).unwrap() <= policy["childFootprintCapBytes"].as_u64().unwrap()
        );
        assert!(device.checked_add(extra).unwrap() <= policy["childGpuCapBytes"].as_u64().unwrap());
        #[cfg(feature = "model-inference-proof")]
        if let Some(plain) = plain {
            let before =
                LlamaProvider::glimmer_load_memory_estimate(&plain, requested, true).unwrap();
            assert!(
                before.host_required_bytes <= host
                    && before.device_required_bytes.unwrap() <= device
            );
            let provider = LlamaProvider::load_glimmer(&plain, requested).unwrap();
            w8_window(&proof, &provider, false);
            provider.synchronize_before_release().unwrap();
            provider.glimmer_base().unwrap().ensure_unchanged().unwrap();
        }
        let provider = LlamaProvider::load_glimmer(&spec, requested).unwrap();
        let Decoder::Causal(model) = &provider.model else {
            panic!("expected causal decoder")
        };
        let candle_core::DeviceLocation::Cuda { gpu_id } = model.device().location() else {
            panic!("expected CUDA")
        };
        assert_eq!(gpu_id, 0);
        assert_eq!(model.compute_dtype(), DType::BF16);
        let actual = provider.glimmer_mode().unwrap();
        assert_eq!(actual, requested);
        let (build, mode, _, activation) =
            modes.into_iter().find(|(_, _, m, _)| *m == actual).unwrap();
        let (layers, vision) = provider.glimmer_residency().unwrap();
        assert_eq!(
            (layers, vision),
            (spec.layer_residency, spec.offload_policy)
        );
        assert_eq!(
            provider.vision_encoder_loaded(),
            Some(!vision.is_sequential())
        );
        assert_eq!(
            provider.descriptor().capabilities.supports_lora_adapter,
            proof.adapter_path.is_some(),
            "loaded adapter capability differs under {layers:?} residency"
        );
        assert_eq!(
            provider
                .adapter_identity
                .as_ref()
                .map(|a| a.adapter_digest.as_str()),
            proof.request["adapter_digest"].as_str()
        );
        assert_eq!(
            provider.block_draft.is_some(),
            proof.draft_path.is_some(),
            "{:?}",
            provider.load_record.fallbacks
        );
        let base = provider.glimmer_base().unwrap();
        let mut arm_generation = None;
        let draft = provider.block_draft.as_ref().map(|b| {
            let id = b.model.glimmer_identity().unwrap();
            assert_eq!(id.target, base.variant());
            #[cfg(not(feature = "model-inference-proof"))]
            assert!(!sensitivity_diagnostic, "requires model-inference-proof");
            #[cfg(feature = "model-inference-proof")]
            if sensitivity_diagnostic {
                // The CUDA Q8 target binds a private 32 MiB cuBLAS workspace that its draft
                // inherits. Repeat this draft with that workspace alone, then without it.
                let handle = super::workspace::experiment(model, |arm| {
                    let (inputs, prefix) = match arm {
                        "stock" => (DraftInputs::Full, String::new()),
                        _ => (DraftInputs::Stock, format!("{arm}.")),
                    };
                    draft_rows(&proof, &b.model, model, inputs, &prefix, DraftArithmetic::Stock);
                });
                arm_generation = Some(json!({"accepted":false,"cases":["short","budget","window"],
                    "layers":[0,1,2,3,4],"native_arms":["stock","workspace","restored"],"handle":handle}));
            }
            if !parity_diagnostic && !sensitivity_diagnostic {
                let inputs = if same_input_diagnostic { DraftInputs::Short } else { DraftInputs::Stock };
                let stock = draft_rows(&proof, &b.model, model, inputs, "", DraftArithmetic::Stock);
                if arithmetic_diagnostic {
                    assert_eq!(id.tier, DraftTier::Nvfp4);
                    let digest = proof.draft_stock_digest().unwrap();
                    assert_eq!(digest, proof.plan["nvfp4_draft_arithmetic"]["stock_digest"].as_str().unwrap(),
                        "unmodified stock draft matrix digest changed; refusing arithmetic alternatives");
                    let mut arms = vec![json!({"arm":"stock","operator_counts":stock})];
                    for arm in [DraftArithmetic::Dense, DraftArithmetic::Packed, DraftArithmetic::Attention] {
                        let counts = draft_rows(&proof, &b.model, model, DraftInputs::Stock, &format!("{}.", arm.name()), arm);
                        arms.push(json!({"arm":arm.name(),"operator_counts":counts}));
                    }
                    arm_generation = Some(json!({"accepted":false,"cases":["short","budget","window"],
                        "stock_digest":digest,"arms":arms}));
                }
            }
            b.glimmer.as_ref().unwrap().ensure_unchanged().unwrap();
            id
        });
        let generation = if window {
            #[cfg(feature = "model-inference-proof")]
            w8_window(&proof, &provider, true);
            None
        } else if sensitivity_diagnostic {
            Some(arm_generation.expect("draft sensitivity executed all native arms"))
        } else if arithmetic_diagnostic {
            Some(arm_generation.expect("arithmetic diagnostic executed all arms"))
        } else if same_input_diagnostic {
            Some(json!({"accepted":false,"cases":["short"],"layers":[0,1]}))
        } else if body_diagnostic {
            Some(json!({"accepted":false,"cases":["short","budget","window"]}))
        } else if parity_diagnostic {
            #[cfg(feature = "model-inference-proof")]
            {
                Some(parity::run(&proof, &provider))
            }
            #[cfg(not(feature = "model-inference-proof"))]
            unreachable!("dedicated parity diagnostic requires model-inference-proof")
        } else {
            target_rows(&proof, &provider, model);
            (!softmax_diagnostic(&proof)).then(|| generation(&proof, &provider, model))
        };
        provider.synchronize_before_release().unwrap();
        base.ensure_unchanged().unwrap();
        let global = match model.new_step_cache().glimmer_packed_tier() {
            None => "bf16",
            Some(g::Tier::Int4) => "q4",
            Some(g::Tier::Nvfp4) => "nvfp4",
            _ => panic!("unexpected KV tier"),
        };
        let label = |staged| if staged { "sequential" } else { "resident" };
        let adapter = provider.adapter_identity.as_ref();
        let transfer_refusal = adapter.filter(|_| base.origin() != g::Tier::Bf16).map(|_| {
            let foreign = spec.clone().with_adapter(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../testdata/glimmer/peft/bf16"
            ));
            let err = admission::validated_adapter_for_load(&foreign).unwrap_err();
            assert!(
                matches!(&err,CoreError::Load(message) if message.contains("origin")),
                "{err}"
            );
            err.to_string()
        });
        let mut runtime = json!({"build":build,"mode":mode,"repo":base.repository(),"revision":base.revision(),
            "config_sha256":base.config_sha256(),"device":"candle-cuda","local_kv":"bf16","global_kv":global,
            "cuda_ordinal":gpu_id,"cuda_visibility":visibility,"host_required_bytes":host,"device_required_bytes":device,
            "activation":activation,"layer_residency":label(layers.is_sequential()),"offload_policy":label(vision.is_sequential()),
            "draft_revision":draft.map(|d|&d.tier.artifact().revision),
            "draft_sha256":draft.map(|d|d.weight_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>()),
            "draft_precision":draft.map(|d|match d.tier {
                DraftTier::Bf16=>"bf16",DraftTier::Int4=>"int4",DraftTier::Nvfp4=>"nvfp4"
            }),
            "adapter_digest":adapter.map(|a|&a.adapter_digest),
            "bf16_transfer":adapter.map(|_| if transfer_refusal.is_some(){"refused"}else{"qualified"}),
            "adapter_transfer_refusal":transfer_refusal,
            "adapter_origin":adapter.map(|a|{
                assert_eq!(a.base_model_name_or_path,base.origin().repository());
                match base.origin(){g::Tier::Bf16=>"bf16",g::Tier::Int4=>"int4",g::Tier::Nvfp4=>"nvfp4"}
            }),
            "adapter_base_revision":adapter.map(|_|base.origin().revision())
        });
        #[cfg(feature = "model-inference-proof")]
        if window {
            runtime["window_extra_bytes"] = json!(extra);
            runtime["workspace_bytes"] = json!(crate::device::W8A16_WORKSPACE_BYTES);
        }
        if sensitivity_diagnostic {
            runtime["sensitivity_extra_bytes"] = json!(extra);
            proof
                .finish_draft_sensitivity(runtime, generation.unwrap())
                .unwrap();
        } else if arithmetic_diagnostic {
            runtime["arithmetic_extra_bytes"] = json!(extra);
            proof
                .finish_draft_arithmetic(runtime, generation.unwrap())
                .unwrap();
        } else if same_input_diagnostic {
            provider
                .block_draft
                .as_ref()
                .unwrap()
                .glimmer
                .as_ref()
                .unwrap()
                .ensure_unchanged()
                .unwrap();
            runtime["same_input_extra_bytes"] = json!(extra);
            proof
                .finish_draft_same_input(runtime, generation.unwrap())
                .unwrap();
        } else if body_diagnostic {
            provider
                .block_draft
                .as_ref()
                .unwrap()
                .glimmer
                .as_ref()
                .unwrap()
                .ensure_unchanged()
                .unwrap();
            proof
                .finish_draft_body(runtime, generation.unwrap())
                .unwrap();
        } else if parity_diagnostic {
            provider
                .block_draft
                .as_ref()
                .unwrap()
                .glimmer
                .as_ref()
                .unwrap()
                .ensure_unchanged()
                .unwrap();
            runtime["parity_extra_bytes"] = json!(extra);
            if components_diagnostic {
                proof
                    .finish_components(runtime, generation.unwrap())
                    .unwrap();
            } else {
                proof.finish_parity(runtime, generation.unwrap()).unwrap();
            }
        } else if let Some(generation) = generation {
            proof.finish(runtime, generation).unwrap();
        } else {
            std::fs::write(
                proof.output_dir().join("runtime.json"),
                serde_json::to_vec(&runtime).unwrap(),
            )
            .unwrap();
        }
    })
}
