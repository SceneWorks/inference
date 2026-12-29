//! One short run of the Q8 build with an adapter and with its draft (SW-7602), started by hand.
//! It takes three loads: no provider switches its adapter or its draft in place.
use super::*;
#[path = "../../../../../../test-support/glimmer_q8_gaps.rs"]
mod asks;
use asks::Sections;

const MODE: GlimmerMode = GlimmerMode::CandleQ8W8A16;
/// Less than any request of this model takes.
const NO_ROOM: u64 = 32 << 20;

fn load(spec: &LoadSpec) -> LlamaProvider {
    let provider = LlamaProvider::load_glimmer(spec, MODE).unwrap();
    assert!(provider.model.device().is_cuda());
    assert_eq!(provider.glimmer_mode(), Some(MODE));
    println!("Glimmer load report {:?}", provider.load_report());
    provider
}

/// The next load hands the idle memory back before it measures.
fn release(provider: LlamaProvider) {
    provider.synchronize_before_release().unwrap();
}

fn generate(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    mode: core_llm::Speculative,
) -> (TextLlmOutput, Capture) {
    let mut req = req.clone();
    req.speculative = Some(mode);
    let mut done = 0;
    let count = &mut |event| done += usize::from(matches!(event, CoreEvent::Done { .. }));
    let (out, seen) = capture(|| provider.generate(&req, count).unwrap());
    assert_eq!(done, 1);
    assert_eq!(seen.tokens.len(), out.usage.generated_tokens as usize);
    println!("Glimmer {mode:?}: {:?}, answer {:?}", out.usage, out.text);
    (out, seen)
}

fn plain(provider: &LlamaProvider, req: &TextLlmRequest) -> (TextLlmOutput, Capture) {
    generate(provider, req, selected(false))
}

/// The logits after the prompt, as bits, and the tokens of a plain answer.
fn state(provider: &LlamaProvider) -> (Vec<u32>, Vec<i32>) {
    let req = asks::sum(core_llm::ReasoningEffort::Low);
    let mut row = Vec::new();
    provider
        .sequence_logits(&req, &[], &mut |r| {
            row = r.iter().map(|v| v.to_bits()).collect()
        })
        .unwrap();
    assert_eq!(row.len(), g::VOCAB_SIZE);
    provider.clear_prefix_cache();
    let (out, seen) = plain(provider, &req);
    asks::check_sum(&out);
    (row, seen.tokens)
}

fn draft_without_room(spec: &LoadSpec) -> LlamaProvider {
    // One byte too little for both on the device.
    let both = LlamaProvider::glimmer_load_memory_estimate(spec, MODE, true).unwrap();
    let budget = both.device_required_bytes.unwrap() - 1;
    with_load_budget(budget, || load(spec))
}

fn refused_draft(provider: &LlamaProvider) {
    assert!(provider.block_draft.is_none());
    let report = provider.load_report().unwrap();
    let reason = report.block_draft.clone().unwrap().refusal.unwrap();
    println!("Glimmer refused draft: {reason}");
    assert!(reason.starts_with("draft model:"), "{reason}");
    assert!(report.fallbacks.contains(&reason));
    let expected = core_llm::resolve_speculative(selected(true), &provider.descriptor.capabilities);
    assert_eq!(expected.plan, SpeculativePlan::Off);
    let req = asks::sum(core_llm::ReasoningEffort::Low);
    let (off, control) = plain(provider, &req);
    provider.clear_prefix_cache();
    let (out, seen) = generate(provider, &req, selected(true));
    asks::check_sum(&out);
    assert_eq!(seen.tokens, control.tokens);
    let (report, off) = (out.decode.unwrap(), off.decode.unwrap());
    plain_reason(&report, &off, &expected.fallback.unwrap()).expect("no reason for plain decoding");
}

/// A request without room ends before any event, and the provider still serves the next one.
fn refused_request(provider: &LlamaProvider) {
    let req = asks::sum(core_llm::ReasoningEffort::Low);
    let result = with_load_budget(NO_ROOM, || {
        provider.generate(&req, &mut |event| {
            panic!("a refused request sent {event:?}")
        })
    });
    let Err(CoreError::RequestResourceExhausted(refusal)) = result else {
        panic!("expected a refusal for want of memory: {result:?}")
    };
    println!("Glimmer refused request: {refusal:?}");
    assert!(!refusal.mid_request);
    assert!(refusal.available_bytes <= NO_ROOM && refusal.required_bytes > NO_ROOM);
    asks::check_sum(&plain(provider, &req).0);
}

fn drafted_tool_turns(provider: &LlamaProvider) {
    let turns = |draft| {
        provider.clear_prefix_cache();
        let ask = |req: &TextLlmRequest| {
            let (out, seen) = generate(provider, req, selected(draft));
            let report = out.decode.as_ref().unwrap();
            println!(
                "Glimmer tool turn: {} of {} drafts kept",
                report.accepted_tokens, report.proposed_tokens
            );
            assert_eq!(report.proposed_tokens > 0, draft, "{report:?}");
            assert_eq!(seen.draft_forwards > 0, draft);
            assert_eq!(report.speculative_demoted_at, None);
            (out, seen.tokens)
        };
        let first = asks::lookup(false);
        let (called, call) = ask(&first);
        let (out, answer) = ask(&asks::with_results(&first, &called, false));
        asks::check_codes(&out, false);
        [call, answer]
    };
    assert_eq!(turns(true), turns(false));
}

fn run_all() {
    let mut sections = Sections::default();
    let path = asks::snapshot("GLIMMER_CANDLE_Q8_DIR");
    let mut base = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(path));
    base.layer_residency = core_llm::LayerResidency::Resident;
    base.offload_policy = core_llm::OffloadPolicy::Resident;
    base.prefix_cache_bytes = Some(1 << 30);
    let drafted = base
        .clone()
        .with_block_draft(asks::snapshot("GLIMMER_BF16_DRAFT_DIR"));
    let adapter = asks::adapter();
    let adapted = base.with_adapter(adapter.to_str().unwrap());

    let mut before = None;
    if let Some(p) = sections.run("load without room for the draft", || {
        draft_without_room(&drafted)
    }) {
        sections.run("a draft without room is refused by name", || {
            refused_draft(&p)
        });
        before = sections.run("base before the adapter", || state(&p));
        release(p);
    }
    let mut under_adapter = None;
    if let Some(p) = sections.run("load the adapter", || load(&adapted)) {
        sections.run("two parallel calls and their results", || {
            let first = asks::lookup(true);
            let called = plain(&p, &first).0;
            let answer = plain(&p, &asks::with_results(&first, &called, true)).0;
            asks::check_codes(&answer, true);
        });
        let efforts = p.descriptor().capabilities.reasoning_efforts.clone();
        sections.run("some effort is advertised", || assert!(!efforts.is_empty()));
        for effort in efforts {
            sections.run(&format!("effort {}", effort.as_str()), || {
                let req = asks::sum(effort);
                let (out, seen) = plain(&p, &req);
                asks::check_sum(&out);
                asks::check_effort(&req, &seen.prompt, &p.tokenizer);
            });
        }
        sections.run("a request without room is refused", || refused_request(&p));
        under_adapter = sections.run("adapter output", || {
            let identity = p.adapter_identity.as_ref().unwrap();
            assert_eq!(identity.adapter_digest, asks::digest(&adapter));
            state(&p)
        });
        release(p);
    }
    if let Some(p) = sections.run("load the draft", || load(&drafted)) {
        sections.run("the base is back after the adapter", || {
            assert!(p.adapter_identity.is_none());
            let (before, under_adapter) = (before.unwrap(), under_adapter.unwrap());
            assert!(before.0 != under_adapter.0, "the adapter changed nothing");
            let after = state(&p);
            assert!(before.0 == after.0, "the logits of the base changed");
            assert_eq!(before.1, after.1);
        });
        sections.run("drafted tool turns", || {
            assert!(p.block_draft.is_some(), "{:?}", p.load_report());
            drafted_tool_turns(&p)
        });
        release(p);
    }
    sections.finish();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_q8_adapter_and_draft() {
    core_llm::template::with_template_clock(1788307200, run_all);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::native::q8_gaps::glimmer_q8_adapter_and_draft");
}
