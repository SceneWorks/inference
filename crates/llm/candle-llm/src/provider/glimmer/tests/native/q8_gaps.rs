//! One short run of the Q8 build with an adapter and with its draft (SW-7602), started by hand.
//! It takes three loads: no provider switches its adapter or its draft in place.
use super::*;
#[path = "../../../../../../test-support/glimmer_q8_gaps.rs"]
// Only a CUDA build stores a prefix here.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod asks;
use asks::Sections;

const MODE: GlimmerMode = GlimmerMode::CandleQ8W8A16;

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
    drop(provider);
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

/// The logits after the prompt.
fn logits(provider: &LlamaProvider) -> Vec<f32> {
    let req = asks::sum(core_llm::ReasoningEffort::Low);
    let mut row = Vec::new();
    provider
        .sequence_logits(&req, &[], &mut |r| row = r.to_vec())
        .unwrap();
    assert_eq!(row.len(), g::VOCAB_SIZE);
    assert!(row.iter().all(|v| v.is_finite()));
    row
}

/// The logits after the prompt and the tokens of a plain answer.
fn state(provider: &LlamaProvider) -> (Vec<f32>, Vec<i32>) {
    let row = logits(provider);
    provider.clear_prefix_cache();
    let req = asks::sum(core_llm::ReasoningEffort::Low);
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

/// The refusal of a request, and what its admission read.
fn refused(
    provider: &LlamaProvider,
    mode: core_llm::Speculative,
) -> (core_llm::RequestResourceExhausted, Capture) {
    let mut req = asks::sum(core_llm::ReasoningEffort::Low);
    req.speculative = Some(mode);
    capture(|| asks::refused(|on_event| provider.generate(&req, on_event)))
}

/// A request without room ends before any event, and the provider still serves the next one.
fn refused_request(provider: &LlamaProvider) {
    let (refusal, _) = with_load_budget(asks::NO_ROOM, || refused(provider, selected(false)));
    assert!(refusal.available_bytes <= asks::NO_ROOM);
    let req = asks::sum(core_llm::ReasoningEffort::Low);
    asks::check_sum(&plain(provider, &req).0);
}

/// On a card that is a little too small, a request first evicts the stored prefix and measures again.
/// Then it runs, or is refused if what came back is still too little.
#[cfg(feature = "cuda")]
fn evicts_for_room(provider: &LlamaProvider) {
    let req = asks::sum(core_llm::ReasoningEffort::Low);
    let store = || {
        provider.clear_prefix_cache();
        plain(provider, &asks::long());
        assert!(provider.prefix_cache_resident_bytes() > 0);
        provider.prefix_cache_stats().evicted
    };
    // The price of the request, and what the pool holds and uses after it gave back what it can. A
    // budget gives evictions no credit, so this refusal evicts nothing.
    let pool = || {
        let (refusal, seen) =
            with_load_budget(asks::NO_ROOM, || refused(provider, selected(false)));
        let (reserved, used) = seen.readings.last().unwrap().1.pool.unwrap();
        (refusal.required_bytes, reserved, used)
    };
    store();
    let (_, with_prefix, used_with) = pool();
    let stored = provider.prefix_cache_resident_bytes();
    provider.clear_prefix_cache();
    let (required, without, used) = pool();
    println!("Glimmer pool: {with_prefix} with a prefix, {without} without, {used} used; the request takes {required}");
    assert!(with_prefix > without && without > used);
    // Admission credits the bytes of the prefix, not what their allocations were rounded up to.
    let rounding = (used_with - used).saturating_sub(stored);
    let idle = (without - used).saturating_sub(rounding);
    assert!(idle > 1, "no idle memory stays: {rounding} of rounding");

    // Too little by half of what the prefix gives back.
    let evicted = store();
    let card = required + without + (with_prefix - without) / 2;
    let (out, seen) = with_small_card(card, || plain(provider, &req));
    asks::check_sum(&out);
    assert!(provider.prefix_cache_stats().evicted > evicted);
    assert!(seen.readings[0].0 < required && seen.readings.last().unwrap().0 >= required);

    // With the prefix gone, idle memory that the pool cannot hand back still leaves it too little.
    // Before that, admission can only tell that evicting might be enough.
    let evicted = store();
    let card = required + without - idle / 2;
    let (_, seen) = with_small_card(card, || refused(provider, selected(false)));
    assert!(provider.prefix_cache_stats().evicted > evicted);
    assert!(seen.readings[0].0 < seen.readings.last().unwrap().0);
    asks::check_sum(&plain(provider, &req).0);
}

/// The price at which admission refuses a request.
fn price(provider: &LlamaProvider, mode: core_llm::Speculative) -> u64 {
    let (refusal, _) = with_load_budget(asks::NO_ROOM, || refused(provider, mode));
    refusal.required_bytes
}

/// One byte too little for a request with the loaded draft. An explicit one is refused. `auto`
/// goes on with what else it may use, which is prompt lookup.
fn request_without_draft_room(provider: &LlamaProvider) {
    provider.clear_prefix_cache();
    let capabilities = &provider.descriptor.capabilities;
    let block = asks::recommended(capabilities, SpeculativeProposer::BlockDraft);
    let room = price(provider, block) - 1;
    assert!(price(provider, selected(false)) <= room);
    let mut req = asks::sum(core_llm::ReasoningEffort::Low);
    req.speculative = Some(core_llm::Speculative::Auto);
    let (out, seen) = with_load_budget(room, || {
        refused(provider, block);
        capture(|| provider.generate(&req, &mut |_| {}).unwrap())
    });
    asks::check_withheld(&out);
    assert_eq!(seen.draft_forwards, 0);
}

/// One byte too little for a request with prompt lookup either, but enough for a plain one (SW-7600).
/// Explicit proposers are refused. `auto` decodes plainly and says why.
fn request_with_only_plain_room(provider: &LlamaProvider) {
    provider.clear_prefix_cache();
    let explicit = [
        SpeculativeProposer::BlockDraft,
        SpeculativeProposer::PromptLookup,
    ]
    .map(|proposer| asks::recommended(&provider.descriptor.capabilities, proposer));
    let [block, lookup] = explicit.map(|mode| price(provider, mode));
    let (off, room) = (price(provider, selected(false)), block.min(lookup) - 1);
    println!("Glimmer request prices: plain {off}, prompt lookup {lookup}, draft {block}");
    assert!(off <= room);
    let mut req = asks::sum(core_llm::ReasoningEffort::Low);
    let (control, (out, seen)) = with_load_budget(room, || {
        for mode in explicit {
            refused(provider, mode);
        }
        let control = plain(provider, &req).1;
        provider.clear_prefix_cache();
        req.speculative = Some(core_llm::Speculative::Auto);
        let auto = capture(|| provider.generate(&req, &mut |_| {}).unwrap());
        (control, auto)
    });
    asks::check_withheld(&out);
    let report = out.decode.unwrap();
    let reason = core_llm::PROMPT_LOOKUP_NOT_ADMITTED;
    assert!(report.fallbacks.iter().any(|f| f == reason));
    assert_eq!(report.proposer, core_llm::ProposerKind::None);
    assert_eq!((report.proposed_tokens, seen.draft_forwards), (0, 0));
    assert_eq!(seen.tokens, control.tokens);
}

fn drafted_tool_turns(provider: &LlamaProvider) {
    let turns = |draft| {
        provider.clear_prefix_cache();
        let mut accepted = 0;
        let mut ask = |req: &TextLlmRequest| {
            let (out, seen) = generate(provider, req, selected(draft));
            let report = out.decode.as_ref().unwrap();
            println!(
                "Glimmer tool turn: {} of {} drafts kept",
                report.accepted_tokens, report.proposed_tokens
            );
            assert_eq!(report.proposed_tokens > 0, draft, "{report:?}");
            accepted += report.accepted_tokens;
            assert_eq!(seen.draft_forwards > 0, draft);
            assert_eq!(report.speculative_demoted_at, None);
            (out, seen.tokens)
        };
        let first = asks::lookup(false);
        let (called, call) = ask(&first);
        let (out, answer) = ask(&asks::with_results(&first, &called, false));
        asks::check_codes(&out, false);
        assert_eq!(accepted > 0, draft, "{accepted} drafts kept in both turns");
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
        sections.release("the base", || release(p));
    }
    let mut under_adapter = None;
    if let Some(p) = sections.run("load the adapter", || load(&adapted)) {
        sections.run("two parallel calls and their results", || {
            let first = asks::lookup(true);
            let called = plain(&p, &first).0;
            let answer = plain(&p, &asks::with_results(&first, &called, true)).0;
            asks::check_codes(&answer, true);
        });
        sections.run("every effort is advertised", || {
            assert_eq!(p.descriptor().capabilities.reasoning_efforts, asks::EFFORTS)
        });
        for effort in asks::EFFORTS {
            sections.run(&format!("effort {}", effort.as_str()), || {
                let req = asks::sum(effort);
                let (out, seen) = plain(&p, &req);
                asks::check_sum(&out);
                asks::check_effort(&req, &seen.prompt, &p.tokenizer);
            });
        }
        sections.run("a request without room is refused", || refused_request(&p));
        #[cfg(feature = "cuda")]
        sections.run(
            "a request evicts a prefix before it runs or is refused",
            || evicts_for_room(&p),
        );
        under_adapter = sections.run("adapter output", || {
            let identity = p.adapter_identity.as_ref().unwrap();
            assert_eq!(identity.adapter_digest, asks::digest(&adapter));
            logits(&p)
        });
        sections.release("the adapter", || release(p));
    }
    if let Some(p) = sections.run("load the draft", || load(&drafted)) {
        sections.run("the base is back after the adapter", || {
            assert!(p.adapter_identity.is_none());
            let (before, under_adapter) = (before.unwrap(), under_adapter.unwrap());
            asks::check_moved(&before.0, &under_adapter);
            let after = state(&p);
            assert!(before.0 == after.0, "the logits of the base changed");
            assert_eq!(before.1, after.1);
        });
        sections.run("drafted tool turns", || {
            assert!(p.block_draft.is_some(), "{:?}", p.load_report());
            drafted_tool_turns(&p)
        });
        sections.run("a request without room for the draft", || {
            request_without_draft_room(&p)
        });
        sections.run("a request with room for plain decoding alone", || {
            request_with_only_plain_room(&p)
        });
        sections.release("the draft", || release(p));
    }
    sections.finish();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_q8_adapter_and_draft() {
    core_llm::template::with_template_clock(1788307200, run_all);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::native::q8_gaps::glimmer_q8_adapter_and_draft");
}
