//! One short run of the Q8 build with an adapter and with its draft (SW-7602), started by hand.
//! It takes four loads: no provider switches its adapter or its draft in place.
use super::*;
use crate::primitives::weights::{footprint, process_footprint_bytes};
#[path = "../../../../../test-support/glimmer_q8_gaps.rs"]
mod asks;
use asks::Sections;

fn load(spec: &LoadSpec) -> LlamaProvider {
    // Metal may still return the memory of the model that ran before.
    footprint::wait_until_at_most(&mut process_footprint_bytes, 8 << 30);
    let provider = LlamaProvider::load_glimmer(spec, Mode::MlxQ8).unwrap();
    assert_eq!(provider.glimmer_mode(), Some(Mode::MlxQ8));
    println!("Glimmer load report {:?}", provider.load_report);
    provider
}

fn release(provider: LlamaProvider) {
    provider.synchronize_before_release().unwrap();
    drop(provider);
    mlx_rs::memory::clear_cache();
}

fn generate(provider: &LlamaProvider, req: &TextLlmRequest) -> (TextLlmOutput, Events) {
    // A failed section leaves its capture behind.
    EVENTS.take();
    let (out, seen, _, _) = observe(provider, req, false);
    (out, seen)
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
    let (out, seen) = generate(provider, &req);
    asks::check_sum(&out);
    (row, seen.tokens)
}

fn hits(out: &TextLlmOutput) -> u64 {
    out.decode.as_ref().unwrap().prefix_hit_tokens
}

/// Store the prefix of the long prompt under the adapter that is loaded, and reuse it.
/// The first request must find nothing, nor may one under the `foreign` key.
fn store_and_reuse(provider: &LlamaProvider, digest: &str, foreign: &str) {
    assert_eq!(provider.adapter_identity().unwrap().adapter_digest, digest);
    let req = asks::long();
    let (cold, first) = generate(provider, &req);
    assert_eq!(hits(&cold), 0, "a prefix of another adapter was reused");
    let (warm, second) = generate(provider, &req);
    assert!(hits(&warm) > 0, "the prefix was not stored");
    assert_eq!(first.tokens, second.tokens);
    // A load starts with an empty cache, so only now is there a prefix that another key could reuse.
    // `observe` wants the key of the load, so these requests run without it.
    let hits_under = |key: &str| {
        let key = Some(key.to_owned());
        provider.prefix.borrow_mut().set_active_adapter(key);
        hits(&provider.generate(&req, &mut |_| {}).unwrap())
    };
    assert_eq!(
        hits_under(foreign),
        0,
        "a prefix of another adapter was reused"
    );
    assert!(hits_under(digest) > 0, "the prefix of this adapter is gone");
}

fn draft_without_room(spec: &LoadSpec) -> LlamaProvider {
    let mut alone = spec.clone();
    alone.block_draft_source = None;
    let price = |spec| LlamaProvider::glimmer_load_memory_estimate(spec, Mode::MlxQ8).unwrap();
    let (target, both) = (price(&alone), price(spec));
    assert!(both.required_bytes > target.required_bytes);
    // One byte too little for the draft, after what the load keeps free to work with.
    let budget = both.required_bytes + target.working_room_bytes - 1;
    with_load_budget(budget, || load(spec))
}

fn refused_draft(provider: &LlamaProvider) {
    assert!(provider.block_draft.is_none());
    let report = provider.load_report().unwrap();
    let reason = report.block_draft.clone().unwrap().refusal.unwrap();
    println!("Glimmer refused draft: {reason}");
    assert!(reason.starts_with("draft model:"), "{reason}");
    assert!(report.fallbacks.contains(&reason));
    let mut req = asks::sum(core_llm::ReasoningEffort::Low);
    let (off, plain) = generate(provider, &req);
    req.speculative = Some(block(provider));
    let capabilities = &provider.descriptor.capabilities;
    let expected = core_llm::resolve_speculative(req.speculative_mode(), capabilities);
    assert_eq!(expected.plan, SpeculativePlan::Off);
    provider.clear_prefix_cache();
    let (out, seen) = generate(provider, &req);
    asks::check_sum(&out);
    assert_eq!(seen.tokens, plain.tokens);
    let (report, off) = (out.decode.unwrap(), off.decode.unwrap());
    plain_reason(&report, &off, &expected.fallback.unwrap()).expect("no reason for plain decoding");
}

fn refused(
    provider: &LlamaProvider,
    mode: Speculative,
    room: u64,
) -> core_llm::RequestResourceExhausted {
    let _room = crate::provider::tests::MemoryOverride::set(room);
    let mut req = asks::sum(core_llm::ReasoningEffort::Low);
    req.speculative = Some(mode);
    let refusal = asks::refused(|on_event| provider.generate(&req, on_event));
    assert!(refusal.available_bytes <= room);
    refusal
}

/// One byte too little for a request with the loaded draft, and for one with prompt lookup, which
/// `auto` tries next. An explicit draft is refused, and `auto` decodes plainly.
fn request_without_draft_room(provider: &LlamaProvider) {
    // `observe` takes one admission per request, and these try several.
    EVENTS.take();
    provider.clear_prefix_cache();
    let mode = |proposer| asks::recommended(&provider.descriptor.capabilities, proposer);
    let block = mode(SpeculativeProposer::BlockDraft);
    let price = |mode| refused(provider, mode, asks::NO_ROOM).required_bytes;
    let room = price(block).min(price(mode(SpeculativeProposer::PromptLookup))) - 1;
    assert!(price(Speculative::Off) <= room);
    refused(provider, block, room);
    let mut req = asks::sum(core_llm::ReasoningEffort::Low);
    req.speculative = Some(Speculative::Auto);
    let out = {
        let _room = crate::provider::tests::MemoryOverride::set(room);
        provider.generate(&req, &mut |_| {}).unwrap()
    };
    asks::check_withheld(&out);
    let report = out.decode.unwrap();
    assert_eq!(report.proposer, core_llm::ProposerKind::None);
    assert_eq!(report.proposed_tokens, 0);
}

fn drafted_tool_turns(provider: &LlamaProvider) {
    let turns = |mode| {
        provider.clear_prefix_cache();
        let mut accepted = 0;
        let mut ask = |mut req: TextLlmRequest| {
            req.speculative = Some(mode);
            let (out, seen) = generate(provider, &req);
            let report = out.decode.as_ref().unwrap();
            println!(
                "Glimmer tool turn {mode:?}: {} of {} drafts kept",
                report.accepted_tokens, report.proposed_tokens
            );
            let drafted = mode != Speculative::Off;
            assert_eq!(report.proposed_tokens > 0, drafted, "{report:?}");
            accepted += report.accepted_tokens;
            assert_eq!(seen.draft_forwards > 0, drafted);
            assert_eq!(report.speculative_demoted_at, None);
            (out, seen.tokens)
        };
        let first = asks::lookup(false);
        let (called, call) = ask(first.clone());
        let (out, answer) = ask(asks::with_results(&first, &called, false));
        asks::check_codes(&out, false);
        let drafted = mode != Speculative::Off;
        assert_eq!(
            accepted > 0,
            drafted,
            "{accepted} drafts kept in both turns"
        );
        [call, answer]
    };
    assert_eq!(turns(block(provider)), turns(Speculative::Off));
}

fn run_all() {
    let mut sections = Sections::default();
    let mut base = proof_spec(Path::new(&asks::snapshot("GLIMMER_MLX_Q8_DIR")));
    base.layer_residency = core_llm::LayerResidency::Resident;
    base.offload_policy = core_llm::OffloadPolicy::Resident;
    let mut drafted = base.clone();
    drafted.block_draft_source = Some(asks::snapshot("GLIMMER_BF16_DRAFT_DIR"));
    let adapted = |dir: &Path| {
        let source = dir.display().to_string();
        let source = core_llm::adapter::LlmAdapterSpec::from_source(source);
        let mut spec = base.clone();
        spec.adapter = Some(source.with_expected_digest(asks::digest(dir)));
        spec
    };
    let one = asks::adapter();
    // A BF16 origin takes any valid PEFT adapter. This one scales the same
    // factors by four, except those of `mlp.gate_proj`, which has an alpha of its own.
    let other = tempfile::tempdir().unwrap();
    let read = |name| std::fs::read(one.join(name)).unwrap();
    let mut config: Value = serde_json::from_slice(&read("adapter_config.json")).unwrap();
    config["lora_alpha"] = json!(4 * config["lora_alpha"].as_u64().unwrap());
    let write = |name, bytes: &[u8]| std::fs::write(other.path().join(name), bytes).unwrap();
    write("adapter_config.json", config.to_string().as_bytes());
    write(
        "adapter_model.safetensors",
        &read("adapter_model.safetensors"),
    );
    let digests = [asks::digest(&one), asks::digest(other.path())];
    assert_ne!(digests[0], digests[1]);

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
    let mut under_one = None;
    if let Some(p) = sections.run("load the adapter", || load(&adapted(&one))) {
        sections.run("two parallel calls and their results", || {
            let first = asks::lookup(true);
            let called = generate(&p, &first).0;
            let answer = generate(&p, &asks::with_results(&first, &called, true)).0;
            asks::check_codes(&answer, true);
        });
        sections.run("every effort is advertised", || {
            assert_eq!(p.descriptor().capabilities.reasoning_efforts, asks::EFFORTS)
        });
        for effort in asks::EFFORTS {
            sections.run(&format!("effort {}", effort.as_str()), || {
                let req = asks::sum(effort);
                let (out, seen) = generate(&p, &req);
                asks::check_sum(&out);
                asks::check_effort(&req, &seen.prompt, &p.tokenizer);
            });
        }
        under_one = sections.run("adapter output", || logits(&p));
        p.clear_prefix_cache();
        sections.run("prefix under the first adapter", || {
            store_and_reuse(&p, &digests[0], &digests[1])
        });
        sections.release("the adapter", || release(p));
    }
    if let Some(p) = sections.run("load the other adapter", || load(&adapted(other.path()))) {
        sections.run("prefix under the other adapter", || {
            store_and_reuse(&p, &digests[1], &digests[0])
        });
        sections.run("the other adapter changes the logits", || {
            asks::check_moved(under_one.as_ref().unwrap(), &logits(&p))
        });
        sections.release("the other adapter", || release(p));
    }
    if let Some(p) = sections.run("load the draft", || load(&drafted)) {
        sections.run("the base is back after the adapters", || {
            assert!(p.adapter_identity().is_none());
            let (before, under_one) = (before.unwrap(), under_one.unwrap());
            asks::check_moved(&before.0, &under_one);
            let after = state(&p);
            assert!(before.0 == after.0, "the logits of the base changed");
            assert_eq!(before.1, after.1);
        });
        sections.run("drafted tool turns", || {
            assert!(p.block_draft.is_some(), "{:?}", p.load_report);
            drafted_tool_turns(&p)
        });
        sections.run("a request without room for the draft", || {
            request_without_draft_room(&p)
        });
        sections.release("the draft", || release(p));
    }
    sections.finish();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_q8_adapter_and_draft() {
    crate::glimmer_app_build::require();
    core_llm::template::with_template_clock(1_788_307_200, run_all);
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_draft_proof::serving::q8_gaps::glimmer_q8_adapter_and_draft");
}
