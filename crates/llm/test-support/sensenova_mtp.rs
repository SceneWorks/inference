//! Controlled real-weight MTP correctness and on/off timing, shared by both native backends.
use core_llm::{
    Constraint, Content, FinishReason, ImageRef, JsonSchema, LoadSpec, Message, Sampling,
    Speculative, SpeculativeProposer, StreamEvent, TextLlm, TextLlmRequest, ThinkingMode,
};
use serde_json::{json, Value};

fn generate(model: &dyn TextLlm, request: &TextLlmRequest) -> (core_llm::TextLlmOutput, Vec<u32>) {
    let mut tokens = Vec::new();
    let output = model
        .generate(request, &mut |event| {
            if let StreamEvent::Token { id, .. } = event {
                tokens.push(id);
            }
        })
        .expect("complete native generation");
    assert!(!tokens.is_empty());
    assert_eq!(tokens.len(), output.usage.generated_tokens as usize);
    (output, tokens)
}

pub type Diagnostic<M> = dyn Fn(&M, &TextLlmRequest, &[u32], &[u32]) -> Value;

pub fn run<M: TextLlm>(
    load: impl Fn(&LoadSpec) -> M,
    backend: &str,
    diagnose: Option<&Diagnostic<M>>,
) {
    let target = std::env::var("SENSENOVA_MTP_TARGET").expect("pinned target snapshot");
    let head = std::env::var("SENSENOVA_MTP_HEAD").expect("pinned official MTP snapshot");
    let mut spec = LoadSpec::dense(target.clone());
    // Target tiers carry their own stored quantization. The official companion remains BF16.
    spec.mtp_head_source = Some(head.clone());
    let model = load(&spec);
    assert!(
        model.descriptor().capabilities.mtp.is_some(),
        "head must attach; fallback is not proof"
    );
    let mut proposed = 0;
    let mut accepted = 0;
    let mut rejected = 0;
    for image in [true, false] {
        let mut message = Message::user(if image {
            "Describe this image in detail, covering visible colors, shapes, texture, composition, lighting and background. Write approximately 200 words and ground every claim in the image."
        } else {
            "Write the integers from 1 through 100, in order, one integer per line. Include every integer and no introduction."
        });
        if image {
            message.content.insert(
                0,
                Content::Image(ImageRef::new(224, 224, [205, 35, 35].repeat(224 * 224)).unwrap()),
            );
        }
        let mut request = TextLlmRequest {
            messages: vec![message],
            sampling: Sampling::greedy(),
            max_new_tokens: 256,
            seed: Some(0),
            thinking: ThinkingMode::Disabled,
            speculative: Some(Speculative::Off),
            ..Default::default()
        };
        let (_, reference) = generate(&model, &request);
        if image {
            let repeated = generate(&model, &request).1;
            if repeated != reference {
                if let Some(diagnose) = diagnose {
                    println!(
                        "SENSENOVA_PLAIN_DIAGNOSTIC {}",
                        diagnose(&model, &request, &reference, &repeated)
                    );
                }
            }
            assert_eq!(
                repeated, reference,
                "plain image decoding must be repeatable"
            );
        }
        // Exercise differing accepted-prefix and rejected-draft cache recovery depths.
        for depth in [1, 3, 5] {
            request.speculative = Some(Speculative::proposer(SpeculativeProposer::Mtp, depth));
            let (output, tokens) = generate(&model, &request);
            if tokens != reference {
                if let Some(diagnose) = diagnose {
                    println!(
                        "SENSENOVA_MTP_DIAGNOSTIC {}",
                        diagnose(&model, &request, &reference, &tokens)
                    );
                }
            }
            assert_eq!(
                tokens, reference,
                "MTP must preserve target greedy tokens, image={image}, depth={depth}"
            );
            let stats = output.mtp.expect("actual MTP statistics");
            assert!(stats.proposed_tokens > 0);
            proposed += stats.proposed_tokens;
            accepted += stats.accepted_tokens;
            rejected += stats.proposed_tokens - stats.accepted_tokens;
        }
        // Warm both routes before timing. Native phase durations synchronize actual device work.
        for mode in [
            Speculative::Off,
            Speculative::proposer(SpeculativeProposer::Mtp, 3),
        ] {
            request.speculative = Some(mode);
            generate(&model, &request);
        }
        let mut rows = Vec::new();
        for repeat in 0..3 {
            for enabled in if repeat % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                request.speculative = Some(if enabled {
                    Speculative::proposer(SpeculativeProposer::Mtp, 3)
                } else {
                    Speculative::Off
                });
                let (out, tokens) = generate(&model, &request);
                assert_eq!(tokens, reference);
                let timing = out.timings.expect("synchronized native timing");
                let stats = out.mtp;
                let decode = out.decode.as_ref().map(|d| {
                    json!({
                        "path":d.path,"proposer":d.proposer.label(),"sampler":d.sampler,
                        "graph_path":d.graph_path,"graph_replayed":d.cuda_graphs.replayed,
                        "graph_captured":d.cuda_graphs.captured,"graph_eager":d.cuda_graphs.eager,
                        "graph_fallback":d.cuda_graphs.fallback_reason,"fallbacks":d.fallbacks,
                        "target_forwards":d.target_forwards,"verify_steps":d.verify_steps,
                        "replay_forwards":d.replay_forwards,"proposed":d.proposed_tokens,
                        "accepted":d.accepted_tokens,"demoted_at":d.speculative_demoted_at
                    })
                });
                rows.push(json!({"repeat":repeat,"mtp":enabled,"tokens":out.usage.generated_tokens,
                    "prefill_seconds":timing.prefill.as_secs_f64(),"decode_seconds":timing.decode.as_secs_f64(),
                    "tokens_per_second":out.usage.generated_tokens as f64/timing.decode.as_secs_f64(),
                    "proposed":stats.map(|s|s.proposed_tokens),"accepted":stats.map(|s|s.accepted_tokens),
                    "target_forwards":stats.map(|s|s.target_forwards),"decode":decode}));
            }
        }
        println!(
            "SENSENOVA_MTP_BENCH {}",
            json!({"backend":backend,"target":target,"head":head,
            "image":image,"sampling":"greedy","thinking":false,"draft_tokens":3,"warmup_pairs":1,"rows":rows})
        );
        // Auto is the product setting; it may demote a slower proposer, while preserving tokens.
        request.speculative = Some(Speculative::Auto);
        assert_eq!(generate(&model, &request).1, reference);
    }
    assert!(
        proposed > 0 && accepted > 0 && rejected > 0,
        "exercise accepted and rejected drafts: {proposed}/{accepted}/{rejected}"
    );
    let schema = JsonSchema::compile(&json!({"type":"object","properties":{"answer":{"type":"string","enum":["90","91","92"]}},"required":["answer"],"additionalProperties":false})).unwrap();
    let mut request = TextLlmRequest {
        messages: vec![Message::user(
            "What is 13 times 7? Output a JSON object with the answer as a string.",
        )],
        sampling: Sampling::greedy(),
        max_new_tokens: 64,
        thinking: ThinkingMode::Disabled,
        constraint: Some(Constraint::JsonSchema(schema.clone())),
        speculative: Some(Speculative::Off),
        ..Default::default()
    };
    let (_, reference) = generate(&model, &request);
    request.speculative = Some(Speculative::proposer(SpeculativeProposer::Mtp, 3));
    let (out, tokens) = generate(&model, &request);
    assert_eq!(tokens, reference);
    assert!(schema.accepts(out.text.trim()));
    assert_eq!(
        serde_json::from_str::<Value>(out.text.trim()).unwrap(),
        json!({"answer":"91"})
    );
    let mut canceled = request.clone();
    canceled.cancel = Default::default();
    canceled.constraint = None;
    let flag = canceled.cancel.clone();
    let result = model.generate(&canceled, &mut |event| {
        if matches!(event, StreamEvent::Token { .. }) {
            flag.cancel();
        }
    });
    assert!(
        matches!(result, Err(core_llm::Error::Canceled))
            || result.unwrap().finish_reason == Some(FinishReason::Cancelled)
    );
    assert_eq!(
        generate(&model, &request).1,
        reference,
        "fresh request after cancellation"
    );
    println!(
        "SENSENOVA_MTP_CORRECTNESS {}",
        json!({"proposed":proposed,"accepted":accepted,"rejected":rejected,"json":true,"cancel_reentry":true})
    );
}
