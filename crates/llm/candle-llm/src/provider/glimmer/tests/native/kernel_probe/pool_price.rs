//! Whether the price of a request covers what the CUDA pool holds for it (SW-7688), in the cases
//! where that is least certain: an answer so long that buffers grow over many steps, a group of
//! long prompts that shrinks, and an image. It reports bytes and never judges them.
use super::*;

/// The most tokens of each lane's answer. More than one lane makes a group.
const POOL_CASES: [(&str, &[u32]); 3] = [
    ("long_answer", &[2048]),
    ("shrinking_group", &[16, 128, 256]),
    ("image", &[64]),
];
/// Asks for an answer that runs until its limit.
const COUNT: &str = "Count from 1 to 3000 in words, one number per line. Do not stop early.";
/// Tokens between two readings of the bytes that the pool holds.
const READING: usize = 16;

pub(super) fn selected(proof: &NativeProof) -> bool {
    proof.plan["kernel_probe"].get("pool_cases").is_some()
}

pub(super) fn validate(proof: &NativeProof) {
    let cases = POOL_CASES.map(|(name, tokens)| json!({"case":name,"max_new_tokens":tokens}));
    assert_eq!(proof.plan["kernel_probe"], json!({"pool_cases":cases}));
}

pub(super) fn asked(proof: &NativeProof, case: &str) -> TextLlmRequest {
    let source = match case {
        "long_answer" => "short",
        "shrinking_group" => "long",
        _ => return request(proof.reference.case(case).unwrap()),
    };
    let mut req = request(proof.reference.case(source).unwrap());
    let [Content::Text(text)] = &mut req.messages[0].content[..] else {
        panic!("{source} holds one text")
    };
    if case == "long_answer" {
        COUNT.clone_into(text);
    } else {
        text.push('\n');
        text.push_str(COUNT);
    }
    req
}

pub(super) fn measure(
    proof: &NativeProof,
    provider: &LlamaProvider,
    model: &CausalLm,
    device: &Device,
) -> Value {
    let mut results = Vec::new();
    for (name, tokens) in POOL_CASES {
        let mut req = asked(proof, name);
        let chat = core_llm::glimmer::Chat::for_request(&req).unwrap();
        let prompt = chat.encode(&req, &provider.tokenizer).unwrap();
        let vision = provider.glimmer_workspace(&prompt, &req).unwrap();
        let length = prompt.ids.len();
        let most = *tokens.iter().max().unwrap();
        // A group decodes without the draft.
        for draft in [false, true].into_iter().take(3 - tokens.len().min(2)) {
            provider.clear_prefix_cache();
            req.speculative = Some(super::super::selected(draft));
            let price = if tokens.len() > 1 {
                glimmer::batch_bytes(model, length, most, tokens.len(), vision).unwrap()
            } else {
                price(provider, length, most, draft, vision)
            };
            let requests: Vec<_> = tokens
                .iter()
                .map(|&max_new_tokens| TextLlmRequest {
                    max_new_tokens,
                    cancel: Default::default(),
                    ..req.clone()
                })
                .collect();
            let mut decoded = 0;
            let mut held = Vec::new();
            let (seen, state) = pool_growth(provider, device, price, || {
                let mut on_event = |event: CoreEvent| {
                    if matches!(event, CoreEvent::Token { .. }) {
                        if decoded % READING == 0 {
                            held.push(json!([decoded, counters(provider, device).held]));
                        }
                        decoded += 1;
                    }
                };
                capture(|| match &requests[..] {
                    [one] => drop(provider.generate(one, &mut on_event).unwrap()),
                    group => {
                        let replies = provider.generate_batch(group, &mut |_, e| on_event(e));
                        assert!(replies.iter().all(Result::is_ok));
                    }
                })
                .1
            });
            // Lanes that really decoded as a group, or the one request.
            let generated: Vec<_> = if tokens.len() > 1 {
                seen.batch.iter().map(|(_, ids)| ids.len()).collect()
            } else {
                vec![seen.tokens.len()]
            };
            let result = json!({"case":name,"draft":draft,"prompt_tokens":length,
                "generated_tokens":generated,"held_over_tokens":held,"pool":state});
            println!("GLIMMER_KERNEL_PROBE {result}");
            results.push(result);
        }
    }
    provider.clear_prefix_cache();
    json!(results)
}
