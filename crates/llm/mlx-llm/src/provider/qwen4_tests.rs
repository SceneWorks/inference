//! The tiny Qwen4 checkpoint served as a provider. Its request fixture, with transformers' logits,
//! comes from `crates/llm/testdata/qwen4/generate_tiny_requests.py`.
use super::tests::run;
use super::*;
use crate::models::qwen35::qwen4::tests::{max_difference, testdata, TOLERANCE};
use crate::primitives::kv_cache::testing::{host, on_cpu};
use core_llm::{PromptSegment, Speculative, ThinkingMode, ToolSpec};
#[cfg(unix)]
use core_llm_testkit::qwen4::{tensor_bytes, tensor_shapes, write_headers};
use serde_json::json;
use std::collections::HashMap;

/// The tiny checkpoint laid out as the official repository is: the tokenizer in a directory of its
/// own, no chat template.
fn snapshot() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for file in std::fs::read_dir(testdata().join("tiny")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.path().join(file.file_name())).unwrap();
    }
    let tokenizer = dir.path().join("tokenizer-compat");
    std::fs::create_dir(&tokenizer).unwrap();
    std::fs::copy(
        testdata().join("tiny_tokenizer.json"),
        tokenizer.join("tokenizer.json"),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("generation_config.json"),
        json!({"eos_token_id": [241, 250]}).to_string(),
    )
    .unwrap();
    dir
}

fn load(dir: &Path) -> LlamaProvider {
    let mut provider = LlamaProvider::load(&LoadSpec::dense(dir.display().to_string())).unwrap();
    // The fixture's picture is smaller than the published minimum, and was not resized.
    provider.vision.as_mut().unwrap().processor.min_pixels = 64;
    provider
}

struct Requests(HashMap<String, Array>);

impl Requests {
    fn open() -> Self {
        Self(Array::load_safetensors(testdata().join("tiny_requests.safetensors")).unwrap())
    }

    fn ids(&self, name: &str) -> Vec<i32> {
        host(&self.0[name])
            .into_iter()
            .map(|id| id as i32)
            .collect()
    }

    /// The request of `case`, thinking off, as `generate_tiny_requests.py` words it.
    fn request(&self, case: &str) -> TextLlmRequest {
        let frames = &self.0[&format!("{case}.frames")];
        let [_, height, width, _] = frames.shape() else {
            panic!("frames are [F, height, width, 3]")
        };
        let frames: Vec<ImageRef> = host(frames)
            .chunks((height * width * 3) as usize)
            .map(|frame| {
                let pixels = frame.iter().map(|&value| value as u8).collect();
                ImageRef::new(*width as u32, *height as u32, pixels).unwrap()
            })
            .collect();
        let content = match case {
            "image" => vec![
                Content::Text("Describe ".into()),
                Content::Image(frames[0].clone()),
                Content::Text(" in two words.".into()),
            ],
            _ => vec![
                Content::Video(VideoRef {
                    timestamps: (0..frames.len()).map(|i| i as f32 / 2.0).collect(),
                    frames,
                }),
                Content::Text("What changes?".into()),
            ],
        };
        TextLlmRequest {
            messages: vec![Message {
                content,
                ..Message::text(Role::User, "")
            }],
            ..text_request("")
        }
    }
}

/// A greedy request with thinking off.
fn text_request(text: &str) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::text(Role::User, text)],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn an_image_request_and_a_video_request_match_the_reference() {
    on_cpu(|| {
        crate::models::qwen35::with_compute_dtype(Dtype::Float32, || {
            let dir = snapshot();
            let provider = load(dir.path());
            let requests = Requests::open();
            for case in ["image", "video"] {
                let req = requests.request(case);
                let (_, ids) = provider.render_prompt(&req, &req.messages).unwrap();
                let mm = provider.prepare_multimodal(&ids, &req.messages).unwrap();
                assert_eq!(
                    mm.expanded_ids,
                    requests.ids(&format!("{case}.input_ids")),
                    "{case}"
                );

                // The last token's logits of the whole prompt, and of every token when it runs in
                // pieces: each ends where the next begins.
                let expected = host(&requests.0[&format!("{case}.logits")]);
                let Decoder::Qwen35(model) = &provider.model else {
                    panic!("Qwen4 runs on the Qwen3.5 decoder")
                };
                let (t, h, w, _) = &mm.positions;
                let total = mm.expanded_ids.len();
                // The largest difference when the lookup hashes `hashed`.
                let difference = |size: usize, hashed: &[i32]| {
                    let mut cache = model.new_cache();
                    let mut worst = 0f32;
                    for start in (0..total).step_by(size) {
                        let end = total.min(start + size);
                        let embeds = mlx_rs::ops::indexing::TryIndexOp::try_index(
                            &mm.embeds,
                            (.., start as i32..end as i32, ..),
                        )
                        .unwrap();
                        let logits = model
                            .prefill_with_deepstack(
                                &hashed[start..end],
                                &embeds,
                                [&t[start..end], &h[start..end], &w[start..end]],
                                &mut cache,
                                &mm.visual_pos_mask[start..end],
                                &mm.deepstack,
                            )
                            .unwrap();
                        let row = &expected[(end - 1) * 256..end * 256];
                        worst = worst.max(max_difference(&host(&logits), row));
                    }
                    worst
                };
                for size in [1, 5, total] {
                    let worst = difference(size, &mm.expanded_ids);
                    println!("{case}, {size} at a time: {worst}");
                    assert!(worst <= TOLERANCE, "{case}, {size} at a time: {worst}");
                }
                // The placeholders are part of what it hashes.
                let no_placeholders: Vec<i32> = mm
                    .expanded_ids
                    .iter()
                    .map(|&id| if id >= 253 { 0 } else { id })
                    .collect();
                assert!(difference(1, &no_placeholders) > 0.05);

                let (_, tokens) = run(&provider, &req);
                let tokens: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
                assert_eq!(tokens, requests.ids(&format!("{case}.greedy")), "{case}");
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::an_image_request_and_a_video_request_match_the_reference");
    });
}

const IM_END: u32 = 241;
const TOOL_CALL: u32 = 242;
const THINK_END: u32 = 245;

#[test]
fn the_provider_advertises_what_qwen4_runs() {
    let dir = snapshot();
    let spec = LoadSpec::dense(dir.path().display().to_string());
    assert!(can_load(&spec) && weightless_vision(&spec));
    let provider = load(dir.path());
    let caps = &provider.descriptor().capabilities;
    assert!(caps.supports_vision && caps.supports_video && caps.supports_tools);
    assert!(caps.supports_thinking && caps.supports_preserve_thinking);
    assert_eq!(
        caps.reasoning_efforts,
        [
            ReasoningEffort::XHigh,
            ReasoningEffort::High,
            ReasoningEffort::Low
        ]
    );
    assert_eq!(caps.max_context_tokens, 1024, "the config's own limit");
    // What its streams and lookup state do not run yet.
    assert!(caps.speculative.is_empty() && caps.mtp.is_none());
    assert!(caps.tree_verify.is_none() && caps.prefix_checkpoints.is_none());
    assert!(!provider.batchable(&text_request("a")));
    let fallbacks = &provider.load_report().unwrap().fallbacks;
    assert!(
        fallbacks.iter().any(|why| why.starts_with("mtp: ")),
        "{fallbacks:?}"
    );
    assert_eq!(provider.stop_tokens, [241, 250]);
}

/// A variant of Qwen4 this runtime does not know is refused by name, before a weight is read.
#[test]
fn an_unknown_qwen4_variant_is_refused_before_any_weight_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut config: serde_json::Value =
        serde_json::from_str(include_str!("../../../testdata/qwen4/config.json")).unwrap();
    config["text_config"]["output_gate_type"] = "unknown".into();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let spec = LoadSpec::dense(dir.path().display().to_string());
    assert!(!can_load(&spec) && !weightless_vision(&spec));
    match LlamaProvider::load(&spec) {
        Err(error) => assert!(error.to_string().contains("output_gate_type"), "{error}"),
        Ok(_) => panic!("an unknown Qwen4 variant loaded"),
    }
}

#[test]
fn a_qwen4_tier_is_refused_before_anything_is_written() {
    let dir = snapshot();
    let out = dir.path().join("q8");
    for quantize in [None, Some(crate::primitives::projection::QuantSpec::q8())] {
        let error = crate::snapshot::write_hf_snapshot(dir.path(), &out, quantize).unwrap_err();
        assert!(error.to_string().contains("Qwen4 tiers"), "{error}");
        assert!(!out.exists());
    }
}

const GIB: f64 = (1u64 << 30) as f64;

fn published_config() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../testdata/qwen4/config.json")).unwrap()
}

/// Load admission of the published sizes, from headers alone: every weight but the lookup table's
/// once, and what converting one layer holds beside them.
#[cfg(unix)]
#[test]
fn the_published_model_is_charged_what_it_holds() {
    let config = published_config();
    let tensors = tensor_shapes(&config);
    let dir = tempfile::tempdir().unwrap();
    write_headers(dir.path(), &config, &tensors, 5_000_000_000);
    let resident: u64 = tensors
        .iter()
        .filter(|(name, _)| !core_llm::qwen4::is_table_tensor(name))
        .map(|(_, (dtype, shape))| tensor_bytes(dtype, shape))
        .sum();
    assert!((resident as f64 / GIB - 67.69).abs() < 0.01);
    let spec = LoadSpec::dense(dir.path().display().to_string());
    let charged = crate::load_memory::required_bytes(&spec).unwrap();
    println!("bf16: {resident} bytes resident, charged {charged}");
    let beside = charged.checked_sub(resident).unwrap() as f64 / GIB;
    assert!(
        (0.3..2.0).contains(&beside),
        "{beside} GiB beside the weights"
    );

    // Refused from the headers: the weights are holes nobody reads.
    let error = with_load_budget(resident, || LlamaProvider::load(&spec));
    let error = error.err().unwrap().to_string();
    assert!(error.contains("load admission"), "{error}");
}

/// A request's price follows the K/V cache, not the square of the prompt.
#[test]
fn a_request_is_priced_linearly_in_its_context() {
    let cfg = Qwen35Config::from_json(&published_config()).unwrap();
    // Ten of the forty layers attend.
    let geometry = LlmMemoryGeometry {
        query_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        layers: 10,
        element_bytes: 2,
        score_element_bytes: 4,
        hidden_size: 2048,
        intermediate_size: 512,
        vocab_size: 248_320,
        recurrent_bytes: 30 * 32 * 128 * 132 * 4,
    };
    let price = |prompt: usize, mtp| {
        let contract = MlxWorkspaceContract::Qwen4(&cfg);
        let bytes = estimate_mlx_request_bytes(prompt, 1024, geometry, 0, mtp, contract).unwrap();
        println!("{prompt} tokens, MTP {mtp}: {:.2} GiB", bytes as f64 / GIB);
        bytes
    };
    let [short, medium, long, longest] =
        [2_048, 16_384, 100_000, 1_000_000].map(|prompt| price(prompt, 0));
    assert!((short as f64) < 4.0 * GIB, "{short}");
    assert!((long as f64) < 9.0 * GIB, "{long}");
    let per_token = |from: (u64, u64), to: (u64, u64)| (to.1 - from.1) / (to.0 - from.0);
    let first = per_token((16_384, medium), (100_000, long));
    let later = per_token((100_000, long), (1_000_000, longest));
    // 20 KiB of it is the K/V of ten layers, which a growing cache holds twice.
    assert!((40_960..60_000).contains(&first), "{first} bytes a token");
    assert!(later < 2 * first, "{first} then {later} bytes a token");

    // The MTP head adds the cache of one more attention layer.
    let head = price(100_000, 4) - long;
    assert!(
        (2 * 100_000 * 2_048..3 * 101_024 * 2_048).contains(&head),
        "{head}"
    );
}

/// Only the layers that attend keep K/V.
#[test]
fn the_geometry_counts_the_layers_that_attend() {
    let dir = snapshot();
    let provider = load(dir.path());
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap()).unwrap();
    let layers = config["text_config"]["layer_types"].as_array().unwrap();
    let attends = layers.iter().filter(|kind| *kind == "full_attention");
    let attends = attends.count() as u64;
    assert!(attends > 0 && attends < layers.len() as u64);
    assert_eq!(provider.model.memory_geometry().layers, attends);
}

/// The vision tower attends in bounded tiles, so an image's price does not follow the square of its
/// patches.
#[test]
fn a_large_image_is_priced_by_the_attention_it_tiles() {
    let cfg = Qwen35VisionConfig::from_json(&published_config()).unwrap();
    let [small, large, largest] =
        [64, 8_192, 65_536].map(|patches| vision_attention_bytes(&cfg, patches).unwrap());
    println!("{small} {large} {largest}");
    assert!(small < large);
    assert!(largest < 2 * large && (large as f64) < 2.0 * GIB);
}

#[test]
fn every_thinking_level_is_worded_as_the_model_expects() {
    let dir = snapshot();
    let provider = load(dir.path());
    let prompt = |effort, thinking| {
        let req = TextLlmRequest {
            reasoning_effort: effort,
            thinking,
            ..text_request("a <think> b")
        };
        provider.render_prompt(&req, &req.messages)
    };
    for (effort, thinking, named, open) in [
        (None, ThinkingMode::Auto, "high", true),
        (
            Some(ReasoningEffort::XHigh),
            ThinkingMode::Auto,
            "xhigh",
            true,
        ),
        (
            Some(ReasoningEffort::High),
            ThinkingMode::Enabled,
            "high",
            true,
        ),
        (
            Some(ReasoningEffort::Low),
            ThinkingMode::Enabled,
            "low",
            true,
        ),
        (None, ThinkingMode::Disabled, "off", false),
    ] {
        let (text, ids) = prompt(effort, thinking).unwrap();
        assert!(
            text.contains(&format!("Reasoning effort is set to {named}.")),
            "{text}"
        );
        assert_eq!(prompt_opens_thinking(&text), open, "{named}");
        // The marker the user typed stays text.
        let opened = ids.iter().filter(|&&id| id == 244).count();
        assert_eq!(opened, 1, "{named}");
    }
    assert!(prompt(Some(ReasoningEffort::Medium), ThinkingMode::Auto).is_err());
}

/// The reply `ids` through the streaming pipeline a request uses.
fn stream(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    ids: &[u32],
) -> (String, String, Vec<ToolCall>) {
    let mut segmenter = ThinkingSegmenter::default();
    if req.thinking != ThinkingMode::Disabled {
        segmenter.push("<think>");
    }
    let mut pipeline = TextPipeline::new(
        &provider.tokenizer,
        Some(segmenter),
        provider.tool_segmenter(req),
        StopMatcher::new(Vec::<String>::new()),
    );
    let halt = std::cell::Cell::new(false);
    for &id in ids {
        pipeline.push(id, &halt, &mut |_| {});
    }
    let (text, thinking, tools) = pipeline.finish(&halt, false, &mut |_| {});
    (text, thinking, tools.unwrap().take_calls())
}

/// Control tokens mark the structure of a reply; the same letters typed out are text.
#[test]
fn only_control_tokens_structure_a_reply() {
    let dir = snapshot();
    let provider = load(dir.path());
    let text = |text: &str| {
        provider
            .tokenizer
            .encode_segments(&[PromptSegment::data(text)])
            .unwrap()
    };
    let req = TextLlmRequest {
        thinking: ThinkingMode::Enabled,
        tools: vec![ToolSpec::new(
            "find",
            "",
            json!({"type": "object", "properties": {
                "count": {}, "name": {"type": "string"}, "tags": {"items": {"type": "string"}}
            }}),
        )],
        ..text_request("a")
    };
    let call = concat!(
        "\n<function=find>\n<parameter=count>\n3\n</parameter>\n",
        "<parameter=name>\n</tool_call> 3\n</parameter>\n",
        "<parameter=tags>\n[\"a\"]\n</parameter>\n</function>\n",
    );
    let ids = [
        text("the </think> marker"),
        vec![THINK_END],
        text("a <tool_call> b"),
        vec![TOOL_CALL],
        text(call),
        vec![TOOL_CALL + 1],
    ]
    .concat();
    let (content, thinking, calls) = stream(&provider, &req, &ids);
    assert_eq!(thinking, "the </think> marker");
    assert_eq!(content, "a <tool_call> b");
    assert_eq!(calls.len(), 1);
    assert_eq!(
        serde_json::Value::from(calls[0].arguments.clone()),
        json!({"count": 3, "name": "</tool_call> 3", "tags": ["a"]}),
        "an argument without a stated type is read as the schema or its JSON says"
    );
}

/// A JSON answer begins where the model closes its reasoning, not where it writes the marker's
/// letters, and no control token but the end of the turn belongs in it.
#[test]
fn a_json_answer_begins_at_the_closing_token() {
    let dir = snapshot();
    let provider = load(dir.path());
    let id = |text: &str| provider.tokenizer.encode(text, false).unwrap()[0];
    let spelled = provider
        .tokenizer
        .encode_segments(&[PromptSegment::data("</think>")])
        .unwrap();
    assert!(spelled.len() > 1);

    let mut mask = provider.json_mask(&Constraint::Json, true);
    for &token in &spelled {
        assert!(mask.allowed()[token as usize]);
        mask.accept(token as i32);
    }
    assert!(mask.allowed()[id("z") as usize], "still reasoning");
    assert!(!mask.allowed()[IM_END as usize], "the turn cannot end here");
    assert!(mask.allowed()[THINK_END as usize]);
    let open = mask.checkpoint();
    mask.accept(THINK_END as i32);
    let mut direct = provider.json_mask(&Constraint::Json, false);
    assert_eq!(mask.allowed(), direct.allowed(), "as with thinking off");
    for control in 240..256 {
        assert!(!mask.allowed()[control], "{control}");
    }
    assert!(!mask.allowed()[id("z") as usize]);
    for token in [id("{"), id("}")] {
        assert!(mask.allowed()[token as usize]);
        mask.accept(token as i32);
    }
    assert!(mask.allowed()[IM_END as usize]);
    mask.rewind(open);
    assert!(mask.allowed()[id("z") as usize], "reasoning again");
}

/// Every mechanism that does not run Qwen4 yet leaves the reply as plain decoding gives it and
/// names itself.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_request_qwen4_cannot_speed_up_decodes_plainly_and_says_so() {
    on_cpu(|| {
        crate::models::qwen35::with_compute_dtype(Dtype::Float32, || {
            let dir = snapshot();
            let mut provider = load(dir.path());
            provider.attach_draft(&LoadSpec::dense(dir.path().display().to_string()));
            let refusal = provider.load_report().unwrap().draft.unwrap().refusal;
            assert!(refusal.unwrap().contains("Qwen4"));

            // A tool call and its result, then a question, so the reply follows several turns.
            let arguments = json!({"count": 3}).as_object().unwrap().clone();
            let mut req = text_request("find it");
            req.messages.extend([
                Message {
                    thinking: Some("look".into()),
                    tool_calls: vec![ToolCall::new("find", arguments)],
                    ..Message::text(Role::Assistant, "ok")
                },
                Message::text(Role::Tool, "three"),
                Message::text(Role::User, "and now?"),
            ]);
            req.tools = vec![ToolSpec::new("find", "", json!({}))];
            req.speculative = Some(Speculative::Off);
            let (plain, tokens) = run(&provider, &req);
            let report = plain.decode.unwrap();
            assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
            assert_eq!(report.prefix_cache.path, "bypassed");
            assert!(report.prefix_cache.reason.unwrap().contains("Qwen4"));

            let asks = [
                Speculative::Auto,
                Speculative::proposer(SpeculativeProposer::PromptLookup, 4),
                Speculative::proposer(SpeculativeProposer::Mtp, 2),
                Speculative::proposer(SpeculativeProposer::BlockDraft, 4),
            ];
            for ask in asks {
                req.speculative = Some(ask);
                let (out, speculated) = run(&provider, &req);
                assert_eq!(speculated, tokens, "{ask:?}");
                let report = out.decode.unwrap();
                assert_eq!(report.proposer, ProposerKind::None, "{ask:?}");
                let why = &report.fallbacks;
                assert!(
                    why.iter().any(|why| why.starts_with("speculative: ")),
                    "{ask:?}: {why:?}"
                );
            }
            // The second of two equal requests finds nothing cached, and a batch runs its requests
            // one by one.
            for out in provider.generate_batch(&[req.clone(), req.clone()], &mut |_, _| {}) {
                let out = out.unwrap();
                assert_eq!(out.text, plain.text);
                assert_eq!(out.decode.unwrap().prefix_hit_tokens, 0);
            }

            // A constrained answer.
            req.speculative = None;
            req.tools.clear();
            req.constraint = Some(Constraint::JsonSchema(
                core_llm::JsonSchema::compile(&json!({"enum": ["one", "two"]})).unwrap(),
            ));
            let (out, _) = run(&provider, &req);
            let answer: serde_json::Value = serde_json::from_str(&out.text).unwrap();
            assert!(answer == "one" || answer == "two", "{answer}");
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_request_qwen4_cannot_speed_up_decodes_plainly_and_says_so");
    });
}

/// The precision a request runs in by default, on the device it runs on.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_answers_text_image_and_video_requests() {
    let dir = snapshot();
    let provider = load(dir.path());
    let requests = Requests::open();
    for case in ["image", "video"] {
        let req = requests.request(case);
        let (out, tokens) = run(&provider, &req);
        assert_eq!(
            out.usage.prompt_tokens as usize,
            requests.ids(&format!("{case}.input_ids")).len()
        );
        // Each token follows from the one before, so bf16 rounding may move all but the first.
        let expected = requests.ids(&format!("{case}.greedy"));
        println!("{case}: {tokens:?}, in fp32 {expected:?}");
        assert_eq!(tokens[0] as i32, expected[0], "{case}");
    }
    let (out, tokens) = run(&provider, &text_request("a b"));
    assert!(out.usage.generated_tokens > 0 && !tokens.is_empty());
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::metal_answers_text_image_and_video_requests");
}

/// Give the snapshot `dir` a lookup table of one tebibyte: a sparse file, so it takes no disk space,
/// but more than any Mac could hold.
fn grow_table(dir: &Path) {
    use std::io::Write;
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    let first = 1u64 << 34;
    config["text_config"]["ngram_vocab_size_base"] = first.into();
    std::fs::write(&config_path, config.to_string()).unwrap();

    // Each head's rows are the next prime from `first` on.
    let prime = |n: &u64| {
        (2..)
            .take_while(|d| d * d <= *n)
            .all(|d| !n.is_multiple_of(d))
    };
    let sizes: Vec<u64> = (first..).filter(prime).take(4).collect();
    let offsets: Vec<u64> = (0..4).map(|head| sizes[..head].iter().sum()).collect();
    let shard_rows = sizes.iter().sum::<u64>().next_multiple_of(8) / 4;
    let shard_bytes = shard_rows * 8 * 2;

    let index_path = dir.join("model.safetensors.index.json");
    let mut index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&index_path).unwrap()).unwrap();
    let files = index["weight_map"].as_object_mut().unwrap();
    let mut header = serde_json::Map::new();
    let root = "model.language_model.layers.1.ple.ple_embedding";
    for (at, name) in ["ngram_heads_vocab_sizes", "ngram_heads_offsets"]
        .iter()
        .enumerate()
    {
        header.insert(
            format!("{root}.{name}"),
            json!({"dtype": "I64", "shape": [4], "data_offsets": [at * 32, at * 32 + 32]}),
        );
    }
    for shard in 0..4 {
        let start = 64 + shard * shard_bytes;
        header.insert(
            format!("{root}.ngram_embedding.shard_{shard}.weight"),
            json!({
                "dtype": "BF16", "shape": [shard_rows, 8], "data_offsets": [start, start + shard_bytes]
            }),
        );
    }
    for name in header.keys() {
        assert!(
            files
                .insert(name.clone(), "table.safetensors".into())
                .is_some(),
            "{name}"
        );
    }
    std::fs::write(index_path, index.to_string()).unwrap();

    let header = serde_json::to_vec(&header).unwrap();
    let mut file = std::fs::File::create(dir.join("table.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    for value in sizes.iter().chain(&offsets) {
        file.write_all(&value.to_le_bytes()).unwrap();
    }
    let length = 8 + header.len() as u64 + 64 + 4 * shard_bytes;
    assert!(length > 1 << 40);
    file.set_len(length).unwrap();
}

/// A snapshot loads and answers in the same memory whatever the size of its lookup table.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_lookup_table_stays_in_its_file() {
    on_cpu(|| {
        let cost = |dir: &Path| {
            let before = mlx_rs::memory::get_active_memory();
            let provider = load(dir);
            let loaded = mlx_rs::memory::get_active_memory() - before;
            mlx_rs::memory::reset_peak_memory();
            assert!(run(&provider, &text_request("a b")).0.usage.prompt_tokens > 0);
            (loaded, mlx_rs::memory::get_peak_memory() - before)
        };
        let dir = snapshot();
        let fp32 =
            || crate::models::qwen35::with_compute_dtype(Dtype::Float32, || cost(dir.path()));
        let (loaded, peak) = fp32();
        grow_table(dir.path());
        let (loaded_grown, peak_grown) = fp32();
        println!("loaded {loaded} and {loaded_grown} bytes, peak {peak} and {peak_grown}");
        assert!(loaded_grown.abs_diff(loaded) < 1 << 20);
        assert!(peak_grown.abs_diff(peak) < 1 << 20);
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::the_lookup_table_stays_in_its_file");
    });
}
