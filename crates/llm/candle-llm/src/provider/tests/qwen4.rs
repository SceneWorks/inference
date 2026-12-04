//! Qwen4 through the Candle provider (SW-7377), on the tiny random checkpoint of
//! `testdata/qwen4`. Tests that run the decoder belong to the explicit model-proof workflow.

use core_llm::{
    PrepareSpec, PromptSegment, Quantize, Role, Sampling, Speculative, SpeculativeProposer,
    TextLlm, TextLlmRequest, ThinkingMode, ToolCall, ToolSpec,
};
use serde_json::json;
use std::collections::HashMap;

use super::super::*;
use super::spec_at;
use crate::decode::ConstraintMask;

fn testdata(name: &str) -> std::path::PathBuf {
    std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4")).join(name)
}

/// The tiny checkpoint laid out as the published repository is: the tokenizer in its own folder and
/// no chat template.
fn snapshot() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for file in std::fs::read_dir(testdata("tiny")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.path().join(file.file_name())).unwrap();
    }
    std::fs::write(
        dir.path().join("generation_config.json"),
        json!({"eos_token_id": [IM_END, END_OF_TEXT]}).to_string(),
    )
    .unwrap();
    let tokenizer = dir.path().join("tokenizer-compat");
    std::fs::create_dir(&tokenizer).unwrap();
    std::fs::copy(
        testdata("tiny_tokenizer.json"),
        tokenizer.join("tokenizer.json"),
    )
    .unwrap();
    dir
}

const IM_END: u32 = 241;
const TOOL_CALL: u32 = 242;
const TOOL_CALL_END: u32 = 243;
const THINK_END: u32 = 245;
const END_OF_TEXT: u32 = 250;

fn load(dir: &std::path::Path) -> LlamaProvider {
    let mut provider = LlamaProvider::load(&spec_at(dir, None)).unwrap();
    // The tiny patches are 4 pixels wide, so the published minimum is more tokens than the tiny
    // context holds.
    provider.vision.as_mut().unwrap().processor.min_pixels = 64;
    provider
}

fn request(content: Vec<Content>) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message {
            role: Role::User,
            content,
            thinking: None,
            tool_calls: Vec::new(),
        }],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
}

/// The request `generate_tiny_requests.py` made for `case`, its prompt ids, its logits and the 16
/// tokens transformers continues it with.
fn reference(case: &str) -> (TextLlmRequest, Vec<i32>, Tensor, Vec<u32>) {
    let tensors =
        candle_core::safetensors::load(testdata("tiny_requests.safetensors"), &Device::Cpu)
            .unwrap();
    let get = |name: &str| tensors[&format!("{case}.{name}")].clone();
    let frames = get("frames");
    let (count, height, width, _) = frames.dims4().unwrap();
    let frames: Vec<ImageRef> = (0..count)
        .map(|i| {
            let pixels = frames.get(i).unwrap().flatten_all().unwrap();
            ImageRef::new(width as u32, height as u32, pixels.to_vec1().unwrap()).unwrap()
        })
        .collect();
    let content = match case {
        "image" => vec![
            Content::text("Describe "),
            Content::Image(frames[0].clone()),
            Content::text(" in two words."),
        ],
        _ => {
            let timestamps = (0..count).map(|i| i as f32 * 0.5).collect();
            vec![
                Content::Video(VideoRef::new(frames, timestamps).unwrap()),
                Content::text("What changes?"),
            ]
        }
    };
    let ids = |name: &str| -> Vec<i64> { get(name).to_vec1().unwrap() };
    (
        request(content),
        ids("input_ids").into_iter().map(|id| id as i32).collect(),
        get("logits"),
        ids("greedy").into_iter().map(|id| id as u32).collect(),
    )
}

fn media_requests_match_transformers(case: &str) {
    let dir = snapshot();
    let provider = load(dir.path());
    let (request, expanded, expected, greedy) = reference(case);

    // The provider's own prompt: the template's tokens, with one placeholder per merged patch.
    let (_, prompt) = provider
        .render_request(&request, &request.messages)
        .unwrap();
    let prepared = provider
        .prepare_multimodal(&prompt, &request.messages)
        .unwrap();
    assert_eq!(prepared.expanded_ids, expanded);

    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    // The largest and the average logit difference.
    let gap = |hashed: &[i32]| -> (f32, f32) {
        let mut cache = model.new_cache();
        cache.set_prompt_ids(hashed);
        let (t, h, w, _) = &prepared.positions;
        let (logits, _) = model
            .forward_from_embeds_deepstack_with_hidden(
                &prepared.embeds,
                [t, h, w],
                &mut cache,
                &prepared.visual_pos_mask,
                &prepared.deepstack,
            )
            .unwrap();
        let logits = logits.squeeze(0).unwrap().to_dtype(DType::F32).unwrap();
        let logits = logits.to_device(&Device::Cpu).unwrap();
        let gap = (logits - &expected).unwrap().abs().unwrap();
        let [largest, mean] = [gap.max_all(), gap.mean_all()].map(|t| t.unwrap().to_scalar());
        (largest.unwrap(), mean.unwrap())
    };
    // The lookup reads the placeholder ids. Without them a logit moves by far more than rounding.
    let no_placeholders: Vec<i32> = expanded
        .iter()
        .map(|&id| if id >= 253 { 0 } else { id })
        .collect();
    let (ours, other) = (gap(&expanded), gap(&no_placeholders));
    println!("{case}: logit differences {ours:?}, without placeholder ids {other:?}");
    // The reference ran in f32. A GPU computes in bf16, where rounding decides some greedy tokens
    // and single logits, so there the average counts. In bf16 on the CPU (with a widened matrix
    // product) it was 0.019 for the image and 0.022 for the video, and 0.136 and 0.167 without the
    // placeholder ids; transformers' own bf16 is 0.026 and 0.030 from its f32.
    let exact = model.compute_dtype() == DType::F32;
    if exact {
        assert!(ours.0 < 5e-4 && other.0 > 0.05);
    } else {
        assert!(ours.1 < 0.045 && other.1 > 0.1);
    }

    // A whole request, on the engine and on the plain loop.
    let replies = [DecodePath::StepModel, DecodePath::Reference].map(|path| {
        let mut provider = load(dir.path());
        provider.set_decode_path(path).unwrap();
        let out = provider.generate(&request, &mut |_| {}).unwrap();
        assert_eq!(out.usage.prompt_tokens as usize, expanded.len());
        out.text
    });
    assert_eq!(replies[0], replies[1]);
    if exact {
        assert_eq!(
            replies[0],
            provider.tokenizer.decode(&greedy, true).unwrap()
        );
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn an_image_request_matches_transformers() {
    media_requests_match_transformers("image");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::an_image_request_matches_transformers");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_video_request_matches_transformers() {
    media_requests_match_transformers("video");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_video_request_matches_transformers");
}

/// What the loaded model says about itself comes from its config, and the parts of the checkpoint
/// this runtime does not run are named.
#[test]
fn a_qwen4_snapshot_loads_with_its_own_capabilities() {
    let dir = snapshot();
    let spec = spec_at(dir.path(), None);
    assert!(can_load(&spec));
    assert!(can_load_vision(&spec));
    let provider = load(dir.path());
    let capabilities = &provider.descriptor().capabilities;
    assert!(capabilities.supports_vision && capabilities.supports_video);
    assert!(capabilities.supports_tools && capabilities.supports_thinking);
    assert!(capabilities.supports_preserve_thinking);
    assert_eq!(
        capabilities.reasoning_efforts,
        [
            ReasoningEffort::XHigh,
            ReasoningEffort::High,
            ReasoningEffort::Low
        ]
    );
    assert_eq!(capabilities.max_context_tokens, 1024);
    assert_eq!(provider.stop_tokens, [IM_END as i32, END_OF_TEXT as i32]);
    let mtp = capabilities.proposer(SpeculativeProposer::Mtp).unwrap();
    assert_eq!(mtp.recommended_depth, core_llm::MTP_RECOMMENDED_DEPTH);
    assert!(provider.load_report().unwrap().fallbacks.is_empty());
}

/// The published config, which no tiny geometry stands in for.
#[test]
fn the_published_config_is_claimed_and_a_changed_one_is_not() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(testdata("config.json")).unwrap()).unwrap();
    let spec = spec_at(dir.path(), None);
    std::fs::write(&path, config.to_string()).unwrap();
    assert!(can_load(&spec) && can_load_vision(&spec));
    let parsed = crate::models::Qwen35Config::from_json(&config).unwrap();
    let descriptor = descriptor_for_qwen35(&parsed, &Device::Cpu);
    assert_eq!(descriptor.capabilities.max_context_tokens, 1_048_576);

    config["text_config"]["hc_count"] = json!(1);
    std::fs::write(&path, config.to_string()).unwrap();
    assert!(!can_load(&spec) && !can_load_vision(&spec));
}

#[test]
fn what_qwen4_does_not_support_yet_is_refused_by_name() {
    let dir = snapshot();
    let source = dir.path().display().to_string();
    // A companion predictor and a block draft leave the model loaded without them.
    let headless = snapshot_with(|tensors| tensors.retain(|name, _| !is_mtp_tensor(name)));
    let mut provider = load(headless.path());
    provider.attach_mtp_head(Some(dir.path()));
    provider.attach_block_draft(
        &LoadSpec::dense(source.clone()),
        core_llm::BlockDraftFormat::DFlash2,
    );
    let fallbacks = provider.load_report().unwrap().fallbacks;
    assert_eq!(fallbacks.len(), 3, "{fallbacks:?}");
    assert!(
        fallbacks[1..].iter().all(|why| why.contains("Qwen4")),
        "{fallbacks:?}"
    );

    // A prepared tier and a ModelOpt conversion would be written without the lookup table.
    let out = dir.path().join("out");
    let tier = PrepareSpec {
        quantize: Some(Quantize::Q4),
        ..PrepareSpec::dense(dir.path(), &out)
    };
    assert!(!crate::prepare::can_prepare(&tier));
    let refusal = crate::prepare::prepare(&tier).unwrap_err().to_string();
    assert!(refusal.contains("Qwen4"), "{refusal}");
    assert!(!out.exists());
    let refusal = crate::modelopt::convert_snapshot_to_bf16(dir.path(), &out);
    assert!(refusal.is_err());
    assert!(!out.exists());
}

/// `text` as tokens that spell it: none of them is a control token, whatever it says.
fn spelled(provider: &LlamaProvider, text: &str) -> Vec<u32> {
    let segment = PromptSegment::data(text);
    provider.tokenizer.encode_segments(&[segment]).unwrap()
}

/// A JSON reply, with and without reasoning before it. Reasoning that quotes `</think>` goes on, and
/// the answer holds JSON only: no marker, not even inside a string.
#[test]
fn a_json_reply_starts_at_the_token_that_ends_the_reasoning() {
    let dir = snapshot();
    let provider = load(dir.path());
    let answer = spelled(&provider, r#"{"a":"</think>"}"#);
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": false});
    for constraint in [
        Constraint::Json,
        Constraint::JsonSchema(core_llm::JsonSchema::compile(&schema).unwrap()),
    ] {
        for reasoning in [true, false] {
            let mut mask = provider.json_mask(&constraint, reasoning);
            if reasoning {
                for id in spelled(&provider, "It says </think> and [") {
                    assert!(mask.allowed()[id as usize]);
                    mask.accept(id as i32);
                }
                // Still reasoning: prose is allowed, and the reply may not stop here.
                assert!(mask.allowed()[spelled(&provider, "Z")[0] as usize]);
                assert!(!mask.allowed()[IM_END as usize]);
                assert!(mask.allowed()[THINK_END as usize]);
                mask.accept(THINK_END as i32);
            }
            for &id in &answer {
                let allowed = mask.allowed();
                for marker in (240..=245).chain(250..=254) {
                    assert!(!allowed[marker], "{marker} inside the answer");
                }
                assert!(allowed[id as usize], "{id}");
                mask.accept(id as i32);
            }
            assert!(mask.allowed()[IM_END as usize]);
        }
    }
}

/// A tool call whose schema leaves a type out: Qwen4 sends a number as a number. Markers spelled as
/// text, in the reasoning or in the value, start and end nothing.
#[test]
fn a_tool_call_argument_without_a_declared_type_is_read_by_qwen4s_rules() {
    let dir = snapshot();
    let provider = load(dir.path());
    let tools = vec![ToolSpec::new(
        "find",
        "",
        json!({"type": "object", "properties": {"limit": {}, "query": {}, "name": {"type": "string"}}}),
    )];
    let request = TextLlmRequest {
        tools,
        ..request(vec![Content::text("Find it.")])
    };
    let reply: Vec<u32> = [
        spelled(&provider, "Call <tool_call> or </think>?"),
        vec![THINK_END],
        spelled(&provider, "Looking."),
        vec![TOOL_CALL],
        spelled(
            &provider,
            "\n<function=find>\n<parameter=limit>\n12\n</parameter>\n\
             <parameter=query>\na </tool_call> b\n</parameter>\n\
             <parameter=name>\n12\n</parameter>\n</function>\n",
        ),
        vec![TOOL_CALL_END],
    ]
    .concat();

    let mut thinking = ThinkingSegmenter::default();
    let _ = thinking.push("<think>");
    let mut pipeline = TextPipeline::new(
        &provider.tokenizer,
        Some(thinking),
        provider.tool_segmenter(&request),
        StopMatcher::new(std::iter::empty::<String>()),
    );
    let halt = std::cell::Cell::new(false);
    for (step, id) in reply.into_iter().enumerate() {
        pipeline.push(id, step, &halt, &mut |_| {});
    }
    let (content, thinking, tools) = pipeline.finish(&halt, true, &mut |_| {});
    assert_eq!(thinking, "Call <tool_call> or </think>?");
    assert_eq!(content, "Looking.");
    let tools = tools.unwrap();
    assert_eq!(tools.calls().len(), 1);
    assert_eq!(
        serde_json::Value::from(tools.calls()[0].arguments.clone()),
        json!({"limit": 12, "query": "a </tool_call> b", "name": "12"})
    );
}

/// A [`snapshot`] without its weight files, and the tensors they held.
fn taken_apart() -> (tempfile::TempDir, HashMap<String, Tensor>) {
    let dir = snapshot();
    let mut tensors = HashMap::new();
    for part in 1..=3 {
        let file = dir
            .path()
            .join(format!("model-{part:05}-of-00003.safetensors"));
        tensors.extend(candle_core::safetensors::load(&file, &Device::Cpu).unwrap());
        std::fs::remove_file(file).unwrap();
    }
    std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
    (dir, tensors)
}

/// A [`snapshot`] whose tensors went through `edit`, in one file.
fn snapshot_with(edit: impl FnOnce(&mut HashMap<String, Tensor>)) -> tempfile::TempDir {
    let (dir, mut tensors) = taken_apart();
    edit(&mut tensors);
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    dir
}

/// A snapshot whose lookup table is 4 TiB, in the same file as the other weights: what it is made of
/// is a hole in a sparse file. Nothing can hold the table in memory, whole or a shard at a time.
#[cfg(unix)]
fn snapshot_with_a_table_larger_than_any_memory() -> tempfile::TempDir {
    use std::io::Write;
    const SHARDS: u64 = 4;
    const ROW_BYTES: u64 = 8 * 2;
    let (dir, mut tensors) = taken_apart();

    // Four heads of 2^36 rows or a few more: the head sizes are the next four primes.
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["text_config"]["ngram_vocab_size_base"] = json!(1u64 << 36);
    std::fs::write(&path, config.to_string()).unwrap();
    let sizes: Vec<i64> = ((1i64 << 36)..)
        .filter(|n| (2..).take_while(|d| d * d <= *n).all(|d| n % d != 0))
        .take(4)
        .collect();
    let offsets: Vec<i64> = (0..4).map(|head| sizes[..head].iter().sum()).collect();
    let rows = (sizes.iter().sum::<i64>() as u64).next_multiple_of(8);
    let table = "model.language_model.layers.1.ple.ple_embedding";
    tensors.retain(|name, _| !name.contains(".shard_"));
    for (name, values) in [("vocab_sizes", sizes), ("offsets", offsets)] {
        let name = format!("{table}.ngram_heads_{name}");
        tensors.insert(name, Tensor::new(values, &Device::Cpu).unwrap());
    }

    // The small tensors as candle writes them, then the table's shards behind them.
    let small = dir.path().join("small.safetensors");
    candle_core::safetensors::save(&tensors, &small).unwrap();
    let bytes = std::fs::read(&small).unwrap();
    std::fs::remove_file(small).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[8..data]).unwrap();
    let mut end = (bytes.len() - data) as u64;
    let per_shard = rows.div_ceil(SHARDS);
    for shard in 0..SHARDS {
        let rows = per_shard.min(rows - shard * per_shard);
        let start = end;
        end += rows * ROW_BYTES;
        header[format!("{table}.ngram_embedding.shard_{shard}.weight")] =
            json!({"dtype": "BF16", "shape": [rows, 8], "data_offsets": [start, end]});
    }
    let mut header = header.to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.write_all(&bytes[data..]).unwrap();
    file.set_len((8 + header.len()) as u64 + end).unwrap();
    assert!(file.metadata().unwrap().len() > 4 << 40);
    dir
}

/// The lookup table stays in its file: a table no machine could load loads, the model holds the same
/// weights as with the small one, and the load is admitted at the same price.
#[cfg(unix)]
#[test]
fn a_lookup_table_is_never_loaded() {
    let (small, huge) = (snapshot(), snapshot_with_a_table_larger_than_any_memory());
    let held = |dir: &std::path::Path| {
        let census = load(dir).load_record().census.unwrap();
        format!("{census:?}")
    };
    assert_eq!(held(small.path()), held(huge.path()));
    for cuda in [false, true] {
        let price = |dir: &std::path::Path| {
            let price = LlamaProvider::load_memory_estimate(&spec_at(dir, None), cuda).unwrap();
            assert!(price.payload_bytes < 1 << 20, "{}", price.payload_bytes);
            price
        };
        let (small, huge) = (price(small.path()), price(huge.path()));
        assert!(huge.payload_bytes <= small.payload_bytes + 4096);
        assert!(huge.device_required_bytes <= small.device_required_bytes.map(|b| b + 8192));
    }
}

/// The shape the published checkpoint gives the tensor `name`, of a layer or a vision block by its
/// name within it.
#[cfg(unix)]
fn published_shape(name: &str) -> Vec<u64> {
    let (head, tail) = name.rsplit_once('.').unwrap();
    let bias = tail == "bias";
    let shape: &[u64] = match head {
        "lm_head" | "model.language_model.embed_tokens" => &[248_320, 2048],
        "mlp.experts" if tail == "gate_up_proj" => &[256, 1024, 2048],
        "mlp.experts" => &[256, 2048, 512],
        "mlp.gate" => &[256, 2048],
        "mlp.shared_expert.down_proj" => &[2048, 512],
        "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj" => &[512, 2048],
        "mlp.shared_expert_gate" => &[1, 2048],
        "linear_attn" => &[32],
        "linear_attn.in_proj_a" | "linear_attn.in_proj_b" => &[32, 2048],
        "linear_attn.in_proj_qkv" => &[8192, 2048],
        "linear_attn.in_proj_z" => &[4096, 2048],
        "linear_attn.conv1d" => &[8192, 1, 4],
        "linear_attn.norm" => &[128],
        "linear_attn.out_proj" => &[2048, 4096],
        "self_attn.indexer.index_qk_proj" => &[640, 2048],
        "self_attn.indexer.k_layernorm" | "self_attn.indexer.q_layernorm" => &[128],
        "self_attn.k_norm" | "self_attn.q_norm" => &[256],
        "self_attn.k_proj" | "self_attn.v_proj" => &[512, 2048],
        "self_attn.o_proj" => &[2048, 4096],
        "self_attn.q_proj" => &[8192, 2048],
        "ple.conv1d" => &[8192, 1, 4],
        "ple.key_proj" => &[8192, 2048],
        "ple.value_proj" => &[2048, 2048],
        "ple.norm_conv" | "ple.norm_key" | "ple.norm_query" => &[8192],
        "attn.proj" => &[1152, 1152],
        "attn.qkv" => &[3456, 1152],
        "mlp.linear_fc1" => &[4304, 1152],
        "mlp.linear_fc2" => &[1152, 4304],
        "norm1" | "norm2" | "model.visual.merger.norm" => &[1152],
        "model.visual.merger.linear_fc1" => &[4608, 4608],
        "model.visual.merger.linear_fc2" => &[2048, 4608],
        "model.visual.patch_embed.proj" => &[1152, 3, 2, 16, 16],
        "model.visual.pos_embed" => &[2304, 1152],
        _ if head.ends_with("block_inject_weight") => &[4, 8192],
        _ if head.ends_with("input_mix_weight_down") => &[256, 8192],
        _ if head.ends_with("input_mix_weight_up") => &[8192, 256],
        _ if head.ends_with("hc_norm") => &[8192],
        _ => panic!("{name}"),
    };
    shape[..if bias { 1 } else { shape.len() }].to_vec()
}

/// The published checkpoint as far as its admission reads it: the config, and the header of every
/// tensor over a hole in a sparse file. It leaves out the MTP head, which only a load that drafts
/// with it holds. The names are the tiny checkpoint's, whose layers alternate the same way.
#[cfg(unix)]
fn published_headers() -> tempfile::TempDir {
    use std::io::Write;
    let (dir, tiny) = taken_apart();
    std::fs::copy(testdata("config.json"), dir.path().join("config.json")).unwrap();
    let (mut header, mut end) = (serde_json::Map::new(), 0);
    let mut put = |name: String, shape: Vec<u64>| {
        let start = end;
        end += 2 * shape.iter().product::<u64>();
        header.insert(
            name,
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}),
        );
    };
    for name in tiny.keys() {
        let numbered = ["model.language_model.layers.", "model.visual.blocks."]
            .into_iter()
            .find_map(|stack| {
                let (index, part) = name.strip_prefix(stack)?.split_once('.')?;
                Some((stack, index.parse::<usize>().unwrap(), part))
            });
        match numbered {
            _ if name.starts_with("mtp.") => {}
            Some((_, _, part)) if part.starts_with("ple.ple_embedding.") => {}
            None => put(name.clone(), published_shape(name)),
            Some((_, _, part)) if part.starts_with("ple.") => {
                put(name.clone(), published_shape(part));
            }
            Some(("model.visual.blocks.", 0, part)) => {
                for block in 0..27 {
                    let name = format!("model.visual.blocks.{block}.{part}");
                    put(name, published_shape(part));
                }
            }
            Some((stack @ "model.language_model.layers.", kind @ (0 | 3), part)) => {
                for layer in (0..40).filter(|layer| (layer % 4 == 3) == (kind == 3)) {
                    put(format!("{stack}{layer}.{part}"), published_shape(part));
                }
            }
            Some(_) => {}
        }
    }
    put(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".into(),
        vec![1 << 36, 8],
    );
    let header = serde_json::Value::from(header).to_string();
    let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + end).unwrap();
    dir
}

/// The published model is admitted at what it holds, its weights without the lookup table, plus the
/// headroom that covers the copies a load makes of one layer's experts and of the vision tower.
#[cfg(unix)]
#[test]
fn the_published_checkpoint_is_admitted_at_its_weights_without_the_table() {
    const WEIGHTS: u64 = 70_968_356_576;
    const LAYER_EXPERTS: u64 = 1_610_612_736;
    const VISION_TOWER: u64 = 893_142_496;
    let dir = published_headers();
    let price = LlamaProvider::load_memory_estimate(&spec_at(dir.path(), None), true).unwrap();
    let mut header = [0; 8];
    let mut file = std::fs::File::open(dir.path().join("model.safetensors")).unwrap();
    std::io::Read::read_exact(&mut file, &mut header).unwrap();
    assert_eq!(
        price.payload_bytes,
        8 + u64::from_le_bytes(header) + WEIGHTS
    );
    let device = price.device_required_bytes.unwrap();
    println!("{} bytes held, {device} admitted", price.payload_bytes);
    assert!(device > WEIGHTS + LAYER_EXPERTS + 2 * VISION_TOWER);
    assert!(device < WEIGHTS / 4 * 5 + (1 << 30), "{device}");
}

/// And it decodes: the rows it reads are holes, so the reply is that of a small table of zeros.
#[cfg(unix)]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_table_larger_than_any_memory_decodes() {
    let (zeros, mut tensors) = taken_apart();
    for (name, tensor) in &mut tensors {
        if name.contains(".shard_") {
            *tensor = tensor.zeros_like().unwrap();
        }
    }
    candle_core::safetensors::save(&tensors, zeros.path().join("model.safetensors")).unwrap();
    let reply = |dir: &std::path::Path| {
        let request = request(vec![Content::text("Hello there.")]);
        load(dir).generate(&request, &mut |_| {}).unwrap()
    };
    let huge = reply(snapshot_with_a_table_larger_than_any_memory().path());
    assert_eq!(huge.usage.generated_tokens, 16);
    assert_eq!(huge.text, reply(zeros.path()).text);
    assert_ne!(huge.text, reply(snapshot().path()).text);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_table_larger_than_any_memory_decodes");
}

/// What differs between the requests the tests below compare: text, an image, and a JSON reply,
/// with reasoning before the answer and without.
fn kinds() -> Vec<(String, TextLlmRequest)> {
    let schema = json!({
        "type": "object",
        "properties": {"a": {"type": "boolean"}, "b": {"type": "boolean"}},
        "required": ["a", "b"],
        "additionalProperties": false
    });
    let schema = Constraint::JsonSchema(core_llm::JsonSchema::compile(&schema).unwrap());
    let text = request(vec![Content::text("abcabcabcabcabcabc")]);
    let json = TextLlmRequest {
        constraint: Some(schema),
        ..text.clone()
    };
    let mut kinds = Vec::new();
    for (name, request) in [
        ("text", text),
        ("image", reference("image").0),
        ("json", json),
    ] {
        for thinking in [ThinkingMode::Disabled, ThinkingMode::Enabled] {
            let request = TextLlmRequest {
                max_new_tokens: 64,
                thinking,
                ..request.clone()
            };
            kinds.push((format!("{name}, thinking {thinking:?}"), request));
        }
    }
    kinds
}

/// A [`snapshot`] whose attention selects `budget` tokens, and whose model is eager to stop
/// reasoning, so that an answer follows its thoughts. The tiny budget is 12 tokens, which every
/// prompt here passes; 2048 is the published one, which none does.
///
/// The random head's drafts are right by chance only. Where `head_agrees`, every block adds a tenth
/// of what it did, so a reply depends on the last token more than on the others, and the head mixes
/// the next token's embedding as the target does: its drafts are right if it gets the right token.
fn snapshot_with_budget(budget: usize, head_agrees: bool) -> tempfile::TempDir {
    let dir = snapshot_with(|tensors| {
        let scaled = |tensor: &Tensor, by: &[f32]| {
            let by = Tensor::new(by, &Device::Cpu)?.unsqueeze(1)?;
            let tensor = tensor.to_dtype(DType::F32)?.broadcast_mul(&by)?;
            tensor.to_dtype(DType::BF16)
        };
        let by: Vec<f32> = (0..256)
            .map(|id| if id == THINK_END { 3.0 } else { 1.0 })
            .collect();
        let head = tensors.get_mut("lm_head.weight").unwrap();
        *head = scaled(head, &by).unwrap();
        if !head_agrees {
            return;
        }
        for (name, tensor) in tensors.iter_mut() {
            let adds = [
                "o_proj.weight",
                "out_proj.weight",
                "down_proj",
                "down_proj.weight",
            ];
            let adds = adds.iter().any(|end| name.ends_with(&format!(".{end}")))
                || name == "mtp.fc_hidden.weight";
            if adds && !name.contains("visual") {
                *tensor = scaled(tensor, &[0.1]).unwrap();
            }
        }
        for part in ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"] {
            let mixer = format!("hyper_connection_mixer.{part}.weight");
            let target = tensors[&format!("model.language_model.{mixer}")].clone();
            tensors.insert(format!("mtp.{mixer}"), target);
        }
        let same = Tensor::eye(32, DType::BF16, &Device::Cpu).unwrap();
        tensors.insert("mtp.fc_embedding.weight".into(), same);
    });
    edit_config(dir.path(), |config| {
        config["indexer_budget"] = json!(budget)
    });
    dir
}

fn edit_config(dir: &std::path::Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut config["text_config"]);
    std::fs::write(&path, config.to_string()).unwrap();
}

/// [`load`], computing in f32 on a GPU too. This model's logits lie so close together that in bf16
/// the widths of two forwards, which a GPU multiplies with different kernels, can decide a token.
fn load_exact(dir: &std::path::Path) -> LlamaProvider {
    let mut provider = load(dir);
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    if model.compute_dtype() != DType::F32 {
        let mut weights = Weights::from_dir(dir, model.device()).unwrap();
        let exact = Qwen35Model::from_weights_dtype(
            &weights,
            "model.language_model",
            model.config().clone(),
            None,
            DType::F32,
        )
        .unwrap();
        if provider.mtp.is_some() {
            let head = Qwen35Mtp::from_weights_format_consuming(&mut weights, &exact, None);
            provider.mtp = Some(head.unwrap());
        }
        provider.model = Decoder::Qwen35(exact);
    }
    provider
}

/// A reply and the tokens it was streamed as.
fn run(provider: &LlamaProvider, request: &TextLlmRequest) -> (TextLlmOutput, Vec<u32>) {
    let mut ids = Vec::new();
    let reply = provider.generate(request, &mut |event| {
        if let CoreEvent::Token { id, .. } = event {
            ids.push(id);
        }
    });
    (reply.unwrap(), ids)
}

/// Greedy replies are the plain ones token for token whichever proposer drafts, below the attention
/// budget and above it.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn speculative_requests_give_the_plain_reply() {
    let mtp = |depth| Speculative::proposer(SpeculativeProposer::Mtp, depth);
    let lookup = |depth| Speculative::proposer(SpeculativeProposer::PromptLookup, depth);
    for (budget, head_agrees) in [(12, false), (12, true), (2048, false), (2048, true)] {
        let dir = snapshot_with_budget(budget, head_agrees);
        let provider = load_exact(dir.path());
        let mut accepted = HashMap::new();
        for (name, request) in kinds() {
            // Every run prefills the whole prompt: what a reused one does has its own test.
            let fresh = |speculative| {
                provider.clear_prefix_cache();
                run(
                    &provider,
                    &TextLlmRequest {
                        speculative: Some(speculative),
                        ..request.clone()
                    },
                )
            };
            let (plain, expected) = fresh(Speculative::Off);
            assert_eq!(plain.decode.unwrap().proposer, ProposerKind::None);
            assert!(expected.len() > 8, "{name}: {}", expected.len());
            if request.thinking == ThinkingMode::Enabled {
                assert!(plain.thinking.is_some_and(|t| !t.is_empty()), "{name}");
            }
            if request.constraint.is_some() {
                let value: serde_json::Value = serde_json::from_str(&plain.text).unwrap();
                assert!(value["a"].is_boolean() && value["b"].is_boolean());
            }
            for speculative in [
                Speculative::Auto,
                mtp(1),
                mtp(3),
                mtp(MTP_MAX_DEPTH),
                lookup(1),
                lookup(PROMPT_LOOKUP_MAX_DEPTH),
            ] {
                let (out, ids) = fresh(speculative);
                let report = out.decode.unwrap();
                assert_eq!(ids, expected, "{budget}, {name}, {speculative:?}");
                assert_eq!(out.text, plain.text);
                assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
                let drafted_by = match speculative {
                    Speculative::Proposer {
                        proposer: SpeculativeProposer::PromptLookup,
                        ..
                    } => ProposerKind::PromptLookup,
                    _ => ProposerKind::Mtp,
                };
                assert_eq!(report.proposer, drafted_by, "{name}, {speculative:?}");
                if drafted_by == ProposerKind::Mtp {
                    assert!(report.proposed_tokens > 0, "{name}, {speculative:?}");
                }
                if drafted_by == ProposerKind::Mtp && head_agrees {
                    assert!(
                        report.accepted_tokens * 5 > report.proposed_tokens,
                        "{name}"
                    );
                }
                println!(
                    "{budget}, {head_agrees}, {name}, {speculative:?}: {} of {}",
                    report.accepted_tokens, report.proposed_tokens
                );
                *accepted.entry(format!("{drafted_by:?}")).or_insert(0) += report.accepted_tokens;
            }
        }
        assert!(accepted.values().all(|&n| n > 0), "{accepted:?}");
        if head_agrees {
            // In the type the provider computes in, where a draft can be off by a rounding.
            let provider = load(dir.path());
            for (name, request) in kinds().into_iter().take(4).step_by(2) {
                let speculative = Some(mtp(3));
                let request = TextLlmRequest {
                    speculative,
                    ..request
                };
                let report = run(&provider, &request).0.decode.unwrap();
                let (accepted, proposed) = (report.accepted_tokens, report.proposed_tokens);
                assert!(accepted * 2 > proposed, "{name}: {accepted} of {proposed}");
            }
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::speculative_requests_give_the_plain_reply");
}

/// A checkpoint whose head cannot run, or is not there, loads without reading or pricing it and
/// says why.
#[test]
fn a_head_that_will_not_run_is_neither_loaded_nor_priced() {
    let price = |dir: &std::path::Path| {
        let price = LlamaProvider::load_memory_estimate(&spec_at(dir, None), false).unwrap();
        price.payload_bytes
    };
    let mut head_bytes = 0;
    let whole = snapshot_with(|tensors| {
        let head = tensors.iter().filter(|(name, _)| is_mtp_tensor(name));
        head_bytes = head.map(|(_, t)| t.elem_count() as u64 * 2).sum();
    });
    let absent = snapshot_with(|tensors| tensors.retain(|name, _| !is_mtp_tensor(name)));
    let layers = snapshot_with(|_| ());
    edit_config(layers.path(), |config| {
        config["mtp_num_hidden_layers"] = json!(2);
        config["mtp"]["num_hidden_layers"] = json!(2);
        config["mtp"]["layer_types"] = json!(["full_attention", "full_attention"]);
    });
    let embeddings = snapshot_with(|_| ());
    edit_config(embeddings.path(), |config| {
        config["mtp_use_dedicated_embeddings"] = json!(true);
    });
    let device = Device::Cpu;
    let held = |dir: &std::path::Path| load(dir).load_record().census.unwrap().projections;
    for (dir, why) in [
        (&absent, "stores no `mtp.*` tensor"),
        (&layers, "declares 2 predictor layers"),
        (&embeddings, "dedicated MTP embeddings"),
    ] {
        let provider = load(dir.path());
        let fallbacks = provider.load_report().unwrap().fallbacks;
        assert!(
            fallbacks.len() == 1 && fallbacks[0].contains(why),
            "{why}: {fallbacks:?}"
        );
        let capabilities = &provider.descriptor().capabilities;
        assert!(provider.mtp.is_none());
        assert!(capabilities.proposer(SpeculativeProposer::Mtp).is_none());
        assert_eq!(
            held(dir.path()).dense.count,
            held(absent.path()).dense.count
        );
        // The other sizes differ by the file's header alone.
        let without = price(whole.path()) - head_bytes;
        assert!(price(dir.path()).abs_diff(without) < 8192, "{why}");
        assert!(head_bytes > 16384);
    }
    let weights = Weights::from_dir_without(whole.path(), &device, is_mtp_tensor).unwrap();
    assert!(weights.keys().count() > 100 && !weights.keys().any(is_mtp_tensor));
}

/// A request that drafts with the head pays for it: for the K and V and the index of its layer, as
/// they were before the drafts and as these left them, and for the residual streams of the prompt,
/// in the decoder's pieces and joined.
#[test]
fn an_mtp_route_pays_for_its_head() {
    let dir = snapshot();
    let provider = load(dir.path());
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    for (prompt, new) in [(40, 16), (100_000, 8_192)] {
        let price = |proposer| {
            let route = DecodeRoute::Engine {
                proposer,
                drafts: 3,
            };
            provider.request_bytes(route, prompt, new, 0).unwrap()
        };
        let positions = prompt + new as usize + 3;
        let layers = model.full_attention_layers() as u64;
        let kv = model.static_kv_bytes(positions) as u64 / layers;
        let head = 2 * (kv + model.mtp_index_bytes(positions));
        let streams = 2 * prompt as u64 * model.mtp_row_bytes();
        assert_eq!(
            price(ProposerKind::Mtp) - price(ProposerKind::PromptLookup),
            head + streams
        );
    }
}

/// A batch pays for each thing once: for one request it is the request's own price, but for the
/// blocks its pool rounds the K and V up to.
#[test]
fn a_batch_of_one_is_priced_as_its_request() {
    use super::super::generate::{
        qwen35_batch_peak_bytes, qwen35_batch_pool_bytes, Qwen35BatchSlotGeom,
    };
    let dir = snapshot();
    let provider = load(dir.path());
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    let geometry = provider.qwen35_batch_geometry(model).unwrap();
    for (prompt, new) in [(3_000, 100), (100_000, 8_192)] {
        let request = DecodeRoute::Reference;
        let single = provider.request_bytes(request, prompt, new, 77).unwrap();
        let workspace = provider.qwen35_prefill_workspace(model, geometry, prompt, new, 77);
        let slot = Qwen35BatchSlotGeom {
            admitted_prompt: prompt,
            max_new_tokens: new,
            single_prefill_workspace: workspace.unwrap(),
        };
        let batch = qwen35_batch_peak_bytes(geometry, &[slot], 1).unwrap();
        let pool = qwen35_batch_pool_bytes(geometry, &[slot], 1).unwrap();
        let positions = prompt + new as usize;
        let kv = model.static_kv_bytes(positions) as u64;
        let index = model.qwen4_state_bytes(positions, 0);
        // The batch counts the index by the token, so it misses its rounding.
        let difference = (batch - pool + kv).abs_diff(single);
        assert!(difference < index / 4, "{difference} of {single}, {index}");
    }
}

/// With room for the model and none for its head, the model loads without it and says so. With
/// less, the load is refused as it is without a head.
#[test]
fn a_head_that_does_not_fit_is_left_out() {
    let cuda = crate::device::select_device().unwrap().is_cuda();
    let whole = snapshot_with(|_| ());
    let absent = snapshot_with(|tensors| tensors.retain(|name, _| !is_mtp_tensor(name)));
    let required = |dir: &std::path::Path| {
        let price = LlamaProvider::load_memory_estimate(&spec_at(dir, None), cuda).unwrap();
        price
            .device_required_bytes
            .unwrap_or(price.host_required_bytes)
    };
    let (with, without) = (required(whole.path()), required(absent.path()));
    assert!(with > without);
    let load_in = |bytes: u64| {
        let _memory = super::prefix_cache::MemoryOverride::set(bytes);
        LlamaProvider::load(&spec_at(whole.path(), None))
    };
    assert!(load_in(with).unwrap().mtp.is_some());
    let provider = load_in(with - 1).unwrap();
    assert!(provider.mtp.is_none());
    let fallbacks = provider.load_report().unwrap().fallbacks;
    assert!(
        fallbacks.len() == 1 && fallbacks[0].starts_with("mtp: no room for the head"),
        "{fallbacks:?}"
    );
    assert!(load_in(without / 2).is_err());
}

/// A request drafts with the most its memory has room for, and names what it went without: the head
/// at a shallower depth before prompt lookup, and that before plain decoding. An explicit `mtp`
/// that does not fit runs plain. A model without a head names that. The memory is chosen from the
/// prices, which depend on the device: the head at one draft can cost less than prompt lookup at
/// its recommended depth.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_request_without_room_for_the_head_runs_without_it() {
    let dir = snapshot_with_budget(12, false);
    let provider = load_exact(dir.path());
    let ask = |speculative| TextLlmRequest {
        speculative: Some(speculative),
        max_new_tokens: 24,
        ..request(vec![Content::text("abcde ".repeat(100))])
    };
    let prompt = provider
        .render_request(&ask(Speculative::Off), &ask(Speculative::Off).messages)
        .unwrap()
        .1
        .len();
    let price = |proposer, drafts| {
        let route = DecodeRoute::Engine { proposer, drafts };
        provider.request_bytes(route, prompt, 24, 0).unwrap()
    };
    for drafts in 1..=PROMPT_LOOKUP_MAX_DEPTH {
        // The head is warmed from the four streams of every prompt token.
        let (mtp, lookup) = (
            price(ProposerKind::Mtp, drafts),
            price(ProposerKind::PromptLookup, drafts),
        );
        assert!(
            mtp > lookup + prompt as u64 * 4 * 32 * 2,
            "{drafts}: {mtp}, {lookup}"
        );
    }
    let capabilities = &provider.descriptor().capabilities;
    let mtp_depth = capabilities.mtp.unwrap().recommended_draft_tokens;
    let halves = |depth: u32| std::iter::successors(Some(depth), |&d| (d > 1).then_some(d / 2));
    let choices: Vec<(ProposerKind, u32)> = halves(mtp_depth)
        .map(|depth| (ProposerKind::Mtp, depth))
        .chain(
            halves(core_llm::PROMPT_LOOKUP_RECOMMENDED_DEPTH)
                .map(|depth| (ProposerKind::PromptLookup, depth)),
        )
        .chain([(ProposerKind::None, 0)])
        .collect();
    let plain = run(&provider, &ask(Speculative::Off)).1;
    let run_in = |memory, speculative| {
        provider.clear_prefix_cache();
        let _memory = super::prefix_cache::MemoryOverride::set(memory);
        let (out, ids) = run(&provider, &ask(speculative));
        assert_eq!(ids, plain, "{memory}, {speculative:?}");
        out.decode.unwrap()
    };
    let mut taken = Vec::new();
    for &(proposer, depth) in &choices {
        let memory = price(proposer, depth);
        let (proposer, depth) = *choices
            .iter()
            .find(|&&(proposer, depth)| price(proposer, depth) <= memory)
            .unwrap();
        let report = run_in(memory, Speculative::Auto);
        let adaptive = report.adaptive_speculative.unwrap();
        assert_eq!(
            (adaptive.initial_proposer, adaptive.initial_depth),
            (proposer, depth),
            "{memory}: {:?}",
            report.fallbacks
        );
        let mut expected = Vec::new();
        if proposer != ProposerKind::Mtp {
            expected.push(core_llm::MTP_NOT_ADMITTED.to_string());
        }
        if proposer == ProposerKind::None {
            expected.push(core_llm::PROMPT_LOOKUP_NOT_ADMITTED.to_string());
        }
        let recommended = match proposer {
            ProposerKind::Mtp => mtp_depth,
            ProposerKind::PromptLookup => core_llm::PROMPT_LOOKUP_RECOMMENDED_DEPTH,
            _ => 0,
        };
        if depth < recommended {
            expected.push(core_llm::auto_depth_not_admitted(
                proposer,
                recommended,
                depth,
            ));
        }
        assert_eq!(report.fallbacks, expected, "{memory}");
        taken.push((proposer, depth));
    }
    assert!(taken.contains(&(ProposerKind::Mtp, 1)) && taken.contains(&(ProposerKind::None, 0)));

    let mtp = Speculative::proposer(SpeculativeProposer::Mtp, 3);
    let memory = price(ProposerKind::Mtp, 3);
    let report = run_in(memory, mtp);
    assert_eq!(report.proposer, ProposerKind::Mtp);
    assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
    let report = run_in(memory - 1, mtp);
    assert_eq!(report.proposer, ProposerKind::None);
    assert_eq!(report.fallbacks, [core_llm::MTP_NOT_ADMITTED]);

    // A model that has no head says so too, and `auto` drafts from the prompt.
    let absent = snapshot_with(|tensors| tensors.retain(|name, _| !is_mtp_tensor(name)));
    let provider = load_exact(absent.path());
    let (out, _) = run(&provider, &ask(Speculative::Auto));
    assert_eq!(out.decode.unwrap().proposer, ProposerKind::PromptLookup);
    let report = run(&provider, &ask(mtp)).0.decode.unwrap();
    assert_eq!(report.proposer, ProposerKind::None);
    assert!(
        report.fallbacks.len() == 1 && report.fallbacks[0].contains("mtp"),
        "{:?}",
        report.fallbacks
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_request_without_room_for_the_head_runs_without_it");
}

/// The second turn of a conversation continues from what the first one left and replies as a cold
/// run does: with a tool call and its result between them, and with an image in the first turn,
/// whose text before the image is what the cache keeps. The reused part ends at every place in a
/// group of four tokens.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_second_turn_continues_from_the_first() {
    let tools = vec![ToolSpec::new(
        "find",
        "",
        json!({"type": "object", "properties": {"name": {"type": "string"}}}),
    )];
    let arguments = json!({"name": "a"}).as_object().unwrap().clone();
    let image = match reference("image").0.messages[0].content[1].clone() {
        Content::Image(image) => image,
        _ => unreachable!(),
    };
    for budget in [12, 2048] {
        let dir = snapshot_with_budget(budget, false);
        for speculative in [
            Speculative::Off,
            Speculative::proposer(SpeculativeProposer::Mtp, 3),
            Speculative::Auto,
        ] {
            for with_image in [false, true] {
                let mut places = std::collections::BTreeSet::new();
                for extra in 0..4 {
                    let provider = load_exact(dir.path());
                    let mut asked =
                        vec![Content::text("Find it. ".to_string() + &"x".repeat(extra))];
                    if with_image {
                        asked.push(Content::Image(image.clone()));
                        asked.push(Content::text("What is it?"));
                    }
                    let first = TextLlmRequest {
                        tools: tools.clone(),
                        speculative: Some(speculative),
                        ..request(asked)
                    };
                    let (reply, _) = run(&provider, &first);
                    assert_eq!(reply.decode.unwrap().prefix_hit_tokens, 0);
                    let mut second = first.clone();
                    second.messages.extend([
                        Message::assistant(reply.text)
                            .with_tool_calls(vec![ToolCall::new("find", arguments.clone())]),
                        Message::text(Role::Tool, "found"),
                        Message::user("And now?"),
                    ]);
                    let (warm, ids) = run(&provider, &second);
                    let report = warm.decode.unwrap();
                    assert!(report.prefix_hit_tokens > 12, "{report:?}");
                    assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
                    if speculative != Speculative::Off {
                        assert_eq!(report.proposer, ProposerKind::Mtp);
                        assert!(report.proposed_tokens > 0);
                    }
                    places.insert(report.prefix_hit_tokens % 4);

                    provider.clear_prefix_cache();
                    let (cold, expected) = run(&provider, &second);
                    assert_eq!(cold.decode.unwrap().prefix_hit_tokens, 0);
                    assert_eq!(
                        ids, expected,
                        "{budget}, {speculative:?}, {with_image}, {extra}"
                    );
                }
                assert_eq!(places.len(), 4, "{speculative:?}, {with_image}: {places:?}");
            }
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_second_turn_continues_from_the_first");
}

/// Up to eight requests run together, each as it would alone: text and images of different lengths,
/// JSON and reasoning, sampled and greedy, some leaving early and others taking their place.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn batched_and_constrained_requests_decode() {
    for budget in [12, 2048] {
        let dir = snapshot_with_budget(budget, false);
        let provider = load_exact(dir.path());
        let mut requests: Vec<TextLlmRequest> = kinds().into_iter().map(|(_, r)| r).collect();
        requests.push(reference("video").0);
        for (n, length) in [3usize, 41, 2, 77, 10].into_iter().enumerate() {
            requests.push(TextLlmRequest {
                max_new_tokens: 3 + 11 * n as u32,
                speculative: Some(Speculative::Auto),
                ..request(vec![Content::text("xyzw ".repeat(length))])
            });
        }
        let sampled: Vec<TextLlmRequest> = requests[..7]
            .iter()
            .enumerate()
            .map(|(n, request)| TextLlmRequest {
                sampling: Sampling {
                    temperature: 0.9,
                    top_p: 0.95,
                    ..Sampling::default()
                },
                seed: Some(n as u64),
                ..request.clone()
            })
            .collect();
        requests.extend(sampled);
        // This one does not fit the context, and the others do not notice.
        let refused = 10;
        requests[refused].messages = vec![Message::user("a ".repeat(1500))];

        for together in [requests.clone(), requests[..2].to_vec()] {
            let mut streamed = vec![Vec::new(); together.len()];
            let replies = provider.generate_batch(&together, &mut |slot, event| {
                if let CoreEvent::Token { id, .. } = event {
                    streamed[slot].push(id);
                }
            });
            for (slot, (request, reply)) in together.iter().zip(replies).enumerate() {
                if slot == refused {
                    let refusal = reply.unwrap_err().to_string();
                    assert!(refusal.contains("context"), "{refusal}");
                    continue;
                }
                let reply = reply.unwrap();
                assert_eq!(reply.decode.unwrap().path, "continuous", "slot {slot}");
                provider.clear_prefix_cache();
                let plain = TextLlmRequest {
                    speculative: Some(Speculative::Off),
                    ..request.clone()
                };
                let (alone, ids) = run(&provider, &plain);
                assert_eq!(streamed[slot], ids, "{budget}, slot {slot}");
                assert_eq!(reply.text, alone.text);
                assert_eq!(reply.thinking, alone.thinking);
                assert_eq!(reply.usage.prompt_tokens, alone.usage.prompt_tokens);
            }
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::batched_and_constrained_requests_decode");
}

/// A prompt is stopped between two of its pieces: a request canceled during the first runs neither
/// of the other two, and says that it was canceled.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_long_prompt_stops_when_its_request_is_canceled() {
    use crate::primitives::host_sync_count;
    let dir = snapshot();
    edit_config(dir.path(), |config| {
        config["max_position_embeddings"] = json!(1 << 15);
    });
    let provider = load_exact(dir.path());
    let words = Content::text("xyzw ".repeat(1700));
    let mut image = reference("image").0.messages[0].content.clone();
    image.push(words.clone());
    let work = |canceled: bool, request: &TextLlmRequest, batch: bool| {
        provider.clear_prefix_cache();
        let cancel = core_llm::CancelFlag::new();
        let (signal, before) = (cancel.clone(), host_sync_count());
        // The prompt begins, and the request is canceled before its first piece has run.
        let progress = core_llm::GenerationProgressObserver::new(move |phase| {
            if canceled && phase == Some(core_llm::GenerationPhase::Prefilling) {
                signal.cancel();
            }
        });
        let request = TextLlmRequest {
            cancel,
            progress: Some(progress),
            max_new_tokens: 1,
            ..request.clone()
        };
        let reply = if batch {
            let other = TextLlmRequest {
                max_new_tokens: 1,
                ..self::request(vec![Content::text("Hello.")])
            };
            let mut replies = provider.generate_batch(&[request, other], &mut |_, _| {});
            assert!(replies.pop().unwrap().is_ok());
            replies.pop().unwrap()
        } else {
            provider.generate(&request, &mut |_| {})
        };
        match reply {
            Err(CoreError::Canceled) => assert!(canceled),
            reply => assert!(!canceled && reply.unwrap().usage.prompt_tokens > 8192),
        }
        host_sync_count() - before
    };
    for content in [vec![words], image] {
        for (speculative, batch) in [
            (Speculative::Off, false),
            (Speculative::proposer(SpeculativeProposer::Mtp, 3), false),
            (Speculative::Off, true),
        ] {
            let request = TextLlmRequest {
                speculative: Some(speculative),
                ..request(content.clone())
            };
            let (whole, stopped) = (work(false, &request, batch), work(true, &request, batch));
            println!("{whole} host reads, {stopped} when canceled");
            // The dispatch of the experts reads once per piece in each of the eight layers.
            assert!(whole >= stopped + 2 * 8, "{stopped} of {whole}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_long_prompt_stops_when_its_request_is_canceled");
}

/// `quantize` packs what it packs of a Qwen3.5 mixture of experts, the experts and the output head
/// included, and leaves the streams' mixers, the attention index and the lookup dense.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_quantized_load_decodes_like_the_dense_one() {
    // The tiny experts are 16 wide and GGML blocks 32, so this model's are doubled.
    let (dir, mut tensors) = taken_apart();
    for (name, tensor) in &mut tensors {
        let axis = match name.rsplit_once(".mlp.") {
            Some((_, "experts.gate_up_proj")) => 1,
            Some((_, "experts.down_proj")) => 2,
            Some((_, "shared_expert.down_proj.weight")) => 1,
            Some((_, name)) if name.starts_with("shared_expert.") => 0,
            _ => continue,
        };
        *tensor = Tensor::cat(&[&*tensor, &*tensor], axis).unwrap();
    }
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for field in ["moe_intermediate_size", "shared_expert_intermediate_size"] {
        config["text_config"][field] = json!(32);
    }
    std::fs::write(&path, config.to_string()).unwrap();

    let tokens = [[72u32, 69, 76, 76, 79, 12, 34, 56, 78, 90, 11]];
    let run = |quantize| {
        let provider = LlamaProvider::load(&spec_at(dir.path(), quantize)).unwrap();
        let census = provider.load_record().census.unwrap().projections;
        if quantize.is_some() {
            // Three small matrices around each of the 16 blocks and two behind the last, two
            // attention indexes, the lookup's two, and the recurrent layers' `a` and `b`. The MTP
            // head adds its two blocks', two behind them and an attention index.
            assert_eq!(
                census.dense.count,
                (3 * 16 + 2 + 2 + 2 + 6) + (3 * 2 + 2 + 1)
            );
            assert!(census.ggml.params > 3 * census.dense.params);
            let drafted = TextLlmRequest {
                speculative: Some(Speculative::proposer(SpeculativeProposer::Mtp, 3)),
                ..request(vec![Content::text("Hello there.")])
            };
            let report = provider.generate(&drafted, &mut |_| {}).unwrap();
            let report = report.decode.unwrap();
            assert!(report.proposer == ProposerKind::Mtp && report.proposed_tokens > 0);
        }
        let Decoder::Qwen35(model) = &provider.model else {
            panic!("not the hybrid decoder");
        };
        let tokens = Tensor::new(&tokens, model.device()).unwrap();
        let logits = model.forward(&tokens, &mut model.new_cache(), 0).unwrap();
        logits.to_dtype(DType::F32).unwrap()
    };
    let dense = run(None);
    // Logits of this model are about 2, and it magnifies a rounding a hundredfold.
    for (quantize, most) in [(Quantize::Q8, 0.1), (Quantize::Q4, 0.4)] {
        let difference = (run(Some(quantize)) - &dense).unwrap().abs().unwrap();
        let difference: f32 = difference.mean_all().unwrap().to_scalar().unwrap();
        println!("{quantize:?}: {difference} on average");
        assert!(
            difference > 0.0 && difference < most,
            "{quantize:?}: {difference}"
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_quantized_load_decodes_like_the_dense_one");
}
