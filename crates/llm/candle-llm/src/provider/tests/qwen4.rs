//! Qwen4 through the Candle provider (SW-7377), on the tiny random checkpoint of
//! `testdata/qwen4`. Tests that run the decoder belong to the explicit model-proof workflow.

use core_llm::{
    PrepareSpec, PromptSegment, Quantize, Role, Sampling, Speculative, SpeculativeProposer,
    TextLlm, TextLlmRequest, ThinkingMode, ToolSpec,
};
use serde_json::json;
use std::collections::HashMap;

use super::super::*;
use super::spec_at;
use crate::decode::ConstraintMask;
use core_llm_testkit::qwen4::{tensor_bytes, tensor_shapes, write_headers, TensorShapes};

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
    assert!(capabilities.proposer(SpeculativeProposer::Mtp).is_none());
    assert_eq!(
        provider.load_report().unwrap().fallbacks,
        [QWEN4_MTP_FALLBACK.to_string()]
    );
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
    let mut provider = load(dir.path());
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

    // A ModelOpt conversion would be written without the lookup table.
    let out = dir.path().join("out");
    let refusal = crate::modelopt::convert_snapshot_to_bf16(dir.path(), &out);
    assert!(refusal.is_err());
    assert!(!out.exists());
}

fn tier(source: &std::path::Path, out: &std::path::Path, quantize: Quantize) -> PrepareSpec {
    PrepareSpec {
        quantize: Some(quantize),
        ..PrepareSpec::dense(source, out)
    }
}

/// A [`snapshot`] with MLPs twice as wide, 32, which is the width of a GGML block. With
/// `a_tensor_per_expert` it is laid out as transformers saves a fine-tuned model: one tensor per
/// expert and projection.
fn snapshot_to_quantize(a_tensor_per_expert: bool) -> tempfile::TempDir {
    let (dir, tensors) = taken_apart();
    let mut wide = HashMap::new();
    for (name, tensor) in tensors {
        let axis = match name.rsplit_once(".mlp.") {
            Some((_, "experts.gate_up_proj")) => 1,
            Some((_, "experts.down_proj")) => 2,
            Some((_, "shared_expert.down_proj.weight")) => 1,
            Some((_, name)) if name.starts_with("shared_expert.") => 0,
            _ => {
                wide.insert(name, tensor);
                continue;
            }
        };
        let tensor = Tensor::cat(&[&tensor, &tensor], axis).unwrap();
        let Some((stem, projection)) = name
            .split_once(".mlp.experts.")
            .filter(|_| a_tensor_per_expert)
        else {
            wide.insert(name, tensor);
            continue;
        };
        for expert in 0..tensor.dim(0).unwrap() {
            let one = tensor.get(expert).unwrap();
            let parts = match projection {
                "down_proj" => vec![("down_proj", one)],
                _ => ["gate_proj", "up_proj"]
                    .into_iter()
                    .zip(one.chunk(2, 0).unwrap())
                    .collect(),
            };
            for (projection, part) in parts {
                let name = format!("{stem}.mlp.experts.{expert}.{projection}.weight");
                wide.insert(name, part.force_contiguous().unwrap());
            }
        }
    }
    candle_core::safetensors::save(&wide, dir.path().join("model.safetensors")).unwrap();
    let path = dir.path().join("config.json");
    let mut config = read_json(dir.path(), "config.json").unwrap();
    for field in ["moe_intermediate_size", "shared_expert_intermediate_size"] {
        config["text_config"][field] = json!(32);
    }
    std::fs::write(&path, config.to_string()).unwrap();
    dir
}

/// The logits of every prompt token of `case`, image encoder included.
fn logits_of(provider: &LlamaProvider, case: &str) -> Vec<f32> {
    let (request, ..) = reference(case);
    let (_, prompt) = provider
        .render_request(&request, &request.messages)
        .unwrap();
    let prepared = provider
        .prepare_multimodal(&prompt, &request.messages)
        .unwrap();
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    let mut cache = model.new_cache();
    cache.set_prompt_ids(&prepared.expanded_ids);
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
    let logits = logits.to_dtype(DType::F32).unwrap();
    logits.flatten_all().unwrap().to_vec1().unwrap()
}

fn largest_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// A prepared tier holds what quantizing the bf16 source while loading it makes, from a fused and
/// from a per-expert source, down to the rounded rows of the lookup table: the logits are the same
/// bits.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_prepared_tier_answers_as_a_tier_quantized_at_load() {
    let mut tiers = Vec::new();
    for source in [false, true].map(snapshot_to_quantize) {
        let bf16 = logits_of(&load(source.path()), "image");
        for quantize in [Quantize::Q8, Quantize::Q4] {
            let out = tempfile::tempdir().unwrap();
            let out = out.path().join("tier");
            let spec = tier(source.path(), &out, quantize);
            assert!(crate::prepare::can_prepare(&spec));
            crate::prepare::prepare(&spec).unwrap();
            let prepared = load(&out);
            let mut at_load = LlamaProvider::load(&spec_at(source.path(), Some(quantize))).unwrap();
            at_load.vision.as_mut().unwrap().processor.min_pixels = 64;
            let [prepared, at_load] = [prepared, at_load].map(|p| logits_of(&p, "image"));
            let rounding = largest_gap(&prepared, &bf16);
            println!("{quantize:?}: {rounding} from bf16");
            assert!(rounding > 1e-3);
            assert_eq!(largest_gap(&prepared, &at_load), 0.0, "{quantize:?}");
            tiers.push(prepared);
        }
    }
    // The two layouts are one model.
    assert_eq!(largest_gap(&tiers[0], &tiers[2]), 0.0);
    assert_eq!(largest_gap(&tiers[1], &tiers[3]), 0.0);
    assert!(largest_gap(&tiers[0], &tiers[1]) > 1e-3);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_prepared_tier_answers_as_a_tier_quantized_at_load");
}

/// What each tensor of a prepared tier is stored as.
#[test]
fn a_prepared_tier_stores_every_part_at_its_own_width() {
    let source = snapshot_to_quantize(false);
    let stored = |dir: &std::path::Path| -> std::collections::BTreeMap<String, Tensor> {
        let files = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path());
        files
            .filter(|file| file.extension().is_some_and(|e| e == "safetensors"))
            .flat_map(|file| candle_core::safetensors::load(file, &Device::Cpu).unwrap())
            .collect()
    };
    let before = stored(source.path());
    for (quantize, block) in [(Quantize::Q4, 18), (Quantize::Q8, 34)] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("tier");
        let report = crate::prepare::prepare(&tier(source.path(), &out, quantize)).unwrap();
        let after = stored(&out);
        assert_eq!(report.num_tensors, before.len());
        assert!(after.keys().eq(before.keys()));
        let index = read_json(&out, "model.safetensors.index.json").unwrap();
        assert_eq!(index["weight_map"].as_object().unwrap().len(), after.len());

        // The bytes of one block, for a tensor stored in blocks.
        let width = |name: &str| {
            let tensor = &after[name];
            (tensor.dtype() == DType::U8).then(|| *tensor.dims().last().unwrap())
        };
        let model = "model.language_model";
        for name in ["lm_head.weight", "model.language_model.embed_tokens.weight"] {
            assert_eq!(width(name), Some(34), "{name}");
        }
        for name in [
            format!("{model}.layers.0.linear_attn.in_proj_qkv.weight"),
            format!("{model}.layers.0.mlp.experts.gate_up_proj"),
            format!("{model}.layers.0.mlp.experts.down_proj"),
            format!("{model}.layers.3.self_attn.q_proj.weight"),
            "mtp.layers.0.mlp.experts.gate_up_proj".into(),
            "mtp.layers.0.self_attn.o_proj.weight".into(),
        ] {
            assert_eq!(width(&name), Some(block), "{name}");
        }
        for (name, tensor) in &after {
            if core_llm::qwen4::is_table_tensor(name) && name.ends_with(".weight") {
                assert_eq!(width(name), Some(block), "{name}");
            }
            let small = [
                ".self_attn.indexer.",
                ".ple.",
                "norm",
                "model.visual.",
                ".mlp.gate.",
            ];
            if small.iter().any(|part| name.contains(part))
                && !core_llm::qwen4::is_table_tensor(name)
            {
                let bytes = |t: &Tensor| {
                    let t = t.flatten_all().unwrap().to_dtype(DType::F32).unwrap();
                    t.to_vec1::<f32>().unwrap()
                };
                assert_eq!(tensor.dtype(), before[name].dtype(), "{name}");
                assert_eq!(bytes(tensor), bytes(&before[name]), "{name}");
            }
        }

        // A tier is not the source of another, and has no fuller one.
        let again = tier(&out, &dir.path().join("again"), Quantize::Q4);
        let refusal = crate::prepare::prepare(&again).unwrap_err().to_string();
        assert!(refusal.contains("already a Qwen4 tier"), "{refusal}");
        let refusal =
            crate::prepare::prepare_fully_quantized(&tier(source.path(), &again.out_dir, quantize));
        assert!(refusal.unwrap_err().to_string().contains("Qwen4"));
        assert!(!again.out_dir.exists());
    }
    // The published layout is the bf16 tier.
    let dense = PrepareSpec::dense(source.path(), source.path().join("unused"));
    let report = crate::prepare::prepare(&dense).unwrap();
    assert!(report.passthrough && report.out_dir == source.path());
}

/// The image encoder is read when a request first has an image, stays for the next request, and is
/// freed by a request that does not fit beside it. The replies are the same either way.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_request_short_of_memory_frees_the_vision_encoder() {
    let dir = snapshot();
    let provider = load(dir.path());
    let loaded = || {
        let tower = &provider.vision.as_ref().unwrap().tower;
        assert_eq!(tower.load_bytes() == 0, tower.freeable_bytes().unwrap() > 0);
        tower.load_bytes() == 0
    };
    let image = reference("image").0;
    let text = request(vec![Content::text("Hello there.")]);
    let ask = |request: &TextLlmRequest| provider.generate(request, &mut |_| {});
    // The least memory a request runs in, which a refusal names.
    let least = |request: &TextLlmRequest| {
        let Err(CoreError::RequestResourceExhausted(refused)) =
            with_load_budget(1, || ask(request))
        else {
            panic!("not refused");
        };
        refused.required_bytes
    };

    assert!(!loaded());
    let plain = ask(&text).unwrap().text;
    assert!(!loaded());
    let needed = least(&image);
    assert!(!loaded());
    assert!(with_load_budget(needed - 1, || ask(&image)).is_err());
    let short = with_load_budget(needed, || ask(&image)).unwrap();
    assert!(!loaded());
    let ample = ask(&image).unwrap();
    assert!(loaded());
    assert_eq!(short.text, ample.text);

    // A request without an image also gets the encoder's bytes.
    let resident = provider
        .vision
        .as_ref()
        .unwrap()
        .tower
        .freeable_bytes()
        .unwrap();
    let needed = least(&text);
    assert!(loaded());
    let short = with_load_budget(needed, || ask(&text)).unwrap();
    assert!(!loaded());
    assert_eq!(short.text, plain);
    assert_eq!(least(&text), needed + resident);
    assert_eq!(ask(&image).unwrap().text, ample.text);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_request_short_of_memory_frees_the_vision_encoder");
}

/// The tensors and the config [`prepare`](crate::prepare) writes for the checkpoint `config`
/// describes, as shapes.
fn tier_shapes(config: &Value, quantize: Quantize) -> (TensorShapes, Value) {
    let (body, bytes) = match quantize {
        Quantize::Q4 => (QuantSpec::q4(), 18),
        _ => (QuantSpec::q8(), 34),
    };
    let mut cfg = Qwen35Config::from_json(config).unwrap();
    cfg.mtp_num_hidden_layers = 1;
    let mut tensors = tensor_shapes(config);
    for (name, (dtype, shape)) in &mut tensors {
        let cols = *shape.last().unwrap();
        let (block, bytes) = if core_llm::qwen4::is_table_tensor(name) && *dtype == "BF16" {
            (32, bytes)
        } else if cfg.is_qwen4_vocabulary_matrix(name) {
            (32, 34)
        } else if crate::models::qwen35::loads_quantized(&cfg, "model.language_model", name) {
            match body.dtype_for_in_dim(cols).block_size() {
                256 => (256, 144),
                block => (block, bytes),
            }
        } else {
            continue;
        };
        *dtype = "U8";
        shape.pop();
        shape.extend([cols.div_ceil(block), bytes]);
    }
    let mut config = config.clone();
    config["quantization"] = json!({"bits": body.bits(), "storage": "ggml"});
    if quantize == Quantize::Q4 {
        for stem in ["lm_head", "model.language_model.embed_tokens"] {
            config["quantization"][stem] = json!({"bits": 8});
        }
    }
    (tensors, config)
}

#[test]
fn the_tier_shapes_are_those_of_a_prepared_tier() {
    let source = snapshot_to_quantize(false);
    let config = read_json(source.path(), "config.json").unwrap();
    for quantize in [Quantize::Q4, Quantize::Q8] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("tier");
        crate::prepare::prepare(&tier(source.path(), &out, quantize)).unwrap();
        let (shapes, config) = tier_shapes(&config, quantize);
        assert_eq!(read_json(&out, "config.json").unwrap(), config);
        let mut stored = 0;
        for file in std::fs::read_dir(&out).unwrap() {
            let file = file.unwrap().path();
            if file.extension().is_none_or(|e| e != "safetensors") {
                continue;
            }
            for (name, tensor) in candle_core::safetensors::load(file, &Device::Cpu).unwrap() {
                assert_eq!(shapes[&name].1, tensor.dims(), "{name}");
                stored += 1;
            }
        }
        assert_eq!(stored, shapes.len());
    }
}

const GIB: f64 = (1u64 << 30) as f64;

/// What a load of the published model is charged, tier by tier, from the headers of its files: the
/// resident weights without the lookup table, the embedding (system memory) and the vision encoder
/// (read later), and the working copies of what is not stored in blocks.
#[cfg(unix)]
#[test]
fn the_published_model_is_charged_what_it_holds() {
    let published: Value =
        serde_json::from_slice(&std::fs::read(testdata("config.json")).unwrap()).unwrap();
    // GiB of the snapshot, and of its weights without the lookup table.
    for (quantize, disk, resident) in [
        (Some(Quantize::Q4), 31.40, 20.67),
        (Some(Quantize::Q8), 56.98, 36.72),
        (None, 105.84, 67.69),
    ] {
        let (tensors, config) = match quantize {
            Some(quantize) => tier_shapes(&published, quantize),
            None => (tensor_shapes(&published), published.clone()),
        };
        let gib = |keep: &dyn Fn(&str) -> bool| -> f64 {
            let kept = tensors.iter().filter(|(name, _)| keep(name));
            kept.map(|(_, (d, s))| tensor_bytes(d, s)).sum::<u64>() as f64 / GIB
        };
        assert!((gib(&|_| true) - disk).abs() < 0.01);
        assert!((gib(&|name| !core_llm::qwen4::is_table_tensor(name)) - resident).abs() < 0.01);
        let embedding = gib(&|name| name.contains("embed_tokens"));
        let mtp = gib(&|name| name.starts_with("mtp."));
        let on_the_card = resident - embedding - gib(&is_vision_tensor) - mtp;

        let dir = tempfile::tempdir().unwrap();
        write_headers(dir.path(), &config, &tensors, 5_000_000_000);
        let spec = spec_at(dir.path(), None);
        let price = LlamaProvider::load_memory_estimate(&spec, true).unwrap();
        let device = price.device_required_bytes.unwrap() as f64 / GIB;
        println!("{quantize:?}: {on_the_card:.2} GiB on the card, charged {device:.2}; {price:?}");
        // A dense load keeps a quarter of its source as headroom, a prepared one a quarter of the
        // little it does not store in blocks.
        let headroom = match quantize {
            Some(_) => 0.6,
            None => 0.25 * resident + embedding,
        } + mtp;
        assert!((on_the_card..on_the_card + headroom).contains(&device));
        assert!(price.host_required_bytes as f64 / GIB > embedding);

        // Refused from the headers: the weights are holes nobody reads.
        let refused = with_load_budget(1 << 30, || LlamaProvider::load(&spec));
        let refused = refused.err().unwrap().to_string();
        assert!(refused.contains("memory"), "{refused}");
    }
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

/// `auto` finds no predictor to run and drafts from the prompt, an explicit `mtp` runs plain and
/// says so, and no draft changes a token. The prefix cache is passed over by name.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn speculative_requests_give_the_plain_reply() {
    let dir = snapshot();
    let provider = load(dir.path());
    let ask = |speculative| TextLlmRequest {
        max_new_tokens: 48,
        speculative: Some(speculative),
        ..request(vec![Content::text("abcabcabcabcabcabc")])
    };
    let plain = provider
        .generate(&ask(Speculative::Off), &mut |_| {})
        .unwrap();
    let report = plain.decode.unwrap();
    assert_eq!(report.proposer, ProposerKind::None);
    assert_eq!(
        report.prefix_cache.reason.as_deref(),
        Some(QWEN4_PREFIX_BYPASS)
    );
    let mut accepted = 0;
    for speculative in [
        Speculative::Auto,
        Speculative::proposer(SpeculativeProposer::PromptLookup, 1),
        Speculative::proposer(SpeculativeProposer::PromptLookup, 4),
        Speculative::proposer(SpeculativeProposer::PromptLookup, PROMPT_LOOKUP_MAX_DEPTH),
    ] {
        let out = provider.generate(&ask(speculative), &mut |_| {}).unwrap();
        assert_eq!(out.text, plain.text, "{speculative:?}");
        let report = out.decode.unwrap();
        assert_eq!(report.proposer, ProposerKind::PromptLookup);
        assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
        println!(
            "{speculative:?}: {} of {}",
            report.accepted_tokens, report.proposed_tokens
        );
        accepted += report.accepted_tokens;
    }
    assert!(accepted > 0);
    let mtp = Speculative::proposer(SpeculativeProposer::Mtp, 2);
    let out = provider.generate(&ask(mtp), &mut |_| {}).unwrap();
    assert_eq!(out.text, plain.text);
    let report = out.decode.unwrap();
    assert_eq!(report.proposer, ProposerKind::None);
    assert!(
        report.fallbacks[0].contains("mtp"),
        "{:?}",
        report.fallbacks
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::speculative_requests_give_the_plain_reply");
}

/// Two requests at once run one after the other, each as it would alone, and a JSON reply is JSON.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn batched_and_constrained_requests_decode() {
    let dir = snapshot();
    let provider = load(dir.path());
    let schema = json!({
        "type": "object",
        "properties": {"a": {"type": "boolean"}, "b": {"type": "boolean"}},
        "required": ["a", "b"],
        "additionalProperties": false
    });
    let requests = [
        request(vec![Content::text("One.")]),
        TextLlmRequest {
            max_new_tokens: 32,
            constraint: Some(Constraint::JsonSchema(
                core_llm::JsonSchema::compile(&schema).unwrap(),
            )),
            ..request(vec![Content::text("Two.")])
        },
    ];
    let together = provider.generate_batch(&requests, &mut |_, _| {});
    for (request, together) in requests.iter().zip(together) {
        let alone = provider.generate(request, &mut |_| {}).unwrap();
        assert_eq!(together.unwrap().text, alone.text);
        if request.constraint.is_some() {
            let value: serde_json::Value = serde_json::from_str(&alone.text).unwrap();
            assert!(
                value["a"].is_boolean() && value["b"].is_boolean(),
                "{value}"
            );
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::batched_and_constrained_requests_decode");
}

/// `quantize` packs what it packs of a Qwen3.5 mixture of experts, the experts and the output head
/// included, and leaves the streams' mixers, the attention index and the lookup dense.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_quantized_load_decodes_like_the_dense_one() {
    let dir = snapshot_to_quantize(false);
    let tokens = [[72u32, 69, 76, 76, 79, 12, 34, 56, 78, 90, 11]];
    let run = |quantize| {
        let provider = LlamaProvider::load(&spec_at(dir.path(), quantize)).unwrap();
        let census = provider.load_record().census.unwrap().projections;
        if quantize.is_some() {
            // Three small matrices around each of the 16 blocks and two behind the last, two
            // attention indexes, the lookup's two, and the recurrent layers' `a` and `b`.
            assert_eq!(census.dense.count, 3 * 16 + 2 + 2 + 2 + 6);
            assert!(census.ggml.params > 3 * census.dense.params);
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
