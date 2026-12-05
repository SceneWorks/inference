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
#[cfg(unix)]
use core_llm_testkit::qwen4::{tensor_bytes, write_headers};
use core_llm_testkit::qwen4::{tensor_shapes, TensorShapes};

mod block_draft;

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
    load_spec(&spec_at(dir, None))
}

fn load_spec(spec: &LoadSpec) -> LlamaProvider {
    let mut provider = LlamaProvider::load(spec).unwrap();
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
    // A companion predictor leaves the model loaded without it.
    let headless = snapshot_with(|tensors| tensors.retain(|name, _| !is_mtp_tensor(name)));
    let mut provider = load(headless.path());
    provider.attach_mtp_head(Some(dir.path()));
    let fallbacks = provider.load_report().unwrap().fallbacks;
    assert_eq!(fallbacks.len(), 2, "{fallbacks:?}");
    assert!(fallbacks[1].contains("Qwen4"), "{fallbacks:?}");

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
    // `spec_at` switches the graph runner off. These loads leave it to its default, as a user's do.
    let _switch = crate::decode::graph::cuda_graphs_policy_guard(None);
    let load = |dir: &std::path::Path, quantize| {
        load_spec(&LoadSpec {
            cuda_graphs: None,
            ..spec_at(dir, quantize)
        })
    };
    let mut tiers = Vec::new();
    for source in [false, true].map(snapshot_to_quantize) {
        let bf16 = logits_of(&load(source.path(), None), "image");
        for quantize in [Quantize::Q8, Quantize::Q4] {
            let out = tempfile::tempdir().unwrap();
            let out = out.path().join("tier");
            let spec = tier(source.path(), &out, quantize);
            assert!(crate::prepare::can_prepare(&spec));
            crate::prepare::prepare(&spec).unwrap();
            let prepared = load(&out, None);
            let at_load = load(source.path(), Some(quantize));
            for (proposer, speculative) in [
                (ProposerKind::None, Speculative::Off),
                (
                    ProposerKind::Mtp,
                    Speculative::proposer(SpeculativeProposer::Mtp, 3),
                ),
            ] {
                let [replied, same] = [&prepared, &at_load].map(|provider| {
                    let (out, ids) = run(
                        provider,
                        &TextLlmRequest {
                            speculative: Some(speculative),
                            ..request(vec![Content::text("Hello there.")])
                        },
                    );
                    let report = out.decode.unwrap();
                    assert_eq!(report.proposer, proposer);
                    // On a GPU a tier's steps replay, as the dense model's do. The one forward too
                    // long for a graph is the prompt's.
                    if provider.model.device().is_cuda() {
                        let graphs = &report.cuda_graphs;
                        assert!(graphs.enabled, "{graphs:?}");
                        assert_eq!(
                            graphs.fallback_reason.as_deref(),
                            Some(crate::decode::graph::REASON_SHAPE),
                            "{graphs:?}"
                        );
                        assert!(graphs.captured > 0 && graphs.replayed > 0, "{graphs:?}");
                    }
                    (ids, report.proposed_tokens, report.accepted_tokens)
                });
                assert_eq!(replied, same);
                assert_eq!(replied.1 > 0, proposer == ProposerKind::Mtp);
                println!("{quantize:?}, {proposer:?}: {replied:?}");
            }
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
        let indexed = index["weight_map"].as_object().unwrap();
        assert_eq!(indexed.len(), after.len());
        assert!(indexed.keys().is_sorted());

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
        provider.vision_encoder_loaded().unwrap()
    };
    // Without drafts, whose routes are priced apart from each other, and without what the request
    // before left in the prefix cache, which a short one also frees.
    let plain = |request| TextLlmRequest {
        speculative: Some(Speculative::Off),
        ..request
    };
    let image = plain(reference("image").0);
    let text = plain(request(vec![Content::text("Hello there.")]));
    let ask = |request: &TextLlmRequest| {
        provider.clear_prefix_cache();
        provider.generate(request, &mut |_| {})
    };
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

    // A larger image also runs in smaller pieces, with the same features and the same reply, and where
    // `auto` has no room to draft it decodes plainly.
    let pixels = (0..160 * 160 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let picture = ImageRef::new(160, 160, pixels).unwrap();
    let large = request(vec![
        Content::Image(picture.clone()),
        Content::text("What is it?"),
    ]);
    let vision = provider.vision.as_ref().unwrap();
    let encode = || {
        let (_, workspace) = vision.estimate_workspace(&[&picture], &[]).unwrap();
        (workspace, vision.encode(&picture).unwrap().0)
    };
    let (workspace, features) = encode();
    let (small_workspace, small_features) = {
        let _small = SmallPieces::begin();
        encode()
    };
    let gap = (features - small_features).unwrap().abs().unwrap();
    let gap: f32 = gap.max_all().unwrap().to_scalar().unwrap();
    println!("in smaller tiles: {gap:e}, {small_workspace} of {workspace} bytes");
    assert!(gap < 1e-4, "{gap}");
    vision.tower.release();
    let needed = least(&large);
    assert!(workspace > small_workspace && workspace > needed);
    let ample = ask(&large).unwrap().text;
    for speculative in [Speculative::Off, Speculative::Auto] {
        vision.tower.release();
        let asked = TextLlmRequest {
            speculative: Some(speculative),
            ..large.clone()
        };
        let short = with_load_budget(needed, || ask(&asked)).unwrap();
        assert_eq!(short.text, ample);
        assert_eq!(short.decode.unwrap().proposer, ProposerKind::None);
        assert!(!loaded());
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::a_request_short_of_memory_frees_the_vision_encoder");
}

/// A tier is far larger than what its load may hold in system memory, so the load reads the stored
/// blocks of one layer at a time, whichever way the experts are stored.
#[test]
fn a_tiers_blocks_are_held_a_layer_at_a_time() {
    for source in [false, true].map(snapshot_to_quantize) {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("tier");
        crate::prepare::prepare(&tier(source.path(), &out, Quantize::Q4)).unwrap();
        let most = &crate::primitives::weights::MOST_BLOCK_BYTES;
        most.set(0);
        let provider = load(&out);
        assert!(provider.mtp.is_some());
        let mut tensors = snapshot_tensor_headers(&out).unwrap();
        tensors.retain(|name, _| !core_llm::qwen4::is_table_tensor(name));
        let all = stored_block_bytes(&tensors).unwrap();
        let priced = stored_block_window_bytes(&tensors).unwrap();
        assert_eq!(2 * most.get() as u64, priced);
        assert!(priced < all / 2, "{priced} of {all}");
    }
}

/// The encoder is read when a request first needs it, so what it lacks is said when the model loads.
#[test]
fn an_incomplete_snapshot_is_refused_when_it_loads() {
    let refusal = |dir: &std::path::Path| {
        let refused = LlamaProvider::load(&spec_at(dir, None)).err();
        refused.expect("loaded").to_string()
    };
    let mut names = Vec::new();
    snapshot_with(|tensors| {
        names.extend(
            tensors
                .keys()
                .filter(|name| is_vision_tensor(name))
                .cloned(),
        );
    });
    let config = read_json(&testdata("tiny"), "config.json").unwrap();
    let config = Qwen35VisionConfig::from_json(&config).unwrap();
    let mut required = Qwen35VisionModel::required_keys("model.visual", &config);
    names.sort();
    required.sort();
    assert_eq!(names, required);
    for name in [
        "model.visual.patch_embed.proj.weight",
        "model.visual.blocks.1.attn.qkv.bias",
        "model.visual.merger.linear_fc2.weight",
    ] {
        let dir = snapshot_with(|tensors| drop(tensors.remove(name).unwrap()));
        let refused = refusal(dir.path());
        assert!(
            refused.contains("vision encoder") && refused.contains(name),
            "{refused}"
        );
    }
    let without = snapshot_with(|tensors| tensors.retain(|name, _| !is_vision_tensor(name)));
    let provider = LlamaProvider::load(&spec_at(without.path(), None)).unwrap();
    assert!(!provider.descriptor().capabilities.supports_vision);

    let dir = snapshot();
    let file = "model-00001-of-00003.safetensors";
    std::fs::remove_file(dir.path().join(file)).unwrap();
    let refused = refusal(dir.path());
    assert!(
        refused.contains("incomplete") && refused.contains(file),
        "{refused}"
    );
}

/// The tensors and the config [`prepare`](crate::prepare) writes for the checkpoint `config`
/// describes, as shapes.
fn tier_shapes(config: &Value, quantize: Quantize) -> (TensorShapes, Value) {
    let (body, bytes) = match quantize {
        Quantize::Q4 => (QuantSpec::q4(), 18),
        _ => (QuantSpec::q8(), 34),
    };
    let cfg = Qwen35Config::from_json(config).unwrap();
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

#[cfg(unix)]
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
        let without_head = resident - embedding - gib(&is_vision_tensor) - mtp;

        let dir = tempfile::tempdir().unwrap();
        write_headers(dir.path(), &config, &tensors, 5_000_000_000);
        let spec = spec_at(dir.path(), None);
        for (head, on_the_card) in [(true, without_head + mtp), (false, without_head)] {
            let price = LlamaProvider::load_memory_estimate_for_device_with_adapter(
                &spec, true, true, None, None, head,
            );
            let price = price.unwrap();
            let device = price.device_required_bytes.unwrap() as f64 / GIB;
            println!(
                "{quantize:?}: {on_the_card:.2} GiB on the card, charged {device:.2}; {price:?}"
            );
            // Beside its weights, a dense load holds the embedding and one layer's experts (1.5
            // GiB) once more. A tier's load copies nothing, and has a quarter of the little it does
            // not store in blocks.
            let (least, most) = match quantize {
                Some(_) => (0.0, 0.6),
                None => (embedding + 3.0 * 1.5, embedding + 3.0 * 1.7),
            };
            assert!((on_the_card + least..on_the_card + most).contains(&device));
            // In system memory: the embedding, one file, and the blocks of the embedding and the head
            // or of a layer, twice.
            let host = price.host_required_bytes as f64 / GIB;
            assert!((5.0..7.5).contains(&host), "{host}");
        }

        // Refused from the headers: the weights are holes nobody reads.
        let refused = with_load_budget(1 << 30, || LlamaProvider::load(&spec));
        let refused = refused.err().unwrap().to_string();
        assert!(refused.contains("memory"), "{refused}");
    }
}

/// The q4 tier on a card with 24 GB or less, from run 47452884811: the memory the model was told of
/// when so much was free, and what its load left in use with the head. The load keeps the head where
/// describing a picture fits beside it, and the request fits with the head left out down to 21.5 GiB.
#[cfg(unix)]
#[test]
fn a_small_card_has_room_to_describe_a_picture() {
    const MB: f64 = 1e6;
    let published: Value =
        serde_json::from_slice(&std::fs::read(testdata("config.json")).unwrap()).unwrap();
    let (tensors, config) = tier_shapes(&published, Quantize::Q4);
    let dir = tempfile::tempdir().unwrap();
    write_headers(dir.path(), &config, &tensors, 5_000_000_000);
    let required = |head| {
        let spec = spec_at(dir.path(), None);
        let price = LlamaProvider::load_memory_estimate_for_device_with_adapter(
            &spec, true, true, None, None, head,
        );
        price.unwrap().device_required_bytes.unwrap()
    };
    let head = required(true) - required(false);
    let vision = Qwen35VisionConfig::from_json(&config).unwrap();
    let tower = VisionTower::on_demand(dir.path(), &Device::Cpu, &vision);
    let tower = tower.unwrap().unwrap();
    // The fox of that run: 84 x 48 patches, whose pixels are charged once more on their way in.
    let pixels = 1_344 * 768 * 12;
    let encoding = || tower.load_bytes() + tower.workspace_bytes(1_008, pixels).unwrap() + pixels;
    let usual = encoding();
    assert_eq!(usual, 2_959_309_760);

    // Answering needs less than encoding did. The experts' rows are those of the indexed q4 kernels.
    let cfg = Qwen35Config::from_json(&config).unwrap();
    let recurrent = 30 * 2 * (3 * 8192 * 2 + 32 * 128 * 128 * 4);
    let answering = |prompt: usize, new: usize| -> u64 {
        crate::models::qwen35::qwen4::request_bytes(
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            DType::BF16,
            [prompt, prompt + new, 1],
            recurrent,
            false,
            |rows| 189_440 * rows as u64,
        )
        .unwrap()
        .into_iter()
        .sum()
    };
    let room = describe_bytes(dir.path(), &Device::Cpu, &config).unwrap();
    let (prompt, new) = core_llm::DESCRIBE_REQUEST_TOKENS;
    let (short, long) = (answering(prompt, new as usize), answering(6_000, 512));
    assert!(short < room, "{short} of {room}");

    let small = SmallPieces::begin();
    let (small_usual, small_long) = (encoding(), answering(6_000, 512));
    drop(small);
    println!(
        "load {:.0} MB with the head, which is {:.0}; room {:.0}; encoding {:.0}, small {:.0}; \
         answering {:.0}, 6,000 tokens {:.0}, small {:.0}",
        required(true) as f64 / MB,
        head as f64 / MB,
        room as f64 / MB,
        usual as f64 / MB,
        small_usual as f64 / MB,
        short as f64 / MB,
        long as f64 / MB,
        small_long as f64 / MB,
    );

    // With the CUDA graphs' parameter cache, which this build has no price for.
    let required = 21_009_654_112;
    let in_use = 20_762_098_880;
    for (free, told, with_head) in [
        (23.5, 24_731_525_120, true),
        (22.5, 23_657_783_296, false),
        (21.5, 22_584_041_472, false),
    ] {
        let keeps = core_llm::admit_working_room(told - required, room).is_ok();
        assert_eq!(keeps, with_head, "{free}");
        let left = told - in_use + if keeps { 0 } else { head };
        let needed = if usual <= left { usual } else { small_usual };
        println!("{free} GiB free: head {keeps}, {left} bytes left, {needed} needed");
        assert!(
            needed <= left && small_long <= left,
            "{free}: {needed} of {left}"
        );
    }
}

/// The config names the format a tier's blocks are priced in, so a tier whose config lost it is
/// refused. The lookup table's blocks are not priced, so a dense model may have a table in blocks.
#[cfg(unix)]
#[test]
fn a_tier_whose_config_does_not_name_its_blocks_is_refused() {
    let dense: Value =
        serde_json::from_slice(&std::fs::read(testdata("config.json")).unwrap()).unwrap();
    let (tier, config) = tier_shapes(&dense, Quantize::Q4);
    let dir = tempfile::tempdir().unwrap();
    write_headers(dir.path(), &dense, &tier, 5_000_000_000);
    refuse_undeclared_blocks(dir.path(), &config).unwrap();
    let refused = refuse_undeclared_blocks(dir.path(), &dense).unwrap_err();
    let refused = refused.to_string();
    assert!(refused.contains("no quantization block"), "{refused}");

    let mut with_table = tensor_shapes(&dense);
    for (name, tensor) in tier {
        if core_llm::qwen4::is_table_tensor(&name) {
            with_table.insert(name, tensor);
        }
    }
    let dir = tempfile::tempdir().unwrap();
    write_headers(dir.path(), &dense, &with_table, 5_000_000_000);
    refuse_undeclared_blocks(dir.path(), &dense).unwrap();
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
                // On a GPU `auto` decodes the first tokens plain, which is all of these replies.
                let drafts = speculative != Speculative::Auto || !provider.model.device().is_cuda();
                if drafted_by == ProposerKind::Mtp && drafts {
                    assert!(report.proposed_tokens > 0, "{name}, {speculative:?}");
                }
                if drafted_by == ProposerKind::Mtp && drafts && head_agrees {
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
            let _graphs = crate::decode::cuda_graphs_scope(Some(provider.request_cuda_graphs()));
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

/// A captured step holds the K and V its queries copy out of the cache, in every token row of every
/// graph, where a sequence grows past what a query reads.
#[test]
fn the_graphs_of_a_request_are_priced_with_the_tokens_their_steps_copy() {
    let dir = snapshot();
    let provider = load(dir.path());
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    let element = model.compute_dtype().size_in_bytes() as u64;
    let drafts = 3;
    let geometry = provider.model.step_memory_geometry(drafts as usize);
    // Three groups of four tokens and the query's own; 2 heads of 32 values each in K and V.
    let row = 16 * (2 * 2 * 32 * element + 8 * 4);
    for (positions, copied) in [(12, 0), (13, (4 + 3 + 2 + 1) * 2 * row)] {
        let reach = positions + u64::from(drafts);
        let others =
            crate::decode::graph_workspace_admission_bytes(&geometry, reach, drafts + 1).unwrap();
        let priced = engine_graph_workspace(&provider.model, drafts, positions, true, None);
        assert_eq!(priced, Some(others + copied), "{positions}");
        let off = engine_graph_workspace(&provider.model, drafts, positions, false, None);
        assert_eq!(off, Some(0));
    }
}

/// The encoder an image loads stays loaded beside the other requests of its batch, however much more
/// memory than the image one of them needs for itself.
#[test]
fn a_batch_pays_for_the_vision_encoder_once() {
    use super::super::generate::qwen35_batch_peak_bytes;
    let dir = snapshot();
    edit_config(dir.path(), |config| {
        config["max_position_embeddings"] = json!(1 << 17);
    });
    let mut provider = load(dir.path());
    provider.vision.as_mut().unwrap().processor.max_pixels = usize::MAX;
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    let encoder = &provider.vision.as_ref().unwrap().tower;
    let cfg = encoder.config();
    let side = (cfg.patch_size * cfg.spatial_merge_size) as u32;
    // 1,500 tokens.
    let (width, height) = (50 * side, 30 * side);
    let pixels = vec![127; (3 * width * height) as usize];
    let image = ImageRef::new(width, height, pixels).unwrap();
    let requests = [
        request(vec![Content::Image(image)]),
        request(vec![Content::text("x".repeat(100_000))]),
    ];
    let price = |which: &[usize]| {
        let (geometry, slots, failed) = provider
            .prepare_qwen35_batch(model, &requests, which)
            .unwrap();
        assert!(failed.is_empty());
        let slots: Vec<_> = slots.iter().map(|slot| slot.geom).collect();
        (
            qwen35_batch_peak_bytes(geometry, &slots, slots.len()).unwrap(),
            slots,
        )
    };
    let alone = price(&[1]).0;
    let (first, slots) = price(&[0, 1]);
    assert!((1_500..1_600).contains(&slots[0].admitted_prompt));
    assert!(slots[1].admitted_prompt > 99_999);
    assert!(slots[1].single_prefill_workspace > slots[0].single_prefill_workspace);
    let two_images = price(&[0, 0]).0;

    let bytes = encoder.load_bytes();
    assert!(bytes > 0 && first > alone + bytes);
    encoder.get().unwrap();
    assert_eq!(encoder.load_bytes(), 0);
    assert_eq!(price(&[1]).0, alone);
    assert_eq!(price(&[0, 1]).0, first - bytes);
    assert_eq!(price(&[0, 0]).0, two_images - bytes);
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
    // The head is loaded where the model with it leaves room to describe a picture.
    let config = read_json(whole.path(), "config.json").unwrap();
    let room = describe_bytes(whole.path(), &Device::Cpu, &config).unwrap();
    assert!(room > 0);
    let provider = load_in(with + room).unwrap();
    assert!(provider.mtp.is_some());
    let side = core_llm::DESCRIBED_PICTURE_SIDE;
    let picture = ImageRef::new(side as u32, side as u32, vec![0; side * side * 3]).unwrap();
    let vision = provider.vision.as_ref().unwrap();
    let encoding = vision.estimate_workspace(&[&picture], &[]).unwrap().1;
    assert_eq!(room, vision.tower.load_bytes() + encoding);
    for (memory, why) in [
        (with + room - 1, "describes a picture"),
        (with, "describes a picture"),
        (with - 1, "loading this model"),
    ] {
        let provider = load_in(memory).unwrap();
        assert!(provider.mtp.is_none());
        let fallbacks = provider.load_report().unwrap().fallbacks;
        assert!(
            fallbacks.len() == 1
                && fallbacks[0].starts_with("mtp: no room for the head")
                && fallbacks[0].contains(why),
            "{fallbacks:?}"
        );
    }
    assert!(load_in(without / 2).is_err());
    // A text model is one without the encoder's tensors, also where its config says `null`.
    let text = snapshot_with(|tensors| tensors.retain(|name, _| !is_vision_tensor(name)));
    let mut config = config;
    for vision in [config["vision_config"].clone(), Value::Null] {
        config["vision_config"] = vision;
        std::fs::write(text.path().join("config.json"), config.to_string()).unwrap();
        let room = describe_bytes(text.path(), &Device::Cpu, &config).unwrap();
        assert_eq!(room, 0);
        let provider = LlamaProvider::load(&spec_at(text.path(), None)).unwrap();
        assert!(provider.vision.is_none() && provider.mtp.is_some());
    }
    // A model without a head has none to leave out.
    let _memory = super::prefix_cache::MemoryOverride::set(without);
    let provider = LlamaProvider::load(&spec_at(absent.path(), None)).unwrap();
    let fallbacks = provider.load_report().unwrap().fallbacks;
    assert!(
        fallbacks.iter().all(|why| !why.contains("no room")),
        "{fallbacks:?}"
    );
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
    // Priced under the CUDA-graph switch the request runs under, not the process's.
    let price = |proposer, drafts| {
        let _graphs = crate::decode::cuda_graphs_scope(Some(provider.request_cuda_graphs()));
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

    // A request for a head the load had no room for gets the load's reason.
    let spec = spec_at(dir.path(), None);
    let cuda = crate::device::select_device().unwrap().is_cuda();
    let needed = LlamaProvider::load_memory_estimate(&spec, cuda).unwrap();
    let needed = needed
        .device_required_bytes
        .unwrap_or(needed.host_required_bytes);
    let provider = {
        let _memory = super::prefix_cache::MemoryOverride::set(needed);
        LlamaProvider::load(&spec).unwrap()
    };
    let report = run(&provider, &ask(mtp)).0.decode.unwrap();
    assert_eq!(report.proposer, ProposerKind::None);
    assert!(
        report.fallbacks.len() == 1 && report.fallbacks[0].contains("no room for the head"),
        "{:?}",
        report.fallbacks
    );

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
                    }
                    // On a GPU `auto` decodes the first tokens plain, which is all of this reply.
                    if speculative != Speculative::Off
                        && (speculative != Speculative::Auto || !provider.model.device().is_cuda())
                    {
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

/// `auto` decodes the first tokens plain only before it tries the MTP head. A block draft, which it
/// may prefer to the head, and every other proposer draft from the start.
#[test]
fn only_the_mtp_head_waits_where_steps_are_graphs() {
    use core_llm::ProposerKind::*;
    for proposer in [None, PromptLookup, Mtp, DraftModel, BlockDraft] {
        for (qwen4, graphs) in [(true, true), (true, false), (false, true), (false, false)] {
            let waits = plain_start(qwen4, graphs, proposer) > 0;
            assert_eq!(waits, qwen4 && graphs && proposer == Mtp, "{proposer:?}");
        }
    }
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
    let dir = snapshot_to_quantize(false);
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
