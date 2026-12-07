//! The tiny Qwen4 checkpoint served as a provider. Its request fixture, with transformers' logits,
//! comes from `crates/llm/testdata/qwen4/generate_tiny_requests.py`.
use super::tests::run;
use super::*;
use crate::models::qwen35::qwen4::tests::{max_difference, testdata, TOLERANCE};
use crate::primitives::kv_cache::testing::{host, on_cpu};
use core_llm::{PromptSegment, Speculative, ThinkingMode, ToolSpec};
#[cfg(unix)]
use core_llm_testkit::qwen4::write_headers;
use core_llm_testkit::qwen4::{tensor_bytes, tensor_shapes, TensorShapes};
use serde_json::json;
use std::collections::HashMap;

pub(crate) mod block_draft;
#[cfg(feature = "model-inference-proof")]
mod lora;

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

/// A [`snapshot`] whose tensors went through `edit`, in one file.
fn snapshot_with(edit: impl FnOnce(&mut HashMap<String, Array>)) -> tempfile::TempDir {
    let dir = snapshot();
    let mut tensors = HashMap::new();
    for part in 1..=3 {
        let file = dir
            .path()
            .join(format!("model-{part:05}-of-00003.safetensors"));
        tensors.extend(Array::load_safetensors(&file).unwrap());
        mlx_rs::transforms::eval(tensors.values()).unwrap();
        std::fs::remove_file(file).unwrap();
    }
    std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
    edit(&mut tensors);
    let file = dir.path().join("model.safetensors");
    Array::save_safetensors(tensors.iter().map(|(k, v)| (k.as_str(), v)), None, file).unwrap();
    dir
}

fn edit_config(dir: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut config["text_config"]);
    std::fs::write(&path, config.to_string()).unwrap();
}

fn headless() -> tempfile::TempDir {
    snapshot_with(|tensors| tensors.retain(|name, _| !name.starts_with("mtp.")))
}

/// A [`snapshot`] whose attention selects `budget` tokens, and whose model is eager to stop
/// reasoning, so that an answer follows its thoughts. The tiny budget is 12 tokens, which every
/// prompt here passes; 2048 is the published one, which none does.
///
/// The random head's drafts are right by chance only. Where `head_agrees`, every block adds a tenth
/// of what it did, so a reply depends on the last token more than on the others, and the head mixes
/// the next token's embedding as the target does: its drafts are right if it gets the right token.
pub(crate) fn snapshot_with_budget(budget: usize, head_agrees: bool) -> tempfile::TempDir {
    let dir = snapshot_with(|tensors| {
        let scaled = |tensor: &Array, by: Array| {
            let tensor = tensor.as_dtype(Dtype::Float32).unwrap();
            let scaled = mlx_rs::ops::multiply(&tensor, by).unwrap();
            scaled.as_dtype(Dtype::Bfloat16).unwrap()
        };
        let by: Vec<f32> = (0..256)
            .map(|id| if id == THINK_END { 3.0 } else { 1.0 })
            .collect();
        let head = tensors.get_mut("lm_head.weight").unwrap();
        *head = scaled(head, Array::from_slice(&by, &[256, 1]));
        if !head_agrees {
            return;
        }
        for (name, tensor) in tensors.iter_mut() {
            let adds = [
                ".o_proj.weight",
                ".out_proj.weight",
                ".down_proj",
                ".down_proj.weight",
            ];
            let adds = adds.iter().any(|end| name.ends_with(end));
            if (adds || name == "mtp.fc_hidden.weight") && !name.contains("visual") {
                *tensor = scaled(tensor, Array::from_f32(0.1));
            }
        }
        for part in ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"] {
            let mixer = format!("hyper_connection_mixer.{part}.weight");
            let target = tensors[&format!("model.language_model.{mixer}")].clone();
            tensors.insert(format!("mtp.{mixer}"), target);
        }
        let same = mlx_rs::ops::eye::<f32>(32, None, None).unwrap();
        tensors.insert(
            "mtp.fc_embedding.weight".into(),
            same.as_dtype(Dtype::Bfloat16).unwrap(),
        );
    });
    edit_config(dir.path(), |config| {
        config["indexer_budget"] = json!(budget)
    });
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

/// Of the encoder's work only the rows it makes are left when the prompt begins, so a request needs no
/// memory for both at once.
fn pictures_are_encoded_before_the_prompt(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    ids: &[i32],
) {
    use mlx_rs::memory::{clear_cache, get_active_memory, get_cache_memory};
    thread_local!(static SEEN: std::cell::RefCell<Vec<(bool, usize, usize)>> = Default::default());
    clear_cache();
    crate::decode::image_encoding::observe(Some(|running| {
        SEEN.with_borrow_mut(|seen| {
            seen.push((running, get_active_memory(), get_cache_memory()));
        });
    }));
    provider
        .prepare_multimodal(ids, &req.messages, None)
        .unwrap();
    crate::decode::image_encoding::observe(None);
    let [(true, before, _), (false, after, freed)] = SEEN.take()[..] else {
        panic!("one encoding begins and ends")
    };
    let vision = provider.vision.as_ref().unwrap();
    let (images, videos) = (collect_images(&req.messages), collect_videos(&req.messages));
    let (tokens, _) = vision.estimate_workspace(&images, &videos).unwrap();
    let cfg = vision.tower.config();
    let patches = tokens * (cfg.spatial_merge_size * cfg.spatial_merge_size) as usize;
    let pixels = patches * cfg.patch_in() as usize * 4;
    println!("{before} bytes, then {after}, {freed} freed; {pixels} of pixels");
    assert_eq!(freed, 0);
    assert!(after < before + pixels / 2);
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
                let mm = provider
                    .prepare_multimodal(&ids, &req.messages, None)
                    .unwrap();
                pictures_are_encoded_before_the_prompt(&provider, &req, &ids);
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
    let mtp = caps.proposer(SpeculativeProposer::Mtp).unwrap();
    assert_eq!(mtp.recommended_depth, core_llm::MTP_RECOMMENDED_DEPTH);
    assert!(caps.proposer(SpeculativeProposer::PromptLookup).is_some());
    assert!(caps.prefix_checkpoints.is_some());
    assert!(provider.batchable(&text_request("a")));
    assert!(provider.load_report().unwrap().fallbacks.is_empty());
    // A tree of drafts needs lookup and index state per branch.
    assert!(caps.tree_verify.is_none());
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

/// A random checkpoint in the published layout whose matrices are as wide as the groups of 64 a tier
/// is quantized in, which the tiny checkpoint's are not. `a_tensor_per_expert`: in the layout
/// Transformers saves a model in.
fn snapshot_to_quantize(a_tensor_per_expert: bool) -> tempfile::TempDir {
    let dir = snapshot();
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (field, value) in [
        ("hidden_size", 64),
        ("moe_intermediate_size", 64),
        ("shared_expert_intermediate_size", 64),
        ("linear_value_head_dim", 16),
    ] {
        config["text_config"][field] = json!(value);
    }
    config["vision_config"]["out_hidden_size"] = json!(64);
    std::fs::write(&path, config.to_string()).unwrap();

    // The hash constants do not depend on the widths.
    let mut constants = HashMap::new();
    for file in std::fs::read_dir(dir.path()).unwrap() {
        let file = file.unwrap().path();
        if file.extension().is_some_and(|e| e == "safetensors") {
            constants.extend(Array::load_safetensors(&file).unwrap());
            std::fs::remove_file(file).unwrap();
        }
    }
    std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
    let mut rng = crate::primitives::sampler::SplitMix64::new(7378);
    let mut tensors = Vec::new();
    for (name, (dtype, shape)) in tensor_shapes(&config) {
        let shape: Vec<i32> = shape.iter().map(|&n| n as i32).collect();
        if dtype == "I64" {
            let value = constants.remove(&name).unwrap();
            tensors.push((name, value));
            continue;
        }
        use crate::primitives::sampler::TokenRng as _;
        let values: Vec<half::bf16> = (0..shape.iter().product())
            .map(|_| half::bf16::from_f32((rng.next_f32() - 0.5) * 0.4))
            .collect();
        let Some((stem, bank)) = name.split_once(".experts.").filter(|_| a_tensor_per_expert)
        else {
            tensors.push((name, Array::from_slice(&values, &shape)));
            continue;
        };
        for (expert, values) in values.chunks((shape[1] * shape[2]) as usize).enumerate() {
            let projections: &[&str] = match bank {
                "gate_up_proj" => &["gate_proj", "up_proj"],
                _ => &["down_proj"],
            };
            let rows = shape[1] / projections.len() as i32;
            let parts = values.chunks((rows * shape[2]) as usize);
            for (projection, values) in projections.iter().zip(parts) {
                let name = format!("{stem}.experts.{expert}.{projection}.weight");
                tensors.push((name, Array::from_slice(values, &[rows, shape[2]])));
            }
        }
    }
    Array::save_safetensors(
        tensors.iter().map(|(name, value)| (name.as_str(), value)),
        None,
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    dir
}

/// The tier `quantize` of `source`, in `out`.
fn prepare(source: &Path, out: &Path, quantize: Quantize) -> core_llm::PrepareReport {
    let spec = core_llm::PrepareSpec::quantized(source, out, quantize);
    assert!(crate::prepare::can_prepare(&spec));
    crate::prepare::prepare(&spec).unwrap()
}

/// The logits of the last token of the image request, the prompt running in one piece.
fn image_logits(provider: &LlamaProvider) -> Vec<f32> {
    let req = Requests::open().request("image");
    let (_, ids) = provider.render_prompt(&req, &req.messages).unwrap();
    let mm = provider
        .prepare_multimodal(&ids, &req.messages, None)
        .unwrap();
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("Qwen4 runs on the Qwen3.5 decoder")
    };
    let (t, h, w, _) = &mm.positions;
    let logits = model
        .prefill_with_deepstack(
            &mm.expanded_ids,
            &mm.embeds,
            [t, h, w],
            &mut model.new_cache(),
            &mm.visual_pos_mask,
            &mm.deepstack,
        )
        .unwrap();
    host(&logits)
}

/// A prepared tier holds what quantizing the bf16 source while loading it makes, from a fused and
/// from a per-expert source, down to the rounded rows of the lookup table: the logits are the same
/// bits.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_prepared_tier_answers_as_a_tier_quantized_at_load() {
    on_cpu(|| {
        let mut tiers = Vec::new();
        for source in [false, true].map(snapshot_to_quantize) {
            // MLX has no bf16 product by a chosen expert on the CPU.
            let bf16 = crate::models::qwen35::with_compute_dtype(Dtype::Float32, || {
                image_logits(&load(source.path()))
            });
            for quantize in [Quantize::Q8, Quantize::Q4] {
                let parent = tempfile::tempdir().unwrap();
                let out = parent.path().join("tier");
                prepare(source.path(), &out, quantize);
                let prepared = image_logits(&load(&out));
                let mut spec = LoadSpec::dense(source.path().display().to_string());
                spec.quantize = Some(quantize);
                let mut at_load = LlamaProvider::load(&spec).unwrap();
                at_load.vision.as_mut().unwrap().processor.min_pixels = 64;
                let drafted = asking(
                    &text_request("Hello there."),
                    Speculative::proposer(SpeculativeProposer::Mtp, 3),
                );
                let [drafts, same] = [&load(&out), &at_load].map(|provider| {
                    let (reply, ids) = run(provider, &drafted);
                    let report = reply.decode.unwrap();
                    assert_eq!(report.proposer, core_llm::ProposerKind::Mtp);
                    (ids, report.proposed_tokens, report.accepted_tokens)
                });
                assert!(drafts.1 > 0 && drafts == same);
                let rounding = max_difference(&prepared, &bf16);
                println!("{quantize:?}: {rounding} from bf16");
                assert!(rounding > 1e-3);
                let gap = max_difference(&prepared, &image_logits(&at_load));
                assert_eq!(gap, 0.0, "{quantize:?}");
                tiers.push(prepared);
            }
        }
        // The two layouts are one model.
        assert_eq!(max_difference(&tiers[0], &tiers[2]), 0.0);
        assert_eq!(max_difference(&tiers[1], &tiers[3]), 0.0);
        assert!(max_difference(&tiers[0], &tiers[1]) > 1e-3);
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_prepared_tier_answers_as_a_tier_quantized_at_load");
    });
}

/// The tensors and the config of the tier `quantize` of the model `config` describes.
fn tier_shapes(
    config: &serde_json::Value,
    quantize: Quantize,
) -> (TensorShapes, serde_json::Value) {
    let (bits, table_block) = match quantize {
        Quantize::Q4 => (4, 18),
        _ => (8, 34),
    };
    let body = [
        ".q_proj.weight",
        ".k_proj.weight",
        ".v_proj.weight",
        ".o_proj.weight",
        ".in_proj_qkv.weight",
        ".in_proj_z.weight",
        ".out_proj.weight",
        ".gate_proj.weight",
        ".up_proj.weight",
        ".down_proj.weight",
        ".experts.gate_up_proj",
        ".experts.down_proj",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
    ];
    let mut tier = TensorShapes::new();
    for (name, (dtype, mut shape)) in tensor_shapes(config) {
        let width = *shape.last().unwrap();
        let bits = if core_llm::qwen4::is_table_tensor(&name) {
            if dtype == "BF16" {
                shape.pop();
                shape.extend([width.div_ceil(32), table_block]);
                tier.insert(name, ("U8", shape));
            } else {
                tier.insert(name, (dtype, shape));
            }
            continue;
        } else if name == "lm_head.weight" || name.ends_with(".embed_tokens.weight") {
            8
        } else if !name.starts_with("model.visual.") && body.iter().any(|end| name.ends_with(end)) {
            bits
        } else {
            tier.insert(name, (dtype, shape));
            continue;
        };
        let stem = name.strip_suffix(".weight").unwrap_or(&name);
        let mut part = |part: &str, dtype, width| {
            *shape.last_mut().unwrap() = width;
            tier.insert(format!("{stem}.{part}"), (dtype, shape.clone()));
        };
        part("weight", "U32", width * bits / 32);
        part("scales", "BF16", width / 64);
        part("biases", "BF16", width / 64);
    }
    let mut config = config.clone();
    let mut block = json!({"group_size": 64, "bits": bits});
    if bits == 4 {
        for module in [
            "language_model.lm_head",
            "language_model.model.embed_tokens",
        ] {
            block[module] = json!({"group_size": 64, "bits": 8});
        }
    }
    config["quantization"] = block.clone();
    config["text_config"]["quantization"] = block;
    (tier, config)
}

/// Every part of a tier in its own format: the body and the MTP head in the tier's, the embedding
/// and the LM head at 8 bits, the lookup table in rows of the tier's, and the rest, the vision
/// encoder included, as it was.
#[test]
fn a_prepared_tier_stores_every_part_at_its_own_width() {
    on_cpu(|| {
        for source in [false, true].map(snapshot_to_quantize) {
            let source_bytes = std::fs::read(source.path().join("model.safetensors")).unwrap();
            let published: serde_json::Value =
                serde_json::from_slice(&std::fs::read(source.path().join("config.json")).unwrap())
                    .unwrap();
            let bf16 = Array::load_safetensors(source.path().join("model.safetensors")).unwrap();
            for quantize in [Quantize::Q4, Quantize::Q8] {
                let parent = tempfile::tempdir().unwrap();
                let out = parent.path().join("tier");
                let report = prepare(source.path(), &out, quantize);
                let (shapes, config) = tier_shapes(&published, quantize);
                let read = |name: &str| -> serde_json::Value {
                    serde_json::from_slice(&std::fs::read(out.join(name)).unwrap()).unwrap()
                };
                assert_eq!(read("config.json"), config);
                assert_eq!(report.num_tensors, shapes.len());
                assert_eq!(std::fs::read_dir(parent.path()).unwrap().count(), 1);
                let index = read("model.safetensors.index.json");
                let total: u64 = shapes.values().map(|(d, s)| tensor_bytes(d, s)).sum();
                assert_eq!(index["metadata"]["total_size"], total);
                let mut stored = 0;
                for (name, file) in index["weight_map"].as_object().unwrap() {
                    let tensors =
                        Array::load_safetensors(out.join(file.as_str().unwrap())).unwrap();
                    let tensor = &tensors[name];
                    let (dtype, shape) = &shapes[name];
                    let dims: Vec<usize> = tensor.shape().iter().map(|&n| n as usize).collect();
                    assert_eq!(&dims, shape, "{name}");
                    assert_eq!(
                        tensor_bytes(dtype, shape),
                        tensor.nbytes() as u64,
                        "{name} {dtype} {:?}",
                        tensor.dtype()
                    );
                    if *dtype == "BF16" && !name.ends_with("s.scales") {
                        if let Some(original) = bf16.get(name) {
                            assert_eq!(host(tensor), host(original), "{name}");
                        }
                    }
                    stored += 1;
                }
                assert_eq!(stored, shapes.len());
                for name in ["tokenizer.json", "generation_config.json"] {
                    assert!(out.join(name).is_file(), "{name}");
                }
            }
            // Preparing a tier leaves its source alone.
            let after = std::fs::read(source.path().join("model.safetensors")).unwrap();
            assert_eq!(source_bytes, after);
        }
    });
}

#[test]
fn what_is_not_a_qwen4_tier_is_refused_before_anything_is_written() {
    let source = snapshot_to_quantize(false);
    let parent = tempfile::tempdir().unwrap();
    let out = parent.path().join("tier");
    let refused = |report: crate::error::Result<crate::snapshot::SnapshotReport>, why: &str| {
        let error = report.unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
        assert_eq!(std::fs::read_dir(parent.path()).unwrap().count(), 0);
    };
    let q4 = QuantSpec::q4();
    use crate::snapshot::{
        write_hf_snapshot, write_hf_snapshot_tier, write_hf_snapshot_without_native_mtp,
    };
    // The published snapshot is the bf16 tier, and `prepare` hands it back.
    let dir = source.path();
    refused(write_hf_snapshot(dir, &out, None), "is the bf16 tier");
    let report = crate::prepare::prepare(&core_llm::PrepareSpec::dense(dir, &out)).unwrap();
    assert!(report.passthrough && report.out_dir == dir && !out.exists());
    refused(
        write_hf_snapshot_without_native_mtp(dir, &out, Some(q4)),
        "keeps the MTP head",
    );
    refused(
        write_hf_snapshot_tier(dir, &out, q4, false),
        "prepare the plain Q4 or Q8",
    );
    let tier = tempfile::tempdir().unwrap();
    let tier = tier.path().join("q8");
    on_cpu(|| prepare(dir, &tier, Quantize::Q8));
    refused(
        write_hf_snapshot(&tier, &out, Some(q4)),
        "already quantized",
    );
}

const GIB: f64 = (1u64 << 30) as f64;

fn published_config() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../testdata/qwen4/config.json")).unwrap()
}

/// Load admission of the published sizes, from headers alone: every weight but the lookup table's
/// once, and what converting one layer holds beside them. A load that quantizes is charged the tier
/// it makes and the bf16 layer it makes it from.
#[cfg(unix)]
#[test]
fn the_published_model_is_charged_what_it_holds() {
    let published = published_config();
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
        let bytes = |table: bool| -> u64 {
            let kept = tensors
                .iter()
                .filter(|(name, _)| table || !core_llm::qwen4::is_table_tensor(name));
            kept.map(|(_, (dtype, shape))| tensor_bytes(dtype, shape))
                .sum()
        };
        let (stored, held) = (bytes(true), bytes(false));
        println!(
            "{quantize:?}: {stored} bytes, {held} without the table ({:.2}, {:.2} GiB)",
            stored as f64 / GIB,
            held as f64 / GIB
        );
        let dir = tempfile::tempdir().unwrap();
        write_headers(dir.path(), &config, &tensors, 5_000_000_000);
        let spec = LoadSpec::dense(dir.path().display().to_string());
        let charged = crate::load_memory::required_bytes(&spec).unwrap();
        println!("    charged {charged}");
        let beside = charged.checked_sub(held).unwrap() as f64 / GIB;
        assert!(
            (0.3..2.0).contains(&beside),
            "{beside} GiB beside the weights"
        );
        assert!((stored as f64 / GIB - disk).abs() < 0.01);
        assert!((held as f64 / GIB - resident).abs() < 0.01);

        // Without its MTP head the load is charged that much less.
        let head = tensors.iter().filter(|(name, _)| name.starts_with("mtp."));
        let head: u64 = head
            .map(|(_, (dtype, shape))| tensor_bytes(dtype, shape))
            .sum();
        let without = crate::load_memory::required_bytes_without_qwen4_head(&spec).unwrap();
        let less = charged - without.unwrap();
        assert!((head..head + (1 << 26)).contains(&less), "{head}, {less}");

        // Refused from the headers: the weights are holes nobody reads.
        let error = with_load_budget(held / 2, || LlamaProvider::load(&spec));
        let error = error.err().unwrap().to_string();
        assert!(error.contains("load admission"), "{error}");

        if quantize.is_some() {
            let source = tempfile::tempdir().unwrap();
            write_headers(
                source.path(),
                &published,
                &tensor_shapes(&published),
                5_000_000_000,
            );
            let mut spec = LoadSpec::dense(source.path().display().to_string());
            spec.quantize = quantize;
            let at_load = crate::load_memory::required_bytes(&spec).unwrap();
            println!("    quantized while loading: {at_load}");
            let layer = (at_load.checked_sub(held).unwrap()) as f64 / GIB;
            assert!(
                (2.0..8.0).contains(&layer),
                "{layer} GiB beside the weights"
            );
        }
    }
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
        let contract = MlxWorkspaceContract::Qwen4(&cfg, 0);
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

/// The room a load of the published model leaves before it loads the head, which is what the request
/// it stands for is priced at.
#[test]
fn a_load_leaves_room_to_describe_a_picture() {
    let room = describe_bytes(&published_config(), true, None).unwrap() as f64 / GIB;
    println!("{room:.2} GiB");
    // The encoder's workspace of 2 GiB is gone when the prompt runs, so it is not on top.
    assert!((3.0..4.0).contains(&room), "{room}");
}

/// The default prefix cache holds a chat of 40,000 tokens on the published model.
#[test]
fn the_default_prefix_cache_holds_a_long_chat() {
    let cfg = Qwen35Config::from_json(&published_config()).unwrap();
    let budget = core_llm::defaults::MLX.prefix_cache_bytes;
    for head in [false, true] {
        let bytes = cfg.prefix_snapshot_bytes(40_000, head).unwrap();
        println!("head {head}: {:.2} GiB", bytes as f64 / GIB);
        // The ten layers' keys and values alone, in the bf16 they are cached in.
        assert!((40_000 * 20_480..budget).contains(&bytes), "{bytes}");
    }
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
    let text = text_request("abcabcabcabcabcabc");
    let json = TextLlmRequest {
        constraint: Some(schema),
        ..text.clone()
    };
    let mut kinds = Vec::new();
    for (name, request) in [
        ("text", text),
        ("image", Requests::open().request("image")),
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

fn fp32_on_cpu(f: impl FnOnce()) {
    on_cpu(|| crate::models::qwen35::with_compute_dtype(Dtype::Float32, f));
}

fn asking(request: &TextLlmRequest, speculative: Speculative) -> TextLlmRequest {
    TextLlmRequest {
        speculative: Some(speculative),
        ..request.clone()
    }
}

/// Greedy replies are the plain ones token for token whichever proposer drafts, below the attention
/// budget and above it.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn speculative_requests_give_the_plain_reply() {
    let mtp = |depth| Speculative::proposer(SpeculativeProposer::Mtp, depth);
    let lookup = |depth| Speculative::proposer(SpeculativeProposer::PromptLookup, depth);
    fp32_on_cpu(|| {
        for (budget, head_agrees) in [(12, false), (12, true), (2048, false), (2048, true)] {
            let dir = snapshot_with_budget(budget, head_agrees);
            let provider = load(dir.path());
            let caps = &provider.descriptor().capabilities;
            let deepest = |proposer| caps.proposer(proposer).unwrap().max_depth;
            let mut accepted = HashMap::new();
            for (name, request) in kinds() {
                // Every run prefills the whole prompt: what a reused one does has its own test.
                let fresh = |speculative| {
                    provider.clear_prefix_cache();
                    run(&provider, &asking(&request, speculative))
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
                    mtp(deepest(SpeculativeProposer::Mtp)),
                    lookup(1),
                    lookup(deepest(SpeculativeProposer::PromptLookup)),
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
                    let what = format!(
                        "{budget}, {head_agrees}, {name}, {speculative:?}: {} of {}",
                        report.accepted_tokens, report.proposed_tokens
                    );
                    println!("{what}");
                    assert_eq!(report.proposer, drafted_by, "{what}");
                    if drafted_by == ProposerKind::Mtp {
                        assert!(report.proposed_tokens > 0, "{what}");
                        assert!(
                            !head_agrees || report.accepted_tokens * 5 > report.proposed_tokens,
                            "{what}"
                        );
                    }
                    *accepted.entry(format!("{drafted_by:?}")).or_insert(0) +=
                        report.accepted_tokens;
                }
            }
            assert!(accepted.values().all(|&n| n > 0), "{accepted:?}");
        }
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::speculative_requests_give_the_plain_reply");
    });
}

/// Timing the parts of a decode step changes no token, and covers the whole step.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_profiled_request_replies_as_an_unprofiled_one() {
    use crate::decode::step_profile::{finish, start, GpuWork, StepTiming};
    fp32_on_cpu(|| {
        let dir = snapshot_with_budget(12, true);
        let provider = load(dir.path());
        let request = text_request("abcabcabcabcabcabcabcabc");
        for speculative in [
            Speculative::Off,
            Speculative::proposer(SpeculativeProposer::Mtp, 2),
        ] {
            let request = asking(&request, speculative);
            let (_, expected) = run(&provider, &request);
            for timing in [StepTiming::Host, StepTiming::Device] {
                start(timing, |_| GpuWork::default());
                let (_, ids) = run(&provider, &request);
                let profile = finish();
                assert_eq!(ids, expected, "{speculative:?}, {timing:?}");
                let per_step = |name: &str| {
                    let part = profile.parts.get(name);
                    part.unwrap_or_else(|| panic!("{name}: {profile:?}")).runs as f64
                        / profile.steps as f64
                };
                assert!(profile.steps > 1, "{profile:?}");
                for name in [
                    "streams: read",
                    "DeltaNet: projections",
                    "DeltaNet: convolution",
                    "DeltaNet: preparation",
                    "DeltaNet: recurrence",
                    "DeltaNet: output",
                    "attention: projections and cache",
                    "attention: index and selected tokens",
                    "attention: output",
                    "experts: routing",
                    "experts: the chosen ones",
                    "experts: the shared one and the sum",
                    "streams: write",
                    "table: read",
                    "table: rows into the streams",
                    "output norm",
                ] {
                    assert!(per_step(name) >= 1.0, "{name}: {profile:?}");
                }
                assert_eq!(
                    profile.parts.contains_key("draft"),
                    speculative != Speculative::Off
                );
            }
        }
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_profiled_request_replies_as_an_unprofiled_one");
    });
}

/// A Qwen4 checkpoint drafts for another, and what does not run for Qwen4 leaves the reply as plain
/// decoding gives it and names itself.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn what_qwen4_does_not_run_is_named_and_decodes_plainly() {
    fp32_on_cpu(|| {
        let dir = snapshot();
        let spec = LoadSpec::dense(dir.path().display().to_string());
        let mut provider = load(dir.path());
        let mut req = text_request("a question of several words");
        let (_, plain) = run(&provider, &asking(&req, Speculative::Off));

        // Its head is a Qwen3.5 head's neither giver nor taker.
        let headless = headless();
        let mut without = load(headless.path());
        without.attach_mtp_head(Some(dir.path()));
        let why = without.load_report().unwrap().fallbacks;
        assert!(
            why.len() == 2 && why[1].starts_with("mtp_head: "),
            "{why:?}"
        );

        // A tree of drafts runs as the linear draft it holds, and says why.
        provider.clear_prefix_cache();
        req.speculative_verify = core_llm::SpeculativeVerify::Tree { max_rows: 8 };
        let mtp = Speculative::proposer(SpeculativeProposer::Mtp, 3);
        let (out, ids) = run(&provider, &asking(&req, mtp));
        assert_eq!(ids, plain);
        let report = out.decode.unwrap();
        assert!(report.proposer == ProposerKind::Mtp && report.proposed_tokens > 0);
        let why = core_llm::speculative::tree::TREE_VERIFY_NOT_ADVERTISED;
        let why = format!("speculative: {why}");
        assert_eq!(report.fallbacks, [why]);
        req.speculative_verify = core_llm::SpeculativeVerify::Linear;

        provider.attach_draft(&spec);
        provider.clear_prefix_cache();
        let draft = Speculative::proposer(SpeculativeProposer::DraftModel, 3);
        let (out, ids) = run(&provider, &asking(&req, draft));
        assert_eq!(ids, plain);
        let report = out.decode.unwrap();
        assert_eq!(report.proposer, ProposerKind::DraftModel);
        assert!(report.accepted_tokens > 0);
        assert_eq!(report.accepted_tokens, report.proposed_tokens);
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::what_qwen4_does_not_run_is_named_and_decodes_plainly");
    });
}

/// A checkpoint whose head cannot run, or is not there, loads without reading or pricing it and
/// says why.
#[test]
fn a_head_that_will_not_run_is_neither_loaded_nor_priced() {
    let price = |dir: &Path| {
        let spec = LoadSpec::dense(dir.display().to_string());
        crate::load_memory::required_bytes(&spec).unwrap()
    };
    let absent = headless();
    let whole = snapshot_with(|_| ());
    let head = price(whole.path()) - price(absent.path());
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
        let caps = &provider.descriptor().capabilities;
        assert!(caps.proposer(SpeculativeProposer::Mtp).is_none());
        // The other sizes differ by the files' headers alone.
        let without = price(dir.path()).abs_diff(price(absent.path()));
        assert!(without < head / 2, "{why}: {without} of {head}");
    }
}

/// With room for the model and none for its head, the model loads without it and says so. With
/// less, the load is refused as it is without a head.
#[test]
fn a_head_that_does_not_fit_is_left_out() {
    let whole = snapshot_with(|_| ());
    let spec = LoadSpec::dense(whole.path().display().to_string());
    let with = crate::load_memory::required_bytes(&spec).unwrap();
    let without = crate::load_memory::required_bytes_without_qwen4_head(&spec);
    let without = without.unwrap().unwrap();
    assert!(with > without);
    let load_in = |bytes| super::with_load_budget(bytes, || LlamaProvider::load(&spec));
    let has_head = |provider: &LlamaProvider| {
        let Decoder::Qwen35(model) = &provider.model else {
            panic!("Qwen4 runs on the Qwen3.5 decoder")
        };
        let caps = &provider.descriptor().capabilities;
        assert_eq!(
            caps.proposer(SpeculativeProposer::Mtp).is_some(),
            model.has_mtp()
        );
        model.has_mtp()
    };
    // The prefix cache, which gets what is left, has its own line.
    let fallbacks = |provider: &LlamaProvider| {
        let mut all = provider.load_report().unwrap().fallbacks;
        all.retain(|why| !why.starts_with("prefix_cache: "));
        all
    };
    // The head is loaded where the model with it leaves room to describe a picture.
    let room = describe_bytes(&read_config_value(whole.path()).unwrap(), true, None).unwrap();
    assert!(room > 0);
    let provider = load_in(with + room).unwrap();
    assert!(has_head(&provider));
    assert_eq!(fallbacks(&provider), [""; 0]);
    // The room is the loaded model's own price of that request.
    let (side, (prompt, new)) = (
        core_llm::DESCRIBED_PICTURE_SIDE,
        core_llm::DESCRIBE_REQUEST_TOKENS,
    );
    let picture = ImageRef::new(side as u32, side as u32, vec![0; side * side * 3]).unwrap();
    let vision = provider.vision.as_ref().unwrap();
    let encoding = vision.estimate_workspace(&[&picture], &[]).unwrap().1;
    let price =
        provider.speculative_request_bytes(SpeculativeRoute::Plain, None, prompt, new, encoding);
    assert_eq!(price, Some(room));
    for bytes in [with + room - 1, without] {
        let provider = load_in(bytes).unwrap();
        let fallbacks = fallbacks(&provider);
        assert!(!has_head(&provider));
        assert!(
            fallbacks.len() == 1 && fallbacks[0].starts_with("mtp: no room for the head"),
            "{fallbacks:?}"
        );
    }
    assert!(load_in(without - 1).is_err());

    // A text model is one without the encoder's tensors, also where its config says `null`, and
    // leaves no room to encode a picture.
    let text = snapshot_with(|tensors| {
        tensors.retain(|name, _| !name.starts_with("model.visual."));
    });
    let spec = LoadSpec::dense(text.path().display().to_string());
    let with = crate::load_memory::required_bytes(&spec).unwrap();
    let mut config = read_config_value(text.path()).unwrap();
    let text_room = describe_bytes(&config, false, None).unwrap();
    assert!(text_room < room);
    for vision in [config["vision_config"].clone(), serde_json::Value::Null] {
        config["vision_config"] = vision;
        std::fs::write(text.path().join("config.json"), config.to_string()).unwrap();
        for (bytes, head) in [(with + text_room, true), (with + text_room - 1, false)] {
            let provider = super::with_load_budget(bytes, || LlamaProvider::load(&spec)).unwrap();
            assert!(provider.vision.is_none());
            assert_eq!(has_head(&provider), head, "{bytes}");
        }
    }
}

/// A request drafts with the most its memory has room for, and names what it went without: the head
/// at a shallower depth before prompt lookup, and that before plain decoding. An explicit `mtp`
/// that does not fit runs plain. A model without a head names that. The memory is chosen from the
/// prices: every choice's own, one byte less, and one between plain decoding and a single draft.
/// Another model's request is refused where its proposer does not fit.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_request_without_room_for_the_head_runs_without_it() {
    fp32_on_cpu(|| {
        let dir = snapshot_with_budget(12, false);
        let provider = load(dir.path());
        let req = TextLlmRequest {
            max_new_tokens: 24,
            ..text_request(&"abcde ".repeat(100))
        };
        let prompt = provider.render_prompt(&req, &req.messages).unwrap().1.len();
        let price = |proposer, depth: u32| {
            let width = depth as usize;
            let route = match proposer {
                ProposerKind::Mtp => SpeculativeRoute::Mtp { width },
                ProposerKind::PromptLookup => SpeculativeRoute::PromptLookup { width },
                _ => SpeculativeRoute::Plain,
            };
            let bytes = provider.speculative_request_bytes(route, None, prompt, 24, 0);
            bytes.unwrap()
        };
        let caps = &provider.descriptor().capabilities;
        let recommended = |proposer| match proposer {
            ProposerKind::Mtp => caps.proposer(SpeculativeProposer::Mtp),
            ProposerKind::PromptLookup => caps.proposer(SpeculativeProposer::PromptLookup),
            _ => None,
        };
        let recommended = |proposer| recommended(proposer).map_or(0, |c| c.recommended_depth);
        // `auto`'s choices, first to last.
        let mut choices = Vec::new();
        for proposer in [ProposerKind::Mtp, ProposerKind::PromptLookup] {
            let mut depth = recommended(proposer);
            while depth > 0 {
                // The head is warmed from the four streams of every prompt token.
                let streams = prompt as u64 * 4 * 32 * 4;
                assert!(
                    price(ProposerKind::Mtp, depth)
                        > price(ProposerKind::PromptLookup, depth) + streams
                );
                choices.push((proposer, depth));
                depth /= 2;
            }
        }
        choices.push((ProposerKind::None, 0));
        let expected = run(&provider, &asking(&req, Speculative::Off)).1;
        let run_in = |memory, speculative| {
            provider.clear_prefix_cache();
            let _memory = super::tests::MemoryOverride::set(memory);
            let (out, ids) = run(&provider, &asking(&req, speculative));
            assert_eq!(ids, expected, "{memory}, {speculative:?}");
            out.decode.unwrap()
        };

        let plain = price(ProposerKind::None, 0);
        let one_draft = price(ProposerKind::Mtp, 1).min(price(ProposerKind::PromptLookup, 1));
        assert!(one_draft > plain + 1, "{one_draft}, {plain}");
        let mut memories = vec![plain + (one_draft - plain) / 2];
        for &(proposer, depth) in &choices {
            let own = price(proposer, depth);
            memories.extend([own, own - 1]);
        }
        let mut taken = Vec::new();
        for memory in memories {
            let fits =
                |&&(proposer, depth): &&(ProposerKind, u32)| price(proposer, depth) <= memory;
            let Some(&(proposer, depth)) = choices.iter().find(fits) else {
                assert_eq!(memory, plain - 1);
                provider.clear_prefix_cache();
                let _memory = super::tests::MemoryOverride::set(memory);
                let refused = provider.generate(&asking(&req, Speculative::Auto), &mut |_| {});
                assert!(matches!(
                    refused,
                    Err(CoreError::RequestResourceExhausted(_))
                ));
                continue;
            };
            let report = run_in(memory, Speculative::Auto);
            let mut names = Vec::new();
            if proposer != ProposerKind::Mtp {
                names.push(core_llm::MTP_NOT_ADMITTED.to_string());
            }
            if proposer == ProposerKind::None {
                names.push(core_llm::PROMPT_LOOKUP_NOT_ADMITTED.to_string());
            }
            let deepest = recommended(proposer);
            if depth < deepest {
                let name = core_llm::auto_depth_not_admitted(proposer, deepest, depth);
                names.push(name);
            }
            assert_eq!(report.fallbacks, names, "{memory}");
            let adaptive = report.adaptive_speculative.unwrap();
            let started = (adaptive.initial_proposer, adaptive.initial_depth);
            assert_eq!(started, (proposer, depth), "{memory}");
            taken.push(started);
        }
        for choice in [
            (ProposerKind::Mtp, 1),
            (ProposerKind::PromptLookup, 1),
            (ProposerKind::None, 0),
        ] {
            assert!(taken.contains(&choice), "{choice:?}: {taken:?}");
        }

        let mtp = Speculative::proposer(SpeculativeProposer::Mtp, 3);
        let memory = price(ProposerKind::Mtp, 3);
        let report = run_in(memory, mtp);
        assert_eq!(report.proposer, ProposerKind::Mtp);
        assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
        for memory in [memory - 1, plain] {
            let report = run_in(memory, mtp);
            assert_eq!(report.proposer, ProposerKind::None);
            assert_eq!(report.fallbacks, [core_llm::MTP_NOT_ADMITTED]);
        }

        // A request for a head the load had no room for gets the load's reason.
        let spec = LoadSpec::dense(dir.path().display().to_string());
        let needed = crate::load_memory::required_bytes(&spec).unwrap();
        let short = super::with_load_budget(needed, || LlamaProvider::load(&spec)).unwrap();
        let report = run(&short, &asking(&req, mtp)).0.decode.unwrap();
        assert_eq!(report.proposer, ProposerKind::None);
        assert!(
            report.fallbacks.len() == 1 && report.fallbacks[0].contains("no room for the head"),
            "{:?}",
            report.fallbacks
        );

        // A model that has no head says so too, and `auto` drafts from the prompt.
        let absent = headless();
        let provider = load(absent.path());
        let (out, _) = run(&provider, &asking(&req, Speculative::Auto));
        assert_eq!(out.decode.unwrap().proposer, ProposerKind::PromptLookup);
        let report = run(&provider, &asking(&req, mtp)).0.decode.unwrap();
        assert_eq!(report.proposer, ProposerKind::None);
        assert!(
            report.fallbacks.len() == 1 && report.fallbacks[0].contains("mtp"),
            "{:?}",
            report.fallbacks
        );

        // Only Qwen4 does this.
        let provider = super::tests::qwen35_mtp_provider();
        let req = asking(&text_request("t3 t9 t4"), Speculative::Auto);
        let prompt = provider.render_prompt(&req, &req.messages).unwrap().1.len();
        let width = core_llm::MTP_RECOMMENDED_DEPTH as usize;
        let route = SpeculativeRoute::Mtp { width };
        let memory = provider.speculative_request_bytes(route, None, prompt, req.max_new_tokens, 0);
        let memory = memory.unwrap();
        {
            let _memory = super::tests::MemoryOverride::set(memory);
            let report = run(&provider, &req).0.decode.unwrap();
            assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
            let adaptive = report.adaptive_speculative.unwrap();
            let started = (adaptive.initial_proposer, adaptive.initial_depth as usize);
            assert_eq!(started, (ProposerKind::Mtp, width));
        }
        provider.clear_prefix_cache();
        let _memory = super::tests::MemoryOverride::set(memory - 1);
        let refused = provider.generate(&req, &mut |_| {});
        assert!(matches!(
            refused,
            Err(CoreError::RequestResourceExhausted(_))
        ));
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_request_without_room_for_the_head_runs_without_it");
    });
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
    let Content::Image(image) = Requests::open().request("image").messages[0].content[1].clone()
    else {
        unreachable!()
    };
    fp32_on_cpu(|| {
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
                        let provider = load(dir.path());
                        let asked = "Find it. ".to_string() + &"x".repeat(extra);
                        let mut first = TextLlmRequest {
                            tools: tools.clone(),
                            ..asking(&text_request(&asked), speculative)
                        };
                        if with_image {
                            first.messages[0].content.extend([
                                Content::Image(image.clone()),
                                Content::Text("What is it?".into()),
                            ]);
                        }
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
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_second_turn_continues_from_the_first");
    });
}

/// Three turns of a conversation longer than two pieces of a prompt, in a prefix cache that holds one
/// snapshot of it: each prefills only what follows the turn before, with reasoning, a tool call and
/// its result between them. Where `exact`, each replies as a cold run does, and a finished request
/// leaves nothing in MLX's buffer cache.
fn continue_a_long_conversation(speculative: Speculative, exact: bool) {
    let dir = snapshot_with_budget(12, false);
    edit_config(dir.path(), |config| {
        config["max_position_embeddings"] = json!(8192);
    });
    let provider = |prefix_cache_bytes| {
        let spec = LoadSpec {
            prefix_cache_bytes,
            ..LoadSpec::dense(dir.path().display().to_string())
        };
        LlamaProvider::load(&spec).unwrap()
    };
    let find = ToolSpec::new("find", "", json!({"type": "object", "properties": {}}));
    let mut request = TextLlmRequest {
        messages: vec![
            Message::system("Be brief."),
            Message::user("a ".repeat(2300)),
        ],
        tools: vec![find],
        thinking: ThinkingMode::Enabled,
        ..asking(&text_request(""), speculative)
    };
    let ends = |request: &TextLlmRequest, provider: &LlamaProvider| {
        let (_, ids) = provider.render_prompt(request, &request.messages).unwrap();
        let policy = request.prefix_checkpoints_or(provider.prefix_checkpoints_default);
        provider
            .resolve_boundary_candidates(&request.messages, request, &ids, policy)
            .0
    };

    let roomy = provider(None);
    run(&roomy, &request);
    let freed = mlx_rs::memory::get_cache_memory() as u64;
    // It holds the system message's snapshot too, and neither takes more than its price.
    let held = roomy.prefix_cache_resident_bytes();
    // The request's own K/V went back with it.
    assert!(
        !exact || freed < held / 8,
        "{freed} bytes freed, {held} held"
    );
    let kept = ends(&request, &roomy);
    let price = |end| {
        roomy
            .prefix_snapshot_bytes(end, speculative != Speculative::Off)
            .unwrap()
    };
    let priced = price(kept.shared_root) + price(kept.conversation_end);
    assert!(held <= priced, "{held} bytes held, {priced} priced");
    let (provider, cold) = (provider(Some(held + held / 4)), provider(Some(0)));
    let mut reused = 0;
    let later = [
        vec![
            Message::assistant("")
                .with_thinking("Look it up.")
                .with_tool_calls(vec![ToolCall::new("find", serde_json::Map::new())]),
            Message::text(Role::Tool, "found ".repeat(20)),
        ],
        vec![
            Message::assistant("It is there.").with_thinking("Found."),
            Message::user("And now?"),
        ],
        Vec::new(),
    ];
    for more in later {
        let (reply, ids) = run(&provider, &request);
        let report = reply.decode.unwrap();
        assert!(reply.usage.prompt_tokens > 4096, "{:?}", reply.usage);
        assert_eq!(report.prefix_hit_tokens, reused, "{report:?}");
        assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
        if exact {
            assert_eq!(ids, run(&cold, &request).1, "{speculative:?}");
        }
        reused = ends(&request, &provider).conversation_end.unwrap() as u64;
        request.messages.extend(more);
    }
}

/// Every turn of a long conversation prefills what is new, and replies as a cold run does.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn every_turn_of_a_long_conversation_prefills_what_is_new() {
    fp32_on_cpu(|| {
        continue_a_long_conversation(Speculative::Off, true);
        continue_a_long_conversation(Speculative::proposer(SpeculativeProposer::Mtp, 3), true);
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::every_turn_of_a_long_conversation_prefills_what_is_new");
    });
}

/// The same on the GPU in the published bf16, whose snapshots take half as much and whose replies may
/// follow how the prompt was divided.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_prefills_what_is_new_in_a_long_conversation() {
    continue_a_long_conversation(Speculative::Off, false);
    continue_a_long_conversation(Speculative::proposer(SpeculativeProposer::Mtp, 3), false);
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::metal_prefills_what_is_new_in_a_long_conversation");
}

/// Up to eight requests run together, each as it would alone: text, an image and a video of
/// different lengths, JSON and reasoning, some leaving early and others taking their place.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn requests_in_a_batch_reply_as_they_do_alone() {
    fp32_on_cpu(|| {
        for budget in [12, 2048] {
            let dir = snapshot_with_budget(budget, false);
            let provider = load(dir.path());
            let mut requests: Vec<TextLlmRequest> = kinds().into_iter().map(|(_, r)| r).collect();
            requests.push(Requests::open().request("video"));
            for (n, length) in [3usize, 41, 2, 77, 10].into_iter().enumerate() {
                let request = TextLlmRequest {
                    max_new_tokens: 3 + 11 * n as u32,
                    ..text_request(&"xyzw ".repeat(length))
                };
                requests.push(asking(&request, Speculative::Auto));
            }
            // This one does not fit the context, and the others do not notice.
            let refused = requests.len() - 2;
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
                    let (alone, ids) = run(&provider, &asking(request, Speculative::Off));
                    assert_eq!(streamed[slot], ids, "{budget}, slot {slot}");
                    assert_eq!(reply.text, alone.text);
                    assert_eq!(reply.thinking, alone.thinking);
                    assert_eq!(reply.usage.prompt_tokens, alone.usage.prompt_tokens);
                }
            }
        }
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::requests_in_a_batch_reply_as_they_do_alone");
    });
}

/// The driver returns the encoder's buffers late, so where there is no room for them and the prompt, the
/// prompt waits for that. Elsewhere it does not.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_prompt_in_little_memory_waits_for_the_encoder() {
    const HELD: u64 = 1 << 30;
    fp32_on_cpu(|| {
        let dir = snapshot_with_budget(12, false);
        let provider = load(dir.path());
        let mut req = asking(&Requests::open().request("image"), Speculative::Off);
        req.max_new_tokens = 4;
        let ids = provider.render_prompt(&req, &req.messages).unwrap().1;

        // The driver holds 2 GiB more for 40 reads after the encoder.
        let reads = std::cell::Cell::new(0);
        let mut slow = || {
            reads.set(reads.get() + 1);
            HELD + if (2..42).contains(&reads.get()) {
                2 * HELD
            } else {
                0
            }
        };
        let mm = provider.prepare_multimodal(&ids, &req.messages, Some(&mut slow));
        let prompt = mm.unwrap().expanded_ids.len();
        assert_eq!(reads.get(), 42);

        // It never does, and the request is cancelled meanwhile.
        let _cancel = crate::decode::cancel::watch_prefill(&req.cancel);
        let mut reads = 0;
        let mut never = || {
            reads += 1;
            if reads == 5 {
                req.cancel.cancel();
            }
            reads * 2 * HELD
        };
        let mm = provider.prepare_multimodal(&ids, &req.messages, Some(&mut never));
        assert!(matches!(mm, Err(CoreError::Canceled)));
        assert_eq!(reads, 5);
        req.cancel = Default::default();

        let images = collect_images(&req.messages);
        let vision = provider.vision.as_ref().unwrap();
        let workspace = vision.estimate_workspace(&images, &[]).unwrap().1
            + request_media_workspace_bytes(&req.messages).unwrap();
        let price = |workspace| {
            provider
                .speculative_request_bytes(SpeculativeRoute::Plain, None, prompt, 4, workspace)
                .unwrap()
        };
        let waits = || footprint::WAITS.take();
        waits();
        let expected = run(&provider, &req).1;
        assert_eq!(waits(), 0);
        let in_memory = |bytes| {
            provider.clear_prefix_cache();
            let _memory = super::tests::MemoryOverride::set(bytes);
            assert_eq!(run(&provider, &req).1, expected, "{bytes}");
            waits()
        };
        assert_eq!(in_memory(price(workspace)), 1);
        assert_eq!(in_memory(price(workspace) + 64 * workspace), 0);

        // The least memory in which two of them run together.
        let together = |bytes| {
            provider.clear_prefix_cache();
            let _memory = super::tests::MemoryOverride::set(bytes);
            waits();
            let replies = provider.generate_batch(&[req.clone(), req.clone()], &mut |_, _| {});
            let batched = replies.iter().all(|reply| {
                let reply = reply.as_ref().unwrap();
                reply.decode.as_ref().unwrap().path == "continuous"
            });
            (batched, waits())
        };
        let (mut no, mut yes) = (price(workspace), 4 * price(workspace) + 64 * workspace);
        assert_eq!(together(yes), (true, 0));
        assert!(!together(no).0);
        while yes - no > workspace / 8 {
            let between = no + (yes - no) / 2;
            *if together(between).0 {
                &mut yes
            } else {
                &mut no
            } = between;
        }
        assert_eq!(together(yes), (true, 2));
    });
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_prompt_in_little_memory_waits_for_the_encoder");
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

/// A request cancelled while its prompt runs ends there, alone and in a batch, whose other requests
/// do not notice.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_request_cancelled_during_its_prompt_ends_there() {
    fp32_on_cpu(|| {
        let dir = snapshot_with_budget(12, false);
        edit_config(dir.path(), |config| {
            config["max_position_embeddings"] = json!(8192);
        });
        let provider = load(dir.path());
        let cancelled = |speculative| {
            let mut request = asking(&text_request(&"a ".repeat(2000)), speculative);
            let cancel = request.cancel.clone();
            request.progress = Some(core_llm::GenerationProgressObserver::new(move |phase| {
                if phase == Some(core_llm::GenerationPhase::Prefilling) {
                    cancel.cancel();
                }
            }));
            request
        };
        for speculative in [Speculative::Off, Speculative::Auto] {
            let result = provider.generate(&cancelled(speculative), &mut |_| {});
            assert!(matches!(result, Err(CoreError::Canceled)), "{result:?}");
            assert!(provider.prefix.borrow().is_empty());
        }

        let other = text_request("Hello.");
        let requests = [cancelled(Speculative::Off), other.clone()];
        let mut replies = provider.generate_batch(&requests, &mut |_, _| {});
        let reply = replies.pop().unwrap().unwrap();
        let result = replies.pop().unwrap();
        assert!(matches!(result, Err(CoreError::Canceled)), "{result:?}");
        provider.clear_prefix_cache();
        assert_eq!(reply.text, run(&provider, &other).0.text);
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::a_request_cancelled_during_its_prompt_ends_there");
    });
}
