//! Native MLX consumes the same independently generated oracle as CUDA.
//! All learned work, including the small synthetic checkpoint, is manual.
use super::*;
use crate::{
    glimmer_app_build as app_build, models::glimmer_vision::Tower, primitives::nn::to_f32_host,
};
use core_llm::{glimmer as g, Channel, Content, Sampling, Speculative};

#[cfg(feature = "model-inference-proof")]
mod attention;
#[cfg(feature = "model-inference-proof")]
#[path = "../../../test-support/glimmer_native.rs"]
pub(super) mod glimmer_native;
#[cfg(feature = "model-inference-proof")]
pub(super) mod packed;
#[cfg(feature = "model-inference-proof")]
#[path = "../../../test-support/glimmer_quant_native.rs"]
mod quant_native;
#[path = "../../../test-support/glimmer_reference.rs"]
pub(super) mod reference;
#[cfg(feature = "model-inference-proof")]
mod step_limit;
use reference::{Case, Reference};
mod memory;

/// The footprint caps of the BF16 adapter proof and of the BF16 draft proof, with or without the
/// adapter. `memory` derives what each needs.
const BF16_ADAPTER_CAP: u64 = 70 << 30;
pub(super) const BF16_DRAFT_CAP: u64 = 75 << 30;
// The header-only regression below derives this boundary from the draft proof's
// cap minus every allocation still required after loading both decoders.
pub(super) const BF16_DRAFT_SETTLED_MAX: u64 = 63_066_205_568;

/// Run a prefill to its last value, and print its time and how often it read streamed layers.
pub(super) fn timed_prefill<T>(
    model: &CausalLm,
    name: &str,
    tokens: usize,
    run: impl FnOnce() -> T,
) -> T {
    let passes = || model.stream_observation().map_or(0, |s| s.passes());
    let (before, start) = (passes(), std::time::Instant::now());
    let result = run();
    println!(
        "Glimmer prefill {name}: {tokens} tokens, {} streamed layer passes, {:.1} s",
        passes() - before,
        start.elapsed().as_secs_f64()
    );
    result
}

fn compare(
    model: &CausalLm,
    runtime: &glimmer::Runtime,
    case: &Case,
    prompt: g::Prompt<'_>,
) -> Vec<f32> {
    let ids: Vec<_> = prompt.ids.iter().map(|&id| id as i32).collect();
    let ranges: Vec<_> = prompt
        .media
        .iter()
        .map(|m| [m.tokens.start, m.tokens.end])
        .collect();
    let mut projected = Vec::new();
    let mut cache = model.new_cache();
    let mut positions = (0..ids.len() as u32).collect::<Vec<_>>();
    let logits = timed_prefill(model, &case.name, ids.len(), || {
        let logits = runtime
            .prefill_with(model, &mut cache, &ids, &prompt.media, 0, |a| {
                assert_eq!(a.dtype(), model.compute_dtype());
                assert_eq!(a.shape()[1], model.config().hidden_size);
                projected.extend(to_f32_host(a)?);
                Ok(())
            })
            .unwrap();
        logits.eval().unwrap();
        logits
    });
    case.verify_projection(&projected).unwrap();
    let mut observed = to_f32_host(&logits).unwrap();
    assert_eq!(observed.len(), model.config().vocab_size as usize);
    assert_eq!(cache.offset() as usize, ids.len());
    for &id in &case.forced_ids {
        let pos = cache.offset();
        positions.push(pos as u32);
        let next = model
            .decode_logits(&input_ids(&[id as i32]), &mut cache, pos)
            .unwrap();
        let row = to_f32_host(&next).unwrap();
        assert_eq!(row.len(), model.config().vocab_size as usize);
        observed.extend(row);
    }
    case.verify_inputs(&prompt.ids, &positions, &ranges)
        .unwrap();
    case.verify_logits(&observed).unwrap();
    for layer in 0..model.config().num_layers {
        let (k, v) = cache.peek(layer).unwrap().unwrap();
        let end = cache.offset();
        let rows = model
            .config()
            .layer_sliding_window(layer)
            .map_or(end, |w| w.min(end));
        assert_eq!(k.shape()[2], rows);
        assert_eq!(v.shape()[2], rows);
    }
    println!(
        "{} retained KV (bytes, absolute end, largest capacity, block) {:?}",
        case.name,
        cache.retained_snapshot().unwrap()
    );
    // Keep only the independently checked prefill row for the placement comparison.
    observed.truncate(model.config().vocab_size as usize);
    observed
}

fn small(root: &Path) {
    visit_small(root, |model, runtime, case, prompt| {
        compare(model, runtime, case, prompt);
    });
}
pub(super) fn visit_small(
    root: &Path,
    mut visit: impl FnMut(&CausalLm, &glimmer::Runtime, &Case, g::Prompt<'_>),
) {
    let reference = Reference::load(root, root).unwrap();
    let raw = read_config_value(root).unwrap();
    // Use the normal frozen layer schedule and precision policy, with only the
    // independently validated fixture dimensions reduced. Production parsing
    // must continue to reject a non-publisher config.
    let real = serde_json::from_str(include_str!(
        "../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let mut cfg = ModelConfig::from_json(&real).unwrap();
    let t = &raw["text_config"];
    let dim = |key: &str| t[key].as_i64().unwrap() as i32;
    cfg.hidden_size = dim("hidden_size");
    cfg.head_dim = dim("head_dim");
    cfg.num_layers = dim("num_hidden_layers") as usize;
    cfg.intermediate_size = dim("intermediate_size");
    cfg.vocab_size = dim("vocab_size");
    cfg.num_heads = dim("num_attention_heads");
    cfg.num_kv_heads = dim("num_key_value_heads");
    let w = Weights::from_dir(root).unwrap();
    let model = CausalLm::from_weights(&w, "", cfg).unwrap();
    let tower = Tower::tiny(&w, g::Config::parse(&real).unwrap()).unwrap();
    let runtime = glimmer::Runtime::tiny(tower);
    for case in &reference.cases {
        let inputs: Vec<_> = case.media.iter().map(|m| m.content().unwrap()).collect();
        let mut media = Vec::new();
        let mut cursor = 0;
        for item in &inputs {
            let (frames, video) = match item {
                Content::Image(im) => (vec![[im, im]], false),
                Content::Video(v) => (
                    v.frames
                        .chunks(2)
                        .map(|p| [&p[0], p.last().unwrap()])
                        .collect(),
                    true,
                ),
                _ => unreachable!(),
            };
            for pair in frames {
                let grid = g::Grid::new(pair[0].height, pair[0].width, video).unwrap();
                let id = runtime.visual_ids[usize::from(video)] as u32;
                let start = cursor
                    + case.input_ids[cursor..]
                        .iter()
                        .position(|&x| x == id)
                        .unwrap();
                cursor = start + grid.tokens();
                assert!(case.input_ids[start..cursor].iter().all(|&x| x == id));
                media.push(g::Media {
                    frames: pair,
                    grid,
                    tokens: start..cursor,
                });
            }
        }
        visit(
            &model,
            &runtime,
            case,
            g::Prompt {
                ids: case.input_ids.clone(),
                media,
            },
        );
    }
}

const PREFIX_BYTES: u64 = 1 << 30;
const GENERATION: u32 = 2048;

pub(super) fn proof_spec(dir: &Path) -> LoadSpec {
    let mut spec = LoadSpec::dense(dir.display().to_string())
        .with_layer_residency(core_llm::LayerResidency::Sequential)
        .with_offload_policy(core_llm::OffloadPolicy::Sequential);
    spec.prefix_cache_bytes = Some(PREFIX_BYTES);
    spec
}

fn bf16_spec(dir: &Path, decoder: Option<&std::ffi::OsStr>) -> LoadSpec {
    let mut spec = proof_spec(dir);
    if let Some(value) = decoder {
        assert_eq!(value, "resident", "unknown Glimmer BF16 proof decoder");
        spec.layer_residency = core_llm::LayerResidency::Resident;
    }
    spec
}

#[test]
fn a_glimmer_proof_refuses_every_build_but_the_apps() {
    let app = |chip: &str, nax: bool| {
        serde_json::json!({"profile": "release", "deployment_target": "26.2", "chip": chip,
            "nax_available": nax, "metal_architecture": null, "imitates": null, "enable_tf32": null})
    };
    for (chip, nax) in [
        ("Apple M5 Max", true),
        ("Apple M6", true),
        ("Apple M4 Max", false),
    ] {
        assert_eq!(app_build::refusal(&app(chip, nax)), None);
        assert!(app_build::refusal(&app(chip, !nax)).is_some());
        for (key, value) in [
            ("profile", "debug"),
            ("deployment_target", "15.0"),
            ("metal_architecture", "applegpu_g16s"),
            ("enable_tf32", "0"),
        ] {
            let mut other = app(chip, nax);
            other[key] = value.into();
            assert!(app_build::refusal(&other).is_some(), "{key}");
        }
    }
    assert!(app_build::refusal(&app("", false)).is_some());

    // A run with older kernels and a normal one never pass as each other.
    let normal = app("Apple M5 Max", true);
    let mut older = app("Apple M5 Max", false);
    older["metal_architecture"] = "applegpu_g16s".into();
    older["imitates"] = "the kernels of an M4 Max, not run on one".into();
    let older_refusal =
        |record: &serde_json::Value| app_build::refusal_for(record, Some("applegpu_g16s"));
    assert_eq!(older_refusal(&older), None);
    assert!(app_build::refusal(&older).is_some());
    assert!(older_refusal(&normal).is_some());
    for (key, value) in [
        ("nax_available", true.into()),
        ("metal_architecture", "applegpu_g13s".into()),
        ("imitates", serde_json::Value::Null),
    ] {
        let mut other = older.clone();
        other[key] = value;
        assert!(older_refusal(&other).is_some(), "{key}");
    }
    // An architecture without a description proves nothing.
    older["metal_architecture"] = "applegpu_g15s".into();
    older["imitates"] = serde_json::Value::Null;
    assert!(app_build::refusal_for(&older, Some("applegpu_g15s")).is_some());
}

#[test]
fn glimmer_bf16_proof_selects_only_the_decoder() {
    let dir = Path::new("glimmer");
    let sequential = bf16_spec(dir, None);
    let resident = bf16_spec(dir, Some("resident".as_ref()));
    assert!(sequential.layer_residency.is_sequential());
    assert_eq!(resident.layer_residency, core_llm::LayerResidency::Resident);
    for spec in [sequential, resident] {
        assert!(spec.offload_policy.is_sequential());
        assert_eq!(spec.prefix_cache_bytes, Some(PREFIX_BYTES));
        assert!(spec.adapter.is_none() && spec.quantize.is_none());
    }
}

#[test]
#[should_panic(expected = "unknown Glimmer BF16 proof decoder")]
fn glimmer_bf16_proof_refuses_unknown_placement() {
    bf16_spec(Path::new("glimmer"), Some("auto".as_ref()));
}

/// Header-only estimates, in bytes of unified memory. The synthetic model
/// drops before loading BF16. The batch owns three caches, one weight window
/// and at most one staged tower: its image/video prefills are serial.
#[test]
fn glimmer_sequential_proof_memory() {
    let spec = proof_spec(Path::new("glimmer"));
    assert!(spec.layer_residency.is_sequential() && spec.offload_policy.is_sequential());
    let (resident, streamed, tower) = crate::load_memory::glimmer_proof_load_bytes();
    let raw = serde_json::from_str(include_str!(
        "../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let cfg = ModelConfig::from_json(&raw).unwrap();
    let inputs: serde_json::Value = serde_json::from_str(include_str!(
        "../../../testdata/glimmer/reference_inputs.json"
    ))
    .unwrap();
    let case = |name| {
        inputs
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == name)
            .unwrap()
    };
    let prompt = |name| case(name)["input_ids"].as_array().unwrap().len();
    let request = |prompt, generation| {
        glimmer::request_bytes(
            &cfg,
            prompt,
            generation,
            glimmer::proof_geometry(),
            0,
            0,
            None,
        )
        .unwrap()
    };
    let media = |name| {
        let hw = &case(name)["media"][0]["input_hw"];
        let h = hw[0].as_u64().unwrap() as u32;
        let w = hw[1].as_u64().unwrap() as u32;
        let frame = ImageRef::new(w, h, vec![0u8; (w * h * 3) as usize]).unwrap();
        let grid = g::Grid::new(h, w, name == "video").unwrap();
        let group = g::Media {
            frames: [&frame; 2],
            grid,
            tokens: 0..grid.tokens(),
        };
        glimmer::vision_workspace(&[group]).unwrap()
    };
    let long = request(
        prompt("long"),
        case("long")["forced_ids"].as_array().unwrap().len() as u32,
    );
    let batch = request(prompt("schema"), GENERATION)
        + request(prompt("image"), GENERATION)
        + media("image")
        + request(prompt("video"), GENERATION)
        + media("video");
    // The MLX Q8 build's steps, one row of each of the three requests.
    let batch_step = ["schema", "image", "video"]
        .map(|name| {
            let total = prompt(name) as u64 + u64::from(GENERATION);
            glimmer::step_bytes(&cfg, total, glimmer::proof_geometry(), 0, None).unwrap()
        })
        .iter()
        .sum::<u64>();
    let layer = crate::load_memory::glimmer_decoder_layer_bytes(g::Config::parse(&raw).unwrap());
    assert!(streamed > layer && streamed + tower < resident);
    // A split physical layer can have two source views live at once. Even
    // though they open lazily, reserve both whole largest files here.
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../release/glimmer-official-manifest.json"
    ))
    .unwrap();
    let build = manifest["builds"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["build"] == "bf16")
        .unwrap();
    let largest = build["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["size"].as_u64().unwrap())
        .max()
        .unwrap();
    // The 192 MiB artifact limit applies before expansion into f32 arrays.
    // Budget both copies plus scoring's projection tiles. The extra 4 GiB
    // covers unmeasured CPU, driver, allocator and cargo overhead. This is
    // a dispatch estimate, never a measured device peak or profile anchor.
    let oracle = 2 * (192 << 20);
    let scoring = 4 * 4 * CausalLm::SCORE_ROWS as u64 * g::VOCAB_SIZE as u64;
    let workspace = batch.max(long) + PREFIX_BYTES + oracle + scoring + (4 << 30);
    let estimate = streamed + tower + 2 * largest + workspace;
    println!("Glimmer resident load {resident} streamed load {streamed} active layer {layer} staged vision {tower} long {long} batch {batch} estimated process {estimate}");
    assert!(estimate <= 32 << 30);
    assert!(resident + long > 32 << 30);
    // Price the resident decoder plus one staged tower. MLX reads each tensor
    // into the buffer that the model keeps and maps no file, so once the model
    // is resident there is no source view beside it. The sequential
    // cross-check runs after this provider and the allocator cache drop.
    let peak = (resident + workspace).max(estimate);
    println!(
        "Glimmer resident decoder load {} estimated process {peak}",
        resident - tower
    );
    assert!(peak <= BF16_ADAPTER_CAP);
    // The decoder prefills in small pieces. The estimates above keep the larger ones.
    let [long_pieces, batch_pieces] = {
        let _small = crate::models::qwen35::qwen4::SmallPieces::begin();
        [
            request(
                prompt("long"),
                case("long")["forced_ids"].as_array().unwrap().len() as u32,
            ),
            request(prompt("schema"), GENERATION)
                + request(prompt("image"), GENERATION)
                + media("image")
                + request(prompt("video"), GENERATION)
                + media("video"),
        ]
    };
    println!("Glimmer BF16 in small pieces: long {long_pieces} batch {batch_pieces}");
    assert!(long_pieces < long && batch_pieces <= batch);
    let media_rows = prompt("schema") + prompt("image") + prompt("video");
    memory::check_profiles(
        &manifest,
        &cfg,
        prompt("long"),
        [batch, batch_step],
        media_rows,
        workspace,
    );
}

pub(super) fn request(reference: &Reference, name: &str) -> TextLlmRequest {
    let mut req = reference.case(name).unwrap().request().unwrap();
    req.seed = Some(1);
    req.sampling = Sampling::greedy();
    req.speculative = Some(Speculative::Off);
    req.max_new_tokens = GENERATION;
    req
}

pub(super) fn check_stream(out: &TextLlmOutput, events: &[CoreEvent]) {
    let mut text = String::new();
    let mut thinking = String::new();
    let mut commentary = String::new();
    for (i, event) in events.iter().enumerate() {
        match event {
            CoreEvent::Token {
                text: piece,
                channel,
                index,
                ..
            } => {
                assert_eq!(i, *index);
                match channel {
                    Channel::Content => &mut text,
                    Channel::Thinking => &mut thinking,
                    Channel::Commentary => &mut commentary,
                }
                .push_str(piece);
            }
            CoreEvent::Done {
                usage,
                finish_reason,
            } => {
                assert_eq!(i + 1, events.len());
                assert_eq!(*usage, out.usage);
                assert_eq!(*finish_reason, CoreFinish::Stop);
            }
        }
    }
    assert!(matches!(events.last(), Some(CoreEvent::Done { .. })));
    assert_eq!(text, out.text);
    assert_eq!(thinking, out.thinking.as_deref().unwrap_or_default());
    assert_eq!(commentary, out.commentary.as_deref().unwrap_or_default());
    assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
    assert!(!out.assistant_messages.is_empty());
    assert!(out.usage.generated_tokens > 0);
    println!(
        "Glimmer generated {:?}, {} reasoning bytes, {} commentary bytes, {} calls, {} answer bytes",
        out.usage,
        thinking.len(),
        commentary.len(),
        out.tool_calls.len(),
        text.len()
    );
}

/// Run a generation and print what it took as soon as it ends, so that a proof stopped by its deadline
/// shows where the time went.
pub(super) fn timed<T>(run: impl FnOnce() -> T, outputs: impl Fn(&T) -> Vec<&TextLlmOutput>) -> T {
    let start = std::time::Instant::now();
    let result = run();
    let seconds = start.elapsed().as_secs_f64();
    let outputs = outputs(&result);
    let sum = |of: &dyn Fn(&TextLlmOutput) -> u64| outputs.iter().map(|o| of(o)).sum::<u64>();
    println!(
        "Glimmer timing: {} requests, {} prompt and {} generated tokens, {} target passes, {seconds:.1} s",
        outputs.len(),
        sum(&|o| o.usage.prompt_tokens.into()),
        sum(&|o| o.usage.generated_tokens.into()),
        sum(&|o| o.decode.as_ref().map_or(0, |d| d.target_forwards)),
    );
    result
}

fn generate(provider: &LlamaProvider, req: &TextLlmRequest) -> TextLlmOutput {
    let mut events = Vec::new();
    let run = || provider.generate_with_strict_tool_completion(req, &mut |e| events.push(e));
    let out = timed(run, |r| r.iter().map(|r| &r.output).collect())
        .unwrap()
        .output;
    check_stream(&out, &events);
    if req.capture_policy_trace {
        let trace = out.policy_trace.as_ref().unwrap();
        let identity = trace
            .policy_identity
            .as_ref()
            .expect("sealed BF16 identity");
        let base = provider.glimmer_base().unwrap();
        assert_eq!(identity.base_family, core_llm::TrainingBaseFamily::Glimmer);
        assert_eq!(identity.base_model_repo, base.repository());
        assert_eq!(identity.base_model_revision, base.revision());
        assert_eq!(identity.base_config_sha256, base.config_sha256());
        assert_eq!(identity.adapter_digest, None);
        assert_eq!(
            identity.template,
            core_llm::TemplateIdentity::official_glimmer("2026-09-02").unwrap()
        );
        assert_eq!(
            provider.observed_policy_identity(None, None).as_ref(),
            Some(identity)
        );
        let turn = trace.to_rollout_turn(0, 0, "glimmer-mlx-bf16", Vec::new(), Some(identity));
        if req.has_image() || req.has_video() {
            assert!(turn
                .unwrap_err()
                .to_string()
                .contains("unbound Glimmer media"));
        } else {
            let turn = turn.unwrap();
            assert_eq!(turn.sampled_token_ids, trace.sampled_token_ids);
            assert_eq!(turn.processed_logprobs, trace.processed_logprobs);
            assert_eq!(turn.action_mask, trace.action_mask);
        }
        let prompt = g::Chat::for_request(req)
            .unwrap()
            .encode(req, &provider.tokenizer)
            .unwrap();
        let drawn = trace.sampled_token_ids.len();
        assert_eq!(trace.prompt_token_ids, prompt.ids);
        assert_eq!(
            trace.action_mask,
            core_llm::build_action_mask(prompt.ids.len(), drawn)
        );
        assert_eq!(drawn, out.usage.generated_tokens as usize);
        assert!(g::EOS_IDS.contains(trace.sampled_token_ids.last().unwrap()));
        assert_eq!(trace.processed_logprobs.len(), drawn);
        assert!(trace
            .processed_logprobs
            .iter()
            .all(|p| p.is_finite() && *p <= 0.));
        assert_eq!(
            trace.sampling_support,
            core_llm::SamplingSupport::from_sampling(
                &req.sampling,
                req.constraint
                    .as_ref()
                    .map(core_llm::Constraint::digest_sha256)
            )
        );
        let mut replay = g::ReplyStream::new(
            &provider.tokenizer,
            req,
            req.constraint.as_ref().map(|_| provider.constraint_table()),
        )
        .unwrap();
        for (i, &id) in trace.sampled_token_ids.iter().enumerate() {
            assert_eq!(replay.push(id, &mut |_| {}), i + 1 == drawn);
        }
        let result = replay.finish(CoreFinish::Stop, &mut |_| {}).unwrap();
        assert_eq!(result.assistant_messages, out.assistant_messages);
    }
    out
}

/// Replay the exact prompt under another wall clock. Recompute processed
/// support from the independent scoring pass and the history before each
/// draw, including hidden reasoning, all framing tokens and the final EOS.
fn verify_scoring(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    output: &TextLlmOutput,
    case: &Case,
) {
    let trace = output.policy_trace.as_ref().unwrap();
    assert_eq!(trace.prompt_token_ids, case.input_ids);
    let mut replay = req.clone();
    replay.policy_trace_context = Some(core_llm::PolicyTraceContext {
        template: Some(trace.policy_identity.as_ref().unwrap().template.clone()),
        ..Default::default()
    });
    let mut mask = req
        .constraint
        .as_ref()
        .map(|_| g::Mask::new(&provider.tokenizer, &replay, provider.constraint_table()));
    let mut history = trace
        .prompt_token_ids
        .iter()
        .map(|&id| id as i32)
        .collect::<Vec<_>>();
    let prompt_len = history.len();
    let mut rows = 0usize;
    let mut max_error = 0.0f64;
    let mut nonzero = 0;
    let scored = core_llm::template::with_template_clock(0, || {
        provider
            .sequence_logits(&replay, &trace.sampled_token_ids, &mut |raw| {
                rows += 1;
                let Some(step) = rows.checked_sub(prompt_len) else {
                    return;
                };
                let Some(&token) = trace.sampled_token_ids.get(step) else {
                    return;
                };
                let allowed = mask.as_mut().map(|m| m.allowed() as &[bool]);
                if let Some(bits) = allowed {
                    assert_eq!(bits.get(token as usize), Some(&true));
                }
                let reference = core_llm::processed_token_logprob_f64(
                    raw,
                    token,
                    &history,
                    &req.sampling,
                    prompt_len,
                    allowed,
                )
                .unwrap();
                let error = (f64::from(trace.processed_logprobs[step]) - reference).abs();
                // The same f64 host reference bound as primitives::sampler's
                // filtered, penalized and masked sampling regression.
                assert!(error < 1e-5, "step {step} token {token} error {error}");
                max_error = max_error.max(error);
                nonzero += usize::from(reference < 0.);
                if let Some(m) = &mut mask {
                    m.accept(token as i32);
                }
                history.push(token as i32);
            })
            .unwrap()
    });
    assert_eq!(rows, prompt_len + trace.sampled_token_ids.len());
    assert_eq!(scored.ids, history);
    for axis in scored.positions {
        assert!(axis.into_iter().eq(0..rows as i32));
    }
    if req.sampling.temperature > 0. {
        assert!(nonzero > 0 && trace.processed_logprobs.iter().any(|&p| p < 0.));
    }
    case.verify_projection(&scored.image_features).unwrap();
    let prompt = g::Chat::for_request(req)
        .unwrap()
        .encode(req, &provider.tokenizer)
        .unwrap();
    let pixels = prompt
        .media
        .iter()
        .flat_map(|item| item.patches().unwrap().values);
    assert!(scored.pixels.into_iter().eq(pixels));
    println!("{} scored {rows} rows, {nonzero} nonzero log probabilities, maximum absolute error {max_error}", case.name);
}

pub(super) fn media_batch(provider: &LlamaProvider, reference: &Reference) {
    let alone = decodes_by_row(provider).then(|| {
        MEDIA_BATCH.map(|name| {
            provider.clear_prefix_cache();
            generate(provider, &request(reference, name)).text
        })
    });
    media_batch_with(provider, reference, None, alone);
}

/// Whether this build promises a group the text of its lone requests. Its decoder must know the same
/// build and, where it is promised, decode by row.
pub(super) fn decodes_by_row(provider: &LlamaProvider) -> bool {
    use core_llm::glimmer::source::Mode;
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected a Glimmer decoder")
    };
    let mode = provider.glimmer_mode();
    let promised = matches!(mode, Some(Mode::Bf16 | Mode::MlxQ8 | Mode::Int4 { .. }));
    assert_eq!(model.glimmer_kernels(), mode);
    assert_eq!(model.decodes_by_row(), promised, "{mode:?}");
    promised
}

/// The plain requests of [`media_batch_with`], in order.
pub(super) const MEDIA_BATCH: [&str; 3] = ["image", "video", "schema"];

/// `alone` holds the text of each [`MEDIA_BATCH`] request run alone and cold,
/// where the build promises the group the same text.
pub(super) fn media_batch_with(
    provider: &LlamaProvider,
    reference: &Reference,
    block: Option<Speculative>,
    alone: Option<[String; 3]>,
) {
    let mut batch = MEDIA_BATCH.map(|name| request(reference, name)).to_vec();
    if let Some(mode) = block {
        let mut video = batch[1].clone();
        video.speculative = Some(mode);
        batch.push(video);
    }
    let mut events: Vec<_> = batch.iter().map(|_| Vec::new()).collect();
    let run = || provider.generate_batch(&batch, &mut |i, e| events[i].push(e));
    let results = timed(run, |r| r.iter().flatten().collect());
    assert_eq!(results.len(), batch.len());
    for ((name, alone), grouped) in MEDIA_BATCH.iter().zip(alone.iter().flatten()).zip(&results) {
        assert_eq!(&grouped.as_ref().unwrap().text, alone, "{name}");
    }
    if block.is_some() {
        let plain = results[1].as_ref().unwrap();
        let speculative = results[3].as_ref().unwrap();
        assert_eq!(plain.text, speculative.text);
        assert_eq!(plain.finish_reason, speculative.finish_reason);
    }
    for (i, result) in results.into_iter().enumerate() {
        let out = result.unwrap();
        check_stream(&out, &events[i]);
        let report = out.decode.as_ref().unwrap();
        if i == 3 {
            let Some(Speculative::Proposer { depth, .. }) = block else {
                panic!("expected explicit block mode")
            };
            assert_eq!(report.proposer.label(), "block_draft");
            assert_eq!(report.draft_tokens, Some(depth));
            assert!(report.verify_steps > 0 && report.proposed_tokens > 0);
            assert!(report.speculative_demoted_at.is_none());
        } else {
            assert_eq!(report.path, "continuous");
            assert_eq!(report.kv_cache, "growing");
            assert!(report.prefill_forwards > 0);
        }
        assert!(!out.text.trim().is_empty());
        if i == 2 {
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&out.text).unwrap()["value"],
                "OK"
            );
        }
    }
}

fn serving(provider: LlamaProvider, reference: &Reference) {
    let mut req = request(reference, "short");
    let answer = generate(&provider, &req);
    assert!(answer.text.contains("OK"));
    req.messages.extend(answer.assistant_messages);
    req.messages.push(Message::user("Repeat the answer."));
    let next = generate(&provider, &req);
    assert!(next.decode.as_ref().unwrap().prefix_hit_tokens > 0);
    assert!(!next.text.trim().is_empty());
    // Compare cold generation to a cold scoring pass after exercising warm reuse.
    let provider = &provider.with_prefix_budget(0);
    let mut schema = request(reference, "schema");
    schema.capture_policy_trace = true;
    schema.sampling = Sampling {
        temperature: 0.75,
        top_k: 8,
        top_p: 1.,
        presence_penalty: 0.25,
        presence_penalty_generated_only: true,
        repetition_penalty: 1.05,
        repetition_context: 64,
    };
    let output = generate(provider, &schema);
    verify_scoring(
        provider,
        &schema,
        &output,
        reference.case("schema").unwrap(),
    );
    for name in ["image", "video"] {
        let mut req = request(reference, name);
        req.capture_policy_trace = true;
        let response = generate(provider, &req);
        assert!(!response.text.trim().is_empty());
        verify_scoring(provider, &req, &response, reference.case(name).unwrap());
    }
    let result: serde_json::Value = serde_json::from_str(&output.text).unwrap();
    assert_eq!(result["value"], "OK");
    let mut tool = request(reference, "tool");
    tool.messages = vec![Message::user(
        "Use the lookup tool once to look up record 7.",
    )];
    let serial = generate(provider, &tool);
    assert_eq!(serial.tool_calls.len(), 1);
    assert_eq!(serial.tool_calls[0].name, "lookup");
    assert_eq!(serial.tool_calls[0].arguments["id"], 7);
    let after = generate(provider, &request(reference, "tool"));
    assert!(after.text.contains("42"));
    tool.messages = vec![Message::user(concat!(
        "First send me a brief commentary update. Then call lookup twice in parallel, ",
        "for record 7 and record 8. Do not answer before both calls."
    ))];
    tool.reasoning_effort = Some(ReasoningEffort::Medium);
    tool.capture_policy_trace = true;
    let parallel = generate(provider, &tool);
    assert!(parallel.commentary.is_some_and(|s| !s.is_empty()));
    assert!(parallel.thinking.is_some_and(|s| !s.is_empty()));
    let mut called = parallel
        .tool_calls
        .iter()
        .map(|call| {
            assert_eq!(call.name, "lookup");
            call.arguments["id"].as_i64().unwrap()
        })
        .collect::<Vec<_>>();
    called.sort_unstable();
    assert_eq!(called, [7, 8]);
    media_batch(provider, reference);
    assert_eq!(provider.vision_encoder_loaded(), Some(false));
    let stages = provider.glimmer.as_ref().unwrap().staged_loads.get();
    // Two oracle prefills, two generated media requests, two scored replays
    // and the two media slots in continuous batching all used staged vision.
    assert!(stages >= 8);
    println!("Glimmer staged vision loads {stages}, resident after batch false");
    let mut oversized = request(reference, "image");
    oversized.max_new_tokens = g::MAX_POSITION_EMBEDDINGS as u32;
    // The Glimmer renderer rejects the expanded multimodal prompt plus generation
    // before the generic provider context check or transient memory admission.
    let image_tokens = reference.case("image").unwrap().input_ids.len();
    let CoreError::InvalidRequest(expected) =
        g::check_positions(image_tokens, oversized.max_new_tokens as usize).unwrap_err()
    else {
        panic!("expected a structural Glimmer context refusal")
    };
    match provider.generate(&oversized, &mut |_| {
        panic!("oversized request emitted an event")
    }) {
        Err(CoreError::InvalidRequest(reason)) => assert_eq!(reason, expected),
        Err(error) => panic!("oversized request returned {error:?}"),
        Ok(_) => panic!("oversized request completed"),
    }
    let interrupted = request(reference, "short");
    let mut emitted = false;
    let partial = provider
        .generate(&interrupted, &mut |event| {
            if matches!(event, CoreEvent::Token { .. }) {
                emitted = true;
                interrupted.cancel.cancel();
            }
        })
        .unwrap();
    assert!(emitted);
    assert_eq!(partial.finish_reason, Some(CoreFinish::Cancelled));
    let cancelled = request(reference, "short");
    cancelled.cancel.cancel();
    assert!(matches!(
        provider.generate(&cancelled, &mut |_| panic!(
            "cancelled request emitted a token"
        )),
        Err(CoreError::Canceled)
    ));
}

// A repeated [1,2,3,4] row has exact mean 2.5 and variance 1.25.
// With unit scale and bias, narrowing before the affine addition changes
// the first BF16 bin. This scalar regression does not run a model.
#[test]
fn glimmer_vision_affine_rounds_after_bias() {
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let first = -1.5 * (1.25 + g::VISION_NORM_EPS as f32).sqrt().recip();
    assert_eq!(bf(first + 1.), -175. / 512.);
    assert_eq!(bf(bf(first) + 1.), -0.34375);
}

#[test]
fn glimmer_final_rms_rounds_after_scale() {
    // The same row has mean square 7.5. A direct learned weight of 11/8
    // distinguishes a single rounding from narrowing before multiplication.
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let third = 3. * (7.5 + g::RMS_NORM_EPS as f32).sqrt().recip();
    assert_eq!(bf(third * 1.375), 193. / 128.);
    assert_eq!(bf(bf(third) * 1.375), 1.5);
}

#[test]
fn glimmer_attention_rounds_after_value_product() {
    // Equal logits yield p=1/3. A single value of 5 puts p*5 on
    // opposite sides of a BF16 midpoint depending on when p is rounded.
    let bf = |x| half::bf16::from_f32(x).to_f32();
    assert_eq!(bf(5. / 3.), 213. / 128.);
    assert_eq!(bf(5. * bf(1. / 3.)), 214. / 128.);
    // For this normalized exponent, TF32 and f16 both have 10 fraction bits.
    let low = half::f16::from_f32(1. / 9.).to_f32();
    assert_eq!(bf(1.0703125 / 9.), 244. / 2048.);
    assert_eq!(bf(1.0703125 * low), 243. / 2048.);
}

/// Check rounding on the proof device before reading any learned weights.
/// These are exact BF16 bins, independent of the oracle tolerances.
pub(super) fn verify_rounding() -> crate::Result<()> {
    use crate::primitives::{
        nn::{gelu_fp32, layer_norm_fp32, linear_addmm, silu_times_fp32},
        Projection,
    };
    let bf = |value: f32, shape: &[i32]| {
        let size = shape.iter().product::<i32>() as usize;
        Array::from_slice(&vec![value; size], shape).as_dtype(Dtype::Bfloat16)
    };
    let check = |value: Array, expected: f32| -> crate::Result<()> {
        assert_eq!(value.dtype(), Dtype::Bfloat16);
        assert_eq!(to_f32_host(&value)?, vec![expected; value.size()]);
        Ok(())
    };
    // Exercise a single-token decode and multi-row prefill on the actual
    // kernel. Compare each BF16 output with the ordered composable path,
    // whose intermediate FP32 mean is also checked against scalar arithmetic.
    for width in [g::HEAD_DIM, g::HIDDEN_SIZE] {
        use crate::primitives::nn::{rounding, vector_rms_ops};
        let row = rounding::vector_row(width);
        let gamma = Array::from_slice(&vec![1.0019531f32; width], &[width as i32]);
        for (rows, weight, eps) in [
            (1, None, g::RMS_NORM_EPS as f32),
            (4, Some(&gamma), g::POST_NORM_EPS as f32),
        ] {
            let x = Array::from_slice(&row.repeat(rows), &[rows as i32, width as i32])
                .as_dtype(Dtype::Bfloat16)?;
            let actual = crate::primitives::decode_kernels::vector_rms(&x, weight, eps)?
                .expect("Glimmer requires the vector RMS Metal witness");
            let (expected, mean) = vector_rms_ops(&x, weight, eps, width as i32)?;
            assert_eq!(to_f32_host(&mean)?, vec![rounding::vector_mean(&row); rows]);
            assert_eq!(actual.dtype(), Dtype::Bfloat16);
            assert_eq!(to_f32_host(&actual)?, to_f32_host(&expected)?);
        }
    }
    println!("Glimmer MLX FP32 vector RMS reduction and BF16 rounding verified");
    // Exercise both Glimmer ViT head widths and a partial final query
    // tile on the registered proof device. Uniform scores make the expected
    // output independent of transcendental approximation.
    for d in [16, 96] {
        // The 9-row case also distinguishes FP32 from a TF32 probability
        // product on NAX. Exercise a full 8-row tile and its 1-row tail.
        for (n, first, expected) in [(3, 5., 213. / 128.), (9, 1.0703125, 244. / 2048.)] {
            let shape = [1, 1, n, d];
            let q = bf(0., &shape)?;
            let mut v = vec![0f32; (n * d) as usize];
            v[..d as usize].fill(first);
            let values = Array::from_slice(&v, &shape).as_dtype(Dtype::Bfloat16)?;
            let precision = crate::primitives::attention::BidirectionalPrecision::F32PostScale;
            let scale = (d as f64).powf(-0.5) as f32;
            let budget = Some((n * n) as usize);
            check(precision.attend(&q, &q, &values, scale, budget)?, expected)?;
            let cancel = core_llm::CancelFlag::new();
            cancel.cancel();
            let _watch = crate::decode::cancel::watch_prefill(&cancel);
            assert!(matches!(
                precision.attend(&q, &q, &values, scale, budget),
                Err(crate::error::Error::Canceled)
            ));
        }
    }
    let repeated = |width: usize| {
        Array::from_slice(&[1f32, 2., 3., 4.].repeat(width / 4), &[1, width as i32])
            .as_dtype(Dtype::Bfloat16)
    };
    let input = repeated(g::VISION_HIDDEN_SIZE)?;
    let unit = bf(1., &[g::VISION_HIDDEN_SIZE as i32])?;
    let norm = layer_norm_fp32(&input, &unit, &unit, g::VISION_NORM_EPS as f32)?;
    assert_eq!(norm.dtype(), Dtype::Bfloat16);
    assert!(to_f32_host(&norm)?
        .iter()
        .step_by(4)
        .all(|&x| x == -175. / 512.));
    let norm = mlx_layers::norm::rms_norm_f32(
        &repeated(g::HIDDEN_SIZE)?,
        &bf(1.375, &[g::HIDDEN_SIZE as i32])?,
        g::RMS_NORM_EPS as f32,
    )?;
    assert_eq!(norm.dtype(), Dtype::Bfloat16);
    assert!(to_f32_host(&norm)?
        .iter()
        .skip(2)
        .step_by(4)
        .all(|&x| x == 193. / 128.));
    println!("Glimmer MLX vision LayerNorm and final RMSNorm FP32 affine rounding verified");
    let rows = bf(129. / 128., &[32, 16])?;
    let projection = Projection::Dense {
        weight: bf(129. / 128., &[16, 16])?,
        bias: Some(bf(-16.25, &[16])?),
    };
    // 16 * (129/128)^2 - 16.25 is 1/1024. Rounding before the add gives zero.
    check(
        projection.forward_with_dense(&rows, linear_addmm)?,
        1. / 1024.,
    )?;
    // Rounding the normal CDF first would give 0.98046875.
    check(gelu_fp32(&bf(1.125, &[16])?)?, 0.9765625)?;
    // Rounding sigmoid(0.625) first would give 0.408203125.
    check(
        silu_times_fp32(&bf(0.625, &[16])?, &bf(1., &[16])?)?,
        0.40625,
    )?;
    println!("Glimmer MLX BF16 biased projection, exact GELU and SiLU single rounding verified");
    Ok(())
}

fn check_layer_drains(stream: &core_llm::StreamObservation) {
    assert_eq!(stream.layers_in_last_pass(), g::NUM_LAYERS);
    assert_eq!(
        stream.layers_materialized(),
        g::NUM_LAYERS * stream.passes()
    );
    assert_eq!(stream.view_drains(), stream.layers_materialized());
}

fn bits(logits: &Array) -> Vec<u32> {
    let values = to_f32_host(logits).unwrap();
    values.into_iter().map(f32::to_bits).collect()
}

/// A prefill that continues from a stored prefix must give the bits of a cold one. The prefix ends
/// at the last cut before the end of the prompt. Returns the cold logits.
fn restored_prefill(provider: &LlamaProvider, case: &Case) -> Vec<f32> {
    let Decoder::Causal(model) = &provider.model else {
        panic!("Glimmer must resolve the causal provider")
    };
    let runtime = provider.glimmer.as_ref().unwrap();
    let req = case.request().unwrap();
    let (_, prompt) = glimmer::render(&req, &provider.tokenizer).unwrap();
    assert!(prompt.media.is_empty());
    let ids = prompt.ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
    let cut = glimmer::prefill_pieces(true, 0, ids.len())
        .last()
        .unwrap()
        .start;
    assert!(cut > 0, "{} has one piece", case.name);
    let prefill = |cache: &mut crate::primitives::ContiguousKvCache, ids: &[i32], start| {
        runtime.prefill(model, cache, ids, &[], start).unwrap()
    };
    let cold = prefill(&mut model.new_cache(), &ids, 0);
    let mut first = model.new_cache();
    prefill(&mut first, &ids[..cut], 0).eval().unwrap();
    let mut stored = first.prefix(cut as i32).unwrap();
    drop(first);
    let restored = prefill(&mut stored, &ids, cut);
    assert!(
        bits(&cold) == bits(&restored),
        "cold and restored {} prefill logits differ",
        case.name
    );
    println!(
        "Glimmer {} prefill restored at {cut} of {} tokens matched every bit",
        case.name,
        ids.len()
    );
    to_f32_host(&cold).unwrap()
}

/// One complete sequential pass opens the trunk and every single/split layer
/// source in the shared reader contract. Compare its entire vocabulary to the
/// resident prefill of the same prompt, given with its least number of pieces.
/// Each reads the layers once.
fn sequential_prefill(provider: LlamaProvider, cases: [(&Case, usize, Vec<f32>); 2]) {
    assert!(decodes_by_row(&provider));
    let Decoder::Causal(model) = &provider.model else {
        panic!("Glimmer must resolve the causal provider")
    };
    assert_eq!(model.compute_dtype(), Dtype::Bfloat16);
    assert_eq!(model.stream_window_size(), Some(1));
    assert_eq!(provider.vision_encoder_loaded(), Some(false));
    let stream = provider.stream_observation().unwrap();
    let runtime = provider.glimmer.as_ref().unwrap();
    runtime.check_source().unwrap();
    for (i, (case, least, expected)) in cases.into_iter().enumerate() {
        let req = case.request().unwrap();
        let (_, prompt) = glimmer::render(&req, &provider.tokenizer).unwrap();
        assert_eq!(prompt.ids, case.input_ids);
        assert!(prompt.media.is_empty());
        let ids = prompt.ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
        let pieces = glimmer::prefill_pieces(true, 0, ids.len()).len();
        assert!(pieces >= least, "{} has {pieces} pieces", case.name);
        let mut cache = model.new_cache();
        let actual = timed_prefill(model, &case.name, ids.len(), || {
            let logits = runtime.prefill(model, &mut cache, &ids, &[], 0).unwrap();
            to_f32_host(&logits).unwrap()
        });
        assert_eq!(actual.len(), g::VOCAB_SIZE);
        assert!(
            actual
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits())),
            "sequential and resident {} prefill logits differ",
            case.name
        );
        assert_eq!(cache.offset() as usize, ids.len());
        runtime.check_source().unwrap();
        assert_eq!(stream.passes(), i + 1);
        check_layer_drains(stream);
        println!(
            "Glimmer sequential {} prefill of {pieces} pieces matched all {} resident logits, {stream:?}",
            case.name,
            actual.len()
        );
        drop(cache);
        mlx_rs::memory::clear_cache();
    }
}

const BF16_PROOF: &str = "provider::glimmer_proof::bf16_native_reference_and_generation";

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn bf16_native_reference_and_generation() {
    let root = std::path::PathBuf::from(
        std::env::var_os("GLIMMER_REFERENCE_DIR").expect("reference directory"),
    );
    let dir =
        std::path::PathBuf::from(std::env::var_os("GLIMMER_BF16_DIR").expect("BF16 directory"));
    core_llm::template::with_template_clock(1_788_307_200, || {
        let checks = || {
            verify_rounding().unwrap();
            #[cfg(feature = "model-inference-proof")]
            packed::verify_layers(core_llm::glimmer::source::Mode::Bf16).unwrap();
        };
        if !app_build::on_every_kernel_path(BF16_PROOF, checks) {
            return;
        }
        small(&root.join("tiny"));
        mlx_rs::memory::clear_cache();
        let reference = Reference::load(&root, &dir).unwrap();
        let decoder = std::env::var_os("GLIMMER_BF16_DECODER");
        let spec = bf16_spec(&dir, decoder.as_deref());
        let sequential = spec.layer_residency.is_sequential();
        let estimate = LlamaProvider::load_memory_estimate(&spec).unwrap();
        println!(
            "Glimmer {:?} decoder with staged vision admission estimate {estimate:?}",
            spec.layer_residency
        );
        mlx_rs::memory::reset_peak_memory();
        let provider = LlamaProvider::load(&spec).unwrap();
        assert!(decodes_by_row(&provider));
        assert_eq!(provider.prefix_cache_budget(), PREFIX_BYTES);
        assert_eq!(provider.vision_encoder_loaded(), Some(false));
        let stream = provider.stream_observation().cloned();
        assert_eq!(stream.is_some(), sequential);
        assert!(!provider.is_quantized());
        let base = provider.glimmer_base().unwrap();
        assert_eq!(base.variant(), core_llm::adapter::glimmer::Variant::Bf16);
        assert_eq!(base.repository(), g::Tier::Bf16.repository());
        assert_eq!(base.revision(), g::Tier::Bf16.revision());
        base.ensure_unchanged().unwrap();
        let chat = g::Chat::new();
        let observed = provider.observed_policy_identity(None, None).unwrap();
        core_llm::template::with_template_clock(0, || {
            assert!(provider
                .observed_policy_identity(None, Some(&observed.template))
                .is_none());
            assert_eq!(
                provider.observed_policy_identity_for_chat(None, None, Some(&chat)),
                Some(observed)
            );
        });
        let Decoder::Causal(model) = &provider.model else {
            panic!("Glimmer must resolve the causal provider")
        };
        assert_eq!(model.compute_dtype(), Dtype::Bfloat16);
        assert_eq!(model.stream_window_size(), sequential.then_some(1));
        let runtime = provider.glimmer.as_ref().unwrap();
        let mut resident = Vec::new();
        // One prompt of two pieces and one of many, longer than the local window.
        let compared = [("short", 2), ("long", 30)];
        for case in &reference.cases {
            let req = case.request().unwrap();
            let prompt = g::Chat::new().encode(&req, &provider.tokenizer).unwrap();
            let before = runtime.staged_loads.get();
            let needs_encoder = !prompt.media.is_empty();
            let first = compare(model, runtime, case, prompt);
            let least = compared.iter().find(|(name, _)| *name == case.name);
            if let (false, Some((_, least))) = (sequential, least) {
                resident.push((case, *least, first));
            }
            assert_eq!(
                runtime.staged_loads.get() - before,
                usize::from(needs_encoder)
            );
            assert_eq!(provider.vision_encoder_loaded(), Some(false));
            mlx_rs::memory::clear_cache();
        }
        for name in ["short", "window"] {
            restored_prefill(&provider, reference.case(name).unwrap());
        }
        runtime.check_source().unwrap();
        let oracle_passes = stream.as_ref().map_or(0, |s| s.passes());
        serving(provider, &reference);
        let peak = mlx_rs::memory::get_peak_memory();
        if let Some(stream) = stream {
            assert!(oracle_passes >= reference.cases.len());
            assert!(stream.passes() > oracle_passes);
            check_layer_drains(&stream);
            println!(
                "Glimmer sequential BF16 {stream:?}, observed MLX peak allocation {peak} bytes"
            );
        } else {
            println!("Glimmer resident BF16 decoder, observed MLX peak allocation {peak} bytes");
            mlx_rs::memory::clear_cache();
            let cases = resident.try_into().ok().expect("two text prompts");
            let provider = LlamaProvider::load(&proof_spec(&dir)).unwrap();
            sequential_prefill(provider, cases);
        }
    });
    if app_build::is_older_process() {
        return;
    }
    reference::require_limits().unwrap();
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_proof::bf16_native_reference_and_generation");
}

#[cfg(feature = "model-inference-proof")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_packed_native_provider() {
    core_llm::template::with_template_clock(1_788_307_200, packed::run);
    if app_build::is_older_process() {
        return;
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_proof::glimmer_packed_native_provider"
    );
}
