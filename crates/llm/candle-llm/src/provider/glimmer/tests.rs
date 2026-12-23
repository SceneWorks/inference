use super::*;

fn config() -> ModelConfig {
    ModelConfig::from_json(
        &serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn glimmer_keeps_drafts_within_context_and_local_block() {
    let lookup = |drafts| DecodeRoute::Engine {
        proposer: ProposerKind::PromptLookup,
        drafts,
    };
    let fit = |room| fit_decode_route(lookup(5), 9, g::MAX_POSITION_EMBEDDINGS - 32 - room, 32);
    assert_eq!(fit(0), (DecodeRoute::PLAIN_ENGINE, 0));
    assert_eq!(fit(2), (lookup(2), 2));
    assert_eq!(fit(7), (lookup(5), 7));
    assert_eq!(fit(9), (lookup(5), 9));
    let block = GLIMMER_BLOCK as u32;
    assert_eq!(
        fit_decode_route(lookup(block), block, 1, 32),
        (lookup(block - 1), block - 1)
    );
}

#[test]
fn glimmer_published_layout_and_block_capacity() {
    let cfg = config();
    assert_eq!(cfg.architecture, Architecture::Glimmer);
    assert_eq!(cfg.num_layers, 52);
    assert_eq!(cfg.num_heads, 32);
    assert_eq!((cfg.num_kv_heads, cfg.head_dim), (2, 128));
    assert_eq!(cfg.rope_theta, g::ROPE_THETA as f32);
    assert_eq!(cfg.final_logit_softcap, Some(20.));
    assert!(!cfg.tie_word_embeddings);
    let ctx = 1 << 20;
    assert_eq!(cfg.max_position_embeddings, ctx as i32);
    let layout =
        crate::models::llama::kv_layout_for_config(&cfg, DType::BF16, &vec![Device::Cpu; 52]);
    for (i, layer) in layout.layers.iter().enumerate() {
        assert_eq!(
            layer.as_ref().unwrap().retention,
            (i % 4 != 3).then_some((2048, GLIMMER_BLOCK))
        );
    }
    assert_eq!(layout.static_bytes(2048), 52 * 2048 * 1024);
    assert_eq!(
        layout.static_bytes(ctx),
        (13 * ctx + 39 * (2047 + GLIMMER_BLOCK)) * 1024
    );
    let desc = descriptor_for(&cfg, &Device::Cpu);
    let cap = desc.capabilities;
    assert!(
        cap.supports_vision
            && cap.supports_video
            && cap.supports_tools
            && cap.always_on_reasoning
            && cap.supports_reasoning_effort
            && !cap.supports_thinking
    );
    assert_eq!(cap.max_context_tokens, ctx);
}

#[test]
fn glimmer_strict_headers_and_sequential_staging_use_the_same_tensor_set() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let config: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    for (name, text) in [
        (
            "config.json",
            include_str!("../../../../../contracts/core-llm/src/glimmer/config.json"),
        ),
        (
            "generation_config.json",
            include_str!("../../../../../contracts/core-llm/src/glimmer/generation_config.json"),
        ),
        (
            "processor_config.json",
            include_str!("../../../../../contracts/core-llm/src/glimmer/processor_config.json"),
        ),
    ] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let write_header = |name: &str, header: &Value| {
        let mut bytes = serde_json::to_vec(header).unwrap();
        let mut data = (bytes.len() as u64).to_le_bytes().to_vec();
        data.append(&mut bytes);
        std::fs::write(dir.join(name), data).unwrap();
    };
    let mut header = serde_json::Map::new();
    let (mut offset, mut vision, mut trunk, mut layer) = (0u64, 0u64, 0u64, 0u64);
    for (name, (dtype, shape)) in g::Config::parse(&config).unwrap().tensors() {
        let bytes = shape.iter().product::<usize>() as u64 * 2;
        if crate::models::glimmer_vision::is_vision(&name) {
            vision += bytes;
        } else if name.starts_with("model.language_model.layers.0.") {
            layer += bytes;
        } else if !name.contains(".layers.") {
            trunk += bytes;
        }
        header.insert(
            name,
            serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+bytes]}),
        );
        offset += bytes;
    }
    assert_eq!(offset, 59_553_253_376);
    assert_eq!(offset, vision + trunk + 52 * layer);
    let mut header = Value::Object(header);
    write_header("model.safetensors", &header);
    assert!(validate_snapshot(&config, dir, true, false).is_ok());
    assert!(matches!(
        validate_snapshot(&config, dir, false, false),
        Err(CoreError::Unsupported(_))
    ));
    assert!(matches!(
        validate_snapshot(&config, dir, true, true),
        Err(CoreError::Unsupported(_))
    ));
    let (resident, staging) = admission::window_bytes_filtered(
        &admission::snapshot_shards(dir).unwrap(),
        true,
        false,
        1,
        crate::models::glimmer_vision::is_vision,
    )
    .unwrap();
    assert_eq!(resident, trunk + layer);
    assert_eq!(staging, trunk.max(layer));
    let gate = "model.language_model.layers.0.self_attn.gate_proj.weight";
    write_header(
        "unexpected.safetensors",
        &serde_json::json!({gate:header[gate]}),
    );
    let error = validate_snapshot(&config, dir, true, false).unwrap_err();
    assert!(error.to_string().contains("duplicate tensor"));
    std::fs::remove_file(dir.join("unexpected.safetensors")).unwrap();
    header[gate]["shape"] = serde_json::json!([32, 6656]);
    write_header("model.safetensors", &header);
    assert!(validate_snapshot(&config, dir, true, false).is_err());
}

#[path = "../../../../test-support/glimmer_reference.rs"]
mod reference;
use crate::models::glimmer_vision::Vision;
use reference::{Case, Reference};

fn verify_forward(case: &Case, model: &CausalLm, vision: &Vision, p: &g::Prompt<'_>) {
    let ids = p.ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
    let n = ids.len() + case.forced_ids.len();
    let mut cache = model.new_static_cache(n).unwrap();
    let mut features = Vec::new();
    let ranges = p
        .media
        .iter()
        .map(|m| [m.tokens.start, m.tokens.end])
        .collect::<Vec<_>>();
    let mut positions = Vec::with_capacity(n);
    let (logits, _, _, _) = prefill(
        model,
        &mut cache,
        0,
        &ids,
        &p.media,
        Some(vision),
        &[],
        false,
        Some(&mut features),
    )
    .unwrap();
    assert_eq!(cache.offset() as usize, ids.len());
    positions.extend(0..cache.offset() as u32);
    let row = |t: &Tensor| {
        assert_eq!(t.dims(), [1, model.config().vocab_size as usize]);
        assert!(t.device().is_cuda());
        sequence_logits::values(t).unwrap()
    };
    let mut observed = row(&logits);
    for &id in &case.forced_ids {
        positions.push(cache.offset() as u32);
        let step = model
            .forward_step(&mut cache, StepRequest::last(&[id as i32]))
            .unwrap();
        observed.extend(row(&step.logits));
    }
    assert_eq!(cache.offset() as usize, n);
    case.verify_inputs(&p.ids, &positions, &ranges).unwrap();
    let mut projected = Vec::new();
    for tensor in features {
        assert!(tensor.device().is_cuda());
        assert_eq!(tensor.dims()[1], model.config().hidden_size as usize);
        projected.extend(sequence_logits::values(&tensor).unwrap());
    }
    case.verify_projection(&projected).unwrap();
    case.verify_logits(&observed).unwrap();
}

// The synthetic checkpoint intentionally has no tokenizer. Use the same
// frame-pair and patch processing with reserved IDs in its 256-token vocabulary.
fn check_tiny(dir: &Path, device: &Device) {
    let reference = Reference::load(dir, dir).unwrap();
    let mut cfg = config();
    cfg.num_layers = 4;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.hidden_size = 96;
    cfg.intermediate_size = 192;
    cfg.vocab_size = 256;
    let weights = Weights::from_dir(dir, device).unwrap();
    let model = CausalLm::from_weights_dtype(&weights, "", cfg, None, DType::BF16).unwrap();
    let tower = Vision::from_weights(&weights, 2, &[false, false, false, true]).unwrap();
    for case in &reference.cases {
        let attachments = case
            .media
            .iter()
            .map(|m| m.content().unwrap())
            .collect::<Vec<_>>();
        let mut p = g::Prompt {
            ids: case.input_ids.clone(),
            media: Vec::new(),
        };
        for content in &attachments {
            let (frames, video) = match content {
                Content::Image(img) => (std::slice::from_ref(img), false),
                Content::Video(video) => (video.frames.as_slice(), true),
                _ => panic!("unexpected oracle input"),
            };
            let id = if video { 255 } else { 254 };
            let mut cursor = 0;
            for pair in frames.chunks(2) {
                let first = &pair[0];
                let grid = g::Grid::new(first.height, first.width, video).unwrap();
                let start = cursor + p.ids[cursor..].iter().position(|&x| x == id).unwrap();
                cursor = start + grid.tokens();
                assert!(p.ids[start..cursor].iter().all(|&x| x == id));
                p.media.push(g::Media {
                    grid,
                    frames: [first, pair.get(1).unwrap_or(first)],
                    tokens: start..cursor,
                });
            }
        }
        verify_forward(case, &model, &tower, &p);
    }
}

fn request(case: &Case) -> TextLlmRequest {
    let mut req = case.request().unwrap();
    req.sampling = core_llm::Sampling::greedy();
    req.speculative = Some(core_llm::Speculative::Off);
    req.seed = Some(7);
    req.max_new_tokens = 1024;
    req
}

fn check_generation(provider: &LlamaProvider, reference: &Reference) {
    let short = reference.case("short").unwrap();
    let image = reference.case("image").unwrap();
    let canceled = request(short);
    canceled.cancel.cancel();
    assert!(matches!(
        provider.generate(&canceled, &mut |_| panic!(
            "canceled request emitted an event"
        )),
        Err(CoreError::Canceled)
    ));
    for case in [short, image] {
        let mut req = request(case);
        req.capture_policy_trace = true;
        let mut channels = [String::new(), String::new(), String::new()];
        let mut done = 0;
        let mut events = 0;
        let out = provider
            .generate(&req, &mut |e| match e {
                CoreEvent::Token {
                    channel,
                    text,
                    index,
                    ..
                } => {
                    assert_eq!(done, 0);
                    assert_eq!(index, events);
                    events += 1;
                    channels[match channel {
                        Channel::Content => 0,
                        Channel::Thinking => 1,
                        Channel::Commentary => 2,
                    }]
                    .push_str(&text);
                }
                CoreEvent::Done { .. } => done += 1,
            })
            .unwrap();
        assert_eq!(done, 1);
        assert_eq!(out.finish_reason, Some(CoreFinish::Stop));
        assert!(!out.text.trim().is_empty());
        assert_eq!(channels[0], out.text);
        assert_eq!(channels[1], out.thinking.as_deref().unwrap_or_default());
        assert_eq!(channels[2], out.commentary.as_deref().unwrap_or_default());
        let trace = out.policy_trace.unwrap();
        let observed = provider.observed_policy_identity(None, None).unwrap();
        let policy = trace.policy_identity.as_ref().unwrap();
        assert_eq!(policy.base_family, core_llm::TrainingBaseFamily::Glimmer);
        assert_eq!(policy.base_model_repo, g::Tier::Bf16.repository());
        assert_eq!(policy.base_model_revision, g::Tier::Bf16.revision());
        assert_eq!(
            policy.base_config_sha256,
            provider
                .glimmer_vision
                .as_ref()
                .unwrap()
                .base()
                .config_sha256()
        );
        assert!(policy.adapter_digest.is_none());
        assert_eq!(
            policy.template,
            core_llm::TemplateIdentity::official_glimmer(&case.current_date).unwrap()
        );
        let turn = trace
            .to_rollout_turn(
                0,
                0,
                format!("glimmer-{}", case.name),
                Vec::new(),
                Some(&observed),
            )
            .unwrap();
        assert_eq!(turn.sampled_token_ids, trace.sampled_token_ids);
        assert_eq!(turn.processed_logprobs, trace.processed_logprobs);
        assert_eq!(trace.prompt_token_ids, case.input_ids);
        assert!(trace
            .sampled_token_ids
            .last()
            .is_some_and(|id| g::EOS_IDS.contains(id)));
        assert_eq!(
            trace.sampled_token_ids.len(),
            trace.processed_logprobs.len()
        );
        assert!(trace
            .processed_logprobs
            .iter()
            .all(|&p| p.is_finite() && p <= 0.));
        assert_eq!(
            trace.action_mask,
            core_llm::build_action_mask(
                trace.prompt_token_ids.len(),
                trace.sampled_token_ids.len()
            )
        );
        println!("Glimmer {} generated {} policy draws including stop {:?} with seed 7, greedy, prompt {}",case.name,trace.sampled_token_ids.len(),trace.sampled_token_ids.last(),trace.prompt_token_ids.len());
    }
    let repeated = provider.generate(&request(image), &mut |_| {}).unwrap();
    assert!(repeated.decode.unwrap().prefix_hit_tokens > 0);
    let reqs = [
        request(short),
        request(reference.case("schema").unwrap()),
        request(reference.case("video").unwrap()),
    ];
    let mut done = [0; 3];
    let outputs = provider.generate_batch(&reqs, &mut |i, e| {
        if matches!(e, CoreEvent::Done { .. }) {
            done[i] += 1;
        }
    });
    assert_eq!(outputs.len(), 3);
    for (i, out) in outputs.into_iter().enumerate() {
        let out = out.unwrap();
        assert_eq!(done[i], 1);
        let report = out.decode.unwrap();
        assert_eq!(report.path, "batched");
        assert_eq!(report.kv_cache, "static");
        assert!(!report.cuda_graphs.enabled);
        assert!(!out.text.trim().is_empty());
        if i == 1 {
            let _: Value = serde_json::from_str(&out.text).unwrap();
        }
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_bf16_cuda_reference() {
    core_llm::template::with_template_clock(1788307200, || {
        let dir = std::path::PathBuf::from(
            std::env::var_os("GLIMMER_BF16_DIR").expect("required publisher snapshot"),
        );
        let root = std::path::PathBuf::from(
            std::env::var_os("GLIMMER_REFERENCE_DIR").expect("required independent reference"),
        );
        {
            let device = select_device().unwrap();
            assert!(device.is_cuda(), "CUDA is mandatory");
            check_tiny(&root.join("tiny"), &device);
            sync_device(&device).unwrap();
        }
        let reference = Reference::load(&root, &dir).unwrap();
        let mut spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(&dir));
        spec.prefix_cache_bytes = Some(256 << 20);
        let mut provider = LlamaProvider::load(&spec).unwrap();
        provider.set_prefix_checkpoints_default(PrefixCheckpointMode::Auto);
        let Decoder::Causal(model) = &provider.model else {
            panic!("wrong decoder")
        };
        assert!(model.device().is_cuda());
        assert_eq!(model.compute_dtype(), DType::BF16);
        let tower = provider.glimmer_vision.as_ref().unwrap();
        let base = tower.base();
        base.ensure_unchanged().unwrap();
        assert_eq!(base.variant(), core_llm::adapter::glimmer::Variant::Bf16);
        assert_eq!(base.revision(), g::Tier::Bf16.revision());
        println!(
            "Glimmer CUDA {:?}, dtype BF16, {}@{}, config {}, context {}, static KV bytes {}",
            model.device(),
            base.repository(),
            base.revision(),
            base.config_sha256(),
            model.config().max_position_embeddings,
            model.static_kv_bytes(g::MAX_POSITION_EMBEDDINGS)
        );
        let vision = tower.get_glimmer().unwrap();
        for case in &reference.cases {
            let req = case.request().unwrap();
            provider.validate(&req).unwrap();
            let prompt = g::Chat::new().encode(&req, &provider.tokenizer).unwrap();
            verify_forward(case, model, &vision, &prompt);
        }
        drop(vision);
        check_generation(&provider, &reference);
        provider.synchronize_before_release().unwrap();
        base.ensure_unchanged().unwrap();
    });
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::glimmer_bf16_cuda_reference"
    );
}
