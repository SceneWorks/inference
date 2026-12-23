//! Ignored, controller-selected native proof bodies. The controller compares
//! the observed matrices independently and owns the device and memory guards.
use super::*;
use crate::glimmer_witness::{capture, update, Capture};
use glimmer_native::NativeProof;
use serde_json::json;

pub(super) enum Rows<'a> {
    Quant(&'a quant_native::NativeProof),
    Component(&'a NativeProof),
}

impl Rows<'_> {
    pub(super) fn record_inputs(
        &self,
        case: &Case,
        ids: &[u32],
        positions: &[u32],
        ranges: &[[usize; 2]],
    ) -> Result<(), String> {
        match self {
            Self::Quant(p) => p.record_inputs(case, ids, positions, ranges),
            Self::Component(p) => p.record_inputs(case, ids, positions, ranges),
        }
    }

    pub(super) fn write_rows(&self, case: &Case, key: &str, values: &[f32]) -> Result<(), String> {
        match self {
            Self::Quant(p) => p.write_rows(case, key, values),
            Self::Component(p) => {
                if p.request["build"] == "bf16"
                    && p.adapter_path.is_none()
                    && key.starts_with("tap")
                {
                    return Ok(());
                }
                let width = if key == "logits" {
                    g::VOCAB_SIZE
                } else {
                    g::HIDDEN_SIZE
                };
                p.write_f32(
                    &format!("target.{}.{key}.native.f32le", case.name),
                    [values.len() / width, width],
                    values,
                )
            }
        }
    }
}

fn write(proof: &NativeProof, name: &str, t: &Tensor) {
    assert!(t.device().is_cuda());
    let n = t.dim(0).unwrap();
    let values = sequence_logits::values(t).unwrap();
    proof
        .write_f32(name, [n, values.len() / n], &values)
        .unwrap();
}

// The frozen independent tap fixture exercises a full block, a shortened
// final block and a rolled window. No reference activations enter the body.
fn draft_rows(proof: &NativeProof, draft: &crate::models::BlockDraft, target: &CausalLm) {
    let root = proof.draft_reference_path.as_ref().unwrap();
    let device = target.device();
    for (name, end, t, anchor) in [
        ("short", 11usize, 16usize, 2391i32),
        ("budget", 37, 5, 51),
        ("window", 2060, 16, 200008),
    ] {
        let cfg = draft.config();
        let kept = end.min(cfg.context_rows().unwrap());
        let start = end - kept;
        let mut taps = Vec::with_capacity(kept * cfg.tap_width());
        for p in start..end {
            for l in [1, 13, 25, 37, 49] {
                for f in 0..g::HIDDEN_SIZE {
                    let code = (17 * p + 31 * l + 13 * f + (p * f) % 97) % 257;
                    taps.push((code as f32 - 128.) / 128.);
                }
            }
        }
        let taps = Tensor::from_vec(taps, (1, kept, cfg.tap_width()), device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let mut ids = vec![cfg.mask_token_id as u32; t];
        ids[0] = anchor as u32;
        let embeddings = target
            .embed_raw(&Tensor::from_vec(ids, (1, t), device).unwrap())
            .unwrap();
        let mut ctx = draft.checked_context(start as i32).unwrap();
        let (block, observed) = capture(|| {
            update(|c| c.draft = true);
            draft.append_context(&mut ctx, &taps).unwrap();
            assert_eq!(ctx.next_position(), end as i32);
            draft.test_dflash2_block_rows(&ctx, &embeddings).unwrap()
        });
        for (key, value) in observed.rows {
            write(proof, &format!("{name}.{key}.f32le"), &value);
        }
        let raw = target.lm_head_raw(&block).unwrap();
        // Forced axes use only the pinned oracle IDs. The actual path
        // independently selects its own IDs, senders and scores.
        let filename = format!("{name}.candidate_ids.i32le");
        let bytes = std::fs::read(root.join(&filename)).unwrap();
        let n = t - 1;
        assert_eq!(bytes.len(), n * 16 * 4);
        let forced = bytes
            .chunks_exact(4)
            .map(|word| {
                let id = u32::from_le_bytes(word.try_into().unwrap());
                assert!((id as usize) < g::VOCAB_SIZE);
                id
            })
            .collect::<Vec<_>>();
        let forced = Tensor::from_vec(forced, (n, 16), device).unwrap();
        let (selector, scores, ids, senders, actual) = draft
            .selector_witness(&block, anchor, target, &forced)
            .unwrap();
        let host_ids = |a: &Tensor| {
            a.to_vec2::<u32>()
                .unwrap()
                .into_iter()
                .map(|r| r.into_iter().map(|id| id as i32).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let ids = host_ids(&ids);
        proof
            .write_axes(
                &format!("{name}.actual_selector_axes.json"),
                &host_ids(&senders),
                &ids,
            )
            .unwrap();
        proof.write_i32(&filename, [n, 16], &ids.concat()).unwrap();
        for (key, value) in [
            ("raw_embeddings", embeddings.squeeze(0).unwrap()),
            ("block_hidden", block),
            ("raw_logits", raw),
            ("selector_hidden", selector),
            ("selector_scores", scores),
            ("actual_selector_scores", actual),
        ] {
            write(proof, &format!("{name}.{key}.f32le"), &value);
        }
    }
}

fn target_rows(proof: &NativeProof, provider: &LlamaProvider, model: &CausalLm) {
    let tower = provider.glimmer_vision.as_ref().unwrap();
    for case in &proof.reference.cases {
        let req = case.request().unwrap();
        provider.validate(&req).unwrap();
        let prompt = g::Chat::for_request(&req)
            .unwrap()
            .encode(&req, &provider.tokenizer)
            .unwrap();
        let _guard = provider
            .offload_policy
            .is_sequential()
            .then(|| tower.release_guard(model.device()));
        let encoder = tower.get_glimmer().unwrap();
        let (_, observed) = capture(|| {
            update(|c| c.peft = proof.adapter_path.is_some() && case.name == "short");
            verify_rows(case, model, &encoder, &prompt, Some(Rows::Component(proof)));
        });
        for (name, tensor) in observed.rows {
            write(proof, &name, &tensor);
        }
    }
}

fn selected(draft: bool) -> core_llm::Speculative {
    if draft {
        core_llm::Speculative::proposer(SpeculativeProposer::BlockDraft, 3)
    } else {
        core_llm::Speculative::Off
    }
}

fn generate(provider: &LlamaProvider, req: &TextLlmRequest, draft: bool) -> (Value, Capture) {
    let mut req = req.clone();
    req.speculative = Some(selected(draft));
    let mut done = 0;
    provider.synchronize_before_release().unwrap();
    let start = std::time::Instant::now();
    let (output, seen) = capture(|| {
        update(|c| c.sampled = req.sampling.temperature > 0.);
        provider
            .generate(&req, &mut |event| {
                if matches!(event, CoreEvent::Done { .. }) {
                    done += 1;
                }
            })
            .unwrap()
    });
    provider.synchronize_before_release().unwrap();
    let elapsed = start.elapsed().as_nanos() as u64;
    let report = output.decode.unwrap();
    assert_eq!(
        report.proposer,
        if draft {
            ProposerKind::BlockDraft
        } else {
            ProposerKind::None
        }
    );
    assert_eq!(report.draft.is_some(), draft);
    assert_eq!(seen.tokens.len(), output.usage.generated_tokens as usize);
    assert_eq!(done, 1);
    let finish = match output.finish_reason.unwrap() {
        CoreFinish::Stop => "stop",
        CoreFinish::Length => "length",
        other => panic!("unexpected finish: {other:?}"),
    };
    let tools = output
        .tool_calls
        .iter()
        .map(|call| json!({"name":call.name,"arguments":call.arguments}))
        .collect::<Vec<_>>();
    (
        json!({"token_ids":seen.tokens,"text":output.text,"finish_reason":finish,"done_events":done,
        "prompt_tokens":output.usage.prompt_tokens,"generated_tokens":output.usage.generated_tokens,
        "target_forwards":report.target_forwards,"elapsed_ns":elapsed,"proposer":report.proposer.label(),
        "proposed_tokens":report.proposed_tokens,"accepted_tokens":report.accepted_tokens,
        "verify_steps":report.verify_steps,"prefix_hit_tokens":report.prefix_hit_tokens,
        "fallbacks":report.fallbacks,"tool_calls":tools}),
        seen,
    )
}

fn paired(provider: &LlamaProvider, req: &TextLlmRequest, draft: bool) -> (Value, Value, Capture) {
    provider.clear_prefix_cache();
    let (baseline, _) = generate(provider, req, false);
    provider.clear_prefix_cache();
    let (selected, observed) = generate(provider, req, draft);
    (baseline, selected, observed)
}

// Compare the selected engine's actual decision rows against ordinary
// single-token decoding conditioned on exactly the same sampled history.
fn sampled(provider: &LlamaProvider, model: &CausalLm, proof: &NativeProof, short: &Case) -> Value {
    let mut req = request(short);
    req.max_new_tokens = 64;
    req.prefix_checkpoints = Some(core_llm::PrefixCheckpointPolicy::off());
    req.sampling = core_llm::Sampling {
        temperature: 1.,
        top_k: 64,
        top_p: 0.95,
        ..Default::default()
    };
    let (baseline, selected, observed) = paired(provider, &req, provider.block_draft.is_some());
    let ids = g::Chat::for_request(&req)
        .unwrap()
        .encode(&req, &provider.tokenizer)
        .unwrap()
        .ids;
    let prompt = ids.iter().map(|&x| x as i32).collect::<Vec<_>>();
    let n = observed.tokens.len();
    assert!(n > 0);
    let mut cache = model
        .new_static_cache(prompt.len() + req.max_new_tokens as usize)
        .unwrap();
    let split = core_llm::prefix::render_prefix_boundary(
        &g::Chat::for_request(&req).unwrap(),
        &provider.tokenizer,
        &req.messages,
        &req,
        &prompt,
        None,
    )
    .unwrap();
    model
        .forward_step(&mut cache, StepRequest::last(&prompt[..split]).as_prefill())
        .unwrap();
    let prefill = model
        .forward_step(&mut cache, StepRequest::last(&prompt[split..]).as_prefill())
        .unwrap();
    let mut values = sequence_logits::values(&prefill.logits).unwrap();
    for token in &observed.tokens[..n - 1] {
        let step = model
            .forward_step(&mut cache, StepRequest::last(std::slice::from_ref(token)))
            .unwrap();
        values.extend(sequence_logits::values(&step.logits).unwrap());
    }
    proof
        .write_f32("sampled.baseline.f32le", [n, g::VOCAB_SIZE], &values)
        .unwrap();
    // The reply stream can stop inside an accepted block. Keep only rows
    // that predicted emitted IDs, in exact emission order.
    proof
        .write_f32(
            "sampled.selected.f32le",
            [n, g::VOCAB_SIZE],
            &observed.decisions[..n * g::VOCAB_SIZE],
        )
        .unwrap();
    json!({"baseline":baseline,"selected":selected,"policy":{"temperature":1.0,"top_k":64,"top_p":0.95},
        "prompt_token_ids":ids,"committed_token_ids":observed.tokens,"rows":n,"distribution_path":"actual_verify"})
}

fn generation(proof: &NativeProof, provider: &LlamaProvider, model: &CausalLm) -> Value {
    let draft = provider.block_draft.is_some();
    let case = |name| proof.reference.case(name).unwrap();
    let mut greedy = Vec::new();
    let mut rollback = Value::Null;
    for name in ["short", "image", "video", "tool", "schema", "long"] {
        let mut req = request(case(name));
        if name == "tool" {
            req.messages.truncate(1);
        }
        let (baseline, selected, observed) = paired(provider, &req, draft);
        assert_eq!(baseline["token_ids"], selected["token_ids"], "{name}");
        if name == "tool" {
            assert!(!selected["tool_calls"].as_array().unwrap().is_empty());
        }
        if name == "schema" {
            let _: Value = serde_json::from_str(selected["text"].as_str().unwrap()).unwrap();
        }
        let proposed = selected["proposed_tokens"].as_u64().unwrap();
        let accepted = selected["accepted_tokens"].as_u64().unwrap();
        if draft && proposed > accepted {
            let (target_end, draft_end, draft_rows) = observed.rejected.expect("actual rejection");
            assert_eq!(target_end, draft_end);
            rollback = json!({"proposed":proposed,"accepted":accepted,"rejected":proposed-accepted,
                "target_end":target_end,"draft_end":draft_end,"draft_rows":draft_rows});
        }
        greedy.push(json!({"case":name,"baseline":baseline,"selected":selected}));
    }
    let sampled = sampled(provider, model, proof, case("short"));
    provider.clear_prefix_cache();
    let req = request(case("image"));
    let (cold, _) = generate(provider, &req, draft);
    let (warm, restored) = generate(provider, &req, draft);
    assert!(warm["prefix_hit_tokens"].as_u64().unwrap() > 0);
    if draft {
        assert!(!rollback.is_null(), "no rejected proposal");
        assert_eq!(restored.restored.0, restored.restored.1);
        assert_eq!(
            restored.restored.0 as u64,
            warm["prefix_hit_tokens"].as_u64().unwrap()
        );
        rollback["restored_target_end"] = json!(restored.restored.0);
        rollback["restored_draft_end"] = json!(restored.restored.1);
    }
    let ids = case("image")
        .input_ids
        .iter()
        .map(|&x| x as i32)
        .collect::<Vec<_>>();
    let other = provider
        .adapter_identity
        .is_none()
        .then_some("foreign-adapter");
    assert_eq!(
        provider
            .prefix_cache()
            .peek_reused_for_adapter(other, &ids, false),
        0
    );
    // A real request with a different rendered system date must also miss.
    let (foreign, identity, bound) =
        core_llm::template::with_template_clock(1788307200 + 86400, || {
            let chat = g::Chat::for_request(&req).unwrap();
            let foreign = chat.encode(&req, &provider.tokenizer).unwrap();
            let bound = foreign
                .ids
                .iter()
                .zip(&ids)
                .take_while(|(a, b)| **a == **b as u32)
                .count();
            assert!(bound < ids.len());
            (
                generate(provider, &req, draft).0,
                format!("template-date:{}", chat.date()),
                bound,
            )
        });
    provider.clear_prefix_cache();
    let (fresh, _) = generate(provider, &req, draft);
    assert_eq!(fresh["token_ids"], warm["token_ids"]);
    let prefix = json!({"cold":cold,"warm":warm,"fresh":fresh,"foreign":foreign,"foreign_identity":identity,"foreign_max_hit_tokens":bound});

    let mut cancel = request(case("short"));
    cancel.speculative = Some(selected(draft));
    cancel.messages = vec![Message::user(
        "Write the numbers one through one hundred, one per line.",
    )];
    let mut done = 0;
    let result = provider.generate_with_execution_report(&cancel, &mut |event| match event {
        CoreEvent::Token { .. } => cancel.cancel.cancel(),
        CoreEvent::Done { .. } => done += 1,
    });
    assert!(matches!(result, Err(CoreError::Canceled)));
    let short = request(case("short"));
    let cancellation = json!({"status":"cancelled","done_events":done,"recovered":generate(provider,&short,draft).0});
    let mut refused = short.clone();
    refused.speculative = Some(selected(true));
    if draft {
        refused.speculative_verify = core_llm::SpeculativeVerify::Tree { max_rows: 3 };
    }
    let requested = if draft { "tree" } else { "block_draft" };
    let fallback = match provider.generate(&refused, &mut |_| {}) {
        Err(e @ CoreError::InvalidRequest(_)) | Err(e @ CoreError::Unsupported(_)) => {
            json!({"requested":requested,"actual":"refused","reason":e.to_string()})
        }
        Ok(out) => {
            let report = out.decode.unwrap();
            let reason = report
                .fallbacks
                .iter()
                .find(|s| s.contains(requested))
                .unwrap();
            assert_eq!(report.proposer == ProposerKind::BlockDraft, draft);
            json!({"requested":requested,"actual":if draft {"linear"}else{"none"},"reason":reason})
        }
        Err(e) => panic!("unexpected fallback: {e}"),
    };
    let (baseline, selected, _) = paired(provider, &short, draft);
    json!({"greedy":greedy,"sampled":sampled,"prefix":prefix,"rollback":rollback,"cancellation":cancellation,
        "fallback":fallback,"speed":{"baseline":baseline,"selected":selected}})
}

pub(super) fn run(selection: &str) {
    core_llm::template::with_template_clock(1788307200, || {
        let proof = NativeProof::load("candle-cuda", selection).unwrap();
        let req = &proof.request;
        let mut modes = native_modes().to_vec();
        modes.push(("bf16", "native-bf16kv", GlimmerMode::Bf16, "native"));
        let (_, _, requested, _) = modes
            .iter()
            .copied()
            .find(|(build, mode, _, _)| req["build"] == *build && req["mode"] == *mode)
            .unwrap();
        let mut spec =
            LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(&proof.model_path));
        spec.layer_residency = match req["layer_residency"].as_str() {
            Some("resident") => core_llm::LayerResidency::Resident,
            Some("sequential") => core_llm::LayerResidency::Sequential,
            _ => panic!("unexpected layer policy"),
        };
        spec.offload_policy = match req["offload_policy"].as_str() {
            Some("resident") => core_llm::OffloadPolicy::Resident,
            Some("sequential") => core_llm::OffloadPolicy::Sequential,
            _ => panic!("unexpected offload policy"),
        };
        spec.prefix_cache_bytes = Some(1 << 30);
        if let Some(dir) = &proof.adapter_path {
            spec = spec.with_adapter(dir.to_str().unwrap());
        }
        if let Some(dir) = &proof.draft_path {
            spec = spec.with_block_draft(dir.to_str().unwrap());
        }
        let visibility = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
        let policy = &proof.plan["policy"];
        assert_eq!(policy["cudaDeviceUuid"], visibility);
        let estimate = LlamaProvider::load_memory_estimate(&spec, true).unwrap();
        let mut host = estimate.host_required_bytes;
        let mut device = estimate.device_required_bytes.unwrap();
        if let Some(dir) = &proof.draft_path {
            let raw = read_json(spec.source_path(), "config.json").unwrap();
            let draft = draft_estimate(&spec, dir, &raw, true).unwrap();
            host += draft.host_required_bytes;
            device += draft.device_required_bytes.unwrap();
        }
        assert!(host <= policy["childFootprintCapBytes"].as_u64().unwrap());
        assert!(device <= policy["childGpuCapBytes"].as_u64().unwrap());
        let provider = LlamaProvider::load_glimmer(&spec, requested).unwrap();
        let Decoder::Causal(model) = &provider.model else {
            panic!("expected causal decoder")
        };
        let candle_core::DeviceLocation::Cuda { gpu_id } = model.device().location() else {
            panic!("expected CUDA")
        };
        assert_eq!(gpu_id, 0);
        assert_eq!(model.compute_dtype(), DType::BF16);
        let actual = provider.glimmer_mode().unwrap();
        assert_eq!(actual, requested);
        let (build, mode, _, activation) =
            modes.into_iter().find(|(_, _, m, _)| *m == actual).unwrap();
        let (layers, vision) = provider.glimmer_residency().unwrap();
        assert_eq!(
            (layers, vision),
            (spec.layer_residency, spec.offload_policy)
        );
        assert_eq!(
            provider.vision_encoder_loaded(),
            Some(!vision.is_sequential())
        );
        assert_eq!(
            provider.adapter_identity.is_some(),
            proof.adapter_path.is_some()
        );
        assert_eq!(
            provider.block_draft.is_some(),
            proof.draft_path.is_some(),
            "{:?}",
            provider.load_record.fallbacks
        );
        let base = provider.glimmer_base().unwrap();
        let draft = provider.block_draft.as_ref().map(|b| {
            let id = b.model.glimmer_identity().unwrap();
            assert_eq!(id.target, base.variant());
            draft_rows(&proof, &b.model, model);
            b.glimmer.as_ref().unwrap().ensure_unchanged().unwrap();
            id
        });
        target_rows(&proof, &provider, model);
        let generation = generation(&proof, &provider, model);
        provider.synchronize_before_release().unwrap();
        base.ensure_unchanged().unwrap();
        let global = match model.new_step_cache().glimmer_packed_tier() {
            None => "bf16",
            Some(g::Tier::Int4) => "q4",
            Some(g::Tier::Nvfp4) => "nvfp4",
            _ => panic!("unexpected KV tier"),
        };
        let label = |staged| if staged { "sequential" } else { "resident" };
        let adapter = provider.adapter_identity.as_ref();
        let transfer_refusal = adapter.filter(|_| base.origin() != g::Tier::Bf16).map(|_| {
            let foreign = spec.clone().with_adapter(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../testdata/glimmer/peft/bf16"
            ));
            let err = admission::validated_adapter_for_load(&foreign).unwrap_err();
            assert!(
                matches!(&err,CoreError::Load(message) if message.contains("origin")),
                "{err}"
            );
            err.to_string()
        });
        let runtime = json!({"build":build,"mode":mode,"repo":base.repository(),"revision":base.revision(),
            "config_sha256":base.config_sha256(),"device":"candle-cuda","local_kv":"bf16","global_kv":global,
            "cuda_ordinal":gpu_id,"cuda_visibility":visibility,"host_required_bytes":host,"device_required_bytes":device,
            "activation":activation,"layer_residency":label(layers.is_sequential()),"offload_policy":label(vision.is_sequential()),
            "draft_revision":draft.map(|d|&d.tier.artifact().revision),
            "draft_sha256":draft.map(|d|d.weight_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>()),
            "draft_precision":provider.block_draft.as_ref().map(|b|&b.report.precision),
            "adapter_digest":adapter.map(|a|&a.adapter_digest),
            "bf16_transfer":adapter.map(|_| if transfer_refusal.is_some(){"refused"}else{"qualified"}),
            "adapter_transfer_refusal":transfer_refusal,
            "adapter_origin":adapter.map(|a|{
                assert_eq!(a.base_model_name_or_path,base.origin().repository());
                match base.origin(){g::Tier::Bf16=>"bf16",g::Tier::Int4=>"int4",g::Tier::Nvfp4=>"nvfp4"}
            }),
            "adapter_base_revision":adapter.map(|_|base.origin().revision())
        });
        proof.finish(runtime, generation).unwrap();
    })
}
