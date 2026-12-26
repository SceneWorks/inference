//! A DFlash2 block draft for Qwen4 through the provider (SW-7381): the tiny draft of
//! `testdata/qwen4/tiny_dflash2`, with the fields and tensors of `RadixArk/Qwen4-35B-A3B-Dflash2`.

use super::*;

fn attach(provider: &mut LlamaProvider, draft: &std::path::Path) {
    let device = match &provider.model {
        Decoder::Qwen35(model) => model.device().clone(),
        _ => panic!("not the hybrid decoder"),
    };
    provider.attach_draft(&LoadSpec::dense(draft.display().to_string()), &device, None);
}

fn block_draft(depth: u32) -> Speculative {
    Speculative::proposer(SpeculativeProposer::BlockDraft, depth)
}

/// The tiny draft with `edit` applied to its config.
fn changed_draft(edit: impl FnOnce(&mut serde_json::Value)) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for name in ["config.json", "model.safetensors"] {
        std::fs::copy(testdata("tiny_dflash2").join(name), dir.path().join(name)).unwrap();
    }
    let mut config = read_json(dir.path(), "config.json").unwrap();
    edit(&mut config);
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    dir
}

/// Drafts that do not fit the tiny Qwen4, and the kind of refusal each one gets.
fn mismatched_drafts() -> Vec<(&'static str, tempfile::TempDir)> {
    vec![
        // The last layer's output never becomes the input of a layer.
        (
            "target_layers",
            changed_draft(|c| c["dflash_config"]["target_layer_ids"] = json!([0, 2, 7])),
        ),
        (
            "target_layers",
            changed_draft(|c| c["num_target_layers"] = json!(64)),
        ),
        // As the drafts for Qwen3.6-35B-A3B.
        (
            "target_family",
            changed_draft(|c| c["is_causal"] = json!(false)),
        ),
        (
            "vocabulary",
            changed_draft(|c| c["vocab_size"] = json!(255)),
        ),
        (
            "mask_token",
            changed_draft(|c| c["dflash_config"]["mask_token_id"] = json!(256)),
        ),
        (
            "tensors",
            changed_draft(|c| c["dflash_config"]["selector_rank"] = json!(4)),
        ),
    ]
}

/// The draft loads beside the model and its head, at either width, and is offered up to its block.
/// One that does not fit is refused by kind, and the model keeps what it had.
#[test]
fn a_qwen4_block_draft_loads_and_a_mismatched_one_is_refused() {
    let dir = snapshot();
    for precision in [None, Some(Quantize::Q4)] {
        let mut provider = load(dir.path());
        let mut spec = LoadSpec::dense(testdata("tiny_dflash2").display().to_string());
        spec.draft_quantize = precision;
        provider.attach_draft(&spec, &Device::Cpu, None);
        let report = provider.draft_report.clone().unwrap();
        assert!(report.is_resident(), "{:?}", report.refusal);
        assert!(provider.load_report().unwrap().fallbacks.is_empty());
        let capabilities = &provider.descriptor().capabilities;
        let drafts = capabilities.proposer(SpeculativeProposer::BlockDraft);
        assert_eq!(drafts.unwrap().max_depth, 7);
        assert!(capabilities.proposer(SpeculativeProposer::Mtp).is_some());
        assert!(provider.block_draft.as_ref().unwrap().model.causal());
    }
    for (kind, draft) in mismatched_drafts() {
        let mut provider = load(dir.path());
        attach(&mut provider, draft.path());
        let why = provider.draft_report.clone().unwrap().refusal.unwrap();
        assert!(why.starts_with(&format!("block draft: {kind}:")), "{why}");
        assert_eq!(provider.load_report().unwrap().fallbacks, [why]);
        let capabilities = &provider.descriptor().capabilities;
        assert!(provider.block_draft.is_none());
        assert!(capabilities
            .proposer(SpeculativeProposer::BlockDraft)
            .is_none());
        assert!(capabilities.proposer(SpeculativeProposer::Mtp).is_some());
    }
}

/// `auto` looks the draft up by the model's own tier, prepared or quantized at load, though a tier's
/// LM head always has 8 bits.
#[test]
fn a_qwen4_tier_is_the_one_auto_looks_the_draft_up_by() {
    use core_llm::ResidentQuantization as R;
    let source = snapshot_to_quantize(false);
    let out = tempfile::tempdir().unwrap();
    let key = |spec: &LoadSpec| {
        let mut provider = LlamaProvider::load(spec).unwrap();
        assert!(provider.mtp.is_some());
        attach(&mut provider, &testdata("tiny_dflash2"));
        let (_, format, resident) = provider.auto_block_draft_key().unwrap();
        assert_eq!(format, core_llm::BlockDraftFormat::DFlash2);
        resident
    };
    assert_eq!(key(&spec_at(source.path(), None)), R::Dense);
    // The config of SceneWorks/qwen4-35b-a3b-heretic-candle, whose tiers add these blocks to it.
    let published = std::fs::read(testdata("config.json")).unwrap();
    let published: Value = serde_json::from_slice(&published).unwrap();
    let q4 = json!({
        "bits": 4, "storage": "ggml", "lm_head": {"bits": 8},
        "model.language_model.embed_tokens": {"bits": 8},
    });
    let q8 = json!({"bits": 8, "storage": "ggml"});
    for (quantize, resident, block, bytes) in [
        (Quantize::Q4, R::Bits(4), q4, 144),
        (Quantize::Q8, R::Bits(8), q8, 34),
    ] {
        let (tensors, config) = tier_shapes(&published, quantize);
        assert_eq!(config["quantization"], block);
        let cfg = Qwen35Config::from_json(&config).unwrap();
        let mut body = 0;
        for (name, (dtype, shape)) in &tensors {
            if *dtype == "U8" && !core_llm::qwen4::is_table_tensor(name) {
                let head = cfg.is_qwen4_vocabulary_matrix(name);
                assert_eq!(
                    shape.last(),
                    Some(if head { &34 } else { &bytes }),
                    "{name}"
                );
                body += usize::from(!head);
            }
        }
        assert_eq!(body, 341);

        let out = out.path().join(format!("{quantize:?}"));
        crate::prepare::prepare(&tier(source.path(), &out, quantize)).unwrap();
        assert_eq!(
            read_json(&out, "config.json").unwrap()["quantization"],
            block
        );
        assert_eq!(key(&spec_at(&out, None)), resident);
        assert_eq!(key(&spec_at(source.path(), Some(quantize))), resident);
    }
}

/// A named draft is loaded where the model with it leaves room to describe a picture, as the head is.
#[test]
fn a_draft_without_room_to_work_is_left_out() {
    // The budget is the load device's: its own memory on CUDA, the host's otherwise.
    let device = crate::device::select_device().unwrap();
    let cuda = device.is_cuda();
    let required = |price: LoadMemoryEstimate| {
        assert_eq!(price.device_required_bytes.is_some(), cuda);
        price
            .device_required_bytes
            .unwrap_or(price.host_required_bytes)
    };
    let dir = snapshot();
    let mut spec = spec_at(dir.path(), None);
    let target = LlamaProvider::load_memory_estimate(&spec, cuda).unwrap();
    let draft = LoadSpec::dense(testdata("tiny_dflash2").display().to_string());
    let draft = LlamaProvider::draft_memory_estimate(&draft, cuda, Some(&device)).unwrap();
    let config = read_json(dir.path(), "config.json").unwrap();
    let needed =
        required(target) + required(draft) + describe_bytes(dir.path(), &device, &config).unwrap();
    spec.draft_source = Some(testdata("tiny_dflash2").display().to_string());
    for (memory, loaded) in [(needed, true), (needed - 1, false)] {
        let provider = with_load_budget(memory, || LlamaProvider::load(&spec)).unwrap();
        assert!(provider.mtp.is_some());
        assert_eq!(provider.block_draft.is_some(), loaded);
        assert_eq!(provider.draft_report.unwrap().is_resident(), loaded);
    }
}

/// A request that drafts with the block draft pays for the draft's own memory, and for the prompt's
/// rows a second time, because a long prompt's pieces are joined.
#[test]
fn a_block_draft_route_pays_for_the_prompts_joined_rows() {
    let dir = snapshot();
    let mut provider = load(dir.path());
    attach(&mut provider, &testdata("tiny_dflash2"));
    let draft = &provider.block_draft.as_ref().unwrap().model;
    let Decoder::Qwen35(model) = &provider.model else {
        panic!("not the hybrid decoder");
    };
    let element = model.compute_dtype().size_in_bytes() as u64;
    for (prompt, new) in [(5, 16), (100_000, 8_192)] {
        let price = |proposer| {
            let _graphs = crate::decode::cuda_graphs_scope(Some(provider.request_cuda_graphs()));
            let route = DecodeRoute::Engine {
                proposer,
                drafts: 7,
            };
            provider.request_bytes(route, prompt, new, 0).unwrap()
        };
        // Three layers' rows of 32, of at most the 19 tokens the draft sees.
        let joined = prompt.min(19) as u64 * 3 * 32 * element;
        let own = block_draft_request_bytes(draft, None, element, prompt, new, 7).unwrap();
        assert_eq!(
            price(ProposerKind::BlockDraft) - price(ProposerKind::PromptLookup),
            own + joined
        );
    }
}

/// What `auto` drafts with first: the block draft where it was measured faster, else the head.
fn auto_runs(provider: &LlamaProvider) -> ProposerKind {
    match provider.auto_prefers_block_draft() {
        true => ProposerKind::BlockDraft,
        false => ProposerKind::Mtp,
    }
}

/// [`snapshot_with_budget`] whose model prefers a few tokens, and whose embeddings and output head
/// make the draft, which uses both, prefer them too: the random draft alone is right by chance only.
fn snapshot_a_draft_agrees_with(budget: usize) -> tempfile::TempDir {
    let dir = snapshot_with(|tensors| {
        let mut add = |name: &str, strength: &dyn Fn(usize) -> f32| {
            let table = tensors.get_mut(name).unwrap();
            let added: Vec<f32> = (0..256 * 32)
                .map(|i| strength(i / 32) * if i % 2 == 0 { 0.25 } else { -0.25 })
                .collect();
            let added = Tensor::from_vec(added, (256, 32), &Device::Cpu).unwrap();
            let sum = (table.to_dtype(DType::F32).unwrap() + added).unwrap();
            *table = sum.to_dtype(DType::BF16).unwrap();
        };
        add("model.language_model.embed_tokens.weight", &|_| 4.0);
        add("lm_head.weight", &|id| match id {
            // The last one ends the reasoning.
            97..103 => 0.8,
            245 => 0.9,
            _ => 0.0,
        });
    });
    edit_config(dir.path(), |config| {
        config["indexer_budget"] = json!(budget)
    });
    dir
}

/// The tiny draft whose layers and selector add a tenth of what they did, so that it follows the
/// preference of [`snapshot_a_draft_agrees_with`].
fn draft_that_agrees() -> tempfile::TempDir {
    let dir = changed_draft(|_| ());
    let file = dir.path().join("model.safetensors");
    let mut tensors = candle_core::safetensors::load(&file, &Device::Cpu).unwrap();
    for (name, tensor) in tensors.iter_mut() {
        if ["o_proj.weight", "down_proj.weight", "codebook"]
            .iter()
            .any(|end| name.ends_with(end))
        {
            let smaller = (tensor.to_dtype(DType::F32).unwrap() * 0.1).unwrap();
            *tensor = smaller.to_dtype(DType::BF16).unwrap();
        }
    }
    candle_core::safetensors::save(&tensors, &file).unwrap();
    dir
}

/// Greedy replies are the plain ones token for token when the block draft proposes, for every kind of
/// request, below the attention budget and above it, and when `auto` chooses. After a refused draft
/// the request still completes, names why, and decodes plainly, and `auto` runs the model's own head.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn block_draft_requests_give_the_plain_reply() {
    let mut kinds = kinds();
    let video = TextLlmRequest {
        max_new_tokens: 64,
        ..reference("video").0
    };
    kinds.push(("video".into(), video));
    for (budget, agrees) in [(12, false), (12, true), (2048, false), (2048, true)] {
        let (dir, draft) = match agrees {
            true => (snapshot_a_draft_agrees_with(budget), draft_that_agrees()),
            false => (snapshot_with_budget(budget, false), changed_draft(|_| ())),
        };
        let mut provider = load_exact(dir.path());
        attach(&mut provider, draft.path());
        let mut counts = (0, 0);
        for (name, request) in &kinds {
            let fresh = |speculative| {
                provider.clear_prefix_cache();
                let speculative = Some(speculative);
                run(
                    &provider,
                    &TextLlmRequest {
                        speculative,
                        ..request.clone()
                    },
                )
            };
            let (plain, expected) = fresh(Speculative::Off);
            for depth in [1, 3, 7] {
                let (out, ids) = fresh(block_draft(depth));
                let report = out.decode.unwrap();
                assert_eq!(ids, expected, "{budget}, {agrees}, {name}, {depth}");
                assert_eq!(out.text, plain.text);
                assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
                assert_eq!(report.proposer, ProposerKind::BlockDraft, "{name}");
                assert!(report.proposed_tokens > 0, "{name}");
                counts.0 += report.accepted_tokens;
                counts.1 += report.proposed_tokens;
            }
            let (out, ids) = fresh(Speculative::Auto);
            assert_eq!(ids, expected, "{budget}, {agrees}, {name}, auto");
            let report = out.decode.unwrap();
            assert_eq!(report.proposer, auto_runs(&provider), "{name}");
        }
        println!("{budget}, {agrees}: {} of {} accepted", counts.0, counts.1);
        assert!(!agrees || counts.0 * 5 > counts.1);
    }

    let dir = snapshot();
    let mut provider = load_exact(dir.path());
    let (_, draft) = mismatched_drafts().swap_remove(0);
    attach(&mut provider, draft.path());
    let loaded = provider.load_report().unwrap().fallbacks;
    assert!(
        loaded[0].starts_with("block draft: target_layers:"),
        "{loaded:?}"
    );
    let mut request = request(vec![Content::text("Hello there.")]);
    let expected = run(&provider, &request).1;
    request.speculative = Some(block_draft(3));
    let (out, ids) = run(&provider, &request);
    let report = out.decode.unwrap();
    assert_eq!(ids, expected);
    assert_eq!(report.proposer, ProposerKind::None);
    assert!(
        report.fallbacks.len() == 1 && report.fallbacks[0].contains("block_draft"),
        "{:?}",
        report.fallbacks
    );
    request.speculative = Some(Speculative::Auto);
    let (out, ids) = run(&provider, &request);
    assert_eq!(ids, expected);
    assert_eq!(out.decode.unwrap().proposer, ProposerKind::Mtp);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::block_draft::block_draft_requests_give_the_plain_reply");
}

/// The second turn of a conversation continues from what the first one left, in the model and in the
/// draft, and replies and drafts as a cold run does. With an image in the first turn, the cache keeps
/// the text before it.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_second_turn_continues_the_draft() {
    let Content::Image(image) = reference("image").0.messages[0].content[1].clone() else {
        panic!("not an image");
    };
    for budget in [12, 2048] {
        let dir = snapshot_a_draft_agrees_with(budget);
        let draft = draft_that_agrees();
        for with_image in [false, true] {
            let mut places = std::collections::BTreeSet::new();
            for extra in 0..4 {
                let mut provider = load_exact(dir.path());
                attach(&mut provider, draft.path());
                let mut asked = vec![Content::text(
                    "Find the first one of them. ".to_string() + &"x".repeat(extra),
                )];
                if with_image {
                    asked.push(Content::Image(image.clone()));
                    asked.push(Content::text("What is it?"));
                }
                let first = TextLlmRequest {
                    speculative: Some(block_draft(7)),
                    ..request(asked)
                };
                let (reply, _) = run(&provider, &first);
                let mut second = first.clone();
                second
                    .messages
                    .extend([Message::assistant(reply.text), Message::user("And now?")]);
                let (warm, ids) = run(&provider, &second);
                let warm = warm.decode.unwrap();
                assert!(warm.prefix_hit_tokens > 12, "{warm:?}");
                places.insert(warm.prefix_hit_tokens % 4);
                provider.clear_prefix_cache();
                let (cold, expected) = run(&provider, &second);
                let cold = cold.decode.unwrap();
                assert_eq!(cold.prefix_hit_tokens, 0);
                let what = format!("{budget}, {with_image}, {extra}");
                assert_eq!(ids, expected, "{what}");
                assert_eq!(warm.proposer, ProposerKind::BlockDraft);
                assert!(warm.accepted_tokens > 0, "{what}");
                assert_eq!(
                    (warm.proposed_tokens, warm.accepted_tokens),
                    (cold.proposed_tokens, cold.accepted_tokens),
                    "{what}"
                );
            }
            assert_eq!(places.len(), 4, "{with_image}: {places:?}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::block_draft::a_second_turn_continues_the_draft");
}

/// The draft embeds its block and scores it with the model's own tables, whatever these are stored as:
/// on every prepared tier it drafts, and the reply is the plain one.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_block_draft_runs_on_every_tier() {
    let source = snapshot_to_quantize(false);
    let out = tempfile::tempdir().unwrap();
    let mut tiers = vec![source.path().to_path_buf()];
    for quantize in [Quantize::Q8, Quantize::Q4] {
        let out = out.path().join(format!("{quantize:?}"));
        crate::prepare::prepare(&tier(source.path(), &out, quantize)).unwrap();
        tiers.push(out);
    }
    for dir in tiers {
        let mut provider = load(&dir);
        attach(&mut provider, &testdata("tiny_dflash2"));
        // A dense tier on CUDA drafts at the depth measured fastest for Qwen4 there; on the CPU
        // at the bf16 default, clamped to the draft's block.
        if provider.load_record.target_quantization() == core_llm::ResidentQuantization::Dense {
            let block = provider
                .descriptor
                .capabilities
                .proposer(SpeculativeProposer::BlockDraft)
                .unwrap();
            let depth = if provider.model.device().is_cuda() {
                6
            } else {
                7
            };
            assert_eq!(block.recommended_depth, depth, "{}", dir.display());
        }
        let mut request = request(vec![Content::text("Hello there.")]);
        let expected = run(&provider, &request).1;
        request.speculative = Some(block_draft(7));
        let (reply, ids) = run(&provider, &request);
        let report = reply.decode.unwrap();
        assert_eq!(report.proposer, ProposerKind::BlockDraft);
        assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
        assert!(report.proposed_tokens > 0);
        provider.clear_prefix_cache();
        request.speculative = Some(Speculative::Auto);
        let (reply, by_auto) = run(&provider, &request);
        let report = reply.decode.unwrap();
        assert_eq!(report.proposer, auto_runs(&provider), "{}", dir.display());
        // In bf16 the widths of two forwards can decide a token between two close logits.
        if matches!(&provider.model, Decoder::Qwen35(m) if m.compute_dtype() == DType::F32) {
            assert_eq!(ids, expected, "{}", dir.display());
            assert_eq!(by_auto, expected, "{}", dir.display());
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::block_draft::a_block_draft_runs_on_every_tier");
}

/// `auto` on a tier where the draft was measured faster drafts with it as deep as the request has
/// memory for. Without room for it the request drafts with the head, then from the prompt, then
/// decodes plainly, and names what it went without. On another tier the head comes before the
/// draft.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn auto_gives_up_a_block_draft_for_the_head() {
    let source = snapshot_to_quantize(false);
    let out = tempfile::tempdir().unwrap();
    let out = out.path().join("q4");
    crate::prepare::prepare(&tier(source.path(), &out, Quantize::Q4)).unwrap();
    let mut provider = load(&out);
    attach(&mut provider, &testdata("tiny_dflash2"));
    let request = TextLlmRequest {
        speculative: Some(Speculative::Auto),
        max_new_tokens: 200,
        ..request(vec![Content::text("abcde ".repeat(100))])
    };
    let prompt = provider.render_request(&request, &request.messages);
    let prompt = prompt.unwrap().1.len();
    // Priced under the CUDA-graph switch the request runs under, not the process's.
    let price = |&(proposer, drafts): &(ProposerKind, u32)| {
        let _graphs = crate::decode::cuda_graphs_scope(Some(provider.request_cuda_graphs()));
        let route = DecodeRoute::Engine { proposer, drafts };
        provider.request_bytes(route, prompt, 200, 0).unwrap()
    };
    let capabilities = &provider.descriptor().capabilities;
    let mut order = [
        (ProposerKind::BlockDraft, SpeculativeProposer::BlockDraft),
        (ProposerKind::Mtp, SpeculativeProposer::Mtp),
        (
            ProposerKind::PromptLookup,
            SpeculativeProposer::PromptLookup,
        ),
    ];
    // The draft is measured faster on CUDA only.
    let preferred = provider.auto_prefers_block_draft();
    assert_eq!(preferred, provider.model.device().is_cuda());
    if !preferred {
        order.swap(0, 1);
    }
    let mut choices = Vec::new();
    for (kind, proposer) in order {
        let mut depth = capabilities.proposer(proposer).unwrap().recommended_depth;
        while depth > 0 {
            choices.push((kind, depth));
            depth /= 2;
        }
    }
    choices.push((ProposerKind::None, 0));
    // Where a request starts, and the proposers before it in `auto`'s order.
    let place = |kind| {
        order
            .iter()
            .position(|o| o.0 == kind)
            .unwrap_or(order.len())
    };
    let plain = TextLlmRequest {
        speculative: Some(Speculative::Off),
        ..request.clone()
    };
    let expected = run(&provider, &plain).1;
    let f32 = matches!(&provider.model, Decoder::Qwen35(m) if m.compute_dtype() == DType::F32);
    let mut taken = Vec::new();
    let memories = choices
        .iter()
        .flat_map(|choice| [price(choice), price(choice) - 1]);
    for memory in memories.filter(|&memory| memory >= price(&(ProposerKind::None, 0))) {
        provider.clear_prefix_cache();
        let (reply, ids) = {
            let _memory = super::super::prefix_cache::MemoryOverride::set(memory);
            run(&provider, &request)
        };
        if f32 {
            assert_eq!(ids, expected, "{memory}");
        }
        let report = reply.decode.unwrap();
        let adaptive = report.adaptive_speculative.unwrap();
        let started = (adaptive.initial_proposer, adaptive.initial_depth);
        let fits = choices.iter().find(|&choice| price(choice) <= memory);
        assert_eq!(Some(&started), fits, "{memory}: {:?}", report.fallbacks);
        let named = |why: &str| report.fallbacks.iter().any(|name| name == why);
        let passed = |kind| place(kind) < place(started.0);
        let draft = named(core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED);
        assert_eq!(draft, passed(ProposerKind::BlockDraft), "{memory}");
        let head = named(core_llm::MTP_NOT_ADMITTED);
        assert_eq!(head, passed(ProposerKind::Mtp), "{memory}");
        taken.push(started.0);
    }
    // The head is taken where it costs less than the shallowest draft.
    let cheaper = |kind| price(&(kind, 1)) < price(&(order[0].0, 1));
    for kind in [order[0].0, order[1].0, order[2].0, ProposerKind::None] {
        let expected = kind == order[0].0 || kind == ProposerKind::None || cheaper(kind);
        assert!(!expected || taken.contains(&kind), "{kind:?}: {taken:?}");
    }
    assert!(taken
        .iter()
        .any(|&kind| ![order[0].0, ProposerKind::None].contains(&kind)));

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::qwen4::block_draft::auto_gives_up_a_block_draft_for_the_head");
}
