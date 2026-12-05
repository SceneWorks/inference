//! A DFlash2 block draft for Qwen4 through the provider (SW-7381): the tiny draft of
//! `testdata/qwen4/tiny_dflash2`, with the fields and tensors of `RadixArk/Qwen4-35B-A3B-Dflash2`.

use core_llm::BlockDraftConfig;

use super::*;
use crate::models::dflash2::DFlash2Draft;

/// Attaches the draft as a load does. A draft that fits is kept as it is stored: a load quantizes it in
/// groups of 64 columns, and the tiny one has 32.
fn attach(provider: &mut LlamaProvider, draft: &Path) {
    provider.attach_draft(&LoadSpec::dense(draft.display().to_string()));
    let report = provider.load_report.draft.as_mut().unwrap();
    let narrow = "divisible by the quantization group size 64";
    if !report
        .refusal
        .as_ref()
        .is_some_and(|why| why.contains(narrow))
    {
        return;
    }
    report.refusal = None;
    provider.load_report.fallbacks.clear();
    let cfg = BlockDraftConfig::read(draft).unwrap();
    let mut weights = Weights::from_dir(draft).unwrap();
    let model = DFlash2Draft::from_weights(&mut weights, cfg, None).unwrap();
    let depths =
        provider.block_draft_capabilities(model.config().format, model.config().max_depth());
    provider.descriptor.capabilities.speculative.push(depths);
    provider.block_draft = Some(ResidentBlockDraft {
        model: crate::models::BlockDraft::DFlash2(model),
        shadow_head: None,
        report: core_llm::DecodeDraft {
            source: draft.display().to_string(),
            format: "dflash2".into(),
            precision: "bf16".into(),
        },
    });
}

fn block_draft(depth: u32) -> Speculative {
    Speculative::proposer(SpeculativeProposer::BlockDraft, depth)
}

/// The tiny draft with `edit` applied to its config.
fn changed_draft(edit: impl FnOnce(&mut serde_json::Value)) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let source = testdata().join("tiny_dflash2");
    let weights = "model.safetensors";
    std::fs::copy(source.join(weights), dir.path().join(weights)).unwrap();
    let mut config =
        serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    edit(&mut config);
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    dir
}

/// A random draft for [`snapshot_to_quantize`], whose width of 64 holds a quantization group.
fn wide_draft() -> tempfile::TempDir {
    let dir = changed_draft(|c| c["hidden_size"] = json!(64));
    let tensors =
        crate::models::dflash2::tests::tiny_tensors(&BlockDraftConfig::read(dir.path()).unwrap());
    let file = dir.path().join("model.safetensors");
    Array::save_safetensors(tensors.iter().map(|(k, v)| (k.as_str(), v)), None, file).unwrap();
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

/// The draft loads beside the model and its head, in q8 or q4, and is offered up to its block. One that does not fit is
/// refused by kind, and the model keeps what it had.
#[test]
fn a_qwen4_block_draft_loads_and_a_mismatched_one_is_refused() {
    let dir = snapshot();
    let (wide, draft) = (snapshot_to_quantize(false), wide_draft());
    for precision in [None, Some(Quantize::Q4)] {
        let mut provider = load(wide.path());
        let mut spec = LoadSpec::dense(draft.path().display().to_string());
        spec.draft_quantize = precision;
        provider.attach_draft(&spec);
        let report = provider.load_report().unwrap();
        let draft = report.draft.unwrap();
        assert!(draft.is_resident(), "{:?}", draft.refusal);
        assert_eq!(report.fallbacks, [""; 0]);
        let caps = &provider.descriptor().capabilities;
        let drafts = caps.proposer(SpeculativeProposer::BlockDraft).unwrap();
        assert_eq!(drafts.max_depth, 7);
        assert!(caps.proposer(SpeculativeProposer::Mtp).is_some());
        assert!(provider.block_draft.as_ref().unwrap().model.causal());
    }
    for (kind, draft) in mismatched_drafts() {
        let mut provider = load(dir.path());
        attach(&mut provider, draft.path());
        let report = provider.load_report().unwrap();
        let why = report.draft.unwrap().refusal.unwrap();
        assert!(why.starts_with(&format!("block draft: {kind}:")), "{why}");
        assert_eq!(report.fallbacks, [why]);
        let caps = &provider.descriptor().capabilities;
        assert!(provider.block_draft.is_none());
        assert!(caps.proposer(SpeculativeProposer::BlockDraft).is_none());
        assert!(caps.proposer(SpeculativeProposer::Mtp).is_some());
    }
}

/// `auto` looks the draft up by the model's own tier, prepared or quantized at load, though a tier's
/// embedding and LM head always have 8 bits.
#[test]
fn a_qwen4_tier_is_the_one_auto_looks_the_draft_up_by() {
    use core_llm::ResidentQuantization as R;
    let (source, draft) = (snapshot_to_quantize(false), wide_draft());
    let out = tempfile::tempdir().unwrap();
    let key = |dir: &Path, quantize| {
        let mut spec = LoadSpec::dense(dir.display().to_string());
        spec.quantize = quantize;
        let mut provider = LlamaProvider::load(&spec).unwrap();
        attach(&mut provider, draft.path());
        provider.auto_block_draft_key()
    };
    let expected = |resident| Some((core_llm::BlockDraftFormat::DFlash2, resident));
    assert_eq!(key(source.path(), None), expected(R::Dense));
    // The blocks in the configs of SceneWorks/qwen4-35b-a3b-heretic-mlx.
    let q4 = json!({
        "group_size": 64, "bits": 4,
        "language_model.lm_head": {"group_size": 64, "bits": 8},
        "language_model.model.embed_tokens": {"group_size": 64, "bits": 8},
    });
    let q8 = json!({"group_size": 64, "bits": 8});
    for (quantize, resident, block) in [
        (Quantize::Q4, R::Bits(4), q4),
        (Quantize::Q8, R::Bits(8), q8),
    ] {
        let out = out.path().join(format!("{quantize:?}"));
        prepare(source.path(), &out, quantize);
        let config = std::fs::read(out.join("config.json")).unwrap();
        let config: serde_json::Value = serde_json::from_slice(&config).unwrap();
        assert_eq!(config["quantization"], block);
        assert_eq!(
            tier_shapes(&published_config(), quantize).1["quantization"],
            block
        );
        assert_eq!(key(&out, None), expected(resident));
        assert_eq!(key(source.path(), Some(quantize)), expected(resident));
    }
}

/// A request that drafts with the block draft pays for the draft's own memory, and for the prompt's
/// rows a second time, because a long prompt's pieces are joined.
#[test]
fn a_block_draft_route_pays_for_the_prompts_joined_rows() {
    let dir = snapshot();
    let mut provider = load(dir.path());
    attach(&mut provider, &testdata().join("tiny_dflash2"));
    let cfg = provider.block_draft.as_ref().unwrap().model.config();
    let element = provider.model.memory_geometry().element_bytes;
    for (prompt, new) in [(5, 16), (100_000, 8_192)] {
        let price = |route| {
            provider
                .speculative_request_bytes(route, None, prompt, new, 0)
                .unwrap()
        };
        // Three layers' rows of 32, of at most the 19 tokens the draft sees.
        let joined = prompt.min(19) as u64 * 3 * 32 * element;
        let own = cfg.request_bytes(prompt, new, 7, element).unwrap();
        assert_eq!(
            price(SpeculativeRoute::BlockDraft { width: 7 })
                - price(SpeculativeRoute::PromptLookup { width: 7 }),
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

fn in_bf16(tensor: &Array, change: impl FnOnce(&Array) -> Array) -> Array {
    let changed = change(&tensor.as_dtype(Dtype::Float32).unwrap());
    changed.as_dtype(Dtype::Bfloat16).unwrap()
}

/// A [`snapshot`] with an attention budget of `budget` whose model prefers a few tokens, and whose
/// embeddings and output head make the draft, which uses both, prefer them too: the random draft alone
/// is right by chance only.
pub(crate) fn snapshot_a_draft_agrees_with(budget: usize) -> tempfile::TempDir {
    let dir = snapshot_with(|tensors| {
        let mut add_to = |name: &str, strength: &dyn Fn(usize) -> f32| {
            let added: Vec<f32> = (0..256 * 32)
                .map(|i| strength(i / 32) * if i % 2 == 0 { 0.25 } else { -0.25 })
                .collect();
            let added = Array::from_slice(&added, &[256, 32]);
            let table = tensors.get_mut(name).unwrap();
            *table = in_bf16(table, |table| mlx_rs::ops::add(table, &added).unwrap());
        };
        add_to("model.language_model.embed_tokens.weight", &|_| 4.0);
        add_to("lm_head.weight", &|id| match id {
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
pub(crate) fn draft_that_agrees() -> tempfile::TempDir {
    let dir = changed_draft(|_| ());
    let file = dir.path().join("model.safetensors");
    let mut tensors = Array::load_safetensors(&file).unwrap();
    mlx_rs::transforms::eval(tensors.values()).unwrap();
    for (name, tensor) in tensors.iter_mut() {
        if ["o_proj.weight", "down_proj.weight", "codebook"]
            .iter()
            .any(|end| name.ends_with(end))
        {
            *tensor = in_bf16(tensor, |t| {
                mlx_rs::ops::multiply(t, Array::from_f32(0.1)).unwrap()
            });
        }
    }
    mlx_rs::transforms::eval(tensors.values()).unwrap();
    Array::save_safetensors(tensors.iter().map(|(k, v)| (k.as_str(), v)), None, file).unwrap();
    dir
}

/// Greedy replies are the plain ones token for token when the block draft proposes, for every kind of
/// request, below the attention budget and above it, and when `auto` chooses. A tree of drafts runs as
/// the linear draft it holds. After a refused draft the request still completes, names why, and decodes
/// plainly, and `auto` runs the model's own head.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn block_draft_requests_give_the_plain_reply() {
    fp32_on_cpu(|| {
        let mut kinds = kinds();
        let video = TextLlmRequest {
            max_new_tokens: 64,
            ..Requests::open().request("video")
        };
        kinds.push(("video".into(), video));
        for (budget, agrees) in [(12, false), (12, true), (2048, false), (2048, true)] {
            let (dir, draft) = match agrees {
                true => (snapshot_a_draft_agrees_with(budget), draft_that_agrees()),
                false => (snapshot_with_budget(budget, false), changed_draft(|_| ())),
            };
            let mut provider = load(dir.path());
            attach(&mut provider, draft.path());
            let mut counts = (0, 0);
            for (name, request) in &kinds {
                let fresh = |request: &TextLlmRequest| {
                    provider.clear_prefix_cache();
                    run(&provider, request)
                };
                let (plain, expected) = fresh(&asking(request, Speculative::Off));
                for depth in [1, 3, 7] {
                    let (out, ids) = fresh(&asking(request, block_draft(depth)));
                    let report = out.decode.unwrap();
                    assert_eq!(ids, expected, "{budget}, {agrees}, {name}, {depth}");
                    assert_eq!(out.text, plain.text);
                    assert_eq!(report.fallbacks, [""; 0]);
                    assert_eq!(report.proposer, ProposerKind::BlockDraft, "{name}");
                    assert!(report.proposed_tokens > 0, "{name}");
                    counts.0 += report.accepted_tokens;
                    counts.1 += report.proposed_tokens;
                }
                let (out, ids) = fresh(&asking(request, Speculative::Auto));
                assert_eq!(ids, expected, "{budget}, {agrees}, {name}, auto");
                let report = out.decode.unwrap();
                assert_eq!(report.proposer, auto_runs(&provider), "{name}");
            }
            println!("{budget}, {agrees}: {} of {} accepted", counts.0, counts.1);
            assert!(!agrees || counts.0 * 5 > counts.1);

            let mut tree = asking(&kinds[0].1, Speculative::Off);
            let expected = run(&provider, &tree).1;
            tree.speculative = Some(block_draft(3));
            tree.speculative_verify = core_llm::SpeculativeVerify::Tree { max_rows: 8 };
            let (out, ids) = run(&provider, &tree);
            let report = out.decode.unwrap();
            assert_eq!(ids, expected);
            assert_eq!(report.proposer, ProposerKind::BlockDraft);
            let why = core_llm::speculative::tree::TREE_VERIFY_NOT_ADVERTISED;
            assert_eq!(report.fallbacks, [format!("speculative: {why}")]);
        }

        let dir = snapshot();
        let mut provider = load(dir.path());
        let (_, draft) = mismatched_drafts().swap_remove(0);
        attach(&mut provider, draft.path());
        let loaded = provider.load_report().unwrap().fallbacks;
        assert!(
            loaded[0].starts_with("block draft: target_layers:"),
            "{loaded:?}"
        );
        let request = text_request("a question of several words");
        let (_, expected) = run(&provider, &asking(&request, Speculative::Off));
        let (out, ids) = run(&provider, &asking(&request, block_draft(3)));
        let report = out.decode.unwrap();
        assert_eq!(ids, expected);
        assert_eq!(report.proposer, ProposerKind::None);
        assert!(
            report.fallbacks.len() == 1 && report.fallbacks[0].contains("block_draft"),
            "{:?}",
            report.fallbacks
        );
        let (out, ids) = run(&provider, &asking(&request, Speculative::Auto));
        assert_eq!(ids, expected);
        assert_eq!(out.decode.unwrap().proposer, ProposerKind::Mtp);
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::block_draft::block_draft_requests_give_the_plain_reply");
    });
}

/// The second turn of a conversation continues from what the first one left, in the model and in the
/// draft, and replies and drafts as a cold run does. With an image in the first turn, the cache keeps
/// the text before it.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_second_turn_continues_the_draft() {
    let Content::Image(image) = Requests::open().request("image").messages[0].content[1].clone()
    else {
        unreachable!()
    };
    fp32_on_cpu(|| {
        for budget in [12, 2048] {
            let dir = snapshot_a_draft_agrees_with(budget);
            let draft = draft_that_agrees();
            for with_image in [false, true] {
                let mut places = std::collections::BTreeSet::new();
                for extra in 0..4 {
                    let mut provider = load(dir.path());
                    attach(&mut provider, draft.path());
                    let asked = "Find the first one of them. ".to_string() + &"x".repeat(extra);
                    let mut first = asking(&text_request(&asked), block_draft(7));
                    if with_image {
                        first.messages[0].content.extend([
                            Content::Image(image.clone()),
                            Content::Text("What is it?".into()),
                        ]);
                    }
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
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::block_draft::a_second_turn_continues_the_draft");
    });
}

/// The draft embeds its block and scores it with the model's own tables, whatever these are stored as:
/// on every prepared tier it drafts, and the reply is the plain one.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_block_draft_runs_on_every_tier() {
    fp32_on_cpu(|| {
        let source = snapshot_to_quantize(false);
        let out = tempfile::tempdir().unwrap();
        let mut tiers = vec![source.path().to_path_buf()];
        for quantize in [Quantize::Q8, Quantize::Q4] {
            let out = out.path().join(format!("{quantize:?}"));
            prepare(source.path(), &out, quantize);
            tiers.push(out);
        }
        let draft = wide_draft();
        for dir in tiers {
            let mut provider = load(&dir);
            attach(&mut provider, draft.path());
            // A dense tier drafts at the depth measured fastest for Qwen4 on MLX.
            if provider.model.resident_quantization() == core_llm::ResidentQuantization::Dense {
                let capabilities = &provider.descriptor().capabilities;
                let block = capabilities
                    .proposer(SpeculativeProposer::BlockDraft)
                    .unwrap();
                assert_eq!(block.recommended_depth, 2, "{}", dir.display());
            }
            let request = text_request("a question of several words");
            let (_, expected) = run(&provider, &asking(&request, Speculative::Off));
            provider.clear_prefix_cache();
            let (reply, ids) = run(&provider, &asking(&request, block_draft(7)));
            let report = reply.decode.unwrap();
            assert_eq!(ids, expected, "{}", dir.display());
            assert_eq!(report.proposer, ProposerKind::BlockDraft);
            assert_eq!(report.fallbacks, [""; 0]);
            assert!(report.proposed_tokens > 0);
            provider.clear_prefix_cache();
            let (reply, ids) = run(&provider, &asking(&request, Speculative::Auto));
            let report = reply.decode.unwrap();
            assert_eq!(ids, expected, "{}", dir.display());
            assert_eq!(report.proposer, auto_runs(&provider), "{}", dir.display());
        }
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::block_draft::a_block_draft_runs_on_every_tier");
    });
}

/// `auto` on a tier where the draft was measured faster drafts with it as deep as the request has
/// memory for. Without room for it the request drafts with the head, then from the prompt, then
/// decodes plainly, and names what it went without.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn auto_gives_up_a_block_draft_for_the_head() {
    fp32_on_cpu(|| {
        let (source, draft) = (snapshot_to_quantize(false), wide_draft());
        let out = tempfile::tempdir().unwrap();
        let out = out.path().join("q4");
        prepare(source.path(), &out, Quantize::Q4);
        let mut provider = load(&out);
        attach(&mut provider, draft.path());
        assert!(provider.auto_prefers_block_draft());
        let mut request = text_request(&"abcde ".repeat(100));
        request.max_new_tokens = 200;
        let prompt = provider.render_prompt(&request, &request.messages);
        let prompt = prompt.unwrap().1.len();
        let price = |&(proposer, depth): &(ProposerKind, u32)| {
            let width = depth as usize;
            let route = match proposer {
                ProposerKind::BlockDraft => SpeculativeRoute::BlockDraft { width },
                ProposerKind::Mtp => SpeculativeRoute::Mtp { width },
                ProposerKind::PromptLookup => SpeculativeRoute::PromptLookup { width },
                _ => SpeculativeRoute::Plain,
            };
            let bytes = provider.speculative_request_bytes(route, None, prompt, 200, 0);
            bytes.unwrap()
        };
        let capabilities = &provider.descriptor().capabilities;
        let order = [
            (ProposerKind::BlockDraft, SpeculativeProposer::BlockDraft),
            (ProposerKind::Mtp, SpeculativeProposer::Mtp),
            (
                ProposerKind::PromptLookup,
                SpeculativeProposer::PromptLookup,
            ),
        ];
        let mut choices = Vec::new();
        for (kind, proposer) in order {
            let mut depth = capabilities.proposer(proposer).unwrap().recommended_depth;
            while depth > 0 {
                choices.push((kind, depth));
                depth /= 2;
            }
        }
        choices.push((ProposerKind::None, 0));
        let expected = run(&provider, &asking(&request, Speculative::Off)).1;
        let mut taken = Vec::new();
        let memories = choices
            .iter()
            .flat_map(|choice| [price(choice), price(choice) - 1]);
        for memory in memories.filter(|&memory| memory >= price(&(ProposerKind::None, 0))) {
            provider.clear_prefix_cache();
            let (out, ids) = {
                let _memory = super::super::tests::MemoryOverride::set(memory);
                run(&provider, &asking(&request, Speculative::Auto))
            };
            assert_eq!(ids, expected, "{memory}");
            let report = out.decode.unwrap();
            let adaptive = report.adaptive_speculative.unwrap();
            let started = (adaptive.initial_proposer, adaptive.initial_depth);
            let fits = choices.iter().find(|&choice| price(choice) <= memory);
            assert_eq!(Some(&started), fits, "{memory}: {:?}", report.fallbacks);
            let named = |why: &str| report.fallbacks.iter().any(|name| name == why);
            let place = |kind| {
                order
                    .iter()
                    .position(|o| o.0 == kind)
                    .unwrap_or(order.len())
            };
            let passed = |kind| place(kind) < place(started.0);
            let draft = named(core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED);
            assert_eq!(draft, passed(ProposerKind::BlockDraft), "{memory}");
            let head = named(core_llm::MTP_NOT_ADMITTED);
            assert_eq!(head, passed(ProposerKind::Mtp), "{memory}");
            taken.push(started.0);
        }
        // The head is taken where it costs less than the shallowest draft.
        let cheaper = |kind| price(&(kind, 1)) < price(&(ProposerKind::BlockDraft, 1));
        for (kind, _) in order {
            let expected = kind == ProposerKind::BlockDraft || cheaper(kind);
            assert!(!expected || taken.contains(&kind), "{kind:?}: {taken:?}");
        }
        assert!(taken.contains(&ProposerKind::None), "{taken:?}");
        let fell_back = [ProposerKind::Mtp, ProposerKind::PromptLookup];
        assert!(
            taken.iter().any(|kind| fell_back.contains(kind)),
            "{taken:?}"
        );
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::block_draft::auto_gives_up_a_block_draft_for_the_head");
    });
}

/// The precision a request runs in by default, on the device it runs on.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_drafts_with_a_block_draft() {
    let dir = snapshot_a_draft_agrees_with(12);
    let draft = draft_that_agrees();
    let mut provider = load(dir.path());
    attach(&mut provider, draft.path());
    for (name, request) in kinds() {
        let (out, ids) = run(&provider, &asking(&request, block_draft(7)));
        let report = out.decode.unwrap();
        println!(
            "{name}: {} of {}",
            report.accepted_tokens, report.proposed_tokens
        );
        assert!(!ids.is_empty());
        assert_eq!(report.proposer, ProposerKind::BlockDraft, "{name}");
        assert!(report.accepted_tokens > 0, "{name}");
    }
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::block_draft::metal_drafts_with_a_block_draft");
}
