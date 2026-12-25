//! Whether requests to the Glimmer 30B builds with streamed layers stay within their price, counted
//! by the driver. Admission counts the idle memory of the CUDA pool as available, so that memory is
//! part of what a request may take: the pool may grow by the price beyond what is in use after the
//! load. This reports the idle memory too. A margin here is a measurement and no bound.
//!
//! The rule was written before the run: in every case the pool holds at most the price and the
//! bytes of the prefixes that the request stored beyond what was in use before it. The cases of
//! every build, without and with its adapter, are a short and a long prompt and another long one
//! right after it, whose prefixes stay, all also with its draft. Without a draft there are also two
//! long prompts that run as one group and a prompt with an image. The BF16 build repeats the two
//! long prompts in [`RUNS`] processes, because one process does not show what varies between them.
use super::*;
use candle_quant_kernels::cuda_mempool::{device_memory, release_idle, MemPool};
use core_llm::adapter::glimmer::Projection;
use serde_json::json;

/// The longest prompt of the release proof. It takes three passes over the layers.
const LONG: usize = 17_161;
const DRAFTS: u32 = 3;
/// The first step after the prefill token has room for [`DRAFTS`] draft tokens, and so have later
/// ones.
const DRAFTED_ANSWER: u32 = 8;
/// The side of the square image: 40 x 40 tokens.
const IMAGE: u32 = 1120;
const SENTENCE: &str = "Describe how rain forms above a warm sea. ";
/// The prompt after another one shares no prefix with it.
const OTHER_SENTENCE: &str = "Explain why the tides follow the moon at night. ";

/// Requests that run alone or as one group. The prefixes of earlier ones stay for `second`.
struct Requests {
    reqs: Vec<TextLlmRequest>,
    second: bool,
}
const RANK: usize = 16;
const RUNS: usize = 16;

/// A publisher build: its name, the variables that name the snapshots of it and of its draft, and
/// the adapter fixture of its origin.
type Build = (&'static str, GlimmerMode, [&'static str; 3]);

const BF16: Build = (
    "native-bf16kv",
    GlimmerMode::Bf16,
    ["GLIMMER_BF16_DIR", "GLIMMER_BF16_DRAFT_DIR", "bf16"],
);
const INT4: Build = (
    "w4a16-q4kv",
    GlimmerMode::Int4 {
        activation: g::int4::Execution::W4A16,
        kv: g::source::Kv::Int4,
    },
    ["GLIMMER_INT4_DIR", "GLIMMER_INT4_DRAFT_DIR", "int4"],
);
const NVFP4: Build = (
    "mixed-nvfp4kv",
    GlimmerMode::Nvfp4 {
        kv: g::source::Kv::Nvfp4,
    },
    ["GLIMMER_NVFP4_DIR", "GLIMMER_NVFP4_DRAFT_DIR", "nvfp4"],
);

fn fixture(origin: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/glimmer/peft")
        .join(origin)
}

/// An adapter of rank `rank` for every projection of the BF16 build, as a trained one has. The
/// packed builds accept only their small fixtures.
fn whole_adapter(directory: &Path, rank: usize) {
    let config = std::fs::read(fixture("bf16").join("adapter_config.json")).unwrap();
    let mut config: Value = serde_json::from_slice(&config).unwrap();
    config["r"] = json!(rank);
    config["lora_alpha"] = json!(rank);
    config["rank_pattern"] = json!({});
    config["alpha_pattern"] = json!({});
    let suffixes = Projection::ALL.map(|projection| projection.peft_suffix().replace('.', r"\."));
    config["target_modules"] = json!(format!(
        r"model\.language_model\.layers\.[0-9]+\.(?:{})",
        suffixes.join("|")
    ));
    std::fs::write(directory.join("adapter_config.json"), config.to_string()).unwrap();
    let mut factors = std::collections::HashMap::new();
    for layer in 0..g::NUM_LAYERS {
        for projection in Projection::ALL {
            let (rows, columns) = projection.shape();
            for (factor, shape) in [("A", (rank, columns)), ("B", (rows, rank))] {
                let suffix = projection.peft_suffix();
                let key = format!(
                    "base_model.model.model.language_model.layers.{layer}.{suffix}.lora_{factor}.weight"
                );
                let values = Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
                factors.insert(key, values);
            }
        }
    }
    candle_core::safetensors::save(&factors, directory.join("adapter_model.safetensors")).unwrap();
}

/// The memory of the device after everything idle that can go has gone back to the driver.
fn reading(device: &Device) -> Value {
    assert!(release_idle(device));
    let memory = device_memory(device).unwrap();
    let (reserved, used) = memory.pool.unwrap();
    json!({"used_bytes": used, "reserved_bytes": reserved, "idle_bytes": reserved - used,
        "driver_free_bytes": memory.driver_free})
}

/// Run one case and compare the growth of the pool with its price.
fn judge(provider: &LlamaProvider, route: DecodeRoute, case: &Requests) -> Value {
    let reqs = &case.reqs[..];
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    let device = model.device();
    let first = &reqs[0];
    let prompt = g::Chat::for_request(first).unwrap();
    let prompt = prompt.encode(first, &provider.tokenizer).unwrap();
    let vision = provider.glimmer_workspace(&prompt, first).unwrap();
    assert_eq!(vision > 0, !prompt.media.is_empty());
    let tokens = prompt.ids.len();
    if !case.second {
        provider.clear_prefix_cache();
    }
    let earlier = provider.prefix_cache_resident_bytes();
    assert_eq!(earlier > 0, case.second, "the prefixes of another request");
    let before = reading(device);
    let evicted = provider.prefix_cache_stats().evicted;
    let pool = MemPool::device_current(0).unwrap();
    assert!(pool.reset_high_water());
    let started = std::time::Instant::now();
    let (outputs, seen) = crate::glimmer_witness::capture(|| match reqs {
        [req] => vec![provider.generate(req, &mut |_| {})],
        _ => provider.generate_batch(reqs, &mut |_, _| {}),
    });
    let seconds = started.elapsed().as_secs();
    let peak = pool.reserved_high().unwrap().max(pool.reserved().unwrap());
    let used = before["used_bytes"].as_u64().unwrap();
    let grew = peak
        .checked_sub(used)
        .expect("a peak below what was in use");
    let mut generated = Vec::new();
    let mut proposed = 0;
    for output in outputs {
        let output = output.unwrap();
        assert_eq!(output.usage.prompt_tokens as usize, tokens);
        generated.push(output.usage.generated_tokens);
        let decode = output.decode.unwrap();
        assert_eq!(decode.prefix_hit_tokens, 0);
        proposed += decode.proposed_tokens;
    }
    // The engine counts a draft token as proposed when a verification step takes it, so that step
    // had more than one token.
    if route.drafts() > 0 {
        assert!(seen.draft_forwards > 0, "the draft did not run");
        assert!(proposed >= u64::from(DRAFTS), "{proposed} drafts verified");
    }
    let price = if reqs.len() > 1 {
        assert_eq!(seen.batch.len(), reqs.len(), "not one group");
        batch_bytes(model, tokens, first.max_new_tokens, reqs.len(), vision).unwrap()
    } else {
        // Admission adds the prefixes that the request may store. Earlier ones are in use before it,
        // and none of them made room for these.
        let stored = provider.prefix_cache_resident_bytes().checked_sub(earlier);
        assert_eq!(provider.prefix_cache_stats().evicted, evicted);
        request_bytes(model, route, tokens, first.max_new_tokens, vision).unwrap()
            + stored.expect("an earlier prefix went")
    };
    json!({"requests": reqs.len(), "second": case.second, "earlier_prefix_bytes": earlier,
        "prompt_tokens": tokens, "generated_tokens": generated,
        "vision_bytes": vision, "draft_forwards": seen.draft_forwards,
        "proposed_tokens": proposed, "before": before, "after": reading(device),
        "price_bytes": price, "pool_growth_bytes": grew,
        "margin_bytes": price as i64 - grew as i64, "seconds": seconds})
}

/// Load a build and run its requests: only the two long ones if they are `repeated`.
fn measure(
    mode: GlimmerMode,
    target: &Path,
    draft: Option<&Path>,
    adapter: Option<&Path>,
    repeated: bool,
) -> Value {
    let started = std::time::Instant::now();
    let empty = {
        // Without CUDA graphs, as the load that follows.
        let _graphs = crate::decode::cuda_graphs_scope(Some(false));
        reading(&crate::device::select_glimmer_device().unwrap())
    };
    let mut spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(target));
    spec.layer_residency = core_llm::LayerResidency::Sequential;
    spec.offload_policy = core_llm::OffloadPolicy::Sequential;
    if let Some(draft) = draft {
        spec = spec.with_block_draft(draft.to_str().unwrap());
    }
    if let Some(adapter) = adapter {
        spec = spec.with_adapter(adapter.to_str().unwrap());
    }
    let provider = LlamaProvider::load_glimmer(&spec, mode).unwrap();
    assert_eq!(provider.block_draft.is_some(), draft.is_some());
    assert_eq!(provider.adapter_identity.is_some(), adapter.is_some());
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    assert!(model.is_sequential());
    let device = model.device().clone();
    let loaded = reading(&device);
    let (route, speculative) = if draft.is_some() {
        (
            DecodeRoute::Engine {
                proposer: ProposerKind::BlockDraft,
                drafts: DRAFTS,
            },
            core_llm::Speculative::proposer(SpeculativeProposer::BlockDraft, DRAFTS),
        )
    } else {
        (DecodeRoute::PLAIN_ENGINE, core_llm::Speculative::Off)
    };
    let asked = |sentence: &str, sentences: usize| TextLlmRequest {
        messages: vec![core_llm::Message::user(sentence.repeat(sentences))],
        sampling: core_llm::Sampling::greedy(),
        max_new_tokens: if draft.is_some() { DRAFTED_ANSWER } else { 2 },
        speculative: Some(speculative),
        ..Default::default()
    };
    // At least [`LONG`] tokens.
    let long = |sentence| {
        let tokens = |sentences| {
            let req = asked(sentence, sentences);
            let chat = g::Chat::for_request(&req).unwrap();
            chat.encode(&req, &provider.tokenizer).unwrap().ids.len()
        };
        let (some, more) = (tokens(100), tokens(200));
        asked(sentence, 100 + (LONG - some).div_ceil((more - some) / 100))
    };
    let first = |reqs| Requests {
        reqs,
        second: false,
    };
    let mut cases = vec![
        first(vec![asked(SENTENCE, 14)]),
        first(vec![long(SENTENCE)]),
        Requests {
            reqs: vec![long(OTHER_SENTENCE)],
            second: true,
        },
    ];
    if repeated {
        cases.remove(0);
    } else if draft.is_none() {
        // Requests of one length leave no padding in the price.
        cases.push(first(vec![long(SENTENCE); 2]));
        let mut image = asked(SENTENCE, 14);
        let pixels = (0..IMAGE * IMAGE * 3).map(|i| (i % 251) as u8).collect();
        let pixels = core_llm::ImageRef::new(IMAGE, IMAGE, pixels).unwrap();
        image.messages[0].content.push(Content::Image(pixels));
        cases.push(first(vec![image]));
    }
    let requests = cases.iter().map(|case| judge(&provider, route, case));
    let requests: Vec<_> = requests.collect();
    let result = json!({"before_load": empty, "after_load": loaded, "requests": requests,
        "seconds": started.elapsed().as_secs()});
    provider.synchronize_before_release().unwrap();
    drop(provider);
    // The frees of the model are on this stream.
    assert!(release_idle(&device));
    result
}

/// Measure every case of a build, without and with its draft and its adapter.
fn stays_within_its_price((name, mode, [target, draft, origin]): Build) {
    let folder = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let (target, draft) = (folder(target), folder(draft));
    let whole = tempfile::tempdir().unwrap();
    let adapter = match mode {
        GlimmerMode::Bf16 => {
            whole_adapter(whole.path(), RANK);
            whole.path().to_owned()
        }
        _ => fixture(origin),
    };
    let (mut failed, mut over) = (Vec::new(), Vec::new());
    for (drafted, adapted) in [(false, false), (true, false), (false, true), (true, true)] {
        let (draft, adapter) = (drafted.then_some(&*draft), adapted.then_some(&*adapter));
        let ran = std::panic::catch_unwind(|| measure(mode, &target, draft, adapter, false));
        let mut result = ran.unwrap_or_else(|panic| {
            failed.push((drafted, adapted));
            let text = panic.downcast_ref::<String>().cloned();
            json!({"error": text.unwrap_or_default()})
        });
        let requests = result["requests"].as_array().into_iter().flatten();
        for request in requests.filter(|r| r["margin_bytes"].as_i64().unwrap() < 0) {
            over.push((drafted, adapted, request.clone()));
        }
        result["build"] = name.into();
        result["draft"] = drafted.into();
        result["adapter"] = adapted.into();
        println!("\nGLIMMER_STREAMED_PRICE {result}");
    }
    assert!(failed.is_empty(), "no reading for {failed:?}");
    assert!(over.is_empty(), "the pool grew beyond the price: {over:?}");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_bf16_build_stays_within_its_price() {
    stays_within_its_price(BF16);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed_price::glimmer_streamed_bf16_build_stays_within_its_price");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_int4_build_stays_within_its_price() {
    stays_within_its_price(INT4);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed_price::glimmer_streamed_int4_build_stays_within_its_price");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_nvfp4_build_stays_within_its_price() {
    stays_within_its_price(NVFP4);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed_price::glimmer_streamed_nvfp4_build_stays_within_its_price");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_bf16_build_repeats_inside_its_price() {
    use super::streamed::repeats::{repeat, report, this_run};
    let Some((run, directory)) = this_run() else {
        repeat(RUNS, 2, tempfile::tempdir().unwrap().path());
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_PARENT_COMPLETED provider::glimmer::tests::streamed_price::glimmer_streamed_bf16_build_repeats_inside_its_price");
        return;
    };
    let (_, mode, [target, ..]) = BF16;
    let target = std::env::var_os(target).expect(target);
    let result = measure(mode, Path::new(&target), None, None, true);
    println!("\nGLIMMER_STREAMED_PRICE {result}");
    let requests = result["requests"].as_array().unwrap();
    let margins = requests.iter().map(|r| r["margin_bytes"].as_i64().unwrap());
    let margins: Vec<_> = ["long", "long-second"].into_iter().zip(margins).collect();
    report(run, &directory, &margins);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed_price::glimmer_streamed_bf16_build_repeats_inside_its_price#child={run}");
}
