//! Whether requests to the Glimmer 30B builds with streamed layers stay within their price, counted
//! by the driver. Admission compares the price with what the driver has after the pool has handed back
//! the idle memory that it can, so the pool may take the price from the driver. A margin here is a
//! measurement and no bound. `margin_with_idle_bytes` counts the idle memory that was left as taken
//! by the request, as admission did before.
//!
//! The rule was written before the run: in every case the pool takes at most the price from the
//! driver. The price is the one that admission used, with the prefixes that the request may store.
//! The cases of every build, without and with its adapter, are a short and a long prompt and another
//! long one right after it, whose prefixes stay, all also with its draft. Without a draft there are
//! also two long prompts that run as one group and a prompt with an image. Another proof answers more
//! long prompts than the prefix cache has room for, and one more two at the same time. What an evicted
//! prefix gives back to the driver before a request is no longer held before it, and two requests may
//! take the sum of their prices.
use super::streamed::stored::places;
use super::*;
use crate::primitives::kv_cache::interrupt;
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
/// The prompts after another one share no prefix with it.
const OTHER_SENTENCES: [&str; 4] = [
    "Explain why the tides follow the moon at night. ",
    "List what a baker needs for a loaf of rye bread. ",
    "Compare how owls and bats find their food in the dark. ",
    "Tell how a clock keeps time with a swinging weight. ",
];

/// Requests that run alone or as one group. The prefixes of earlier ones stay for `second`.
struct Requests {
    reqs: Vec<TextLlmRequest>,
    second: bool,
    /// Whether the device has too little memory for it at first. It may then give up its snapshot.
    short: bool,
}
const RANK: usize = 16;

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

/// The snapshot that a variable names.
fn folder(name: &str) -> std::path::PathBuf {
    std::env::var_os(name).expect(name).into()
}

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

/// What the pool held during one or more requests.
struct Window {
    before: Value,
    /// What the pool held before, and what of it was in use.
    held: (u64, u64),
    reserved_peak: u64,
    live_peak: u64,
    seconds: u64,
}

fn window<T>(device: &Device, run: impl FnOnce() -> T) -> (T, Window) {
    let before = reading(device);
    let pool = MemPool::device_current(0).unwrap();
    assert!(pool.reset_high_water());
    let started = std::time::Instant::now();
    let out = run();
    let bytes = |name: &str| before[name].as_u64().unwrap();
    let window = Window {
        held: (bytes("reserved_bytes"), bytes("used_bytes")),
        before,
        reserved_peak: pool.reserved_high().unwrap().max(pool.reserved().unwrap()),
        live_peak: pool.used_high().unwrap(),
        seconds: started.elapsed().as_secs(),
    };
    (out, window)
}

impl Window {
    /// Compare what the pool took from the driver with the `price` of what ran. The pool held `held`
    /// after the evictions for it, given as in [`Window::held`].
    fn against(&self, price: u64, held: (u64, u64), device: &Device) -> Value {
        let (reserved, used) = held;
        let grew = |from| self.reserved_peak.checked_sub(from).expect("a peak below");
        let margin = |from| price as i64 - grew(from) as i64;
        json!({"before": self.before, "after": reading(device),
            "held_at_admission_bytes": reserved, "idle_at_admission_bytes": reserved - used,
            "price_bytes": price, "pool_growth_bytes": grew(reserved),
            "new_blocks": grew(reserved) as f64 / f64::from(32 << 20),
            "live_peak_bytes": self.live_peak - used, "margin_bytes": margin(reserved),
            "margin_with_idle_bytes": margin(used), "seconds": self.seconds})
    }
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
    let evicted = provider.prefix_cache_stats().evicted;
    let ((outputs, seen), window) = window(device, || {
        crate::glimmer_witness::capture(|| match reqs {
            [req] => vec![provider.generate(req, &mut |_| {})],
            _ => provider.generate_batch(reqs, &mut |_, _| {}),
        })
    });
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
    if reqs.len() > 1 {
        assert_eq!(seen.batch.len(), reqs.len(), "not one group");
    }
    // Whatever was evicted made room for the admission of the request.
    let evicted = provider.prefix_cache_stats().evicted - evicted;
    // A group evicts and stores nothing.
    let alone = reqs.len() == 1;
    // The last reading is the one that admitted the request. It leaves out what is idle.
    let (available, memory) = *seen.readings.last().unwrap();
    let (reserved, used) = memory.pool.unwrap();
    assert_eq!(available, memory.driver_free);
    assert_eq!(available + (reserved - used), memory.usable);
    let (kept, held) = if alone {
        (seen.earlier, (reserved, used))
    } else {
        (earlier, window.held)
    };
    assert_eq!(evicted > 0, kept < earlier);
    let stored = provider.prefix_cache_resident_bytes() - kept;
    if !case.short {
        assert_eq!(stored > 0, alone);
    }
    // The very price that admission compared with the free memory.
    let price = seen.admitted.expect("admitted without a price");
    let mut result = window.against(price, held, device);
    let about = json!({"requests": reqs.len(), "second": case.second,
        "earlier_prefix_bytes": earlier, "evicted_bytes": earlier - kept,
        "stored_prefix_bytes": stored,
        "stored": places(&seen.stored), "prompt_tokens": tokens, "generated_tokens": generated,
        "vision_bytes": vision, "draft_forwards": seen.draft_forwards,
        "proposed_tokens": proposed});
    let about = about.as_object().unwrap().clone();
    result.as_object_mut().unwrap().extend(about);
    result
}

/// The memory of the device before any load.
fn empty() -> Value {
    // Without CUDA graphs, as the load that follows.
    let _graphs = crate::decode::cuda_graphs_scope(Some(false));
    reading(&crate::device::select_glimmer_device().unwrap())
}

fn load(
    mode: GlimmerMode,
    target: &Path,
    draft: Option<&Path>,
    adapter: Option<&Path>,
) -> LlamaProvider {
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
    provider
}

fn device_of(provider: &LlamaProvider) -> Device {
    provider.model.device().clone()
}

fn route(drafted: bool) -> (DecodeRoute, core_llm::Speculative) {
    if !drafted {
        return (DecodeRoute::PLAIN_ENGINE, core_llm::Speculative::Off);
    }
    let engine = DecodeRoute::Engine {
        proposer: ProposerKind::BlockDraft,
        drafts: DRAFTS,
    };
    let proposer = SpeculativeProposer::BlockDraft;
    (engine, core_llm::Speculative::proposer(proposer, DRAFTS))
}

fn asked(sentence: &str, sentences: usize, drafted: bool) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![core_llm::Message::user(sentence.repeat(sentences))],
        sampling: core_llm::Sampling::greedy(),
        max_new_tokens: if drafted { DRAFTED_ANSWER } else { 2 },
        speculative: Some(route(drafted).1),
        ..Default::default()
    }
}

/// A prompt of at least [`LONG`] tokens.
fn long(provider: &LlamaProvider, sentence: &str, drafted: bool) -> TextLlmRequest {
    let tokens = |sentences| {
        let req = asked(sentence, sentences, drafted);
        let chat = g::Chat::for_request(&req).unwrap();
        chat.encode(&req, &provider.tokenizer).unwrap().ids.len()
    };
    let (some, more) = (tokens(100), tokens(200));
    let sentences = 100 + (LONG - some).div_ceil((more - some) / 100);
    asked(sentence, sentences, drafted)
}

/// Release a build. The frees of the model are on its stream.
fn release(provider: LlamaProvider) {
    let device = device_of(&provider);
    provider.synchronize_before_release().unwrap();
    drop(provider);
    assert!(release_idle(&device));
}

/// Load a build and run its requests.
fn measure(
    mode: GlimmerMode,
    target: &Path,
    draft: Option<&Path>,
    adapter: Option<&Path>,
) -> Value {
    let started = std::time::Instant::now();
    let empty = empty();
    let provider = load(mode, target, draft, adapter);
    let loaded = reading(&device_of(&provider));
    let drafted = draft.is_some();
    let first = |reqs| Requests {
        reqs,
        second: false,
        short: false,
    };
    let mut cases = vec![
        first(vec![asked(SENTENCE, 14, drafted)]),
        first(vec![long(&provider, SENTENCE, drafted)]),
        Requests {
            reqs: vec![long(&provider, OTHER_SENTENCES[0], drafted)],
            second: true,
            short: false,
        },
    ];
    if !drafted {
        // Requests of one length leave no padding in the price.
        cases.push(first(vec![long(&provider, SENTENCE, drafted); 2]));
        let mut image = asked(SENTENCE, 14, drafted);
        let pixels = (0..IMAGE * IMAGE * 3).map(|i| (i % 251) as u8).collect();
        let pixels = core_llm::ImageRef::new(IMAGE, IMAGE, pixels).unwrap();
        image.messages[0].content.push(Content::Image(pixels));
        cases.push(first(vec![image]));
    }
    let route = route(drafted).0;
    let requests = cases.iter().map(|case| judge(&provider, route, case));
    let requests: Vec<_> = requests.collect();
    let result = json!({"before_load": empty, "after_load": loaded, "requests": requests,
        "seconds": started.elapsed().as_secs()});
    release(provider);
    result
}

/// Load a build and answer four long prompts after each other. The prefix cache has room for the
/// prefixes of three of the BF16 build, so there the last prompt evicts the first.
fn keep_prefixes(
    (name, mode, [target, draft, origin]): Build,
    drafted: bool,
    adapted: bool,
) -> Vec<Value> {
    let adapter = adapted.then(|| fixture(origin));
    let draft = drafted.then(|| folder(draft));
    let provider = load(mode, &folder(target), draft.as_deref(), adapter.as_deref());
    let sentences = [SENTENCE].into_iter().chain(OTHER_SENTENCES).take(4);
    let results = sentences.enumerate().map(|(nth, sentence)| {
        let case = Requests {
            reqs: vec![long(&provider, sentence, drafted)],
            second: nth > 0,
            short: false,
        };
        let mut result = judge(&provider, route(drafted).0, &case);
        result["build"] = name.into();
        result["prompt"] = nth.into();
        result["draft"] = drafted.into();
        result["adapter"] = adapted.into();
        println!("\nGLIMMER_STREAMED_STORED {result}");
        result
    });
    let results: Vec<_> = results.collect();
    if adapted {
        starts_short(&provider, drafted, results.last().unwrap());
    }
    release(provider);
    results
}

/// Answer another prompt on a card so small that the driver has a block less than the request needs
/// without storing its prefix. `last` is the result of the prompt before it, which has about the same
/// price. The request has to evict, and then stays within the card.
fn starts_short(provider: &LlamaProvider, drafted: bool, last: &Value) {
    let bytes = |name: &str| last[name].as_u64().unwrap();
    let required = bytes("price_bytes") - bytes("stored_prefix_bytes");
    let held = reading(&device_of(provider))["reserved_bytes"]
        .as_u64()
        .unwrap();
    let card = held + required - (32 << 20);
    let case = Requests {
        reqs: vec![long(provider, OTHER_SENTENCES[3], drafted)],
        second: true,
        short: true,
    };
    let result = with_small_card(card, || judge(provider, route(drafted).0, &case));
    let bytes = |name: &str| result[name].as_u64().unwrap();
    let peak = bytes("held_at_admission_bytes") + bytes("pool_growth_bytes");
    let line = json!({"card_bytes": card, "pool_peak_bytes": peak, "request": result});
    println!("\nGLIMMER_STREAMED_SHORT {line}");
    assert!(bytes("evicted_bytes") > 0, "nothing was evicted");
    assert!(peak <= card, "more than the card has");
}

/// How long each of two threads may take for a load, or for a request. Alone, one request with a long
/// prompt takes two minutes.
const STEP: std::time::Duration = std::time::Duration::from_secs(900);

/// What the thread of one load tells the test.
enum Told {
    Reached(&'static str),
    /// The device of a load that has answered its first prompt.
    Ready(Device),
    /// The price of the second request and the prefixes that it stored.
    Answered(u64, Value),
    /// The end of the thread: whether it did all of its work.
    Ended(bool),
}

/// Load the BF16 build and answer two prompts, the second one when `wait` says so and at the same
/// time as the other thread. Keep the model until `wait` says that everything has been read.
fn one_of_two(
    [first, second]: [&str; 2],
    both: std::sync::Arc<std::sync::Barrier>,
    tell: &std::sync::Arc<dyn Fn(Told) + Send + Sync>,
    wait: &std::sync::mpsc::Receiver<()>,
) {
    crate::decode::graph::share_cuda_test_lock();
    tell(Told::Reached("the load"));
    let provider = load(BF16.1, &folder(BF16.2[0]), None, None);
    let [first, second] = [first, second].map(|sentence| long(&provider, sentence, false));
    tell(Told::Reached("the first request"));
    provider.generate(&first, &mut |_| {}).unwrap();
    tell(Told::Ready(device_of(&provider)));
    wait.recv().unwrap();
    tell(Told::Reached("the second request"));
    // Both write their first K/V together, so neither prefill ends before the other has begun.
    let mut met = false;
    let told = tell.clone();
    let meet = move || {
        if !std::mem::replace(&mut met, true) {
            both.wait();
            told(Told::Reached(MET));
        }
        Ok(())
    };
    let run = || provider.generate(&second, &mut |_| {}).unwrap();
    let (_, seen) = crate::glimmer_witness::capture(|| interrupt::writes(meet, run));
    assert_eq!(provider.prefix_cache_stats().evicted, 0);
    let stored = places(&seen.stored);
    tell(Told::Answered(seen.admitted.unwrap(), stored));
    wait.recv().unwrap();
    release(provider);
}

/// The step in which both threads are in their second prefill.
const MET: &str = "the K/V of the second request beside the other thread";

/// Two loads of the BF16 build, each beside the prefix of a first long prompt, answer another one at
/// the same time. Each has a thread of its own, because the type of a provider allows no other
/// thread to use it: requests to one provider cannot overlap.
///
/// A thread that fails or hangs fails the test: nothing here waits for a thread without a limit.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_two_streamed_loads_stay_within_the_sum_of_their_prices() {
    use std::sync::mpsc::channel;
    // The threads open their devices under the lock of this one.
    crate::decode::graph::hold_cuda_test_lock();
    let (tell, told) = channel();
    let both = std::sync::Arc::new(std::sync::Barrier::new(2));
    let [a, b, c, ..] = OTHER_SENTENCES;
    let threads = [[SENTENCE, a], [b, c]].into_iter().enumerate();
    let threads = threads.map(|(nth, sentences)| {
        let (go, wait) = channel::<()>();
        let (tell, both) = (tell.clone(), both.clone());
        std::thread::spawn(move || {
            // The test may have failed and gone.
            let tell = move |what| drop(tell.send((nth, what)));
            let tell: std::sync::Arc<dyn Fn(Told) + Send + Sync> = std::sync::Arc::new(tell);
            let run = || one_of_two(sentences, both, &tell, &wait);
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
            tell(Told::Ended(ran.is_ok()));
        });
        go
    });
    let threads: Vec<_> = threads.collect();
    let mut at = ["the start"; 2];
    // The next message of a thread that is more than a step.
    let mut next = || loop {
        match told.recv_timeout(STEP) {
            Ok((nth, Told::Reached(step))) => {
                println!("\nGLIMMER_TWO_LOADS thread {nth} is at {step}");
                at[nth] = step;
            }
            Ok((nth, Told::Ended(false))) => panic!("thread {nth} failed; they were at {at:?}"),
            Ok((_, message)) => return (message, at),
            Err(_) => panic!("no news for {STEP:?}; the threads are at {at:?}"),
        }
    };
    let mut ready = || match next() {
        (Told::Ready(device), _) => device,
        _ => panic!("a thread is ahead"),
    };
    let (device, _) = (ready(), ready());
    let go = || threads.iter().for_each(|go| go.send(()).unwrap());
    let ((ran, at), window) = window(&device, || {
        go();
        let mut answered = || match next() {
            (Told::Answered(price, stored), at) => ((price, stored), at),
            _ => panic!("a thread is ahead"),
        };
        let (first, _) = answered();
        let (second, at) = answered();
        ([first, second], at)
    });
    assert_eq!(at, [MET; 2], "the requests did not overlap");
    let price = ran.iter().map(|(price, ..)| price).sum();
    let mut result = window.against(price, window.held, &device);
    result["stored"] = ran.into_iter().map(|(.., stored)| stored).collect();
    println!("\nGLIMMER_STREAMED_STORED {result}");
    go();
    for _ in 0..2 {
        assert!(matches!(next().0, Told::Ended(true)));
    }
    assert!(result["margin_bytes"].as_i64().unwrap() >= 0, "{result}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed_price::glimmer_two_streamed_loads_stay_within_the_sum_of_their_prices");
}

/// Measure every case of a build, without and with its draft and its adapter.
fn stays_within_its_price((name, mode, [target, draft, origin]): Build) {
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
        let ran = std::panic::catch_unwind(|| measure(mode, &target, draft, adapter));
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
    assert!(
        over.is_empty(),
        "the pool took more than the price: {over:?}"
    );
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
fn glimmer_streamed_builds_beside_stored_prefixes_stay_within_their_price() {
    let mut results = keep_prefixes(BF16, false, false);
    assert!(results
        .iter()
        .any(|r| r["evicted_bytes"].as_u64() > Some(0)));
    results.extend(keep_prefixes(BF16, true, false));
    results.extend(keep_prefixes(INT4, true, true));
    let over = |result: &&Value| result["margin_bytes"].as_i64().unwrap() < 0;
    let over: Vec<_> = results.iter().filter(over).collect();
    assert!(
        over.is_empty(),
        "the pool took more than the price: {over:?}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed_price::glimmer_streamed_builds_beside_stored_prefixes_stay_within_their_price");
}
