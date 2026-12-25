//! What a request to a decoder with streamed layers does when CUDA has no memory for an allocation
//! that admission had counted on: it ends with the typed error and leaves nothing behind.
use super::*;
use crate::primitives::kv_cache::interrupt;
use std::{cell::Cell, rc::Rc};

/// The text that Candle makes of an error of the driver.
const SHORT: &str = "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")";
const OTHER: &str = "DriverError(CUDA_ERROR_LAUNCH_FAILED, \"launch failed\")";

fn provider(model: CausalLm) -> LlamaProvider {
    let tokenizer = include_str!("../../../../../../testdata/glimmer/tokenizer_subset.json");
    let tokenizer = core_llm::Tokenizer::from_json(tokenizer).unwrap();
    LlamaProvider::from_parts(model, tokenizer, vec![])
}

fn exhausted(error: &CoreError) -> bool {
    matches!(error, CoreError::RequestResourceExhausted(seen) if seen.mid_request)
}

/// Only a failed allocation gets the typed error, and only with a streamed Glimmer decoder. Nothing
/// learned runs: no decoder runs here.
#[test]
fn only_a_failed_allocation_of_a_streamed_decoder_is_typed() {
    let streamed = provider(llama::streamed_without_layers().unwrap());
    let mut other = provider(llama::streamed_without_layers().unwrap());
    other.architecture = Architecture::Llama;
    let (cfg, tensors) = synthetic();
    let resident = provider(resident(cfg, &tensors, &Device::Cpu));
    let failure = |text: &str| to_core(crate::Error::Msg(text.into()));
    let cublas = "CublasError(CUBLAS_STATUS_ALLOC_FAILED)";
    for text in [SHORT, cublas] {
        let error = streamed.shortage_error(failure(text), 900, 4, 1 << 30);
        assert!(exhausted(&error), "{error}");
        let CoreError::RequestResourceExhausted(seen) = error else {
            unreachable!()
        };
        let budget = (seen.prompt_tokens, seen.max_new_tokens, seen.required_bytes);
        assert_eq!(budget, (900, 4, 1 << 30));
        for provider in [&other, &resident] {
            let error = provider.shortage_error(failure(text), 900, 4, 1);
            assert_eq!(error.to_string(), failure(text).to_string());
        }
    }
    let error = streamed.shortage_error(failure(OTHER), 900, 4, 1);
    assert_eq!(error.to_string(), failure(OTHER).to_string());
    let canceled = streamed.shortage_error(CoreError::Canceled, 900, 4, 1);
    assert!(matches!(canceled, CoreError::Canceled));
}

/// What the client got: the text, the tokens and, on CUDA, the rows that chose them.
type Answer = (String, Vec<i32>, Vec<u32>);

/// Run `req` with `act` in every write into a K/V cache. Return the answer or the error, the
/// events that the client received, and the bytes of the stored prefixes.
fn answer(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    act: impl FnMut(usize) -> crate::Result<()> + 'static,
) -> (CoreResult<Answer>, usize, u64) {
    provider.clear_prefix_cache();
    let events = Rc::new(Cell::new(0));
    let (sent, mut act) = (events.clone(), act);
    let (done, seen) = crate::glimmer_witness::capture(|| {
        crate::glimmer_witness::update(|c| c.logits = cfg!(feature = "cuda"));
        let mut count = |_| events.set(events.get() + 1);
        interrupt::writes(
            move || Ok(act(sent.get()).map_err(candle_core::Error::wrap)?),
            || provider.generate(req, &mut count),
        )
    });
    let done = done.map(|out| {
        let rows: Vec<_> = seen.decisions.iter().map(|v| v.to_bits()).collect();
        assert_eq!(rows.is_empty(), cfg!(not(feature = "cuda")));
        (out.text, seen.tokens, rows)
    });
    (done, events.get(), provider.prefix_cache_resident_bytes())
}

fn asked(sentences: usize, answer: u32, speculative: core_llm::Speculative) -> TextLlmRequest {
    let text = "Describe how rain forms above a warm sea. ".repeat(sentences);
    TextLlmRequest {
        messages: vec![core_llm::Message::user(text)],
        sampling: core_llm::Sampling::greedy(),
        max_new_tokens: answer,
        speculative: Some(speculative),
        ..Default::default()
    }
}

/// The K/V of the prefix of `req` that `provider` stores.
fn stored_bits(provider: &LlamaProvider, req: &TextLlmRequest) -> Vec<Vec<u8>> {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    let chat = g::Chat::for_request(req).unwrap();
    let ids = chat.encode(req, &provider.tokenizer).unwrap().ids;
    let ids: Vec<_> = ids.iter().map(|&id| id as i32).collect();
    let mut cache = model.new_static_cache(ids.len()).unwrap();
    let mut prefix = provider.prefix_cache();
    let restored = prefix.restore_into(&mut cache, &ids, false).unwrap();
    assert!(restored.unwrap().reused >= GLIMMER_BLOCK);
    let layers = (0..KvCache::num_layers(&cache)).flat_map(|layer| {
        let (k, v) = cache.layer_kv(layer).unwrap().unwrap();
        [bytes(&k), bytes(&v)]
    });
    layers.collect()
}

/// An allocation fails in turn in every write of a request into its K/V cache, after the keys and
/// before the values, in the prefill and while decoding. The request ends with the typed error and
/// stores no prefix, and the next one has the bits of an undisturbed one, K/V included. Any
/// other error of the driver keeps its text. The same holds for a group of requests.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_requests_end_cleanly_without_memory() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cfg, mut tensors) = synthetic();
    // The tokenizer needs the whole vocabulary. Every token has the weights of one of the first 128.
    let rows = Tensor::from_iter((0..g::VOCAB_SIZE as u32).map(|i| i % 128), &Device::Cpu);
    let rows = rows.unwrap();
    for name in ["model.language_model.embed_tokens.weight", "lm_head.weight"] {
        let wide = tensors[name].index_select(&rows, 0).unwrap();
        tensors.insert(name.into(), wide);
    }
    cfg.vocab_size = g::VOCAB_SIZE as i32;
    let path = dir.path().join("model.safetensors");
    let provider = provider(streamed(&path, &cfg, &tensors, &Device::Cpu));
    let req = asked(60, 4, core_llm::Speculative::Off);
    // Fail in write `at`, and count the writes.
    let failing = |at: usize, text: &'static str| {
        let writes = Rc::new(Cell::new(0));
        let count = writes.clone();
        let act = move || {
            count.set(count.get() + 1);
            if count.get() == at {
                return Err(crate::Error::Msg(text.into()));
            }
            Ok(())
        };
        (writes, act)
    };
    let (writes, act) = failing(0, SHORT);
    let (expected, _, stored) = answer(&provider, &req, move |_| act());
    let expected = expected.unwrap();
    assert_eq!(expected.1.len(), 4);
    assert!(stored > 0, "an undisturbed request stores a prefix");
    let bits = stored_bits(&provider, &req);
    let writes = writes.get();
    // The tiles of the prompt and the three steps after the first token, in four layers.
    let chat = g::Chat::for_request(&req).unwrap();
    let prompt = chat.encode(&req, &provider.tokenizer).unwrap().ids.len();
    assert!(prompt > 2 * GLIMMER_BLOCK);
    assert_eq!(writes, 4 * (prompt.div_ceil(GLIMMER_BLOCK) + 3));
    for at in 1..=writes {
        let (_, act) = failing(at, SHORT);
        let (done, _, stored) = answer(&provider, &req, move |_| act());
        let error = done.unwrap_err();
        assert!(exhausted(&error), "write {at}: {error}");
        assert_eq!(stored, 0, "write {at}");
        let (done, ..) = answer(&provider, &req, |_| Ok(()));
        assert!(done.unwrap() == expected, "after write {at}");
        assert!(stored_bits(&provider, &req) == bits, "after write {at}");
    }
    let (_, act) = failing(writes / 2, OTHER);
    let (done, _, stored) = answer(&provider, &req, move |_| act());
    let error = done.unwrap_err();
    assert!(
        !exhausted(&error) && error.to_string().contains(OTHER),
        "{error}"
    );
    assert_eq!(stored, 0);

    let group = [
        asked(60, 4, core_llm::Speculative::Off),
        asked(20, 4, core_llm::Speculative::Off),
    ];
    let run = |at, text| {
        let (writes, act) = failing(at, text);
        let (done, seen) = crate::glimmer_witness::capture(|| {
            interrupt::writes(
                move || Ok(act().map_err(candle_core::Error::wrap)?),
                || provider.generate_batch(&group, &mut |_, _| {}),
            )
        });
        if done.iter().any(Result::is_ok) {
            assert_eq!(seen.batch.len(), group.len(), "write {at}: not one group");
        }
        let texts: Vec<_> = done
            .into_iter()
            .map(|done| done.map(|out| out.text))
            .collect();
        (texts, writes.get())
    };
    let (expected, writes) = run(0, SHORT);
    let expected: Vec<_> = expected.into_iter().map(Result::unwrap).collect();
    for at in 1..=writes {
        let (done, _) = run(at, SHORT);
        assert!(done.iter().any(Result::is_err), "write {at}");
        for (done, expected) in done.iter().zip(&expected) {
            match done {
                Ok(text) => assert_eq!(text, expected, "write {at}"),
                Err(error) => assert!(exhausted(error), "write {at}: {error}"),
            }
        }
    }
    let (done, _) = run(writes / 2, OTHER);
    let errors: Vec<_> = done.iter().filter_map(|done| done.as_ref().err()).collect();
    assert!(!errors.is_empty(), "the failed write ended no request");
    for error in errors {
        let text = error.to_string();
        assert!(!exhausted(error) && text.contains(OTHER), "{text}");
    }
    let (done, _) = run(0, SHORT);
    let done: Vec<_> = done.into_iter().map(Result::unwrap).collect();
    assert_eq!(done, expected);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::shortage::glimmer_streamed_requests_end_cleanly_without_memory");
}

/// The pool of this process, which holds the resident weights and one request.
#[cfg(feature = "cuda")]
const POOL: u64 = 20 << 30;

/// Make a pool of at most [`POOL`] bytes the current one of the device, so that a test can fill it
/// without taking the memory of the whole device.
#[cfg(feature = "cuda")]
fn cap_pool() {
    use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
    let context = CudaContext::new(0).unwrap();
    context.bind_to_thread().unwrap();
    // SAFETY: the context is bound, the properties are zeroed as the driver asks, and the pool is
    // never destroyed.
    unsafe {
        let mut properties: sys::CUmemPoolProps = std::mem::zeroed();
        properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id = context.cu_device();
        properties.maxSize = POOL as usize;
        let mut pool = std::ptr::null_mut();
        sys::cuMemPoolCreate(&mut pool, &properties)
            .result()
            .unwrap();
        sys::cuDeviceSetMemPool(context.cu_device(), pool)
            .result()
            .unwrap();
    }
    std::mem::forget(context);
}

/// Take all the memory that is left in the pool.
#[cfg(feature = "cuda")]
fn fill(device: &Device) -> Vec<Tensor> {
    let mut taken = Vec::new();
    for size in [256 << 20, 32 << 20, 2 << 20, 64 << 10] {
        while let Ok(block) = Tensor::zeros(size, DType::U8, device) {
            taken.push(block);
        }
    }
    taken
}

/// Print the memory of the device after a step. What is neither free nor in the pool belongs to the
/// context, to allocations outside the pool or to other processes.
#[cfg(feature = "cuda")]
fn print_memory(step: &str, started: std::time::Instant, device: &Device) {
    let memory = candle_quant_kernels::cuda_mempool::device_memory(device).unwrap();
    let (reserved, used) = memory.pool.unwrap();
    let reading = serde_json::json!({"step": step, "seconds": started.elapsed().as_secs(),
        "pool_reserved_bytes": reserved, "pool_used_bytes": used,
        "driver_free_bytes": memory.driver_free,
        "outside_pool_bytes": memory.total - memory.driver_free - reserved});
    println!("\nGLIMMER_SHORTAGE_MEMORY {reading}");
}

/// Allocations of CUDA fail in requests to the BF16 build of 30B with streamed layers, because the
/// pool then holds less than they need: in the prefill and while decoding, without and with its
/// draft. The request ends with the typed error, without any event in the prefill and after some
/// tokens while decoding. It stores no prefix, and the next request has the bits of an undisturbed
/// one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_requests_end_cleanly_in_a_full_pool_on_cuda() {
    let started = std::time::Instant::now();
    cap_pool();
    let folder = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let target = core_llm::WeightsSource::from_path(folder("GLIMMER_BF16_DIR"));
    let mut spec = LoadSpec::from_weights_source(target)
        .with_block_draft(folder("GLIMMER_BF16_DRAFT_DIR").to_str().unwrap());
    spec.layer_residency = core_llm::LayerResidency::Sequential;
    spec.offload_policy = core_llm::OffloadPolicy::Sequential;
    let provider = LlamaProvider::load_glimmer(&spec, GlimmerMode::Bf16).unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    assert!(model.is_sequential());
    let device = model.device().clone();
    print_memory("load", started, &device);
    let proposer = core_llm::SpeculativeProposer::BlockDraft;
    for speculative in [
        core_llm::Speculative::Off,
        core_llm::Speculative::proposer(proposer, 3),
    ] {
        // The header of the answer takes some tokens, which make no event.
        let req = asked(40, 32, speculative);
        let (expected, ..) = answer(&provider, &req, |_| Ok(()));
        let expected = expected.unwrap();
        print_memory(&format!("undisturbed {speculative:?}"), started, &device);
        // The pool fills up in this write after that many events: in the first layer of the
        // prefill, in a later one, and in a step after the first token.
        for (name, after, at) in [("first", 0, 1), ("later", 0, 61), ("decode", 1, 9)] {
            let (mut writes, mut taken, on) = (0, Vec::new(), device.clone());
            let step = format!("{name} {speculative:?}");
            let full = format!("full in {step}");
            let (done, sent, stored) = answer(&provider, &req, move |events| {
                if events >= after {
                    writes += 1;
                    if writes == at {
                        print_memory(&format!("before the {full}"), started, &on);
                        taken.extend(fill(&on));
                        print_memory(&full, started, &on);
                    }
                }
                Ok(())
            });
            let error = done.expect_err("the pool had no memory left");
            println!("GLIMMER_SHORTAGE {step}: {sent} events, {error}");
            print_memory(&format!("failed in {step}"), started, &device);
            assert!(exhausted(&error));
            assert_eq!(stored, 0);
            assert_eq!(sent > 0, name == "decode");
            let (done, ..) = answer(&provider, &req, |_| Ok(()));
            print_memory(&format!("undisturbed after {step}"), started, &device);
            assert!(done.unwrap() == expected, "{name}: other bits afterwards");
        }
    }
    provider.synchronize_before_release().unwrap();

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::streamed::shortage::glimmer_streamed_requests_end_cleanly_in_a_full_pool_on_cuda");
}
