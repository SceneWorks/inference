//! How much idle memory stays in the CUDA pool beside a loaded Glimmer 30B build whose layers are
//! streamed, and what a request is priced at. Admission counts that idle memory as available. If
//! it stopped, a request would need that much more free memory. This reports bytes and judges none.
use super::*;
use candle_quant_kernels::cuda_mempool::{device_memory, release_idle, MemPool};
use core_llm::adapter::glimmer::Projection;
use serde_json::json;

const PROMPTS: [usize; 3] = [156, 7387, 17161];
/// The answer that the prices allow for.
const PRICED_ANSWER: u32 = 256;
const DRAFTS: u32 = 3;
const RANK: usize = 16;

/// The publisher snapshots of a build and of its draft, and the adapter fixture of its origin.
fn builds() -> [(&'static str, GlimmerMode, [&'static str; 3]); 3] {
    use g::int4::Execution::W4A16;
    use g::source::Kv;
    let int4 = GlimmerMode::Int4 {
        activation: W4A16,
        kv: Kv::Int4,
    };
    let nvfp4 = GlimmerMode::Nvfp4 { kv: Kv::Nvfp4 };
    [
        (
            "native-bf16kv",
            GlimmerMode::Bf16,
            ["GLIMMER_BF16_DIR", "GLIMMER_BF16_DRAFT_DIR", "bf16"],
        ),
        (
            "w4a16-q4kv",
            int4,
            ["GLIMMER_INT4_DIR", "GLIMMER_INT4_DRAFT_DIR", "int4"],
        ),
        (
            "mixed-nvfp4kv",
            nvfp4,
            ["GLIMMER_NVFP4_DIR", "GLIMMER_NVFP4_DRAFT_DIR", "nvfp4"],
        ),
    ]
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

fn measure(
    mode: GlimmerMode,
    target: &Path,
    draft: Option<&Path>,
    adapter: Option<&Path>,
) -> Value {
    let started = std::time::Instant::now();
    let empty = reading(&crate::device::select_glimmer_device().unwrap());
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
    let price = |prompt, answer| provider.request_bytes(route, prompt, answer, 0).unwrap();
    let prices = PROMPTS.map(|prompt| {
        json!({"prompt_tokens": prompt, "answer_tokens": PRICED_ANSWER,
            "price_bytes": price(prompt, PRICED_ANSWER)})
    });
    let text = "Describe how rain forms above a warm sea. ".repeat(14);
    let req = TextLlmRequest {
        messages: vec![core_llm::Message::user(text)],
        sampling: core_llm::Sampling::greedy(),
        max_new_tokens: 2,
        speculative: Some(speculative),
        ..Default::default()
    };
    let pool = MemPool::device_current(0).unwrap();
    assert!(pool.reset_high_water());
    let out = provider.generate(&req, &mut |_| {}).unwrap();
    let peak = pool.reserved_high().unwrap();
    let completed = reading(&device);
    let prompt = out.usage.prompt_tokens as usize;
    let result = json!({"before_load": empty, "after_load": loaded, "after_request": completed,
        "prefix_cache_bytes": provider.prefix_cache_resident_bytes(), "prices": prices,
        "request": {"prompt_tokens": prompt, "answer_tokens": req.max_new_tokens,
            "generated_tokens": out.usage.generated_tokens,
            "price_bytes": price(prompt, req.max_new_tokens),
            "reserved_peak_bytes": peak},
        "seconds": started.elapsed().as_secs()});
    provider.synchronize_before_release().unwrap();
    drop(provider);
    // The frees of the model are on this stream.
    assert!(release_idle(&device));
    result
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_streamed_builds_report_their_idle_memory() {
    let whole = tempfile::tempdir().unwrap();
    whole_adapter(whole.path(), RANK);
    let folder = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let mut failed = Vec::new();
    for (name, mode, [target, draft, origin]) in builds() {
        let (target, draft) = (folder(target), folder(draft));
        let adapter = match mode {
            GlimmerMode::Bf16 => whole.path().to_owned(),
            _ => fixture(origin),
        };
        for (drafted, adapted) in [(false, false), (true, false), (false, true), (true, true)] {
            let (draft, adapter) = (drafted.then_some(&*draft), adapted.then_some(&*adapter));
            let ran = std::panic::catch_unwind(|| measure(mode, &target, draft, adapter));
            let mut result = ran.unwrap_or_else(|panic| {
                failed.push((name, drafted, adapted));
                let text = panic.downcast_ref::<String>().cloned();
                json!({"error": text.unwrap_or_default()})
            });
            result["build"] = name.into();
            result["draft"] = drafted.into();
            result["adapter"] = adapted.into();
            println!("\nGLIMMER_IDLE_MEMORY {result}");
        }
    }
    assert!(failed.is_empty(), "no reading for {failed:?}");
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer::tests::idle_memory::glimmer_streamed_builds_report_their_idle_memory");
}
