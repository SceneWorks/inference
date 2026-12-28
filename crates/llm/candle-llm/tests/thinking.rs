//! Thinking-mode contract conformance (story 7707).
//!
//! Drives the registered `LlamaProvider` through the thinking-aware `core-llm` conformance suite with
//! a synthetic snapshot whose chat template gates an `enable_thinking` kwarg — so the provider
//! advertises a controllable reasoning mode (`supports_thinking = true`). This exercises the
//! `supports_thinking = true` branch of `check_thinking` in CI (Auto/Enabled/Disabled all validate;
//! Content deltas reconstruct `out.text`, Thinking deltas reconstruct `out.thinking`; a Disabled
//! request emits no reasoning) without needing model weights. The synthetic model never emits a
//! `<think>` block, so its reasoning is empty — a valid thinking-capable model that simply did not
//! reason. A model that *actually reasons* is covered by the gated `real_qwen3_produces_reasoning`
//! below (and by the Qwen3 conformance run in `conformance.rs`, now thinking-aware).

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};

use candle_llm::primitives::sampler::{SplitMix64, TokenRng};
use candle_llm::LlamaProvider;
use core_llm::{Channel, LoadSpec, Message, StreamEvent, TextLlm, TextLlmRequest, ThinkingMode};
use core_llm_testkit::{textllm_conformance, TextLlmProfile};

const VOCAB: usize = 32;

/// A ChatML-style Jinja template that **gates `enable_thinking`** (so the provider advertises a
/// thinking mode) and, in no-think mode, injects the model's closed `<think></think>` generation
/// prompt — the transformers convention `load_chat_template` detects by source.
const THINKING_TEMPLATE: &str = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and not enable_thinking %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}{% endif %}";

fn randn(shape: (usize, usize), rng: &mut SplitMix64) -> Tensor {
    let data: Vec<f32> = (0..shape.0 * shape.1)
        .map(|_| (rng.next_f32() - 0.5) * 0.4)
        .collect();
    Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
}

fn ones(d: usize) -> Tensor {
    Tensor::ones((d,), DType::F32, &Device::Cpu).unwrap()
}

/// A WordLevel `tokenizer.json` whose vocab is `t0..t{VOCAB-1}`, so distinct token ids decode to
/// distinct pieces (template markup tokenizes to the `t0` unk).
fn tokenizer_json() -> String {
    let entries: Vec<String> = (0..VOCAB).map(|i| format!("\"t{i}\": {i}")).collect();
    format!(
        r#"{{ "version": "1.0", "added_tokens": [], "normalizer": null,
            "pre_tokenizer": {{ "type": "Whitespace" }}, "post_processor": null, "decoder": null,
            "model": {{ "type": "WordLevel", "vocab": {{ {} }}, "unk_token": "t0" }} }}"#,
        entries.join(", ")
    )
}

/// sc-17755: returns the `TempDir` guard rather than a bare `PathBuf`. Callers load from the
/// snapshot after this returns, so the guard must stay bound; the tree then leaves on `Drop`.
fn write_thinking_snapshot() -> tempfile::TempDir {
    let guard = tempfile::Builder::new()
        .prefix("candle-llm-thinking-")
        .tempdir()
        .expect("fixture temp dir");
    let dir = guard.path();
    std::fs::write(
        dir.join("config.json"),
        r#"{ "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 32,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false,
            "eos_token_id": 999 }"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json()).unwrap();
    // The chat template (with its `enable_thinking` gate) is read from tokenizer_config.json — this
    // is what flips supports_thinking on for the loaded provider.
    let tok_cfg = serde_json::json!({ "chat_template": THINKING_TEMPLATE });
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string(&tok_cfg).unwrap(),
    )
    .unwrap();

    let (h, inter, qd, kvd) = (8usize, 16usize, 8usize, 4usize);
    let mut rng = SplitMix64::new(0xBEEF);
    let mut arrays: HashMap<String, Tensor> = HashMap::new();
    arrays.insert(
        "model.embed_tokens.weight".into(),
        randn((VOCAB, h), &mut rng),
    );
    arrays.insert("model.norm.weight".into(), ones(h));
    arrays.insert("lm_head.weight".into(), randn((VOCAB, h), &mut rng));
    for i in 0..2 {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        arrays.insert(p("input_layernorm.weight"), ones(h));
        arrays.insert(p("post_attention_layernorm.weight"), ones(h));
        arrays.insert(p("self_attn.q_proj.weight"), randn((qd, h), &mut rng));
        arrays.insert(p("self_attn.k_proj.weight"), randn((kvd, h), &mut rng));
        arrays.insert(p("self_attn.v_proj.weight"), randn((kvd, h), &mut rng));
        arrays.insert(p("self_attn.o_proj.weight"), randn((h, qd), &mut rng));
        arrays.insert(p("mlp.gate_proj.weight"), randn((inter, h), &mut rng));
        arrays.insert(p("mlp.up_proj.weight"), randn((inter, h), &mut rng));
        arrays.insert(p("mlp.down_proj.weight"), randn((h, inter), &mut rng));
    }
    candle_core::safetensors::save(&arrays, dir.join("model.safetensors")).unwrap();
    guard
}

#[test]
#[ignore = "model inference; explicit model workflow only"]
fn thinking_provider_passes_core_llm_conformance() {
    let guard = write_thinking_snapshot();
    let dir = guard.path();
    let spec = LoadSpec::dense(dir.to_str().unwrap().to_string());

    // The template gates `enable_thinking`, so the provider advertises a thinking mode.
    let p = LlamaProvider::load(&spec).expect("load thinking provider");
    assert!(
        p.descriptor().capabilities.supports_thinking,
        "a template gating enable_thinking must set supports_thinking"
    );
    drop(p);

    // The thinking-aware suite drives the supports_thinking=true branch end-to-end.
    textllm_conformance(
        || Box::new(LlamaProvider::load(&spec).expect("load thinking provider")),
        &TextLlmProfile::cheap(),
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED thinking_provider_passes_core_llm_conformance");
}

/// The provider records which decode path ran and its measured counters (sc-24129). A plain
/// llama-family text request decodes through the unified engine over the step seam on the static
/// KV cache (sc-24138): the record says `step_model` / `static` / `gqa` / no proposer, one
/// forward per emitted token including the prefill, and one device->host transfer per sampled
/// token. The reference loop stays selectable (`set_decode_path`); attending in the same
/// (default, un-expanded) formulation, it produces the same text on CPU f32, where the two loops
/// are bit-identical. (On a CUDA device the bf16 attention GEMMs over the static cache's strided
/// views and the growing cache's contiguous ones may round differently in the last bit, which a
/// sampled request on this random-weight model can turn into a different token — so there only
/// the paths are compared.)
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn provider_records_the_decode_path_it_ran() {
    use candle_llm::decode::DecodePath;
    use candle_llm::primitives::{AttnFormulation, KvCacheKind};

    let guard = write_thinking_snapshot();
    // The eager loop's accounting (one host sync per token): graphs pinned off, since a CUDA
    // load captures by default (sc-24446) and a capture's bit-exact self-check reads its outputs
    // back too — `causal_engine_requests_record_the_graph_runner` covers the graph path.
    let spec = LoadSpec {
        cuda_graphs: Some(false),
        ..LoadSpec::dense(guard.path().to_str().unwrap().to_string())
    };
    let mut p = LlamaProvider::load(&spec).expect("load thinking provider");
    assert!(p.last_decode_record().is_none(), "no request yet");
    // On CUDA the decoder stages device positions by default, so both loops' cached steps run
    // the length-aware decode attention and say so (sc-24441).
    let attention = if candle_llm::primitives::device_positions_default(
        &candle_llm::device::select_device().unwrap(),
    ) {
        AttnFormulation::DecodeAttention
    } else {
        AttnFormulation::Gqa
    };
    assert_eq!(p.decode_path(), DecodePath::StepModel);

    let mut req = TextLlmRequest::new(vec![Message::user("t1 t2 t3")], 6);
    req.seed = Some(0);
    let out = p.generate(&req, &mut |_| {}).expect("generate");
    let record = p.last_decode_record().expect("record after generate");
    assert_eq!(record.path, DecodePath::StepModel, "the engine ran");
    assert_eq!(
        record.kv_cache,
        KvCacheKind::Static,
        "on the static KV cache"
    );
    assert_eq!(record.attn_formulation, attention);
    assert_eq!(record.proposer, core_llm::ProposerKind::None);
    assert_eq!(
        record.generated_tokens,
        u64::from(out.usage.generated_tokens)
    );
    assert_eq!(
        record.target_forwards, record.generated_tokens,
        "prefill plus one forward per token after the first"
    );
    assert_eq!(record.host_syncs, record.generated_tokens);
    assert_eq!(record.proposed_tokens, 0);
    assert_eq!(record.acceptance_rate(), None);
    assert!(
        out.mtp.is_none(),
        "MTP off leaves the contract's MTP stats absent"
    );

    // The reference loop, selected: the oracle's record, the same text.
    p.set_decode_path(DecodePath::Reference)
        .expect("the reference loop is selectable");
    let reference = p.generate(&req, &mut |_| {}).expect("generate (reference)");
    let record = p.last_decode_record().expect("record after generate");
    assert_eq!(record.path, DecodePath::Reference, "the reference loop ran");
    assert_eq!(record.kv_cache, KvCacheKind::Growing);
    assert_eq!(record.attn_formulation, attention);
    assert_eq!(record.target_forwards, record.generated_tokens);
    assert_eq!(reference.usage.prompt_tokens, out.usage.prompt_tokens);
    if !candle_llm::device::select_device().unwrap().is_cuda() {
        assert_eq!(reference.text, out.text, "the same tokens on both loops");
        assert_eq!(reference.usage, out.usage);
    }
    // Speculation is chosen per request, not here.
    assert!(p.set_decode_path(DecodePath::PromptLookup).is_err());
    assert_eq!(p.decode_path(), DecodePath::Reference);
    p.set_decode_path(DecodePath::StepModel).unwrap();

    // A request that fails (here: cancelled before inference) clears the previous record rather
    // than leaving it readable as if it described this request.
    let cancelled = TextLlmRequest::new(vec![Message::user("t1 t2 t3")], 6);
    cancelled.cancel.cancel();
    assert!(p.generate(&cancelled, &mut |_| {}).is_err());
    assert!(
        p.last_decode_record().is_none(),
        "a failed request must not expose the previous request's record"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider_records_the_decode_path_it_ran");
}

/// sc-24134 × sc-24138 × sc-24441: with the CUDA-graph switch on, the llama family's engine path
/// runs through the graph runner as the MTP path does, and the record says which graph path ran:
/// on a CUDA own-stream device the decode step is captured and replays (`graph_path =
/// captured`, no fallback); elsewhere every step is eager and the record names why (the build or
/// device) rather than a bare `graph: none`. With the switch off the model runs bare and the
/// record is `graph: none`.
///
/// The switch is a load option (sc-24139): each case loads the provider under it
/// (`LoadSpec::cuda_graphs`), since a CUDA load settles the model's stream then and every
/// generation runs under the switch the load recorded, not the process switch of the moment.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn causal_engine_requests_record_the_graph_runner() {
    use candle_llm::decode::DecodePath;

    let guard = write_thinking_snapshot();
    let mut req = TextLlmRequest::new(vec![Message::user("t1 t2 t3")], 6);
    req.seed = Some(0);
    let record = |on: bool| {
        let spec = LoadSpec {
            cuda_graphs: Some(on),
            ..LoadSpec::dense(guard.path().to_str().unwrap().to_string())
        };
        let p = LlamaProvider::load(&spec).expect("load thinking provider");
        assert_eq!(p.load_record().cuda_graphs, Some(on));
        p.generate(&req, &mut |_| {}).expect("generate");
        p.last_decode_record().expect("record after generate")
    };

    let on = record(true);
    assert_eq!(on.path, DecodePath::StepModel, "the engine ran");
    let capturable = cfg!(feature = "cuda")
        && !cfg!(feature = "flash-attn")
        && candle_llm::device::select_device().unwrap().is_cuda();
    if capturable {
        assert_eq!(
            on.cuda_graphs.fallback_reason,
            None,
            "{}",
            on.cuda_graphs.describe()
        );
        // The dense decode step is captured once and replayed (sc-24441 AC1).
        assert_eq!(on.cuda_graphs.captured, 1, "{}", on.cuda_graphs.describe());
        assert!(on.cuda_graphs.replayed > 0, "{}", on.cuda_graphs.describe());
        assert_eq!(on.report(true).graph_path, "captured");
    } else {
        assert_eq!(
            on.cuda_graphs.label(),
            "eager",
            "{}",
            on.cuda_graphs.describe()
        );
        assert_eq!(
            on.cuda_graphs.eager, on.target_forwards,
            "every target forward went through the runner, eager"
        );
        assert_eq!((on.cuda_graphs.replayed, on.cuda_graphs.captured), (0, 0));
        assert!(
            on.cuda_graphs.fallback_reason.is_some(),
            "{}",
            on.cuda_graphs.describe()
        );
        assert_eq!(on.report(true).graph_path, "eager");
    }

    let off = record(false);
    assert_eq!(off.path, DecodePath::StepModel);
    assert_eq!(
        off.cuda_graphs.label(),
        "none",
        "{}",
        off.cuda_graphs.describe()
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED causal_engine_requests_record_the_graph_runner");
}

/// sc-24140 (E0 / E2): a llama-family temperature + top-p request — ChatWorks' default — decodes
/// on the engine with no proposer and draws every token through `sample`: on CUDA the device
/// sampler (zero logits rows copied to the host), on CPU the host reference and the record says
/// why; every draw is recorded either way.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn a_stochastic_request_draws_through_the_device_sampler_where_there_is_one() {
    use candle_llm::decode::DecodePath;

    let guard = write_thinking_snapshot();
    let spec = LoadSpec::dense(guard.path().to_str().unwrap().to_string());
    let p = LlamaProvider::load(&spec).expect("load thinking provider");
    let mut req = TextLlmRequest::new(vec![Message::user("t1 t2 t3")], 8);
    req.sampling = core_llm::Sampling {
        temperature: 0.8,
        top_p: 0.9,
        ..core_llm::Sampling::greedy()
    };
    req.seed = Some(5);
    let out = p.generate(&req, &mut |_| {}).expect("generate");
    let record = p.last_decode_record().expect("record after generate");
    assert_eq!(record.path, DecodePath::StepModel, "the engine ran");
    // A stop token is drawn but not emitted.
    let stopped = out.finish_reason == Some(core_llm::FinishReason::Stop);
    let draws = u64::from(out.usage.generated_tokens) + u64::from(stopped);
    assert!(draws > 0);
    assert_eq!(
        record.sampler.device_draws + record.sampler.host_draws,
        draws,
        "every draw is recorded: {:?}",
        record.sampler
    );
    if candle_llm::device::select_device().unwrap().is_cuda() {
        assert_eq!(record.sampler.label(), "device");
        assert_eq!(record.sampler.device_draws, draws);
        assert_eq!(
            record.sampler.logits_to_host, 0,
            "no logits row reached the host"
        );
    } else {
        assert_eq!(record.sampler.label(), "host:device_unavailable");
        assert_eq!(record.sampler.host_draws, draws);
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED a_stochastic_request_draws_through_the_device_sampler_where_there_is_one");
}

/// A model that *actually reasons*: Qwen3's chat template gates `enable_thinking`, so an Enabled
/// request produces `<think>…</think>` reasoning. Asserts the provider advertises thinking, the
/// streamed channels reconstruct `out.text` / `out.thinking`, and reasoning is non-empty.
#[test]
#[ignore = "needs a Qwen3 snapshot via CANDLE_LLM_QWEN3_MODEL (real reasoning)"]
fn real_qwen3_produces_reasoning() {
    let dir = std::env::var("CANDLE_LLM_QWEN3_MODEL").expect("set CANDLE_LLM_QWEN3_MODEL");
    let p = LlamaProvider::load(&LoadSpec::dense(dir)).expect("load qwen3");
    assert!(
        p.descriptor().capabilities.supports_thinking,
        "Qwen3's chat template gates enable_thinking -> supports_thinking"
    );

    let mut req = TextLlmRequest::new(vec![Message::user("What is 17 + 25? Think briefly.")], 160);
    req.thinking = ThinkingMode::Enabled;
    req.seed = Some(0);

    let mut content = String::new();
    let mut thinking = String::new();
    let out = p
        .generate(&req, &mut |ev| {
            if let StreamEvent::Token { text, channel, .. } = ev {
                match channel {
                    Channel::Commentary => panic!("unexpected commentary channel"),
                    Channel::Thinking => thinking.push_str(&text),
                    Channel::Content => content.push_str(&text),
                }
            }
        })
        .expect("generate");

    assert_eq!(
        content, out.text,
        "Content deltas must reconstruct out.text"
    );
    assert_eq!(
        thinking,
        out.thinking.clone().unwrap_or_default(),
        "Thinking deltas must reconstruct out.thinking"
    );
    assert!(
        out.thinking.as_deref().is_some_and(|t| !t.is_empty()),
        "Qwen3 in Enabled mode should produce reasoning"
    );
    eprintln!(
        "[qwen3 thinking] reasoning={:?}\n[qwen3 answer] {:?}",
        out.thinking, out.text
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED real_qwen3_produces_reasoning");
}
