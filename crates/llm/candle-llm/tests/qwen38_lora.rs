#![allow(unused_macros)]
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_llm::candle_layers::llm_projection::Projection;
use candle_llm::decode::{generate_step, GenerationConfig, GraphRunner};
use candle_llm::device::{compute_dtype, select_device};
use candle_llm::models::{Qwen35Config, Qwen35Model};
use candle_llm::primitives::Weights;
use candle_llm::LlamaProvider;
use candle_nn::Linear;
use core_llm::adapter::{validate_qwen_adapter_load, QwenLoraProjection};
use core_llm::{
    CancelFlag, Channel, ConstraintKind, Content, Error as CoreError, FinishReason as CoreFinish,
    LlmAdapterSpec, LoadSpec, Message, PrefixCheckpointPolicy, Role, Sampling, StreamEvent,
    TextLlm, TextLlmRequest, ThinkingMode, AVAILABLE_MEMORY_OVERRIDE,
};
use serde_json::{json, Value};

const MICRO_REF_JSON: &str = include_str!("../../../../release/qwen38-lora-micro-reference.json");
const FIXTURE_JSON: &str = include_str!("../../../../release/qwen38-lora-fixture.json");

struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

fn synthetic_tokenizer_json(vocab: usize) -> String {
    let entries: Vec<String> = (0..vocab).map(|i| format!("\"t{i}\": {i}")).collect();
    format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{ "type": "Whitespace" }},
            "post_processor": null,
            "decoder": null,
            "model": {{ "type": "WordLevel", "vocab": {{ {} }}, "unk_token": "t0" }}
        }}"#,
        entries.join(", ")
    )
}

fn parse_f32_tensor(val: &Value, device: &Device) -> Tensor {
    fn collect(v: &Value, dims: &mut Vec<usize>, flat: &mut Vec<f32>, depth: usize) {
        if let Some(arr) = v.as_array() {
            if dims.len() == depth {
                dims.push(arr.len());
            }
            for item in arr {
                collect(item, dims, flat, depth + 1);
            }
        } else if let Some(n) = v.as_f64() {
            flat.push(n as f32);
        }
    }
    let mut dims = Vec::new();
    let mut flat = Vec::new();
    collect(val, &mut dims, &mut flat, 0);
    Tensor::from_vec(flat, dims, device).unwrap()
}

fn parse_f32_vec(val: &Value) -> Vec<f32> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

fn tokens_to_prompt(ids: &[i32]) -> String {
    ids.iter()
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn tensor_to_f32_vec(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn argmax_idx(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0
}

fn write_micro_bundle(root: &Path, reference: &Value) -> (PathBuf, PathBuf, PathBuf) {
    let base_dir = root.join("micro_base");
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::write(
        base_dir.join("config.json"),
        serde_json::to_vec_pretty(&reference["config"]).unwrap(),
    )
    .unwrap();
    let vocab = reference["config"]["vocab_size"].as_u64().unwrap() as usize;
    std::fs::write(
        base_dir.join("tokenizer.json"),
        synthetic_tokenizer_json(vocab),
    )
    .unwrap();
    std::fs::write(
        base_dir.join("tokenizer_config.json"),
        json!({
            "bos_token": "",
            "eos_token": "t23",
            "chat_template": "{# enable_thinking reasoning_effort preserve_thinking tool_call #}{% for m in messages %}{{ m.content }}{% endfor %}"
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        base_dir.join("generation_config.json"),
        json!({ "eos_token_id": [99] }).to_string(),
    )
    .unwrap();

    let cpu = Device::Cpu;
    let base_tensors: HashMap<String, Tensor> = reference["base_weights"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), parse_f32_tensor(v, &cpu)))
        .collect();
    candle_core::safetensors::save(&base_tensors, base_dir.join("model.safetensors")).unwrap();

    let write_adapter = |name: &str| {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let adp = &reference["adapters"][name];
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_vec_pretty(&adp["adapter_config"]).unwrap(),
        )
        .unwrap();
        let tensors: HashMap<String, Tensor> = adp["tensors"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), parse_f32_tensor(v, &cpu)))
            .collect();
        candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors")).unwrap();
        dir
    };

    let pi_dir = write_adapter("pi_style_lora");
    let rs_dir = write_adapter("all_projections_rslora");
    (base_dir, pi_dir, rs_dir)
}

fn check_vector_tolerance(
    label: &str,
    got: &[f32],
    want: &[f32],
    max_diff_limit: f32,
    min_cos_limit: f64,
    check_argmax: bool,
) {
    let diff = max_abs_diff(got, want);
    let cos = cosine_similarity(got, want);
    assert!(
        diff <= max_diff_limit,
        "{label}: max_abs_diff {diff} exceeded tolerance {max_diff_limit}"
    );
    assert!(
        cos >= min_cos_limit,
        "{label}: cosine similarity {cos} below tolerance {min_cos_limit}"
    );
    if check_argmax {
        assert_eq!(
            argmax_idx(got),
            argmax_idx(want),
            "{label}: top-1 argmax mismatch (got={} want={})",
            argmax_idx(got),
            argmax_idx(want)
        );
    }
}

fn collect_tokens(
    provider: &dyn TextLlm,
    req: &TextLlmRequest,
) -> core_llm::Result<(core_llm::CompletedTextLlm, Vec<u32>, String)> {
    let mut token_ids = Vec::new();
    let mut text = String::new();
    let completed = provider.generate_with_execution_report(req, &mut |ev| {
        if let StreamEvent::Token {
            id,
            text: chunk,
            channel,
            ..
        } = ev
        {
            if channel == Channel::Content {
                token_ids.push(id);
                text.push_str(&chunk);
            }
        }
    })?;
    Ok((completed, token_ids, text))
}

fn execution_adapter_digest(completed: &core_llm::CompletedTextLlm) -> Option<String> {
    completed
        .execution
        .resolved()
        .and_then(|resolved| resolved.adapter_digest.clone())
}

fn assert_lora_cuda_graphs_clean(
    rec: &candle_llm::decode::DecodeRecord,
    allow_shape_fallback: bool,
) {
    if cfg!(feature = "flash-attn") {
        assert_eq!(
            rec.cuda_graphs.fallback_reason,
            Some(candle_llm::decode::graph::REASON_FLASH_ATTN_STREAM)
        );
        return;
    }
    assert!(
        rec.cuda_graphs.replayed > 0,
        "expected CUDA graph replay under LoRA: {}",
        rec.cuda_graphs.describe()
    );
    assert!(
        rec.cuda_graphs.captured > 0,
        "expected CUDA graph capture under LoRA: {}",
        rec.cuda_graphs.describe()
    );
    assert_eq!(rec.cuda_graphs.graph_path(), "captured");
    match rec.cuda_graphs.fallback_reason {
        None => {}
        Some(reason)
            if allow_shape_fallback && reason == candle_llm::decode::graph::REASON_SHAPE => {}
        Some(reason) => panic!(
            "unexpected CUDA graph fallback reason under LoRA (`{reason}`): {}",
            rec.cuda_graphs.describe()
        ),
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_lora_micro_peft_parity_candle() {
    let reference: Value = serde_json::from_str(MICRO_REF_JSON).unwrap();
    let fixture: Value = serde_json::from_str(FIXTURE_JSON).unwrap();
    let device = select_device().unwrap();
    let dtype = compute_dtype(&device);

    let tol_key = if dtype == DType::F32 {
        "micro_f32"
    } else {
        "micro_bf16"
    };
    let tol = &fixture["reference"]["tolerances"][tol_key];
    let max_diff_tol = tol["max_abs_diff"].as_f64().unwrap() as f32;
    let min_cos_tol = tol["min_cosine_similarity"].as_f64().unwrap();
    let top1_required = tol["top1_argmax_match_required"].as_bool().unwrap();

    let work = common::Fixture::new("candle-qwen38-lora-micro-", None);
    let (base_dir, pi_dir, rs_dir) = write_micro_bundle(&work, &reference);

    // 1. Direct projection checks for reference vectors AND all 12 QwenLoraProjection variants.
    for chk in reference["projection_checks"].as_array().unwrap() {
        let id = chk["id"].as_str().unwrap();
        let layer = chk["layer"].as_u64().unwrap() as usize;
        let suffix = chk["suffix"].as_str().unwrap();
        let scale = chk["scale"].as_f64().unwrap();
        let adapter_name = if id.starts_with("pi_style") {
            "pi_style_lora"
        } else {
            "all_projections_rslora"
        };
        let w_key = format!("model.layers.{layer}.{suffix}.weight");
        let a_key = format!("base_model.model.model.layers.{layer}.{suffix}.lora_A.weight");
        let b_key = format!("base_model.model.model.layers.{layer}.{suffix}.lora_B.weight");
        let base_w = parse_f32_tensor(&reference["base_weights"][&w_key], &device)
            .to_dtype(dtype)
            .unwrap();
        let lora_a_t = parse_f32_tensor(
            &reference["adapters"][adapter_name]["tensors"][&a_key],
            &device,
        )
        .t()
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .contiguous()
        .unwrap();
        let lora_b_t = parse_f32_tensor(
            &reference["adapters"][adapter_name]["tensors"][&b_key],
            &device,
        )
        .t()
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .contiguous()
        .unwrap();
        let x_vec = parse_f32_vec(&chk["input"]);
        let x_len = x_vec.len();
        let x = Tensor::from_vec(x_vec, (1, x_len), &device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let base_proj = Projection::Dense(Linear::new(base_w, None));
        let adapted_proj = base_proj
            .with_lora(lora_a_t, lora_b_t, scale, dtype)
            .unwrap();

        let got_base = tensor_to_f32_vec(&base_proj.forward(&x).unwrap());
        let got_adapted = tensor_to_f32_vec(&adapted_proj.forward(&x).unwrap());
        let want_base = parse_f32_vec(&chk["base_output"]);
        let want_adapted = parse_f32_vec(&chk["adapted_output"]);
        check_vector_tolerance(
            &format!("{id}.base"),
            &got_base,
            &want_base,
            max_diff_tol,
            min_cos_tol,
            false,
        );
        check_vector_tolerance(
            &format!("{id}.adapted"),
            &got_adapted,
            &want_adapted,
            max_diff_tol,
            min_cos_tol,
            false,
        );
    }

    // Verify all 12 QwenLoraProjection variants apply and compose exactly through Projection::with_lora.
    let rs_resolved = reference["adapters"]["all_projections_rslora"]["resolved"]
        .as_array()
        .unwrap();
    let mut covered_variants = std::collections::BTreeSet::new();
    for item in rs_resolved {
        let layer = item["layer"].as_u64().unwrap() as usize;
        let suffix = item["suffix"].as_str().unwrap();
        let variant = QwenLoraProjection::from_peft_suffix(suffix).unwrap();
        covered_variants.insert(variant);
        let scale = item["scale"].as_f64().unwrap();
        let in_f = item["in_features"].as_u64().unwrap() as usize;
        let out_f = item["out_features"].as_u64().unwrap() as usize;

        let w_key = format!("model.layers.{layer}.{suffix}.weight");
        let a_key = item["lora_a_key"].as_str().unwrap();
        let b_key = item["lora_b_key"].as_str().unwrap();
        let base_w = parse_f32_tensor(&reference["base_weights"][&w_key], &device)
            .to_dtype(dtype)
            .unwrap();
        let raw_a = parse_f32_tensor(
            &reference["adapters"]["all_projections_rslora"]["tensors"][a_key],
            &device,
        );
        let raw_b = parse_f32_tensor(
            &reference["adapters"]["all_projections_rslora"]["tensors"][b_key],
            &device,
        );
        assert_eq!(base_w.dims2().unwrap(), (out_f, in_f));

        let x_raw: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.17) - 0.5).collect();
        let x = Tensor::from_vec(x_raw.clone(), (1, 1, in_f), &device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let base_proj = Projection::Dense(Linear::new(base_w.clone(), None));
        let adapted_proj = base_proj
            .with_lora(
                raw_a
                    .t()
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .contiguous()
                    .unwrap(),
                raw_b
                    .t()
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .contiguous()
                    .unwrap(),
                scale,
                dtype,
            )
            .unwrap();
        let y_adapted = tensor_to_f32_vec(&adapted_proj.forward(&x).unwrap());
        let y_base = tensor_to_f32_vec(&base_proj.forward(&x).unwrap());

        let ref_base = tensor_to_f32_vec(
            &Tensor::from_vec(x_raw.clone(), (1, in_f), &Device::Cpu)
                .unwrap()
                .matmul(
                    &parse_f32_tensor(&reference["base_weights"][&w_key], &Device::Cpu)
                        .t()
                        .unwrap(),
                )
                .unwrap(),
        );
        let ref_delta = tensor_to_f32_vec(
            &Tensor::from_vec(x_raw, (1, in_f), &Device::Cpu)
                .unwrap()
                .matmul(&raw_a.to_device(&Device::Cpu).unwrap().t().unwrap())
                .unwrap()
                .matmul(&raw_b.to_device(&Device::Cpu).unwrap().t().unwrap())
                .unwrap()
                .affine(scale, 0.0)
                .unwrap(),
        );
        let ref_adapted: Vec<f32> = ref_base
            .iter()
            .zip(&ref_delta)
            .map(|(b, d)| b + d)
            .collect();
        check_vector_tolerance(
            &format!("variant_base_{suffix}"),
            &y_base,
            &ref_base,
            max_diff_tol,
            min_cos_tol,
            false,
        );
        check_vector_tolerance(
            &format!("variant_adapted_{suffix}"),
            &y_adapted,
            &ref_adapted,
            max_diff_tol,
            min_cos_tol,
            false,
        );
    }
    assert_eq!(covered_variants.len(), QwenLoraProjection::ALL.len());

    // 2. Full 2-layer decoder parity against frozen PEFT reference (prompt outputs + next step).
    let cfg = Qwen35Config::from_json(&reference["config"]).unwrap();
    let base_w = Weights::from_dir(&base_dir, &device).unwrap();
    let base_spec = LoadSpec::dense(base_dir.display().to_string());
    let pi_spec = base_spec
        .clone()
        .with_adapter_spec(LlmAdapterSpec::from_source(pi_dir.display().to_string()));
    let rs_spec = base_spec
        .clone()
        .with_adapter_spec(LlmAdapterSpec::from_source(rs_dir.display().to_string()));
    let pi_validated = validate_qwen_adapter_load(&pi_spec).unwrap().unwrap();
    let rs_validated = validate_qwen_adapter_load(&rs_spec).unwrap().unwrap();
    let pi_w = Weights::from_file(&pi_validated.weights_path, &device).unwrap();
    let rs_w = Weights::from_file(&rs_validated.weights_path, &device).unwrap();

    let base_model = Qwen35Model::from_weights(&base_w, "model", cfg.clone()).unwrap();
    let mut pi_model = Qwen35Model::from_weights(&base_w, "model", cfg.clone()).unwrap();
    pi_model
        .apply_qwen_lora_adapter(&pi_validated, &pi_w)
        .unwrap();
    let mut rs_model = Qwen35Model::from_weights(&base_w, "model", cfg).unwrap();
    rs_model
        .apply_qwen_lora_adapter(&rs_validated, &rs_w)
        .unwrap();

    for p_entry in reference["prompt_outputs"].as_array().unwrap() {
        let pid = p_entry["id"].as_str().unwrap();
        let prompt_ids: Vec<i32> = p_entry["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let prompt_tensor = Tensor::from_vec(
            prompt_ids.iter().map(|&id| id as u32).collect::<Vec<_>>(),
            (1, prompt_ids.len()),
            &device,
        )
        .unwrap();

        for (case_name, model_ref) in [
            ("base", &base_model),
            ("pi_style_lora", &pi_model),
            ("all_projections_rslora", &rs_model),
        ] {
            let mut cache = model_ref.new_cache();
            let (logits, hidden_norm) = model_ref
                .forward_with_hidden(&prompt_tensor, &mut cache, 0)
                .unwrap();
            let last_logits = tensor_to_f32_vec(
                &logits
                    .narrow(1, prompt_ids.len() - 1, 1)
                    .unwrap()
                    .squeeze(1)
                    .unwrap(),
            );
            let last_hidden = tensor_to_f32_vec(
                &hidden_norm
                    .narrow(1, prompt_ids.len() - 1, 1)
                    .unwrap()
                    .squeeze(1)
                    .unwrap(),
            );
            let want = &p_entry[case_name];
            check_vector_tolerance(
                &format!("{pid}.{case_name}.hidden_norm"),
                &last_hidden,
                &parse_f32_vec(&want["last_hidden_normalized"]),
                max_diff_tol,
                min_cos_tol,
                false,
            );
            let want_logits = parse_f32_vec(&want["last_logits"]);
            check_vector_tolerance(
                &format!("{pid}.{case_name}.logits"),
                &last_logits,
                &want_logits,
                max_diff_tol,
                min_cos_tol,
                top1_required,
            );
            assert_eq!(
                argmax_idx(&last_logits),
                want["argmax_next_token"].as_u64().unwrap() as usize
            );

            if case_name == "pi_style_lora" {
                let next_tok = want["argmax_next_token"].as_u64().unwrap() as u32;
                let step_tensor = Tensor::from_vec(vec![next_tok], (1, 1), &device).unwrap();
                let (step_logits, step_hidden) = model_ref
                    .forward_with_hidden(
                        &step_tensor,
                        &mut cache,
                        i32::try_from(prompt_ids.len()).unwrap(),
                    )
                    .unwrap();
                let next_want = &p_entry["pi_style_next_step"];
                let got_step_logits = tensor_to_f32_vec(&step_logits);
                let got_step_hidden = tensor_to_f32_vec(&step_hidden);
                check_vector_tolerance(
                    &format!("{pid}.pi_style_next_step.hidden_norm"),
                    &got_step_hidden,
                    &parse_f32_vec(&next_want["last_hidden_normalized"]),
                    max_diff_tol,
                    min_cos_tol,
                    false,
                );
                check_vector_tolerance(
                    &format!("{pid}.pi_style_next_step.logits"),
                    &got_step_logits,
                    &parse_f32_vec(&next_want["last_logits"]),
                    max_diff_tol,
                    min_cos_tol,
                    top1_required,
                );
                assert_eq!(
                    argmax_idx(&got_step_logits),
                    next_want["argmax_next_token"].as_u64().unwrap() as usize
                );
            }
        }
    }

    // 3. Step seam + CUDA graph capture verification when device is CUDA (or step-path parity on CPU).
    let p_a: Vec<i32> = reference["prompt_outputs"][0]["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let step_cfg = GenerationConfig {
        max_new_tokens: 6,
        seed: Some(0),
        stop_tokens: Vec::new(),
        ..Default::default()
    };
    let (eager_step, _) = generate_step(
        &pi_model,
        &p_a,
        &step_cfg,
        &CancelFlag::new(),
        &mut |_| {},
        None,
    )
    .unwrap();
    if device.is_cuda() {
        let _graphs = candle_llm::decode::graph::cuda_graphs_policy_guard(Some(true));
        let runner = GraphRunner::new(&pi_model);
        let (graph_step, graph_rec) = generate_step(
            &runner,
            &p_a,
            &step_cfg,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(graph_step.tokens, eager_step.tokens);
        assert_lora_cuda_graphs_clean(&graph_rec, false);
    }

    // 4. End-to-end LlamaProvider parity, capabilities, overlapping requests, cache isolation,
    // eviction/reload, memory refusal, and cancellation.
    let mut base_spec_graphs = base_spec.clone();
    base_spec_graphs.cuda_graphs = Some(device.is_cuda());
    let mut pi_spec_graphs = pi_spec.clone();
    pi_spec_graphs.cuda_graphs = Some(device.is_cuda());
    let mut rs_spec_graphs = rs_spec.clone();
    rs_spec_graphs.cuda_graphs = Some(device.is_cuda());

    let base_prov = LlamaProvider::load(&base_spec_graphs).unwrap();
    let pi_prov = LlamaProvider::load(&pi_spec_graphs).unwrap();
    let rs_prov = LlamaProvider::load(&rs_spec_graphs).unwrap();

    assert_eq!(base_prov.adapter_identity(), None);
    assert_eq!(pi_prov.adapter_identity(), Some(&pi_validated.identity));
    assert_eq!(
        pi_prov.load_report().unwrap().adapter.as_ref(),
        Some(&pi_validated.identity)
    );
    assert_eq!(rs_prov.adapter_identity(), Some(&rs_validated.identity));

    let base_caps = &base_prov.descriptor().capabilities;
    let pi_caps = &pi_prov.descriptor().capabilities;
    assert!(pi_caps.supports_lora_adapter);
    assert_eq!(pi_caps.supports_tools, base_caps.supports_tools);
    assert_eq!(pi_caps.supports_thinking, base_caps.supports_thinking);
    assert_eq!(
        pi_caps.supports_reasoning_effort,
        base_caps.supports_reasoning_effort
    );
    assert_eq!(
        pi_caps.supports_preserve_thinking,
        base_caps.supports_preserve_thinking
    );
    assert_eq!(
        pi_caps.supported_constraints,
        base_caps.supported_constraints
    );
    assert!(pi_caps
        .supported_constraints
        .contains(&ConstraintKind::Json));
    assert!(pi_caps
        .supported_constraints
        .contains(&ConstraintKind::JsonSchema));

    let prompt_a_str = tokens_to_prompt(&p_a);
    let p_b: Vec<i32> = reference["prompt_outputs"][1]["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let prompt_b_str = tokens_to_prompt(&p_b);

    let make_req =
        |messages: Vec<Message>, max_new_tokens: u32, checkpoints: bool| TextLlmRequest {
            messages,
            sampling: Sampling::greedy(),
            max_new_tokens,
            seed: Some(0),
            thinking: ThinkingMode::Disabled,
            prefix_checkpoints: checkpoints.then(|| {
                PrefixCheckpointPolicy::with_document(core_llm::PrefixDocumentSpan::Messages {
                    count: 1,
                })
            }),
            ..Default::default()
        };

    // Uncached baseline tokens across base / pi / rs providers on Prompt A & B.
    let uncached_pi = LlamaProvider::load(&LoadSpec {
        prefix_cache_bytes: Some(0),
        ..pi_spec_graphs.clone()
    })
    .unwrap();
    let req_a4 = make_req(vec![Message::user(prompt_a_str.clone())], 4, false);
    let req_b4 = make_req(vec![Message::user(prompt_b_str.clone())], 4, false);

    let (base_comp_a, base_toks_a, _) = collect_tokens(&base_prov, &req_a4).unwrap();
    let (pi_comp_a, pi_toks_a, _) = collect_tokens(&pi_prov, &req_a4).unwrap();
    let (rs_comp_a, rs_toks_a, _) = collect_tokens(&rs_prov, &req_a4).unwrap();
    let (uncached_pi_comp_a, uncached_pi_toks_a, _) =
        collect_tokens(&uncached_pi, &req_a4).unwrap();

    assert_eq!(execution_adapter_digest(&base_comp_a), None);
    assert_eq!(
        execution_adapter_digest(&pi_comp_a).as_deref(),
        Some(pi_validated.identity.adapter_digest.as_str())
    );
    assert_eq!(
        execution_adapter_digest(&rs_comp_a).as_deref(),
        Some(rs_validated.identity.adapter_digest.as_str())
    );
    assert_eq!(pi_toks_a, uncached_pi_toks_a);
    assert_eq!(
        execution_adapter_digest(&uncached_pi_comp_a),
        execution_adapter_digest(&pi_comp_a)
    );
    assert_eq!(
        base_toks_a[0] as u64,
        reference["prompt_outputs"][0]["base"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        pi_toks_a[0] as u64,
        reference["prompt_outputs"][0]["pi_style_lora"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        pi_toks_a[1] as u64,
        reference["prompt_outputs"][0]["pi_style_next_step"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        rs_toks_a[0] as u64,
        reference["prompt_outputs"][0]["all_projections_rslora"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );
    assert_ne!(base_toks_a[0], pi_toks_a[0]);
    assert_ne!(pi_toks_a[0], rs_toks_a[0]);

    // Check Prompt B too.
    let (_, base_toks_b, _) = collect_tokens(&base_prov, &req_b4).unwrap();
    let (_, pi_toks_b, _) = collect_tokens(&pi_prov, &req_b4).unwrap();
    let (_, rs_toks_b, _) = collect_tokens(&rs_prov, &req_b4).unwrap();
    assert_eq!(
        base_toks_b[0] as u64,
        reference["prompt_outputs"][1]["base"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        pi_toks_b[0] as u64,
        reference["prompt_outputs"][1]["pi_style_lora"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        rs_toks_b[0] as u64,
        reference["prompt_outputs"][1]["all_projections_rslora"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );

    if device.is_cuda() && candle_llm::decode::graph::cuda_graphs_enabled() {
        let rec = pi_prov.last_decode_record().unwrap();
        assert_lora_cuda_graphs_clean(&rec, false);
    }

    // Interleaved overlapping multi-provider residency + shared-prefix checkpoint reuse without cross-contamination.
    let follow_a = make_req(
        vec![
            Message::user(prompt_a_str.clone()),
            Message::user(" t3".to_string()),
        ],
        4,
        true,
    );
    // Warm up and interleave checkpoint-enabled turns across simultaneous base, pi, and rs providers.
    for _ in 0..3 {
        let (c_base, t_base, _) = collect_tokens(&base_prov, &follow_a).unwrap();
        assert_eq!(execution_adapter_digest(&c_base), None);

        let (c_pi, t_pi, _) = collect_tokens(&pi_prov, &follow_a).unwrap();
        assert_eq!(
            execution_adapter_digest(&c_pi).as_deref(),
            Some(pi_validated.identity.adapter_digest.as_str())
        );

        let (c_rs, t_rs, _) = collect_tokens(&rs_prov, &follow_a).unwrap();
        assert_eq!(
            execution_adapter_digest(&c_rs).as_deref(),
            Some(rs_validated.identity.adapter_digest.as_str())
        );

        assert_ne!(t_pi[0], t_base[0]);
        assert_ne!(t_pi[0], t_rs[0]);
    }
    assert!(base_prov.prefix_cache_resident_bytes() > 0);
    assert!(pi_prov.prefix_cache_resident_bytes() > 0);
    assert!(rs_prov.prefix_cache_resident_bytes() > 0);
    // Repeat identical turns through cached providers vs uncached pi provider to confirm exact parity.
    let (follow_pi_cached, follow_toks_cached, _) = collect_tokens(&pi_prov, &follow_a).unwrap();
    let (follow_pi_uncached, follow_toks_uncached, _) =
        collect_tokens(&uncached_pi, &follow_a).unwrap();
    assert_eq!(follow_toks_cached, follow_toks_uncached);
    assert_eq!(
        execution_adapter_digest(&follow_pi_cached),
        execution_adapter_digest(&follow_pi_uncached)
    );
    let (_, follow_base_toks, _) = collect_tokens(&base_prov, &follow_a).unwrap();
    let (_, follow_rs_toks, _) = collect_tokens(&rs_prov, &follow_a).unwrap();
    assert_ne!(follow_toks_cached[0], follow_base_toks[0]);
    assert_ne!(follow_toks_cached[0], follow_rs_toks[0]);

    // Eviction & reload: drop adapted provider, reload fresh, and verify identical output and identity.
    base_prov.synchronize_before_release().unwrap();
    pi_prov.synchronize_before_release().unwrap();
    rs_prov.synchronize_before_release().unwrap();
    drop(pi_prov);
    let reloaded_pi = LlamaProvider::load(&pi_spec_graphs).unwrap();
    assert_eq!(reloaded_pi.adapter_identity(), Some(&pi_validated.identity));
    let (reloaded_comp, reloaded_toks, _) = collect_tokens(&reloaded_pi, &req_a4).unwrap();
    assert_eq!(reloaded_toks, pi_toks_a);
    assert_eq!(
        execution_adapter_digest(&reloaded_comp).as_deref(),
        Some(pi_validated.identity.adapter_digest.as_str())
    );

    // Request memory refusal & cancellation under active adapter.
    {
        let _budget = EnvVarGuard::set(AVAILABLE_MEMORY_OVERRIDE, "1");
        let mem_err = reloaded_pi
            .generate(&req_a4, &mut |_| {})
            .expect_err("1-byte request budget must refuse cleanly");
        assert!(
            matches!(mem_err, CoreError::RequestResourceExhausted(_)),
            "{mem_err:?}"
        );
    }
    let cancel_pre = CancelFlag::new();
    cancel_pre.cancel();
    let mut cancelled_req = req_a4.clone();
    cancelled_req.cancel = cancel_pre;
    let cancel_err = collect_tokens(&reloaded_pi, &cancelled_req)
        .expect_err("cancelled request must fail with Canceled");
    assert!(matches!(cancel_err, CoreError::Canceled), "{cancel_err:?}");

    let mid_cancel = CancelFlag::new();
    let mid_trigger = mid_cancel.clone();
    let mut mid_req = req_a4.clone();
    mid_req.cancel = mid_cancel;
    let mid_out = reloaded_pi
        .generate(&mid_req, &mut |ev| {
            if matches!(ev, StreamEvent::Token { .. }) {
                mid_trigger.cancel();
            }
        })
        .unwrap();
    assert_eq!(mid_out.finish_reason, Some(CoreFinish::Cancelled));

    // Provider stays usable after refusal and cancellation.
    let (after_comp, after_toks, _) = collect_tokens(&reloaded_pi, &req_a4).unwrap();
    assert_eq!(after_toks, pi_toks_a);
    assert_eq!(
        execution_adapter_digest(&after_comp).as_deref(),
        Some(pi_validated.identity.adapter_digest.as_str())
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen38_lora_micro_peft_parity_candle");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_27b_pi_lora_qualification_candle_cuda() {
    let base_snapshot = std::env::var("BONSAI_QWEN38_SNAPSHOT")
        .unwrap_or_else(|_| panic!("set BONSAI_QWEN38_SNAPSHOT"));
    let adapter_snapshot = std::env::var("PI_QWEN38_27B_ADAPTER_SNAPSHOT")
        .unwrap_or_else(|_| panic!("set PI_QWEN38_27B_ADAPTER_SNAPSHOT"));

    let cpu_forced = std::env::var_os("CANDLE_LLM_DEVICE")
        .is_some_and(|s| s.to_string_lossy().eq_ignore_ascii_case("cpu"));
    assert!(
        cfg!(feature = "cuda") && !cpu_forced,
        "qwen38_27b_pi_lora_qualification_candle_cuda requires --features cuda and a CUDA GPU"
    );

    let fixture: Value = serde_json::from_str(FIXTURE_JSON).unwrap();
    let base_spec = LoadSpec::dense(base_snapshot.clone());
    let adapter_spec = LlmAdapterSpec::from_source(adapter_snapshot.clone())
        .with_expected_digest(fixture["adapter"]["adapter_digest"].as_str().unwrap())
        .with_expected_base_model(fixture["base_model"]["repository"].as_str().unwrap())
        .with_expected_base_config_sha256(fixture["base_model"]["config_sha256"].as_str().unwrap());
    let adapted_spec = base_spec.clone().with_adapter_spec(adapter_spec.clone());

    let validated = validate_qwen_adapter_load(&adapted_spec).unwrap().unwrap();
    let prompts: Vec<(String, String)> = fixture["reference"]["decoding"]["prompt_suite"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p["id"].as_str().unwrap().to_string(),
                p["prompt"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let max_new_tokens = fixture["reference"]["decoding"]["max_new_tokens"]
        .as_u64()
        .unwrap() as u32;

    let build_req = |prompt: &str| TextLlmRequest {
        messages: vec![Message::user(prompt.to_string())],
        sampling: Sampling::greedy(),
        max_new_tokens,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    };

    // 1. Base Qwen3.8-27B run (run first, record outputs, then synchronize and drop before adapted load).
    let (base_outputs, base_caps_snapshot) = {
        let base_provider = LlamaProvider::load(&base_spec).unwrap();
        assert_eq!(base_provider.adapter_identity(), None);
        assert_eq!(base_provider.load_report().unwrap().adapter, None);
        let caps = base_provider.descriptor().capabilities.clone();
        assert!(caps.supports_lora_adapter);
        assert!(caps.supports_tools);
        assert!(caps.supports_thinking);
        assert!(caps.supports_reasoning_effort);
        assert!(caps.supports_preserve_thinking);
        assert!(caps.supports_vision);

        let mut out = BTreeMap::new();
        for (pid, prompt) in &prompts {
            let (completed, toks, text) =
                collect_tokens(&base_provider, &build_req(prompt)).unwrap();
            assert_eq!(execution_adapter_digest(&completed), None);
            out.insert(pid.clone(), (toks, text));
        }
        base_provider.synchronize_before_release().unwrap();
        (out, caps)
    };

    // 2. Adapted Qwen3.8-27B + Pi LoRA run with full contract verification.
    let adapted_provider = LlamaProvider::load(&adapted_spec).unwrap();
    assert_eq!(
        adapted_provider.adapter_identity(),
        Some(&validated.identity)
    );
    assert_eq!(
        adapted_provider.load_report().unwrap().adapter.as_ref(),
        Some(&validated.identity)
    );
    let adapted_caps = &adapted_provider.descriptor().capabilities;
    assert!(adapted_caps.supports_lora_adapter);
    assert_eq!(
        adapted_caps.supports_tools,
        base_caps_snapshot.supports_tools
    );
    assert_eq!(
        adapted_caps.supports_thinking,
        base_caps_snapshot.supports_thinking
    );
    assert_eq!(
        adapted_caps.supports_reasoning_effort,
        base_caps_snapshot.supports_reasoning_effort
    );
    assert_eq!(
        adapted_caps.supports_preserve_thinking,
        base_caps_snapshot.supports_preserve_thinking
    );
    assert_eq!(
        adapted_caps.supports_vision,
        base_caps_snapshot.supports_vision
    );
    assert_eq!(
        adapted_caps.supported_constraints,
        base_caps_snapshot.supported_constraints
    );

    let mut prompt_results = Vec::new();
    let mut diverged = false;
    for (pid, prompt) in &prompts {
        let req = build_req(prompt);
        let (completed, toks, text) = collect_tokens(&adapted_provider, &req).unwrap();
        assert_eq!(
            execution_adapter_digest(&completed).as_deref(),
            Some(validated.identity.adapter_digest.as_str())
        );
        let (base_toks, base_text) = &base_outputs[pid];
        if toks != *base_toks {
            diverged = true;
        }
        if let Some(rec) = adapted_provider.last_decode_record() {
            if candle_llm::decode::graph::cuda_graphs_enabled() {
                assert_lora_cuda_graphs_clean(&rec, true);
            }
        }
        prompt_results.push(json!({
            "id": pid,
            "base_tokens": base_toks,
            "base_text": base_text,
            "adapted_tokens": toks,
            "adapted_text": text,
            "diverges_from_base": toks != *base_toks,
        }));
    }
    assert!(
        diverged,
        "Pi LoRA adapted Qwen3.8-27B must diverge behaviorally from unadapted base on qualification prompts"
    );

    // Follow-up conversation turn exercising prefix reuse and eviction/cancellation/memory refusal.
    let assistant_reply = {
        let text = &base_outputs[&prompts[0].0].1;
        if text.trim().is_empty() {
            "Understood.".to_string()
        } else {
            text.clone()
        }
    };
    let follow_turn = TextLlmRequest {
        messages: vec![
            Message::user(prompts[0].1.clone()),
            Message {
                role: Role::Assistant,
                content: vec![Content::text(assistant_reply)],
                thinking: None,
                tool_calls: Vec::new(),
            },
            Message::user("Continue concisely in one sentence.".to_string()),
        ],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        prefix_checkpoints: Some(PrefixCheckpointPolicy::with_document(
            core_llm::PrefixDocumentSpan::Messages { count: 1 },
        )),
        ..Default::default()
    };
    let (follow_comp, follow_toks, _) = collect_tokens(&adapted_provider, &follow_turn).unwrap();
    assert!(!follow_toks.is_empty());
    assert_eq!(
        execution_adapter_digest(&follow_comp).as_deref(),
        Some(validated.identity.adapter_digest.as_str())
    );

    // CUDA request memory refusal via strict override leaves adapter and prefix state intact.
    {
        let _budget = EnvVarGuard::set(AVAILABLE_MEMORY_OVERRIDE, "1");
        let err = adapted_provider
            .generate(&build_req(&prompts[0].1), &mut |_| {})
            .expect_err("1-byte CUDA memory budget must refuse cleanly");
        assert!(
            matches!(err, CoreError::RequestResourceExhausted(_)),
            "{err:?}"
        );
    }

    // Cancellation leaves adapter and prefix isolation intact.
    let cancel = CancelFlag::new();
    cancel.cancel();
    let mut cancelled_req = build_req(&prompts[0].1);
    cancelled_req.cancel = cancel;
    let cancel_err = collect_tokens(&adapted_provider, &cancelled_req)
        .expect_err("pre-cancelled request must fail with Canceled");
    assert!(matches!(cancel_err, CoreError::Canceled), "{cancel_err:?}");

    adapted_provider.synchronize_before_release().unwrap();
    drop(adapted_provider);

    if let Ok(receipt_path) = std::env::var("QWEN38_LORA_RECEIPT_OUT") {
        let receipt = json!({
            "schema_version": 1,
            "backend": "candle-cuda",
            "base_model": fixture["base_model"]["repository"],
            "base_revision": fixture["base_model"]["revision"],
            "adapter_repository": fixture["adapter"]["repository"],
            "adapter_revision": fixture["adapter"]["revision"],
            "adapter_digest": validated.identity.adapter_digest,
            "mapped_projection_count": validated.identity.mapped_projection_count,
            "prompts": prompt_results,
        });
        std::fs::write(receipt_path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen38_27b_pi_lora_qualification_candle_cuda");
}
