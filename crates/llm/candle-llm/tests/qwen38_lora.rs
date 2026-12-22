#![allow(unused_macros)]
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_llm::candle_layers::adapt::Adapter;
use candle_llm::candle_layers::llm_projection::Projection;
use candle_llm::decode::{generate_step, GenerationConfig, GraphRunner};
use candle_llm::device::{compute_dtype, select_device};
use candle_llm::models::{Qwen35Config, Qwen35Model};
use candle_llm::primitives::Weights;
use candle_llm::LlamaProvider;
use candle_nn::{Linear, Module};
use core_llm::adapter::{validate_qwen_adapter_load, QwenLoraProjection, SafetensorsDType};
use core_llm::{
    CancelFlag, Channel, Constraint, ConstraintKind, Content, Error as CoreError,
    FinishReason as CoreFinish, ImageRef, JsonSchema, LlmAdapterSpec, LoadSpec, Message,
    PrefixCheckpointPolicy, ReasoningEffort, Role, Sampling, StreamEvent, TextLlm, TextLlmRequest,
    ThinkingMode, ToolSpec, AVAILABLE_MEMORY_OVERRIDE,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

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

fn delta_vec(adapted: &[f32], base: &[f32]) -> Vec<f32> {
    assert_eq!(adapted.len(), base.len(), "delta vector lengths must match");
    adapted.iter().zip(base).map(|(a, b)| a - b).collect()
}

fn sha256_f32_le_hex(vals: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for v in vals {
        hasher.update(v.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn topk_logits_json(logits: &[f32], k: usize) -> Vec<Value> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed
        .into_iter()
        .take(k)
        .map(|(id, logit)| json!({ "token_id": id, "logit": logit }))
        .collect()
}

fn greedy_match_fraction(got: &[u32], want: &[u32]) -> f64 {
    let len = got.len().min(want.len());
    if len == 0 {
        return 0.0;
    }
    let matches = got.iter().zip(want).filter(|(a, b)| a == b).count();
    matches as f64 / len as f64
}

fn verify_installed_lora_factor_dtypes(
    model: &Qwen35Model,
    validated: &core_llm::ValidatedLlmAdapter,
) {
    let compute = model.compute_dtype();
    for item in &validated.projections {
        let proj = model
            .lora_projection(item.layer, item.projection)
            .unwrap_or_else(|| {
                panic!(
                    "missing adapted projection layer {} `{}`",
                    item.layer,
                    item.projection.peft_suffix()
                )
            });
        let adapt = proj.adapt_linear().expect("adapted projection");
        assert_eq!(adapt.frozen_adapter_preparation_count(), 1);
        assert_eq!(adapt.adapters.len(), 1);
        let expected_dtype = match (item.dtype, compute) {
            (SafetensorsDType::F32, _) => DType::F32,
            (_, DType::F32) => DType::F32,
            (SafetensorsDType::BF16, _) => DType::BF16,
            (SafetensorsDType::F16, _) => DType::F16,
        };
        let (a, b) = match &adapt.adapters[0] {
            Adapter::Lora { a, b, .. } => (a, b),
            _ => panic!("expected Adapter::Lora"),
        };
        assert_eq!(
            a.dtype(),
            expected_dtype,
            "layer {} `{}` lora_A dtype {:?} != expected {:?}",
            item.layer,
            item.projection.peft_suffix(),
            a.dtype(),
            expected_dtype
        );
        assert_eq!(
            b.dtype(),
            expected_dtype,
            "layer {} `{}` lora_B dtype {:?} != expected {:?}",
            item.layer,
            item.projection.peft_suffix(),
            b.dtype(),
            expected_dtype
        );
        let expected_bytes =
            a.elem_count() * a.dtype().size_in_bytes() + b.elem_count() * b.dtype().size_in_bytes();
        assert_eq!(
            adapt.frozen_adapter_bytes(),
            expected_bytes,
            "layer {} `{}` PreparedLora must not retain redundant downcast copies",
            item.layer,
            item.projection.peft_suffix()
        );
    }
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

    let f32_tol = &fixture["reference"]["tolerances"]["micro_f32"];
    let f32_max_diff = f32_tol["max_abs_diff"].as_f64().unwrap() as f32;
    let f32_min_cos = f32_tol["min_cosine_similarity"]
        .as_f64()
        .unwrap()
        .max(0.999999);
    let f32_top1_required = f32_tol["top1_argmax_match_required"].as_bool().unwrap();

    let bf16_tol = &fixture["reference"]["tolerances"]["micro_bf16"];
    let bf16_max_diff = bf16_tol["max_abs_diff"].as_f64().unwrap() as f32;
    let bf16_min_cos = bf16_tol["min_cosine_similarity"].as_f64().unwrap();
    let bf16_top1_required = bf16_tol["top1_argmax_match_required"].as_bool().unwrap();

    let work = common::Fixture::new("candle-qwen38-lora-micro-", None);
    let (base_dir, pi_dir, rs_dir) = write_micro_bundle(&work, &reference);

    // 1. Direct projection checks for reference vectors AND all 12 QwenLoraProjection variants.
    // Factors stay in F32 (never downcast to BF16) on both F32 and BF16 base projections.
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
        let base_w_f32 = parse_f32_tensor(&reference["base_weights"][&w_key], &device);
        let lora_a_t = parse_f32_tensor(
            &reference["adapters"][adapter_name]["tensors"][&a_key],
            &device,
        )
        .t()
        .unwrap()
        .contiguous()
        .unwrap();
        let lora_b_t = parse_f32_tensor(
            &reference["adapters"][adapter_name]["tensors"][&b_key],
            &device,
        )
        .t()
        .unwrap()
        .contiguous()
        .unwrap();
        let x_vec = parse_f32_vec(&chk["input"]);
        let x_len = x_vec.len();
        let x_f32 = Tensor::from_vec(x_vec, (1, x_len), &device).unwrap();

        let base_proj_f32 = Projection::Dense(Linear::new(base_w_f32.clone(), None));
        let adapted_proj_f32 = base_proj_f32
            .with_lora(lora_a_t.clone(), lora_b_t.clone(), scale, DType::F32)
            .unwrap();

        let got_base_f32 = tensor_to_f32_vec(&base_proj_f32.forward(&x_f32).unwrap());
        let got_adapted_f32 = tensor_to_f32_vec(&adapted_proj_f32.forward(&x_f32).unwrap());
        let want_base = parse_f32_vec(&chk["base_output"]);
        let want_adapted = parse_f32_vec(&chk["adapted_output"]);
        check_vector_tolerance(
            &format!("{id}.f32.base"),
            &got_base_f32,
            &want_base,
            f32_max_diff,
            f32_min_cos,
            false,
        );
        check_vector_tolerance(
            &format!("{id}.f32.adapted"),
            &got_adapted_f32,
            &want_adapted,
            f32_max_diff,
            f32_min_cos,
            false,
        );

        if dtype != DType::F32 {
            let base_w_bf16 = base_w_f32.to_dtype(dtype).unwrap();
            let x_bf16 = x_f32.to_dtype(dtype).unwrap();
            let base_proj_bf16 = Projection::Dense(Linear::new(base_w_bf16.clone(), None));
            let adapted_proj_bf16 = base_proj_bf16
                .with_lora(lora_a_t.clone(), lora_b_t.clone(), scale, dtype)
                .unwrap();
            let expected_bytes = (base_w_bf16.elem_count() * dtype.size_in_bytes()
                + (lora_a_t.elem_count() + lora_b_t.elem_count()) * DType::F32.size_in_bytes())
                as u64;
            assert_eq!(adapted_proj_bf16.resident_bytes(), Some(expected_bytes));
            let got_base_bf16 = tensor_to_f32_vec(&base_proj_bf16.forward(&x_bf16).unwrap());
            let got_adapted_bf16 = tensor_to_f32_vec(&adapted_proj_bf16.forward(&x_bf16).unwrap());
            check_vector_tolerance(
                &format!("{id}.bf16.base"),
                &got_base_bf16,
                &want_base,
                bf16_max_diff,
                bf16_min_cos,
                false,
            );
            check_vector_tolerance(
                &format!("{id}.bf16.adapted"),
                &got_adapted_bf16,
                &want_adapted,
                bf16_max_diff,
                bf16_min_cos,
                false,
            );
            let peft_delta = tensor_to_f32_vec(
                &x_bf16
                    .to_dtype(DType::F32)
                    .unwrap()
                    .matmul(&lora_a_t)
                    .unwrap()
                    .matmul(&lora_b_t)
                    .unwrap()
                    .affine(scale, 0.0)
                    .unwrap(),
            );
            let got_delta = delta_vec(&got_adapted_bf16, &got_base_bf16);
            check_vector_tolerance(
                &format!("{id}.bf16_plus_f32_lora_delta"),
                &got_delta,
                &peft_delta,
                bf16_max_diff,
                bf16_min_cos,
                false,
            );
        }
    }

    // Verify all 12 QwenLoraProjection variants apply and compose cleanly with F32 LoRA factors.
    let rs_resolved = reference["adapters"]["all_projections_rslora"]["resolved"]
        .as_array()
        .unwrap();
    let mut covered_variants = BTreeSet::new();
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
        let base_w_f32 = parse_f32_tensor(&reference["base_weights"][&w_key], &device);
        let raw_a = parse_f32_tensor(
            &reference["adapters"]["all_projections_rslora"]["tensors"][a_key],
            &device,
        );
        let raw_b = parse_f32_tensor(
            &reference["adapters"]["all_projections_rslora"]["tensors"][b_key],
            &device,
        );
        assert_eq!(base_w_f32.dims2().unwrap(), (out_f, in_f));

        let x_raw: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.17) - 0.5).collect();
        let x_f32 = Tensor::from_vec(x_raw.clone(), (1, 1, in_f), &device).unwrap();
        let lora_a_t = raw_a.t().unwrap().contiguous().unwrap();
        let lora_b_t = raw_b.t().unwrap().contiguous().unwrap();

        let base_proj_f32 = Projection::Dense(Linear::new(base_w_f32.clone(), None));
        let adapted_proj_f32 = base_proj_f32
            .with_lora(lora_a_t.clone(), lora_b_t.clone(), scale, DType::F32)
            .unwrap();
        let y_adapted_f32 = tensor_to_f32_vec(&adapted_proj_f32.forward(&x_f32).unwrap());
        let y_base_f32 = tensor_to_f32_vec(&base_proj_f32.forward(&x_f32).unwrap());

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
            &format!("variant_f32_base_{suffix}"),
            &y_base_f32,
            &ref_base,
            f32_max_diff,
            f32_min_cos,
            false,
        );
        check_vector_tolerance(
            &format!("variant_f32_adapted_{suffix}"),
            &y_adapted_f32,
            &ref_adapted,
            f32_max_diff,
            f32_min_cos,
            false,
        );

        if dtype != DType::F32 {
            let base_w_bf16 = base_w_f32.to_dtype(dtype).unwrap();
            let x_bf16 = x_f32.to_dtype(dtype).unwrap();
            let base_proj_bf16 = Projection::Dense(Linear::new(base_w_bf16, None));
            let adapted_proj_bf16 = base_proj_bf16
                .with_lora(lora_a_t.clone(), lora_b_t.clone(), scale, dtype)
                .unwrap();
            let y_base_bf16 = tensor_to_f32_vec(&base_proj_bf16.forward(&x_bf16).unwrap());
            let y_adapted_bf16 = tensor_to_f32_vec(&adapted_proj_bf16.forward(&x_bf16).unwrap());
            check_vector_tolerance(
                &format!("variant_bf16_adapted_{suffix}"),
                &y_adapted_bf16,
                &ref_adapted,
                bf16_max_diff,
                bf16_min_cos,
                false,
            );
            let peft_delta = tensor_to_f32_vec(
                &x_bf16
                    .to_dtype(DType::F32)
                    .unwrap()
                    .squeeze(1)
                    .unwrap()
                    .matmul(&lora_a_t)
                    .unwrap()
                    .matmul(&lora_b_t)
                    .unwrap()
                    .affine(scale, 0.0)
                    .unwrap(),
            );
            check_vector_tolerance(
                &format!("variant_bf16_f32_delta_{suffix}"),
                &delta_vec(&y_adapted_bf16, &y_base_bf16),
                &peft_delta,
                bf16_max_diff,
                bf16_min_cos,
                false,
            );
        }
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

    verify_installed_lora_factor_dtypes(&pi_model, &pi_validated);
    verify_installed_lora_factor_dtypes(&rs_model, &rs_validated);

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

        let mut base_got_logits: Option<Vec<f32>> = None;
        let mut base_got_hidden: Option<Vec<f32>> = None;
        let ref_base_logits = parse_f32_vec(&p_entry["base"]["last_logits"]);
        let ref_base_hidden = parse_f32_vec(&p_entry["base"]["last_hidden_normalized"]);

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
            let want_hidden = parse_f32_vec(&want["last_hidden_normalized"]);
            let want_logits = parse_f32_vec(&want["last_logits"]);
            let want_argmax = want["argmax_next_token"].as_u64().unwrap() as usize;

            if case_name == "base" {
                base_got_logits = Some(last_logits.clone());
                base_got_hidden = Some(last_hidden.clone());
            }

            if dtype == DType::F32 {
                check_vector_tolerance(
                    &format!("{pid}.{case_name}.hidden_norm"),
                    &last_hidden,
                    &want_hidden,
                    f32_max_diff,
                    f32_min_cos,
                    false,
                );
                check_vector_tolerance(
                    &format!("{pid}.{case_name}.logits"),
                    &last_logits,
                    &want_logits,
                    f32_max_diff,
                    f32_min_cos,
                    f32_top1_required,
                );
            } else {
                // On GPU (`BF16`), the tiny d=8 RMSNorm amplifies BF16 base rounding (~0.035 on
                // hidden_norm). Compare raw outputs against frozen f64 by cosine + exact argmax,
                // and verify the LoRA-minus-base delta accurately isolates adapter precision.
                let hidden_cos = cosine_similarity(&last_hidden, &want_hidden);
                assert!(
                    hidden_cos >= bf16_min_cos,
                    "{pid}.{case_name}.hidden_norm cosine {hidden_cos} below {bf16_min_cos}"
                );
                let logits_cos = cosine_similarity(&last_logits, &want_logits);
                assert!(
                    logits_cos >= bf16_min_cos,
                    "{pid}.{case_name}.logits cosine {logits_cos} below {bf16_min_cos}"
                );
                if bf16_top1_required {
                    assert_eq!(
                        argmax_idx(&last_logits),
                        want_argmax,
                        "{pid}.{case_name}.logits top-1 argmax mismatch"
                    );
                }
                if case_name != "base" {
                    let got_logits_delta =
                        delta_vec(&last_logits, base_got_logits.as_ref().unwrap());
                    let ref_logits_delta = delta_vec(&want_logits, &ref_base_logits);
                    let got_hidden_delta =
                        delta_vec(&last_hidden, base_got_hidden.as_ref().unwrap());
                    let ref_hidden_delta = delta_vec(&want_hidden, &ref_base_hidden);
                    check_vector_tolerance(
                        &format!("{pid}.{case_name}.logits_delta_vs_base"),
                        &got_logits_delta,
                        &ref_logits_delta,
                        0.05,
                        bf16_min_cos,
                        false,
                    );
                    check_vector_tolerance(
                        &format!("{pid}.{case_name}.hidden_delta_vs_base"),
                        &got_hidden_delta,
                        &ref_hidden_delta,
                        0.08,
                        bf16_min_cos,
                        false,
                    );
                }
            }
            assert_eq!(argmax_idx(&last_logits), want_argmax);

            if case_name == "pi_style_lora" {
                let next_tok = want_argmax as u32;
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
                let next_want_hidden = parse_f32_vec(&next_want["last_hidden_normalized"]);
                let next_want_logits = parse_f32_vec(&next_want["last_logits"]);
                let next_want_argmax = next_want["argmax_next_token"].as_u64().unwrap() as usize;

                if dtype == DType::F32 {
                    check_vector_tolerance(
                        &format!("{pid}.pi_style_next_step.hidden_norm"),
                        &got_step_hidden,
                        &next_want_hidden,
                        f32_max_diff,
                        f32_min_cos,
                        false,
                    );
                    check_vector_tolerance(
                        &format!("{pid}.pi_style_next_step.logits"),
                        &got_step_logits,
                        &next_want_logits,
                        f32_max_diff,
                        f32_min_cos,
                        f32_top1_required,
                    );
                } else {
                    let step_hidden_cos = cosine_similarity(&got_step_hidden, &next_want_hidden);
                    assert!(
                        step_hidden_cos >= bf16_min_cos,
                        "{pid}.pi_style_next_step.hidden_norm cosine {step_hidden_cos} below {bf16_min_cos}"
                    );
                    let step_logits_cos = cosine_similarity(&got_step_logits, &next_want_logits);
                    assert!(
                        step_logits_cos >= bf16_min_cos,
                        "{pid}.pi_style_next_step.logits cosine {step_logits_cos} below {bf16_min_cos}"
                    );
                    if bf16_top1_required {
                        assert_eq!(
                            argmax_idx(&got_step_logits),
                            next_want_argmax,
                            "{pid}.pi_style_next_step.logits top-1 argmax mismatch"
                        );
                    }
                }
                assert_eq!(argmax_idx(&got_step_logits), next_want_argmax);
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

struct Prompt27bRecord {
    id: String,
    prompt_ids: Vec<i32>,
    base_tokens: Vec<u32>,
    base_step0_logits: Vec<f32>,
    adapted_tokens: Vec<u32>,
    adapted_step0_logits: Vec<f32>,
}

fn verify_live_projection_peft_parity(
    model: &Qwen35Model,
    validated: &core_llm::ValidatedLlmAdapter,
    device: &Device,
) -> Vec<Value> {
    verify_installed_lora_factor_dtypes(model, validated);
    let compute = model.compute_dtype();
    let mut seen_variants = BTreeSet::new();
    let mut parity_rows = Vec::new();

    for item in &validated.projections {
        if !seen_variants.insert(item.projection) {
            continue;
        }
        let proj = model
            .lora_projection(item.layer, item.projection)
            .expect("validated LoRA projection exists on decoder");
        let adapt = proj.adapt_linear().expect("adapted projection");
        let base_linear = adapt.dense_base().expect("dense base linear");
        let (a_t, b_t, scale) = match &adapt.adapters[0] {
            Adapter::Lora { a, b, scale, .. } => (a, b, *scale),
            _ => panic!("expected Adapter::Lora"),
        };

        let x_raw: Vec<f32> = (0..2 * item.in_features)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let x = Tensor::from_vec(x_raw, (1, 2, item.in_features), device)
            .unwrap()
            .to_dtype(compute)
            .unwrap();

        let y_base_t = base_linear.forward(&x).unwrap();
        let y_adapted_t = proj.forward(&x).unwrap();
        let y_base = tensor_to_f32_vec(&y_base_t);
        let y_adapted = tensor_to_f32_vec(&y_adapted_t);

        let peft_delta_t = (x
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((2, item.in_features))
            .unwrap()
            .matmul(&a_t.to_dtype(DType::F32).unwrap())
            .unwrap()
            .matmul(&b_t.to_dtype(DType::F32).unwrap())
            .unwrap()
            .reshape((1, 2, item.out_features))
            .unwrap()
            * scale)
            .unwrap();
        let peft_delta = tensor_to_f32_vec(&peft_delta_t);
        let peft_additive =
            tensor_to_f32_vec(&(&y_base_t + &peft_delta_t.to_dtype(compute).unwrap()).unwrap());

        let w_merged = (base_linear.weight().to_dtype(DType::F32).unwrap()
            + (b_t
                .to_dtype(DType::F32)
                .unwrap()
                .t()
                .unwrap()
                .contiguous()
                .unwrap()
                .matmul(
                    &a_t.to_dtype(DType::F32)
                        .unwrap()
                        .t()
                        .unwrap()
                        .contiguous()
                        .unwrap(),
                )
                .unwrap()
                * scale)
                .unwrap())
        .unwrap()
        .to_dtype(compute)
        .unwrap();
        let mut y_merged_t = x.broadcast_matmul(&w_merged.t().unwrap()).unwrap();
        if let Some(bias) = base_linear.bias() {
            y_merged_t = y_merged_t.broadcast_add(bias).unwrap();
        }
        let y_merged = tensor_to_f32_vec(&y_merged_t);

        let got_delta = delta_vec(&y_adapted, &y_base);
        let expected_quantized_delta = delta_vec(&peft_additive, &y_base);
        let delta_cos = cosine_similarity(&got_delta, &expected_quantized_delta);
        let raw_f32_delta_cos = cosine_similarity(&got_delta, &peft_delta);
        let add_cos = cosine_similarity(&y_adapted, &peft_additive);
        let merged_cos = cosine_similarity(&y_adapted, &y_merged);
        let add_diff = max_abs_diff(&y_adapted, &peft_additive);
        let merged_diff = max_abs_diff(&y_adapted, &y_merged);
        let add_scale = peft_additive.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let merged_scale = y_merged.iter().map(|v| v.abs()).fold(1.0f32, f32::max);

        assert!(
            delta_cos >= 0.999,
            "27B projection layer {} `{}` PEFT delta cosine {} < 0.999 (raw_f32_delta_cos={raw_f32_delta_cos})",
            item.layer,
            item.projection.peft_suffix(),
            delta_cos
        );
        assert!(
            add_cos >= 0.9999 && add_diff <= 0.02 * add_scale,
            "27B projection layer {} `{}` additive mismatch: cos={add_cos} diff={add_diff}",
            item.layer,
            item.projection.peft_suffix()
        );
        assert!(
            merged_cos >= 0.9995 && merged_diff <= 0.05 * merged_scale,
            "27B projection layer {} `{}` merged-weight mismatch: cos={merged_cos} diff={merged_diff}",
            item.layer,
            item.projection.peft_suffix()
        );

        parity_rows.push(json!({
            "layer": item.layer,
            "projection": item.projection.peft_suffix(),
            "factor_dtype": format!("{:?}", a_t.dtype()),
            "delta_cosine": delta_cos,
            "raw_f32_delta_cosine": raw_f32_delta_cos,
            "additive_cosine": add_cos,
            "additive_max_abs_diff": add_diff,
            "merged_cosine": merged_cos,
            "merged_max_abs_diff": merged_diff,
        }));
    }
    assert!(!parity_rows.is_empty());
    parity_rows
}

fn find_reference_prompt_entry<'a>(reference: &'a Value, pid: &str) -> Option<&'a Value> {
    if let Some(arr) = reference["prompts"].as_array() {
        arr.iter().find(|item| item["id"].as_str() == Some(pid))
    } else if let Some(obj) = reference["prompts"].as_object() {
        obj.get(pid)
    } else {
        None
    }
}

fn verify_logits_against_reference(
    label: &str,
    got_logits: &[f32],
    entry: &Value,
    dense_key: &str,
    topk_key: &str,
    min_cos: f64,
) -> f64 {
    if let Some(dense_arr) = entry.get(dense_key).and_then(Value::as_array) {
        let want: Vec<f32> = dense_arr
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(got_logits.len(), want.len(), "{label}: vocab size mismatch");
        let cos = cosine_similarity(got_logits, &want);
        assert!(
            cos >= min_cos,
            "{label}: step0 cosine {cos} below tolerance {min_cos}"
        );
        return cos;
    }
    if let Some(topk_arr) = entry.get(topk_key).and_then(Value::as_array) {
        assert!(!topk_arr.is_empty(), "{label}: empty {topk_key}");
        let mut got_sub = Vec::with_capacity(topk_arr.len());
        let mut want_sub = Vec::with_capacity(topk_arr.len());
        let mut best_ref_id = 0usize;
        let mut best_ref_logit = f32::NEG_INFINITY;
        for row in topk_arr {
            let (id, logit) = if let Some(obj) = row.as_object() {
                let id = obj["token_id"].as_u64().unwrap() as usize;
                let logit = obj["logit"].as_f64().unwrap() as f32;
                (id, logit)
            } else {
                let pair = row.as_array().expect("topk pair array");
                (
                    pair[0].as_u64().unwrap() as usize,
                    pair[1].as_f64().unwrap() as f32,
                )
            };
            if logit > best_ref_logit {
                best_ref_logit = logit;
                best_ref_id = id;
            }
            got_sub.push(got_logits[id]);
            want_sub.push(logit);
        }
        let cos = cosine_similarity(&got_sub, &want_sub);
        assert!(
            cos >= min_cos,
            "{label}: step0 topk cosine {cos} below tolerance {min_cos}"
        );
        assert_eq!(
            argmax_idx(got_logits),
            best_ref_id,
            "{label}: step0 argmax mismatch vs reference topk"
        );
        return cos;
    }
    panic!("{label}: QWEN38_LORA_REFERENCE_JSON entry missing `{dense_key}` or `{topk_key}`");
}

fn verify_27b_reference_parity(
    reference: &Value,
    records: &[Prompt27bRecord],
    real_27b_tol: &Value,
) -> Value {
    let min_cos = real_27b_tol["step0_logits_min_cosine_similarity"]
        .as_f64()
        .unwrap();
    let min_greedy = real_27b_tol["greedy_token_match_min_fraction"]
        .as_f64()
        .unwrap();
    let mut rows = Vec::new();
    for rec in records {
        let entry = find_reference_prompt_entry(reference, &rec.id)
            .unwrap_or_else(|| panic!("QWEN38_LORA_REFERENCE_JSON missing prompt `{}`", rec.id));
        if let Some(ref_prompt_ids) = entry.get("prompt_ids").and_then(Value::as_array) {
            let want_ids: Vec<i32> = ref_prompt_ids
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            assert_eq!(
                rec.prompt_ids, want_ids,
                "prompt `{}` tokenized ids diverged from frozen reference",
                rec.id
            );
        }
        let adapted_cos = verify_logits_against_reference(
            &format!("{}.adapted", rec.id),
            &rec.adapted_step0_logits,
            entry,
            "adapted_step0_logits",
            "adapted_step0_topk",
            min_cos,
        );
        let base_cos =
            if entry.get("base_step0_logits").is_some() || entry.get("base_step0_topk").is_some() {
                Some(verify_logits_against_reference(
                    &format!("{}.base", rec.id),
                    &rec.base_step0_logits,
                    entry,
                    "base_step0_logits",
                    "base_step0_topk",
                    min_cos,
                ))
            } else {
                None
            };
        let want_adapted_tokens: Vec<u32> = entry["adapted_tokens"]
            .as_array()
            .unwrap_or_else(|| {
                panic!(
                    "QWEN38_LORA_REFERENCE_JSON `{}` missing `adapted_tokens`",
                    rec.id
                )
            })
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let greedy_frac = greedy_match_fraction(&rec.adapted_tokens, &want_adapted_tokens);
        assert!(
            greedy_frac >= min_greedy,
            "prompt `{}` adapted greedy token match fraction {greedy_frac} below {min_greedy}",
            rec.id
        );
        rows.push(json!({
            "id": rec.id,
            "adapted_step0_cosine": adapted_cos,
            "base_step0_cosine": base_cos,
            "greedy_token_match_fraction": greedy_frac,
            "min_cosine_threshold": min_cos,
            "min_greedy_match_threshold": min_greedy,
        }));
    }
    json!({
        "verified": true,
        "prompts": rows,
    })
}

fn verify_27b_reasoning_efforts(
    provider: &LlamaProvider,
    efforts: &[ReasoningEffort],
    expected_digest: &str,
) -> Vec<Value> {
    assert!(
        !efforts.is_empty(),
        "Qwen3.8-27B adapted provider must advertise reasoning_efforts"
    );
    let mut results = Vec::new();
    for &effort in efforts {
        let req = TextLlmRequest {
            messages: vec![Message::user(
                "Compute 17 + 25 and state only the final integer.".to_string(),
            )],
            sampling: Sampling::greedy(),
            max_new_tokens: 192,
            seed: Some(0),
            thinking: ThinkingMode::Enabled,
            reasoning_effort: Some(effort),
            ..Default::default()
        };
        let mut thinking_stream = String::new();
        let mut content_stream = String::new();
        let mut thinking_tokens = 0usize;
        let mut content_tokens = 0usize;
        let completed = provider
            .generate_with_execution_report(&req, &mut |ev| {
                if let StreamEvent::Token { text, channel, .. } = ev {
                    match channel {
                        Channel::Commentary => panic!("unexpected commentary channel"),
                        Channel::Thinking => {
                            thinking_tokens += 1;
                            thinking_stream.push_str(&text);
                        }
                        Channel::Content => {
                            content_tokens += 1;
                            content_stream.push_str(&text);
                        }
                    }
                }
            })
            .unwrap_or_else(|e| panic!("reasoning effort {effort:?} failed: {e:?}"));
        assert_eq!(
            execution_adapter_digest(&completed).as_deref(),
            Some(expected_digest)
        );
        assert_eq!(
            thinking_stream,
            completed.output.thinking.as_deref().unwrap_or(""),
            "Channel::Thinking stream must reconstruct output.thinking ({effort:?})"
        );
        assert_eq!(
            content_stream, completed.output.text,
            "Channel::Content stream must reconstruct output.text ({effort:?})"
        );
        assert!(
            thinking_tokens > 0 && (thinking_tokens + content_tokens) > 0,
            "ThinkingMode::Enabled ({effort:?}) must stream tokens cleanly"
        );
        results.push(json!({
            "effort": format!("{effort:?}"),
            "thinking_tokens": thinking_tokens,
            "content_tokens": content_tokens,
            "thinking_chars": thinking_stream.len(),
            "content_chars": content_stream.len(),
            "adapter_digest": expected_digest,
        }));
    }
    results
}

fn verify_27b_tool_call_and_continuation(provider: &LlamaProvider, expected_digest: &str) -> Value {
    let weather_tool = ToolSpec::new(
        "get_weather",
        "Get the current weather for a given city.",
        json!({
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name, e.g. 'Paris'."
                }
            },
            "required": ["location"]
        }),
    );
    let user_msg = Message::user(
        "What is the weather in Paris right now? Call the get_weather tool immediately."
            .to_string(),
    );
    let req1 = TextLlmRequest {
        messages: vec![user_msg.clone()],
        sampling: Sampling::greedy(),
        max_new_tokens: 128,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        tools: vec![weather_tool.clone()],
        ..Default::default()
    };
    let mut streamed_text = String::new();
    let comp1 = provider
        .generate_with_execution_report(&req1, &mut |ev| {
            if let StreamEvent::Token {
                text,
                channel: Channel::Content,
                ..
            } = ev
            {
                streamed_text.push_str(&text);
            }
        })
        .unwrap();
    assert_eq!(
        execution_adapter_digest(&comp1).as_deref(),
        Some(expected_digest)
    );
    assert_eq!(
        streamed_text, comp1.output.text,
        "Channel::Content stream must match tool-turn output.text"
    );
    assert!(
        !comp1.output.text.contains("<tool_call>") && !comp1.output.text.contains("<function="),
        "raw tool markup leaked into text: {:?}",
        comp1.output.text
    );
    let call = comp1
        .output
        .tool_calls
        .iter()
        .find(|c| c.name == "get_weather")
        .unwrap_or_else(|| {
            panic!(
                "expected get_weather ToolCall, got tool_calls={:?} text={:?}",
                comp1.output.tool_calls, comp1.output.text
            )
        })
        .clone();

    let assistant_msg =
        Message::assistant(comp1.output.text.clone()).with_tool_calls(comp1.output.tool_calls);
    let tool_msg = Message::text(
        Role::Tool,
        json!({ "location": "Paris", "temperature_c": 18, "condition": "sunny" }).to_string(),
    );
    let req2 = TextLlmRequest {
        messages: vec![user_msg, assistant_msg, tool_msg],
        sampling: Sampling::greedy(),
        max_new_tokens: 64,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        tools: vec![weather_tool],
        ..Default::default()
    };
    let (comp2, toks2, text2) = collect_tokens(provider, &req2).unwrap();
    assert_eq!(
        execution_adapter_digest(&comp2).as_deref(),
        Some(expected_digest)
    );
    assert!(
        !toks2.is_empty() && !text2.trim().is_empty(),
        "Role::Tool continuation must produce non-empty answer text"
    );
    json!({
        "tool_name": call.name,
        "tool_arguments": call.arguments,
        "continuation_tokens": toks2.len(),
        "continuation_text": text2,
        "adapter_digest": expected_digest,
    })
}

fn verify_27b_constrained_json(provider: &LlamaProvider, expected_digest: &str) -> Value {
    let json_req = TextLlmRequest {
        messages: vec![Message::user(
            "Return a JSON object with field status set to ok.".to_string(),
        )],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        constraint: Some(Constraint::Json),
        ..Default::default()
    };
    let (json_comp, _, json_text) = collect_tokens(provider, &json_req).unwrap();
    assert_eq!(
        execution_adapter_digest(&json_comp).as_deref(),
        Some(expected_digest)
    );
    let parsed_json: Value = serde_json::from_str(&json_text)
        .unwrap_or_else(|e| panic!("Constraint::Json failed to parse `{json_text}`: {e}"));

    let raw_schema = json!({
        "type": "object",
        "properties": {
            "status": { "type": "string", "enum": ["ok", "error"] },
            "verified": { "type": "boolean" }
        },
        "required": ["status", "verified"],
        "additionalProperties": false
    });
    let compiled = JsonSchema::compile(&raw_schema).unwrap();
    let schema_req = TextLlmRequest {
        messages: vec![Message::user(
            "Emit JSON with status equal to \"ok\" and verified equal to true.".to_string(),
        )],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        constraint: Some(Constraint::JsonSchema(compiled.clone())),
        ..Default::default()
    };
    let (schema_comp, _, schema_text) = collect_tokens(provider, &schema_req).unwrap();
    assert_eq!(
        execution_adapter_digest(&schema_comp).as_deref(),
        Some(expected_digest)
    );
    assert!(
        compiled.accepts(&schema_text),
        "Constraint::JsonSchema output must satisfy compiled schema: `{schema_text}`"
    );
    let parsed_schema: Value = serde_json::from_str(&schema_text).unwrap();
    let obj = parsed_schema.as_object().expect("schema output object");
    assert!(
        matches!(
            obj.get("status").and_then(Value::as_str),
            Some("ok" | "error")
        ) && obj.get("verified").and_then(Value::as_bool).is_some(),
        "parsed schema object mismatch: {parsed_schema}"
    );
    json!({
        "json_text": json_text,
        "parsed_json": parsed_json,
        "schema_text": schema_text,
        "parsed_schema": parsed_schema,
        "adapter_digest": expected_digest,
    })
}

fn verify_27b_vision(provider: &LlamaProvider, expected_digest: &str) -> Value {
    let (w, h) = (256u32, 256u32);
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        pixels.extend_from_slice(&[205u8, 35, 35]);
    }
    let img = ImageRef::new(w, h, pixels).unwrap();
    let req = TextLlmRequest {
        messages: vec![Message {
            role: Role::User,
            content: vec![
                Content::Image(img),
                Content::text("What is the dominant color of this image? Answer with one word."),
            ],
            thinking: None,
            tool_calls: Vec::new(),
        }],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    };
    let (comp, toks, text) = collect_tokens(provider, &req).unwrap();
    assert_eq!(
        execution_adapter_digest(&comp).as_deref(),
        Some(expected_digest)
    );
    assert!(
        !toks.is_empty() && !text.trim().is_empty(),
        "vision conditioning on adapted Qwen3.8-27B must emit non-empty output"
    );
    assert!(
        text.to_lowercase().contains("red"),
        "vision conditioning on solid red 256x256 image must ground on red, got {text:?}"
    );
    json!({
        "image_width": w,
        "image_height": h,
        "tokens": toks.len(),
        "answer": text,
        "adapter_digest": expected_digest,
    })
}

fn verify_27b_prefix_reuse(
    provider: &LlamaProvider,
    prompt0: &str,
    assistant_reply: &str,
    expected_digest: &str,
) -> Value {
    let checkpoint_policy = Some(PrefixCheckpointPolicy::with_document(
        core_llm::PrefixDocumentSpan::Messages { count: 1 },
    ));
    let turn1 = TextLlmRequest {
        messages: vec![
            Message::user(prompt0.to_string()),
            Message {
                role: Role::Assistant,
                content: vec![Content::text(assistant_reply.to_string())],
                thinking: None,
                tool_calls: Vec::new(),
            },
            Message::user("Continue concisely in one sentence.".to_string()),
        ],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        prefix_checkpoints: checkpoint_policy,
        ..Default::default()
    };
    let (comp1, toks1, _) = collect_tokens(provider, &turn1).unwrap();
    assert!(!toks1.is_empty());
    assert_eq!(
        execution_adapter_digest(&comp1).as_deref(),
        Some(expected_digest)
    );
    let turn1_hits = comp1
        .output
        .decode
        .as_ref()
        .map_or(0, |d| d.prefix_hit_tokens);
    assert!(
        provider.prefix_cache_resident_bytes() > 0,
        "prefix checkpoint turn1 must populate resident prefix cache"
    );

    let turn2 = TextLlmRequest {
        messages: vec![
            Message::user(prompt0.to_string()),
            Message {
                role: Role::Assistant,
                content: vec![Content::text(assistant_reply.to_string())],
                thinking: None,
                tool_calls: Vec::new(),
            },
            Message::user("Summarize in five words.".to_string()),
        ],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        prefix_checkpoints: checkpoint_policy,
        ..Default::default()
    };
    let (comp2, toks2, _) = collect_tokens(provider, &turn2).unwrap();
    assert!(!toks2.is_empty());
    assert_eq!(
        execution_adapter_digest(&comp2).as_deref(),
        Some(expected_digest)
    );
    let turn2_hits = comp2
        .output
        .decode
        .as_ref()
        .map_or(0, |d| d.prefix_hit_tokens);
    assert!(
        turn2_hits > 0,
        "repeated-prefix follow-up turn must hit resident LoRA prefix cache (turn2_hits={turn2_hits})"
    );
    json!({
        "turn1_prefix_hit_tokens": turn1_hits,
        "turn2_prefix_hit_tokens": turn2_hits,
        "prefix_cache_resident_bytes": provider.prefix_cache_resident_bytes(),
        "adapter_digest": expected_digest,
    })
}

fn verify_27b_refusal_and_cancellation(
    provider: &LlamaProvider,
    req0: &TextLlmRequest,
    expected_toks0: &[u32],
    expected_digest: &str,
) -> Value {
    // 1. Request-level CUDA memory refusal + post-refusal recovery parity.
    // Size the refused request above any reclaimable prefix-cache checkpoints (while remaining
    // within Qwen3.8's 262,144-token context) so admission cannot satisfy it by evicting cache.
    {
        let _budget = EnvVarGuard::set(AVAILABLE_MEMORY_OVERRIDE, "1");
        let refuse_req = TextLlmRequest {
            max_new_tokens: 65_536,
            ..req0.clone()
        };
        let err = provider
            .generate(&refuse_req, &mut |_| {})
            .expect_err("1-byte CUDA memory budget must refuse cleanly");
        assert!(
            matches!(err, CoreError::RequestResourceExhausted(_)),
            "{err:?}"
        );
    }
    let (after_refusal_comp, after_refusal_toks, _) = collect_tokens(provider, req0).unwrap();
    assert_eq!(
        execution_adapter_digest(&after_refusal_comp).as_deref(),
        Some(expected_digest)
    );
    assert_eq!(
        after_refusal_toks, expected_toks0,
        "adapted output must recover identically after CUDA memory refusal"
    );

    // 2. Pre-inference cancellation.
    let cancel_pre = CancelFlag::new();
    cancel_pre.cancel();
    let mut cancelled_req = req0.clone();
    cancelled_req.cancel = cancel_pre;
    let cancel_err = collect_tokens(provider, &cancelled_req)
        .expect_err("pre-cancelled request must fail with Canceled");
    assert!(matches!(cancel_err, CoreError::Canceled), "{cancel_err:?}");

    // 3. Mid-stream cancellation after first token + recovery parity.
    let cancel_mid = CancelFlag::new();
    let mid_trigger = cancel_mid.clone();
    let mut mid_req = req0.clone();
    mid_req.cancel = cancel_mid;
    let mut tokens_before_cancel = 0usize;
    let mid_out = provider
        .generate(&mid_req, &mut |ev| {
            if matches!(ev, StreamEvent::Token { .. }) {
                tokens_before_cancel += 1;
                mid_trigger.cancel();
            }
        })
        .unwrap();
    assert_eq!(mid_out.finish_reason, Some(CoreFinish::Cancelled));
    assert!(tokens_before_cancel >= 1);

    let (after_cancel_comp, after_cancel_toks, _) = collect_tokens(provider, req0).unwrap();
    assert_eq!(
        execution_adapter_digest(&after_cancel_comp).as_deref(),
        Some(expected_digest)
    );
    assert_eq!(
        after_cancel_toks, expected_toks0,
        "adapted output must recover identically after mid-stream cancellation"
    );
    json!({
        "request_refusal_verified": true,
        "post_refusal_recovery_parity": true,
        "pre_cancel_verified": true,
        "mid_stream_tokens_before_cancel": tokens_before_cancel,
        "mid_stream_finish_reason": "Cancelled",
        "post_cancel_recovery_parity": true,
    })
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

    // 1. Base Qwen3.8-27B run (record tokens + step0 logits, synchronize and drop before adapted load).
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
            let req = build_req(prompt);
            let (prompt_ids, step0_logits) = base_provider.step0_logits(&req).unwrap();
            let step0_sha256 = sha256_f32_le_hex(&step0_logits);
            let (completed, toks, text) = collect_tokens(&base_provider, &req).unwrap();
            assert_eq!(execution_adapter_digest(&completed), None);
            out.insert(
                pid.clone(),
                (prompt_ids, step0_logits, step0_sha256, toks, text),
            );
        }
        base_provider.synchronize_before_release().unwrap();
        (out, caps)
    };

    // 2. Adapted Qwen3.8-27B + Pi LoRA load + F32 factor retention + live projection PEFT parity.
    let adapted_provider = LlamaProvider::load(&adapted_spec).unwrap();
    let expected_digest = validated.identity.adapter_digest.as_str();
    assert_eq!(
        adapted_provider.adapter_identity(),
        Some(&validated.identity)
    );
    assert_eq!(
        adapted_provider.load_report().unwrap().adapter.as_ref(),
        Some(&validated.identity)
    );
    let adapted_caps = adapted_provider.descriptor().capabilities.clone();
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

    let adapted_model = adapted_provider
        .qwen35_model()
        .expect("adapted Qwen3.8-27B hosts Qwen35Model");
    let projection_parity =
        verify_live_projection_peft_parity(adapted_model, &validated, adapted_model.device());

    // 3. Frozen prompt suite step-0 logits + greedy continuations + divergence + CUDA graphs.
    let mut prompt_records = Vec::new();
    let mut prompt_results = Vec::new();
    let mut diverged = false;
    let mut last_cuda_graphs_summary = Value::Null;
    for (pid, prompt) in &prompts {
        let req = build_req(prompt);
        let (prompt_ids, adapted_step0_logits) = adapted_provider.step0_logits(&req).unwrap();
        let adapted_step0_sha256 = sha256_f32_le_hex(&adapted_step0_logits);
        let (completed, toks, text) = collect_tokens(&adapted_provider, &req).unwrap();
        assert_eq!(
            execution_adapter_digest(&completed).as_deref(),
            Some(expected_digest)
        );
        let (base_prompt_ids, base_step0_logits, base_step0_sha256, base_toks, base_text) =
            &base_outputs[pid];
        assert_eq!(&prompt_ids, base_prompt_ids);
        let step0_cos = cosine_similarity(&adapted_step0_logits, base_step0_logits);
        let step0_diff = max_abs_diff(&adapted_step0_logits, base_step0_logits);
        if toks != *base_toks || step0_diff > 0.0 {
            diverged = true;
        }
        if let Some(rec) = adapted_provider.last_decode_record() {
            if candle_llm::decode::graph::cuda_graphs_enabled() {
                assert_lora_cuda_graphs_clean(&rec, true);
            }
            last_cuda_graphs_summary = json!({
                "graph_path": rec.cuda_graphs.graph_path(),
                "captured": rec.cuda_graphs.captured,
                "replayed": rec.cuda_graphs.replayed,
                "fallback_reason": rec.cuda_graphs.fallback_reason,
            });
        }
        prompt_results.push(json!({
            "id": pid,
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "base_tokens": base_toks,
            "base_text": base_text,
            "base_step0_argmax": argmax_idx(base_step0_logits),
            "base_step0_logits_sha256": base_step0_sha256,
            "base_step0_topk": topk_logits_json(base_step0_logits, 32),
            "adapted_tokens": toks,
            "adapted_text": text,
            "adapted_step0_argmax": argmax_idx(&adapted_step0_logits),
            "adapted_step0_logits_sha256": adapted_step0_sha256,
            "adapted_step0_topk": topk_logits_json(&adapted_step0_logits, 32),
            "base_adapted_step0_cosine": step0_cos,
            "base_adapted_step0_max_abs_diff": step0_diff,
            "diverges_from_base": toks != *base_toks,
        }));
        prompt_records.push(Prompt27bRecord {
            id: pid.clone(),
            prompt_ids,
            base_tokens: base_toks.clone(),
            base_step0_logits: base_step0_logits.clone(),
            adapted_tokens: toks,
            adapted_step0_logits,
        });
    }
    assert!(
        diverged,
        "Pi LoRA adapted Qwen3.8-27B must diverge behaviorally from unadapted base on qualification prompts"
    );

    let reference_comparison = if let Ok(ref_path) = std::env::var("QWEN38_LORA_REFERENCE_JSON") {
        let raw = std::fs::read_to_string(&ref_path).unwrap_or_else(|e| {
            panic!("failed reading QWEN38_LORA_REFERENCE_JSON={ref_path}: {e}")
        });
        let ref_val: Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
            panic!("invalid JSON in QWEN38_LORA_REFERENCE_JSON={ref_path}: {e}")
        });
        verify_27b_reference_parity(
            &ref_val,
            &prompt_records,
            &fixture["reference"]["tolerances"]["real_27b_bf16"],
        )
    } else {
        Value::Null
    };

    // 4. Reasoning efforts, tool calling, constrained JSON, vision, prefix reuse, refusal/cancel.
    let reasoning_results = verify_27b_reasoning_efforts(
        &adapted_provider,
        &adapted_caps.reasoning_efforts,
        expected_digest,
    );
    let tool_results = verify_27b_tool_call_and_continuation(&adapted_provider, expected_digest);
    let json_results = verify_27b_constrained_json(&adapted_provider, expected_digest);
    let vision_results = verify_27b_vision(&adapted_provider, expected_digest);

    let assistant_reply = {
        let text = &base_outputs[&prompts[0].0].4;
        if text.trim().is_empty() {
            "Understood.".to_string()
        } else {
            text.clone()
        }
    };
    let prefix_results = verify_27b_prefix_reuse(
        &adapted_provider,
        &prompts[0].1,
        &assistant_reply,
        expected_digest,
    );

    let req0 = build_req(&prompts[0].1);
    let mut cancel_refusal_results = verify_27b_refusal_and_cancellation(
        &adapted_provider,
        &req0,
        &prompt_records[0].adapted_tokens,
        expected_digest,
    );

    adapted_provider.synchronize_before_release().unwrap();
    drop(adapted_provider);

    // 5. Load-time CUDA admission refusal (pricing F32 resident factors) + eviction/reload parity.
    let base_cuda_est = LlamaProvider::load_memory_estimate(&base_spec, true).unwrap();
    let adapted_cuda_est = LlamaProvider::load_memory_estimate(&adapted_spec, true).unwrap();
    assert!(
        adapted_cuda_est.cast_copy_bytes - base_cuda_est.cast_copy_bytes
            == adapted_cuda_est.source_bytes - base_cuda_est.source_bytes,
        "27B CUDA admission must price F32 resident adapter factors at 4 B/elem"
    );
    assert!(
        adapted_cuda_est.device_required_bytes.unwrap()
            > base_cuda_est.device_required_bytes.unwrap()
    );
    {
        let base_device_budget = base_cuda_est.device_required_bytes.unwrap().to_string();
        let _budget = EnvVarGuard::set(AVAILABLE_MEMORY_OVERRIDE, &base_device_budget);
        let load_refused = LlamaProvider::load(&adapted_spec)
            .err()
            .expect("adapted load exceeding base CUDA budget must refuse at load admission");
        assert!(
            matches!(load_refused, CoreError::InvalidRequest(ref msg) if msg.contains("load admission:")),
            "{load_refused:?}"
        );
    }
    if let Some(obj) = cancel_refusal_results.as_object_mut() {
        obj.insert("load_admission_refusal_verified".into(), json!(true));
        obj.insert(
            "load_estimate_base_device_bytes".into(),
            json!(base_cuda_est.device_required_bytes),
        );
        obj.insert(
            "load_estimate_adapted_device_bytes".into(),
            json!(adapted_cuda_est.device_required_bytes),
        );
        obj.insert(
            "load_estimate_cast_copy_delta_bytes".into(),
            json!(adapted_cuda_est.cast_copy_bytes - base_cuda_est.cast_copy_bytes),
        );
    }

    let reloaded_base_parity = {
        let base_reloaded = LlamaProvider::load(&base_spec).unwrap();
        assert_eq!(base_reloaded.adapter_identity(), None);
        let (comp, toks, _) = collect_tokens(&base_reloaded, &req0).unwrap();
        assert_eq!(execution_adapter_digest(&comp), None);
        assert_eq!(
            toks, prompt_records[0].base_tokens,
            "base reload after adapter eviction must remain bit/token identical"
        );
        base_reloaded.synchronize_before_release().unwrap();
        true
    };
    let (reloaded_adapted_parity, reloaded_digest) = {
        let adapted_reloaded = LlamaProvider::load(&adapted_spec).unwrap();
        assert_eq!(
            adapted_reloaded.adapter_identity(),
            Some(&validated.identity)
        );
        let (comp, toks, _) = collect_tokens(&adapted_reloaded, &req0).unwrap();
        let got_digest = execution_adapter_digest(&comp);
        assert_eq!(got_digest.as_deref(), Some(expected_digest));
        assert_eq!(
            toks, prompt_records[0].adapted_tokens,
            "adapted reload after eviction must produce identical greedy tokens"
        );
        adapted_reloaded.synchronize_before_release().unwrap();
        (true, got_digest)
    };

    let receipt = json!({
        "schema_version": 2,
        "backend": "candle-cuda",
        "base_model": fixture["base_model"]["repository"],
        "base_revision": fixture["base_model"]["revision"],
        "adapter_repository": fixture["adapter"]["repository"],
        "adapter_revision": fixture["adapter"]["revision"],
        "adapter_digest": validated.identity.adapter_digest,
        "mapped_projection_count": validated.identity.mapped_projection_count,
        "cuda_graphs_enabled": candle_llm::decode::graph::cuda_graphs_enabled(),
        "cuda_graphs": last_cuda_graphs_summary,
        "projection_parity": projection_parity,
        "prompts": prompt_results,
        "reference_comparison": reference_comparison,
        "witnesses": {
            "reasoning_efforts": reasoning_results,
            "tool_call_and_continuation": tool_results,
            "constrained_json": json_results,
            "vision_image": vision_results,
            "prefix_reuse": prefix_results,
            "refusal_and_cancellation": cancel_refusal_results,
            "eviction_and_reload": {
                "reloaded_base_parity": reloaded_base_parity,
                "reloaded_adapted_parity": reloaded_adapted_parity,
                "reloaded_adapter_digest": reloaded_digest,
            }
        }
    });
    if let Ok(receipt_path) = std::env::var("QWEN38_LORA_RECEIPT_OUT") {
        if let Some(parent) = Path::new(&receipt_path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap();
            }
        }
        std::fs::write(receipt_path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
    }
    println!(
        "\nQWEN38_LORA_RECEIPT_JSON {}",
        serde_json::to_string(&receipt).unwrap()
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen38_27b_pi_lora_qualification_candle_cuda");
}
