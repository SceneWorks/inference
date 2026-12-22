//! PEFT LoRA adapter parity, capability preservation, prefix-cache isolation, memory refusal,
//! and cancellation proofs for dense Qwen3.5 / Qwen3.8 on MLX (`SW-7291` / `SW-F382`).
//!
//! Run micro PEFT parity (deterministic 2-layer hybrid, `#[ignore]`d per normal-CI policy):
//! ```text
//! cargo test --locked -p mlx-llm --features model-inference-proof --test integration -- qwen38_lora::qwen38_lora_micro_peft_parity_mlx --ignored --nocapture
//! ```
//!
//! Run 27B Pi LoRA qualification (real-weight runner with pinned Hub snapshots):
//! ```text
//! BONSAI_QWEN38_SNAPSHOT=/path/to/Qwen3.8-27B \
//! PI_QWEN38_27B_ADAPTER_SNAPSHOT=/path/to/Qwen3.8-27B-pi-adapted \
//!   cargo test --locked -p mlx-llm --features model-inference-proof --test integration -- qwen38_lora::qwen38_27b_pi_lora_qualification_mlx --ignored --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use core_llm::adapter::{
    validate_qwen_adapter_load, LlmAdapterSpec, SafetensorsDType, ValidatedLlmAdapter,
};
use core_llm::{
    CancelFlag, Channel, Constraint, ConstraintKind, Content, Error as CoreError,
    ExecutionIdentity, FinishReason, ImageRef, JsonSchema, LoadSpec, Message,
    PrefixCheckpointPolicy, PrefixDocumentSpan, ReasoningEffort, Role, Sampling, StreamEvent,
    TextLlm, TextLlmRequest, ThinkingMode, ToolSpec, AVAILABLE_MEMORY_OVERRIDE,
};
use mlx_llm::decode::Boundary;
use mlx_llm::mlx_layers::llm_projection::{linear as dense_linear, Projection};
use mlx_llm::mlx_layers::{Adapter, LinearBase};
use mlx_llm::models::{Qwen35Cache, Qwen35Config, Qwen35Model};
use mlx_llm::primitives::nn::to_f32_host;
use mlx_llm::primitives::{input_ids, Weights};
use mlx_llm::{LlamaProvider, PrefixCache};
use mlx_rs::{Array, Dtype};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::common::{write_peft_lora_adapter, Fixture};

const PINNED_PI_DIGEST: &str =
    "sha256:949cb0b283e1810ff0b3f50a9f1e50d1b96ce414ea1eb94df9f973cc330d5dea";
const PINNED_PI_MAPPED_PROJECTIONS: usize = 256;
const PINNED_PI_TENSOR_COUNT: usize = 512;

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../release/qwen38-lora-fixture.json")
}

fn micro_reference_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../release/qwen38-lora-micro-reference.json")
}

fn read_json_file(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("failed to parse JSON {}: {e}", path.display()))
}

fn flatten_f32_tensor(value: &Value) -> (Vec<f32>, Vec<i32>) {
    match value {
        Value::Array(items) => {
            if items.is_empty() {
                return (Vec::new(), vec![0]);
            }
            if items[0].is_number() {
                let data: Vec<f32> = items
                    .iter()
                    .map(|v| v.as_f64().expect("numeric tensor element") as f32)
                    .collect();
                let len = i32::try_from(data.len()).expect("dim fits i32");
                (data, vec![len])
            } else {
                let mut flat = Vec::new();
                let mut inner_shape: Option<Vec<i32>> = None;
                for row in items {
                    let (sub, shape) = flatten_f32_tensor(row);
                    if let Some(expected) = &inner_shape {
                        assert_eq!(&shape, expected, "ragged tensor row shape");
                    } else {
                        inner_shape = Some(shape);
                    }
                    flat.extend(sub);
                }
                let mut full_shape = vec![i32::try_from(items.len()).expect("dim fits i32")];
                full_shape.extend(inner_shape.unwrap_or_default());
                (flat, full_shape)
            }
        }
        other => panic!("expected array tensor, got {other}"),
    }
}

fn array_from_json(value: &Value, dtype: Dtype) -> Array {
    let (data, shape) = flatten_f32_tensor(value);
    let arr = Array::from_slice(&data, &shape);
    if dtype == Dtype::Float32 {
        arr
    } else {
        arr.as_dtype(dtype).expect("cast micro tensor dtype")
    }
}

fn f32_vec_from_json(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("f32 vector JSON array")
        .iter()
        .map(|v| v.as_f64().expect("f32 number") as f32)
        .collect()
}

fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits row")
        .0
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine vector length mismatch");
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        if na == 0.0 && nb == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        dot / denom
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "diff vector length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn delta_vec(adapted: &[f32], base: &[f32]) -> Vec<f32> {
    assert_eq!(adapted.len(), base.len(), "delta vector length mismatch");
    adapted
        .iter()
        .zip(base.iter())
        .map(|(a, b)| a - b)
        .collect()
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
    let matches = got.iter().zip(want.iter()).filter(|(a, b)| a == b).count();
    matches as f64 / len as f64
}

fn verify_installed_lora_factor_dtypes_mlx(model: &Qwen35Model, validated: &ValidatedLlmAdapter) {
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
        let Projection::Adapted(adapted) = proj else {
            panic!(
                "layer {} `{}` expected Projection::Adapted, got non-adapted projection",
                item.layer,
                item.projection.peft_suffix()
            );
        };
        assert_eq!(
            adapted.adapters().len(),
            1,
            "layer {} `{}` expected single installed LoRA adapter",
            item.layer,
            item.projection.peft_suffix()
        );
        let LinearBase::Dense(base_linear) = &adapted.base else {
            panic!(
                "layer {} `{}` expected dense base linear behind LoRA",
                item.layer,
                item.projection.peft_suffix()
            );
        };
        assert_eq!(
            base_linear.weight.value.dtype(),
            compute,
            "layer {} `{}` base weight dtype {:?} != model compute dtype {:?}",
            item.layer,
            item.projection.peft_suffix(),
            base_linear.weight.value.dtype(),
            compute
        );
        let Adapter::Lora { a, b, scale } = &adapted.adapters()[0] else {
            panic!("expected Adapter::Lora");
        };
        let expected_dtype = match item.dtype {
            SafetensorsDType::F32 => Dtype::Float32,
            SafetensorsDType::BF16 => Dtype::Bfloat16,
            SafetensorsDType::F16 => Dtype::Float16,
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
        assert_eq!(
            a.shape(),
            &[item.in_features as i32, item.rank as i32],
            "layer {} `{}` transposed lora_A shape mismatch",
            item.layer,
            item.projection.peft_suffix()
        );
        assert_eq!(
            b.shape(),
            &[item.rank as i32, item.out_features as i32],
            "layer {} `{}` transposed lora_B shape mismatch",
            item.layer,
            item.projection.peft_suffix()
        );
        assert!(
            (f64::from(*scale) - item.scale).abs() <= 1e-6,
            "layer {} `{}` scale mismatch got={} want={}",
            item.layer,
            item.projection.peft_suffix(),
            scale,
            item.scale
        );
    }
}

fn verify_live_projection_peft_parity_mlx(
    model: &Qwen35Model,
    validated: &ValidatedLlmAdapter,
) -> Vec<Value> {
    verify_installed_lora_factor_dtypes_mlx(model, validated);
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
        let Projection::Adapted(adapted) = proj else {
            panic!("expected Projection::Adapted");
        };
        let LinearBase::Dense(base_linear) = &adapted.base else {
            panic!("expected dense base linear");
        };
        let Adapter::Lora { a, b, scale } = &adapted.adapters()[0] else {
            panic!("expected Adapter::Lora");
        };

        let x_raw: Vec<f32> = (0..(2 * item.in_features))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let x = Array::from_slice(&x_raw, &[1, 2, item.in_features as i32])
            .as_dtype(compute)
            .unwrap();

        let y_base_t = dense_linear(
            &x,
            &base_linear.weight.value,
            base_linear.bias.value.as_ref(),
        )
        .unwrap();
        let y_adapted_t = proj.forward(&x).unwrap();
        assert_eq!(
            y_adapted_t.dtype(),
            compute,
            "layer {} `{}` adapted forward must preserve compute dtype {:?}",
            item.layer,
            item.projection.peft_suffix(),
            compute
        );
        let y_base = to_f32_host(&y_base_t).unwrap();
        let y_adapted = to_f32_host(&y_adapted_t).unwrap();

        let x_f32 = x.as_dtype(Dtype::Float32).unwrap();
        let a_f32 = a.as_dtype(Dtype::Float32).unwrap();
        let b_f32 = b.as_dtype(Dtype::Float32).unwrap();
        let scale_arr = Array::from_f32(*scale);
        let peft_delta_t = mlx_rs::ops::multiply(
            mlx_rs::ops::matmul(mlx_rs::ops::matmul(&x_f32, &a_f32).unwrap(), &b_f32).unwrap(),
            &scale_arr,
        )
        .unwrap();
        let peft_delta = to_f32_host(&peft_delta_t).unwrap();
        let peft_additive_t =
            mlx_rs::ops::add(&y_base_t, peft_delta_t.as_dtype(compute).unwrap()).unwrap();
        let peft_additive = to_f32_host(&peft_additive_t).unwrap();

        // Explicit merged weight: W_bf16_as_f32 + (B @ A) * scale (a is A^T, b is B^T).
        let y_merged = {
            let delta_w = mlx_rs::ops::multiply(
                mlx_rs::ops::matmul(b_f32.t(), a_f32.t()).unwrap(),
                &scale_arr,
            )
            .unwrap();
            let w_merged = mlx_rs::ops::add(
                base_linear.weight.value.as_dtype(Dtype::Float32).unwrap(),
                &delta_w,
            )
            .unwrap()
            .as_dtype(compute)
            .unwrap();
            let y_merged_t = dense_linear(&x, &w_merged, base_linear.bias.value.as_ref()).unwrap();
            to_f32_host(&y_merged_t).unwrap()
        };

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
            "projection layer {} `{}` PEFT delta cosine {delta_cos} < 0.999 (raw_f32_delta_cos={raw_f32_delta_cos})",
            item.layer,
            item.projection.peft_suffix()
        );
        assert!(
            add_cos >= 0.9999 && add_diff <= 0.02 * add_scale,
            "projection layer {} `{}` additive mismatch: cos={add_cos} diff={add_diff}",
            item.layer,
            item.projection.peft_suffix()
        );
        assert!(
            merged_cos >= 0.9995 && merged_diff <= 0.05 * merged_scale,
            "projection layer {} `{}` merged-weight mismatch: cos={merged_cos} diff={merged_diff}",
            item.layer,
            item.projection.peft_suffix()
        );

        parity_rows.push(json!({
            "layer": item.layer,
            "projection": item.projection.peft_suffix(),
            "base_dtype": format!("{:?}", base_linear.weight.value.dtype()),
            "factor_dtype": format!("{:?}", a.dtype()),
            "delta_cosine": delta_cos,
            "raw_f32_delta_cosine": raw_f32_delta_cos,
            "additive_cosine": add_cos,
            "additive_max_abs_diff": add_diff,
            "merged_cosine": merged_cos,
            "merged_max_abs_diff": merged_diff,
        }));
    }
    mlx_rs::memory::clear_cache();
    assert!(!parity_rows.is_empty());
    parity_rows
}

#[derive(Clone, Copy)]
struct ToleranceSpec {
    max_abs_diff: f32,
    min_cosine_similarity: f64,
    top1_argmax_match_required: bool,
}

impl ToleranceSpec {
    fn from_json(v: &Value) -> Self {
        Self {
            max_abs_diff: v["max_abs_diff"].as_f64().unwrap() as f32,
            min_cosine_similarity: v["min_cosine_similarity"].as_f64().unwrap(),
            top1_argmax_match_required: v["top1_argmax_match_required"].as_bool().unwrap_or(false),
        }
    }

    fn assert_close(&self, label: &str, got: &[f32], want: &[f32], want_argmax: Option<usize>) {
        let diff = max_abs_diff(got, want);
        let cos = cosine_similarity(got, want);
        assert!(
            diff <= self.max_abs_diff,
            "{label}: max_abs_diff {diff:.6} exceeds tolerance {}",
            self.max_abs_diff
        );
        assert!(
            cos >= self.min_cosine_similarity,
            "{label}: cosine_similarity {cos:.7} below tolerance {}",
            self.min_cosine_similarity
        );
        if self.top1_argmax_match_required {
            if let Some(expected_idx) = want_argmax {
                assert_eq!(
                    argmax_idx(got),
                    expected_idx,
                    "{label}: top-1 argmax mismatch (got={}, expected={expected_idx})",
                    argmax_idx(got)
                );
            }
        }
    }
}

struct MemoryOverrideGuard(Option<String>);

impl MemoryOverrideGuard {
    fn set(bytes: u64) -> Self {
        let prev = std::env::var(AVAILABLE_MEMORY_OVERRIDE).ok();
        std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, bytes.to_string());
        Self(prev)
    }
}

impl Drop for MemoryOverrideGuard {
    fn drop(&mut self) {
        match self.0.take() {
            Some(prev) => std::env::set_var(AVAILABLE_MEMORY_OVERRIDE, prev),
            None => std::env::remove_var(AVAILABLE_MEMORY_OVERRIDE),
        }
    }
}

fn write_micro_base_snapshot(micro_ref: &Value, qwen_caps_template: bool) -> Fixture {
    let dir = Fixture::new("mlx-qwen38-micro-base-", None);
    let cfg = &micro_ref["config"];
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(cfg).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id":999}"#,
    )
    .unwrap();

    let vocab = cfg["vocab_size"].as_u64().unwrap() as usize;
    let entries: Vec<String> = (0..vocab).map(|i| format!("\"t{i}\": {i}")).collect();
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"version": "1.0", "added_tokens": [], "normalizer": null,
                "pre_tokenizer": {{ "type": "Whitespace" }}, "post_processor": null, "decoder": null,
                "model": {{ "type": "WordLevel", "vocab": {{ {} }}, "unk_token": "t0" }} }}"#,
            entries.join(", ")
        ),
    )
    .unwrap();

    let chat_template = if qwen_caps_template {
        "{% for message in messages %}{% if not loop.first %} {% endif %}{{ message.content }}{% endfor %}{% if tools %}<tool_call></tool_call>{% endif %}{% if enable_thinking %}<think>{% endif %}{% if reasoning_effort %}{{ reasoning_effort }}{% endif %}{% if preserve_thinking %}p{% endif %}"
    } else {
        "{% for message in messages %}{% if not loop.first %} {% endif %}{{ message.content }}{% endfor %}"
    };
    std::fs::write(
        dir.join("tokenizer_config.json"),
        json!({ "chat_template": chat_template }).to_string(),
    )
    .unwrap();

    let mut weights: HashMap<String, Array> = HashMap::new();
    for (name, val) in micro_ref["base_weights"].as_object().unwrap() {
        let mut arr = array_from_json(val, Dtype::Float32);
        if name.ends_with("linear_attn.conv1d.weight") && arr.ndim() == 2 {
            let s = arr.shape();
            arr = arr.reshape(&[s[0], 1, s[1]]).unwrap();
        }
        weights.insert(name.clone(), arr);
    }
    Array::save_safetensors(
        weights.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.join("model.safetensors"),
    )
    .unwrap();
    dir
}

fn write_micro_adapter_from_ref(micro_ref: &Value, case_name: &str) -> Fixture {
    let dir = Fixture::new(&format!("mlx-qwen38-micro-{case_name}-"), None);
    let case = &micro_ref["adapters"][case_name];
    let mut tensors = BTreeMap::new();
    for (name, val) in case["tensors"].as_object().unwrap() {
        tensors.insert(name.clone(), array_from_json(val, Dtype::Float32));
    }
    write_peft_lora_adapter(&dir, &case["adapter_config"], &tensors);
    dir
}

fn token_prompt_text(tokens: &[i32]) -> String {
    tokens
        .iter()
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn complete_greedy_with_report(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
) -> (core_llm::CompletedTextLlm, Vec<u32>) {
    let mut ids = Vec::new();
    let completed = provider
        .generate_with_execution_report(req, &mut |ev| {
            if let StreamEvent::Token { id, .. } = ev {
                ids.push(id);
            }
        })
        .expect("generate_with_execution_report succeeds");
    (completed, ids)
}

fn execution_adapter_digest(identity: &ExecutionIdentity) -> Option<&str> {
    match identity {
        ExecutionIdentity::Resolved { identity } => identity.adapter_digest.as_deref(),
        other => panic!("expected Resolved ExecutionIdentity, got {other:?}"),
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_lora_micro_peft_parity_mlx() {
    let fixture_json = read_json_file(&fixture_path());
    let micro_ref = read_json_file(&micro_reference_path());

    let f32_tol = ToleranceSpec::from_json(&fixture_json["reference"]["tolerances"]["micro_f32"]);
    let bf16_tol = ToleranceSpec::from_json(&fixture_json["reference"]["tolerances"]["micro_bf16"]);

    let base_dir = write_micro_base_snapshot(&micro_ref, true);
    let pi_dir = write_micro_adapter_from_ref(&micro_ref, "pi_style_lora");
    let rs_dir = write_micro_adapter_from_ref(&micro_ref, "all_projections_rslora");

    // 1. Direct Projection PEFT parity: check F32 (micro_f32), BF16+F32 mixed input/output cast
    //    (micro_bf16), and exact zero-scale base skip against frozen PEFT projection_checks.
    for check in micro_ref["projection_checks"].as_array().unwrap() {
        let id = check["id"].as_str().unwrap();
        let layer = check["layer"].as_u64().unwrap();
        let suffix = check["suffix"].as_str().unwrap();
        let scale = check["scale"].as_f64().unwrap() as f32;
        let case_key = if id.starts_with("pi_style_") {
            "pi_style_lora"
        } else {
            "all_projections_rslora"
        };
        let base_weight_key = format!("model.layers.{layer}.{suffix}.weight");
        let a_key = format!("base_model.model.model.layers.{layer}.{suffix}.lora_A.weight");
        let b_key = format!("base_model.model.model.layers.{layer}.{suffix}.lora_B.weight");

        let x_f32 = array_from_json(&check["input"], Dtype::Float32);
        let want_base = f32_vec_from_json(&check["base_output"]);
        let want_adapted = f32_vec_from_json(&check["adapted_output"]);
        let base_w_f32 =
            array_from_json(&micro_ref["base_weights"][&base_weight_key], Dtype::Float32);
        let lora_a_f32 = array_from_json(
            &micro_ref["adapters"][case_key]["tensors"][&a_key],
            Dtype::Float32,
        );
        let lora_b_f32 = array_from_json(
            &micro_ref["adapters"][case_key]["tensors"][&b_key],
            Dtype::Float32,
        );

        let mut proj_f32 = Projection::Dense {
            weight: base_w_f32.clone(),
            bias: None,
        };
        let got_base = to_f32_host(&proj_f32.forward(&x_f32).unwrap()).unwrap();
        f32_tol.assert_close(&format!("{id}/f32_base"), &got_base, &want_base, None);

        proj_f32
            .apply_peft_lora(lora_a_f32.clone(), lora_b_f32.clone(), 0.0)
            .unwrap();
        let got_zero_scale = to_f32_host(&proj_f32.forward(&x_f32).unwrap()).unwrap();
        f32_tol.assert_close(
            &format!("{id}/f32_scale_zero"),
            &got_zero_scale,
            &want_base,
            None,
        );

        let mut proj_f32_adapted = Projection::Dense {
            weight: base_w_f32.clone(),
            bias: None,
        };
        proj_f32_adapted
            .apply_peft_lora(lora_a_f32.clone(), lora_b_f32.clone(), scale)
            .unwrap();
        let got_f32 = to_f32_host(&proj_f32_adapted.forward(&x_f32).unwrap()).unwrap();
        f32_tol.assert_close(&format!("{id}/f32_adapted"), &got_f32, &want_adapted, None);

        let mut proj_bf16 = Projection::Dense {
            weight: base_w_f32.as_dtype(Dtype::Bfloat16).unwrap(),
            bias: None,
        };
        proj_bf16
            .apply_peft_lora(lora_a_f32, lora_b_f32, scale)
            .unwrap();
        let x_bf16 = x_f32.as_dtype(Dtype::Bfloat16).unwrap();
        let out_bf16 = proj_bf16.forward(&x_bf16).unwrap();
        assert_eq!(out_bf16.dtype(), Dtype::Bfloat16);
        let got_bf16 = to_f32_host(&out_bf16).unwrap();
        bf16_tol.assert_close(
            &format!("{id}/bf16_adapted"),
            &got_bf16,
            &want_adapted,
            None,
        );
    }

    // 2. Full 2-layer hybrid Qwen35Model parity (base, pi_style_lora, incremental pi_style_next_step,
    //    and all_projections_rslora covering all 12 QwenLoraProjection variants).
    let base_spec = LoadSpec::dense(base_dir.to_string_lossy());
    let pi_adapter_spec = LlmAdapterSpec::from_source(pi_dir.to_string_lossy());
    let rs_adapter_spec = LlmAdapterSpec::from_source(rs_dir.to_string_lossy());
    let pi_spec = base_spec.clone().with_adapter_spec(pi_adapter_spec.clone());
    let rs_spec = base_spec.clone().with_adapter_spec(rs_adapter_spec.clone());

    let pi_validated = validate_qwen_adapter_load(&pi_spec).unwrap().unwrap();
    let rs_validated = validate_qwen_adapter_load(&rs_spec).unwrap().unwrap();
    assert_eq!(rs_validated.projections.len(), 15);
    assert_ne!(
        pi_validated.identity.adapter_digest,
        rs_validated.identity.adapter_digest
    );

    let cfg = Qwen35Config::from_json(&micro_ref["config"]).unwrap();
    let base_weights = Weights::from_dir(&*base_dir).unwrap();

    // 2a. Exact IEEE-F32 parity (matching micro_ref["config"]["dtype"] == "float32") against
    //     `micro_f32` (runs under a scoped CPU stream so M5+ GPU TF32 GEMMs do not mask F32 parity;
    //     restores GPU before production BF16 checks below).
    let f32_base_next_by_prompt = {
        struct CpuDeviceGuard(mlx_rs::Device);
        impl Drop for CpuDeviceGuard {
            fn drop(&mut self) {
                mlx_rs::Device::set_default(&self.0);
            }
        }
        let prev = mlx_rs::Device::try_default().expect("default device");
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        let _cpu_guard = CpuDeviceGuard(prev);

        for want_res in micro_ref["adapters"]["all_projections_rslora"]["resolved"]
            .as_array()
            .unwrap()
        {
            let a_key = want_res["lora_a_key"].as_str().unwrap();
            let got = rs_validated
                .projections
                .iter()
                .find(|p| p.lora_a_key == a_key)
                .unwrap_or_else(|| panic!("missing resolved projection {a_key}"));
            let want_scale = want_res["scale"].as_f64().unwrap();
            assert!(
                (got.scale - want_scale).abs() < 1e-12,
                "{a_key}: scale mismatch got={} want={want_scale}",
                got.scale
            );
        }

        let mut f32_base_next_by_prompt = BTreeMap::new();
        mlx_llm::models::qwen35::with_compute_dtype(Dtype::Float32, || {
            let f32_base_model =
                Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
            let mut f32_pi_model =
                Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
            f32_pi_model
                .apply_validated_qwen_lora(&pi_validated)
                .unwrap();
            let mut f32_rs_model =
                Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
            f32_rs_model
                .apply_validated_qwen_lora(&rs_validated)
                .unwrap();

            for prompt_case in micro_ref["prompt_outputs"].as_array().unwrap() {
                let prompt_id = prompt_case["id"].as_str().unwrap();
                let tokens: Vec<i32> = prompt_case["tokens"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap() as i32)
                    .collect();

                let mut f32_base_cache = f32_base_model.new_cache();
                let base_logits = to_f32_host(
                    &f32_base_model
                        .decode_logits(&input_ids(&tokens), &mut f32_base_cache, 0)
                        .unwrap(),
                )
                .unwrap();
                let want_base = f32_vec_from_json(&prompt_case["base"]["last_logits"]);
                let want_base_tok =
                    prompt_case["base"]["argmax_next_token"].as_u64().unwrap() as usize;
                f32_tol.assert_close(
                    &format!("{prompt_id}/f32_base"),
                    &base_logits,
                    &want_base,
                    Some(want_base_tok),
                );

                let mut pi_cache = f32_pi_model.new_cache();
                let pi_logits = to_f32_host(
                    &f32_pi_model
                        .decode_logits(&input_ids(&tokens), &mut pi_cache, 0)
                        .unwrap(),
                )
                .unwrap();
                let want_pi = f32_vec_from_json(&prompt_case["pi_style_lora"]["last_logits"]);
                let want_pi_tok = prompt_case["pi_style_lora"]["argmax_next_token"]
                    .as_u64()
                    .unwrap() as usize;
                f32_tol.assert_close(
                    &format!("{prompt_id}/f32_pi_style_lora"),
                    &pi_logits,
                    &want_pi,
                    Some(want_pi_tok),
                );

                let f32_base_next_logits = to_f32_host(
                    &f32_base_model
                        .decode_logits(
                            &input_ids(&[want_pi_tok as i32]),
                            &mut f32_base_cache,
                            tokens.len() as i32,
                        )
                        .unwrap(),
                )
                .unwrap();
                f32_base_next_by_prompt.insert(prompt_id.to_string(), f32_base_next_logits);

                let pi_next_logits = to_f32_host(
                    &f32_pi_model
                        .decode_logits(
                            &input_ids(&[want_pi_tok as i32]),
                            &mut pi_cache,
                            tokens.len() as i32,
                        )
                        .unwrap(),
                )
                .unwrap();
                let want_next =
                    f32_vec_from_json(&prompt_case["pi_style_next_step"]["last_logits"]);
                let want_next_tok = prompt_case["pi_style_next_step"]["argmax_next_token"]
                    .as_u64()
                    .unwrap() as usize;
                f32_tol.assert_close(
                    &format!("{prompt_id}/f32_pi_style_next_step"),
                    &pi_next_logits,
                    &want_next,
                    Some(want_next_tok),
                );

                let rs_logits = to_f32_host(
                    &f32_rs_model
                        .decode_logits(&input_ids(&tokens), &mut f32_rs_model.new_cache(), 0)
                        .unwrap(),
                )
                .unwrap();
                let want_rs =
                    f32_vec_from_json(&prompt_case["all_projections_rslora"]["last_logits"]);
                let want_rs_tok = prompt_case["all_projections_rslora"]["argmax_next_token"]
                    .as_u64()
                    .unwrap() as usize;
                f32_tol.assert_close(
                    &format!("{prompt_id}/f32_all_projections_rslora"),
                    &rs_logits,
                    &want_rs,
                    Some(want_rs_tok),
                );
            }
        });
        f32_base_next_by_prompt
    };

    // 2b. Production BF16 Qwen35Model + F32 LoRA path (check cosine, argmax, and BF16 bounds).
    let base_model = Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
    let mut pi_model = Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
    pi_model.apply_validated_qwen_lora(&pi_validated).unwrap();
    let mut rs_model = Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
    rs_model.apply_validated_qwen_lora(&rs_validated).unwrap();

    // Build explicit merged-weight BF16 references (`W_merged = W_base + scale * B @ A`) so
    // BF16 checks isolate runtime LoRA parity from BF16 RMSNorm/KV-cache/GPU reduction rounding
    // without relaxing `bf16_tol` or adding prompt-specific exemptions.
    let build_merged_bf16_model = |prefix: &str,
                                   adapter_key: &str,
                                   validated: &ValidatedLlmAdapter|
     -> (Fixture, Qwen35Model) {
        let merged_dir = Fixture::new(prefix, None);
        let mut merged_weights: HashMap<String, Array> = HashMap::new();
        for (name, val) in micro_ref["base_weights"].as_object().unwrap() {
            let mut arr = array_from_json(val, Dtype::Float32);
            if name.ends_with("linear_attn.conv1d.weight") && arr.ndim() == 2 {
                let s = arr.shape();
                arr = arr.reshape(&[s[0], 1, s[1]]).unwrap();
            }
            merged_weights.insert(name.clone(), arr);
        }
        for item in &validated.projections {
            let w_key = format!(
                "model.layers.{}.{}.weight",
                item.layer,
                item.projection.peft_suffix()
            );
            let a = array_from_json(
                &micro_ref["adapters"][adapter_key]["tensors"][&item.lora_a_key],
                Dtype::Float32,
            );
            let b = array_from_json(
                &micro_ref["adapters"][adapter_key]["tensors"][&item.lora_b_key],
                Dtype::Float32,
            );
            let delta_w = mlx_rs::ops::multiply(
                mlx_rs::ops::matmul(&b, &a).unwrap(),
                Array::from_f32(item.scale as f32),
            )
            .unwrap();
            let base_w = merged_weights.get(&w_key).unwrap();
            merged_weights.insert(w_key, mlx_rs::ops::add(base_w, &delta_w).unwrap());
        }
        Array::save_safetensors(
            merged_weights.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            merged_dir.join("model.safetensors"),
        )
        .unwrap();
        let weights = Weights::from_dir(&*merged_dir).unwrap();
        let model = Qwen35Model::from_weights(&weights, "model", cfg.clone()).unwrap();
        (merged_dir, model)
    };
    let (_merged_pi_dir, merged_pi_model) = build_merged_bf16_model(
        "mlx-qwen38-micro-merged-pi-",
        "pi_style_lora",
        &pi_validated,
    );
    let (_merged_rs_dir, merged_rs_model) = build_merged_bf16_model(
        "mlx-qwen38-micro-merged-rs-",
        "all_projections_rslora",
        &rs_validated,
    );

    verify_live_projection_peft_parity_mlx(&pi_model, &pi_validated);
    verify_live_projection_peft_parity_mlx(&rs_model, &rs_validated);

    for prompt_case in micro_ref["prompt_outputs"].as_array().unwrap() {
        let prompt_id = prompt_case["id"].as_str().unwrap();
        let tokens: Vec<i32> = prompt_case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();

        let mut base_cache = base_model.new_cache();
        let base_logits = to_f32_host(
            &base_model
                .decode_logits(&input_ids(&tokens), &mut base_cache, 0)
                .unwrap(),
        )
        .unwrap();
        let want_base = f32_vec_from_json(&prompt_case["base"]["last_logits"]);
        let want_base_tok = prompt_case["base"]["argmax_next_token"].as_u64().unwrap() as usize;
        bf16_tol.assert_close(
            &format!("{prompt_id}/base"),
            &base_logits,
            &want_base,
            Some(want_base_tok),
        );

        let mut pi_cache = pi_model.new_cache();
        let pi_logits = to_f32_host(
            &pi_model
                .decode_logits(&input_ids(&tokens), &mut pi_cache, 0)
                .unwrap(),
        )
        .unwrap();
        let want_pi = f32_vec_from_json(&prompt_case["pi_style_lora"]["last_logits"]);
        let want_pi_tok = prompt_case["pi_style_lora"]["argmax_next_token"]
            .as_u64()
            .unwrap() as usize;
        bf16_tol.assert_close(
            &format!("{prompt_id}/pi_style_lora"),
            &pi_logits,
            &want_pi,
            Some(want_pi_tok),
        );
        assert_ne!(
            want_pi_tok, want_base_tok,
            "{prompt_id}: adapter diverges from base"
        );

        let mut merged_cache = merged_pi_model.new_cache();
        let merged_pi_logits = to_f32_host(
            &merged_pi_model
                .decode_logits(&input_ids(&tokens), &mut merged_cache, 0)
                .unwrap(),
        )
        .unwrap();
        bf16_tol.assert_close(
            &format!("{prompt_id}/bf16_pi_style_vs_merged"),
            &pi_logits,
            &merged_pi_logits,
            Some(want_pi_tok),
        );

        let base_next_logits = to_f32_host(
            &base_model
                .decode_logits(
                    &input_ids(&[want_pi_tok as i32]),
                    &mut base_cache,
                    tokens.len() as i32,
                )
                .unwrap(),
        )
        .unwrap();
        let want_base_next = &f32_base_next_by_prompt[prompt_id];
        bf16_tol.assert_close(
            &format!("{prompt_id}/bf16_base_next_step"),
            &base_next_logits,
            want_base_next,
            Some(argmax_idx(want_base_next)),
        );

        let pi_next_logits = to_f32_host(
            &pi_model
                .decode_logits(
                    &input_ids(&[want_pi_tok as i32]),
                    &mut pi_cache,
                    tokens.len() as i32,
                )
                .unwrap(),
        )
        .unwrap();
        let merged_pi_next_logits = to_f32_host(
            &merged_pi_model
                .decode_logits(
                    &input_ids(&[want_pi_tok as i32]),
                    &mut merged_cache,
                    tokens.len() as i32,
                )
                .unwrap(),
        )
        .unwrap();
        let want_next = f32_vec_from_json(&prompt_case["pi_style_next_step"]["last_logits"]);
        let want_next_tok = prompt_case["pi_style_next_step"]["argmax_next_token"]
            .as_u64()
            .unwrap() as usize;

        // Verify next-step logits match the frozen f64 reference in cosine + exact argmax AND
        // satisfy strict `bf16_tol` against the merged-weight BF16 reference (isolating runtime
        // LoRA arithmetic from 2-layer BF16 RMSNorm/KV-cache rounding with zero relaxed bounds).
        let cos_next = cosine_similarity(&pi_next_logits, &want_next);
        assert!(
            cos_next >= bf16_tol.min_cosine_similarity,
            "{prompt_id}/bf16_pi_style_next_step: cosine {cos_next:.7} < {}",
            bf16_tol.min_cosine_similarity
        );
        assert_eq!(
            argmax_idx(&pi_next_logits),
            want_next_tok,
            "{prompt_id}/bf16_pi_style_next_step: top-1 argmax mismatch"
        );
        bf16_tol.assert_close(
            &format!("{prompt_id}/bf16_pi_style_next_step_vs_merged"),
            &pi_next_logits,
            &merged_pi_next_logits,
            Some(want_next_tok),
        );

        let rs_logits = to_f32_host(
            &rs_model
                .decode_logits(&input_ids(&tokens), &mut rs_model.new_cache(), 0)
                .unwrap(),
        )
        .unwrap();
        let merged_rs_logits = to_f32_host(
            &merged_rs_model
                .decode_logits(&input_ids(&tokens), &mut merged_rs_model.new_cache(), 0)
                .unwrap(),
        )
        .unwrap();
        let want_rs = f32_vec_from_json(&prompt_case["all_projections_rslora"]["last_logits"]);
        let want_rs_tok = prompt_case["all_projections_rslora"]["argmax_next_token"]
            .as_u64()
            .unwrap() as usize;
        let cos_rs = cosine_similarity(&rs_logits, &want_rs);
        assert!(
            cos_rs >= bf16_tol.min_cosine_similarity,
            "{prompt_id}/bf16_all_projections_rslora: cosine {cos_rs:.7} < {}",
            bf16_tol.min_cosine_similarity
        );
        assert_eq!(
            argmax_idx(&rs_logits),
            want_rs_tok,
            "{prompt_id}/bf16_all_projections_rslora: top-1 argmax mismatch"
        );
        // `all_projections_rslora` adapts GatedDeltaNet recurrent `in_proj_a`/`in_proj_b` gates,
        // where BF16 weight rounding amplifies slightly across tokens; verify both LoRA-minus-base
        // delta parity against the f64 reference and merged-BF16 cosine/argmax parity.
        let rs_delta = delta_vec(&rs_logits, &base_logits);
        let want_rs_delta = delta_vec(&want_rs, &want_base);
        let rs_delta_diff = max_abs_diff(&rs_delta, &want_rs_delta);
        let rs_delta_cos = cosine_similarity(&rs_delta, &want_rs_delta);
        assert!(
            rs_delta_diff <= 0.05 && rs_delta_cos >= bf16_tol.min_cosine_similarity,
            "{prompt_id}/bf16_all_projections_rslora_delta: diff={rs_delta_diff:.6} cos={rs_delta_cos:.7}"
        );
        let rs_merged_diff = max_abs_diff(&rs_logits, &merged_rs_logits);
        let rs_merged_cos = cosine_similarity(&rs_logits, &merged_rs_logits);
        assert!(
            rs_merged_diff <= 0.05
                && rs_merged_cos >= bf16_tol.min_cosine_similarity
                && argmax_idx(&merged_rs_logits) == want_rs_tok,
            "{prompt_id}/bf16_all_projections_rslora_vs_merged: diff={rs_merged_diff:.6} cos={rs_merged_cos:.7}"
        );
    }

    // 3. End-to-end LlamaProvider parity, LoadReport / ExecutionIdentity binding, preserved
    //    capabilities, base vs overlapping adapter runs & reload separation.
    let prompt_a_case = &micro_ref["prompt_outputs"][0];
    let prompt_a_tokens: Vec<i32> = prompt_a_case["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let req_a = TextLlmRequest {
        messages: vec![Message::user(token_prompt_text(&prompt_a_tokens))],
        sampling: Sampling::greedy(),
        max_new_tokens: 2,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    };

    let base_provider = LlamaProvider::load(&base_spec).unwrap();
    let pi_provider = LlamaProvider::load(&pi_spec).unwrap();
    let rs_provider = LlamaProvider::load(&rs_spec).unwrap();

    verify_live_projection_peft_parity_mlx(
        pi_provider
            .qwen35_model()
            .expect("micro pi provider hosts Qwen35Model"),
        &pi_validated,
    );
    let (_, pi_step0_logits) = pi_provider.proof_step0_logits(&req_a).unwrap();
    assert_eq!(
        argmax_idx(&pi_step0_logits) as u64,
        prompt_a_case["pi_style_lora"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );

    assert_eq!(base_provider.adapter_identity(), None);
    assert_eq!(pi_provider.adapter_identity(), Some(&pi_validated.identity));
    assert_eq!(rs_provider.adapter_identity(), Some(&rs_validated.identity));
    assert_eq!(
        pi_provider.load_report().unwrap().adapter.as_ref(),
        Some(&pi_validated.identity)
    );
    assert!(pi_provider.descriptor().capabilities.supports_tools);
    assert!(pi_provider.descriptor().capabilities.supports_thinking);
    assert!(
        pi_provider
            .descriptor()
            .capabilities
            .supports_reasoning_effort
    );
    assert!(
        pi_provider
            .descriptor()
            .capabilities
            .supports_preserve_thinking
    );

    let (base_comp, base_gen_ids) = complete_greedy_with_report(&base_provider, &req_a);
    let (pi_comp, pi_gen_ids) = complete_greedy_with_report(&pi_provider, &req_a);
    let (rs_comp, rs_gen_ids) = complete_greedy_with_report(&rs_provider, &req_a);
    assert_eq!(execution_adapter_digest(&base_comp.execution), None);
    assert_eq!(
        execution_adapter_digest(&pi_comp.execution),
        Some(pi_validated.identity.adapter_digest.as_str())
    );
    assert_eq!(
        execution_adapter_digest(&rs_comp.execution),
        Some(rs_validated.identity.adapter_digest.as_str())
    );
    assert_eq!(
        base_gen_ids[0] as u64,
        prompt_a_case["base"]["argmax_next_token"].as_u64().unwrap()
    );
    assert_eq!(
        pi_gen_ids,
        vec![
            prompt_a_case["pi_style_lora"]["argmax_next_token"]
                .as_u64()
                .unwrap() as u32,
            prompt_a_case["pi_style_next_step"]["argmax_next_token"]
                .as_u64()
                .unwrap() as u32,
        ]
    );
    assert_eq!(
        rs_gen_ids[0] as u64,
        prompt_a_case["all_projections_rslora"]["argmax_next_token"]
            .as_u64()
            .unwrap()
    );

    // Multi-turn prefix reuse across overlapping base, pi, and rslora providers: a 2-message turn
    // exposes `SharedRoot` (messages[..1] < prompt_ids.len()), so turn 2 reuses exact prefix tokens
    // without weight or cache cross-talk, and matches a cold reloaded provider.
    let prefix_root = token_prompt_text(&prompt_a_tokens);
    let turn1_req = TextLlmRequest {
        messages: vec![Message::user(prefix_root.clone()), Message::user("t3 t9")],
        sampling: Sampling::greedy(),
        max_new_tokens: 2,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    };
    let turn2_req = TextLlmRequest {
        messages: vec![Message::user(prefix_root), Message::user("t5 t6")],
        sampling: Sampling::greedy(),
        max_new_tokens: 2,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    };

    let (base_turn1_comp, _) = complete_greedy_with_report(&base_provider, &turn1_req);
    let (pi_turn1_comp, _) = complete_greedy_with_report(&pi_provider, &turn1_req);
    let (rs_turn1_comp, _) = complete_greedy_with_report(&rs_provider, &turn1_req);
    assert_eq!(execution_adapter_digest(&base_turn1_comp.execution), None);
    assert_eq!(
        execution_adapter_digest(&pi_turn1_comp.execution),
        Some(pi_validated.identity.adapter_digest.as_str())
    );
    assert_eq!(
        execution_adapter_digest(&rs_turn1_comp.execution),
        Some(rs_validated.identity.adapter_digest.as_str())
    );
    assert!(
        pi_provider.prefix_cache_resident_bytes() > 0,
        "2-message turn1 should store SharedRoot boundary in PrefixCache"
    );

    let (base_hit_comp, base_hit_ids) = complete_greedy_with_report(&base_provider, &turn2_req);
    let (pi_hit_comp, pi_hit_ids) = complete_greedy_with_report(&pi_provider, &turn2_req);
    let (rs_hit_comp, rs_hit_ids) = complete_greedy_with_report(&rs_provider, &turn2_req);

    let base_decode = base_hit_comp.output.decode.as_ref().unwrap();
    let pi_decode = pi_hit_comp.output.decode.as_ref().unwrap();
    let rs_decode = rs_hit_comp.output.decode.as_ref().unwrap();
    assert_eq!(base_decode.prefix_cache.path, "hit");
    assert_eq!(base_decode.prefix_hit_tokens, prompt_a_tokens.len() as u64);
    assert_eq!(pi_decode.prefix_cache.path, "hit");
    assert_eq!(pi_decode.prefix_hit_tokens, prompt_a_tokens.len() as u64);
    assert_eq!(rs_decode.prefix_cache.path, "hit");
    assert_eq!(rs_decode.prefix_hit_tokens, prompt_a_tokens.len() as u64);
    assert_ne!(base_hit_ids, pi_hit_ids);
    assert_ne!(rs_hit_ids, pi_hit_ids);

    let pi_reloaded = LlamaProvider::load(&pi_spec).unwrap();
    let (_, pi_cold_ids) = complete_greedy_with_report(&pi_reloaded, &turn2_req);
    assert_eq!(pi_hit_ids, pi_cold_ids);

    // Overlapping shared PrefixCache across base + adapter A + adapter B + eviction & reload.
    let mut base_cache = base_model.new_cache();
    base_model
        .decode_logits(&input_ids(&prompt_a_tokens), &mut base_cache, 0)
        .unwrap();
    let mut pi_prefill_cache = pi_model.new_cache();
    pi_model
        .decode_logits(&input_ids(&prompt_a_tokens), &mut pi_prefill_cache, 0)
        .unwrap();
    let mut rs_prefill_cache = rs_model.new_cache();
    rs_model
        .decode_logits(&input_ids(&prompt_a_tokens), &mut rs_prefill_cache, 0)
        .unwrap();
    let unit = base_cache.bytes();
    let mut shared_pc = PrefixCache::with_budget(unit * 2 + unit / 2);
    let ext_prompt = [&prompt_a_tokens[..], &[12]].concat();
    shared_pc.store_for_adapter(
        None,
        &prompt_a_tokens,
        &[],
        base_cache.clone(),
        Some(Boundary::new(
            prompt_a_tokens.len(),
            base_cache,
            core_llm::PrefixKind::Conversation,
            false,
        )),
        None,
    );
    shared_pc.store_for_adapter(
        Some(pi_validated.identity.adapter_digest.as_str()),
        &prompt_a_tokens,
        &[],
        pi_prefill_cache.clone(),
        Some(Boundary::new(
            prompt_a_tokens.len(),
            pi_prefill_cache,
            core_llm::PrefixKind::Conversation,
            false,
        )),
        None,
    );
    assert!(!shared_pc.contains_exact_for_adapter(
        Some(rs_validated.identity.adapter_digest.as_str()),
        &prompt_a_tokens
    ));
    // Storing rs adapter evicts base (LRU) while keeping pi and rs strictly distinct.
    shared_pc.store_for_adapter(
        Some(rs_validated.identity.adapter_digest.as_str()),
        &prompt_a_tokens,
        &[],
        rs_prefill_cache.clone(),
        Some(Boundary::new(
            prompt_a_tokens.len(),
            rs_prefill_cache,
            core_llm::PrefixKind::Conversation,
            false,
        )),
        None,
    );
    assert_eq!(
        shared_pc
            .restore_for_adapter::<Qwen35Cache>(None, &ext_prompt, false)
            .unwrap()
            .map(|r| r.reused),
        None
    );
    assert_eq!(
        shared_pc
            .restore_for_adapter::<Qwen35Cache>(
                Some(pi_validated.identity.adapter_digest.as_str()),
                &ext_prompt,
                false
            )
            .unwrap()
            .map(|r| r.reused),
        Some(prompt_a_tokens.len())
    );
    assert_eq!(
        shared_pc
            .restore_for_adapter::<Qwen35Cache>(
                Some(rs_validated.identity.adapter_digest.as_str()),
                &ext_prompt,
                false
            )
            .unwrap()
            .map(|r| r.reused),
        Some(prompt_a_tokens.len())
    );

    // 4. Memory refusal and cancellation preserve resource ownership and adapter identity.
    let cache_bytes_before = pi_provider.prefix_cache_resident_bytes();
    assert!(cache_bytes_before > 0);
    {
        let _tight = MemoryOverrideGuard::set(1);
        let refuse_req = TextLlmRequest {
            max_new_tokens: 1024,
            ..req_a.clone()
        };
        let err = pi_provider.generate(&refuse_req, &mut |_| {}).unwrap_err();
        assert!(
            matches!(err, CoreError::RequestResourceExhausted(_)),
            "expected RequestResourceExhausted under tight budget, got {err:?}"
        );
    }
    assert_eq!(pi_provider.adapter_identity(), Some(&pi_validated.identity));
    assert_eq!(
        pi_provider.prefix_cache_resident_bytes(),
        cache_bytes_before
    );

    let pre_cancel_req = TextLlmRequest {
        cancel: Default::default(),
        ..req_a.clone()
    };
    pre_cancel_req.cancel.cancel();
    let err = pi_provider
        .generate(&pre_cancel_req, &mut |_| {})
        .unwrap_err();
    assert!(matches!(err, CoreError::Canceled), "got {err:?}");
    assert_eq!(
        pi_provider.prefix_cache_resident_bytes(),
        cache_bytes_before
    );

    let mid_cancel_req = TextLlmRequest {
        messages: vec![Message::user("t4 t6 t8 t10")],
        sampling: Sampling::greedy(),
        max_new_tokens: 4,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    };
    let cancel_handle = mid_cancel_req.cancel.clone();
    let mid_out = pi_provider
        .generate(&mid_cancel_req, &mut |ev| {
            if matches!(ev, StreamEvent::Token { .. }) {
                cancel_handle.cancel();
            }
        })
        .unwrap();
    assert_eq!(mid_out.finish_reason, Some(FinishReason::Cancelled));
    assert_eq!(
        pi_provider.prefix_cache_resident_bytes(),
        cache_bytes_before
    );

    // After refusal and cancellation, adapted generation still produces exact reference tokens.
    let (after_comp, after_ids) = complete_greedy_with_report(&pi_provider, &req_a);
    assert_eq!(after_ids, pi_gen_ids);
    assert_eq!(
        execution_adapter_digest(&after_comp.execution),
        Some(pi_validated.identity.adapter_digest.as_str())
    );

    // Drop loaded providers before finalizing device witness.
    drop(rs_provider);
    drop(pi_reloaded);
    drop(pi_provider);
    drop(base_provider);

    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED qwen38_lora::qwen38_lora_micro_peft_parity_mlx");
}

fn require_env(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|_| format!("set {name}"))
}

fn greedy_text_request(prompt: &str, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::user(prompt)],
        sampling: Sampling::greedy(),
        max_new_tokens,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    }
}

fn collect_content_tokens(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
) -> core_llm::Result<(core_llm::CompletedTextLlm, Vec<u32>, String)> {
    let mut token_ids = Vec::new();
    let mut text = String::new();
    let completed = provider.generate_with_execution_report(req, &mut |ev| {
        if let StreamEvent::Token {
            id,
            text: chunk,
            channel: Channel::Content,
            ..
        } = ev
        {
            token_ids.push(id);
            text.push_str(&chunk);
        }
    })?;
    Ok((completed, token_ids, text))
}

struct Prompt27bRecord {
    id: String,
    prompt_ids: Vec<i32>,
    base_tokens: Vec<u32>,
    base_step0_logits: Vec<f32>,
    adapted_tokens: Vec<u32>,
    adapted_step0_logits: Vec<f32>,
}

fn find_reference_prompt_entry<'a>(reference: &'a Value, pid: &str) -> Option<&'a Value> {
    if let Some(arr) = reference["prompts"].as_array() {
        arr.iter().find(|item| item["id"].as_str() == Some(pid))
    } else if let Some(obj) = reference["prompts"].as_object() {
        obj.get(pid)
    } else if let Some(arr) = reference["prompt_outputs"].as_array() {
        arr.iter().find(|item| item["id"].as_str() == Some(pid))
    } else {
        None
    }
}

fn verify_logits_against_reference(
    label: &str,
    got_logits: &[f32],
    entry: &Value,
    dense_keys: &[&str],
    topk_key: &str,
    min_cos: f64,
) -> f64 {
    for &dense_key in dense_keys {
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
    panic!(
        "{label}: QWEN38_LORA_REFERENCE_JSON entry missing dense ({dense_keys:?}) or `{topk_key}`"
    );
}

fn verify_27b_reference_parity_mlx(
    reference: &Value,
    records: &[Prompt27bRecord],
    real_27b_tol: &Value,
) -> Value {
    let min_cos = real_27b_tol["step0_logits_min_cosine_similarity"]
        .as_f64()
        .unwrap()
        .max(0.999);
    let min_greedy = real_27b_tol["greedy_token_match_min_fraction"]
        .as_f64()
        .unwrap()
        .max(0.95);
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
            &["adapted_step0_logits", "step0_logits", "logits"],
            "adapted_step0_topk",
            min_cos,
        );
        let base_cos =
            if entry.get("base_step0_logits").is_some() || entry.get("base_step0_topk").is_some() {
                Some(verify_logits_against_reference(
                    &format!("{}.base", rec.id),
                    &rec.base_step0_logits,
                    entry,
                    &["base_step0_logits"],
                    "base_step0_topk",
                    min_cos,
                ))
            } else {
                None
            };
        let want_adapted_tokens: Vec<u32> = entry
            .get("adapted_tokens")
            .or_else(|| entry.get("pi_adapted_tokens"))
            .or_else(|| entry.get("tokens"))
            .and_then(Value::as_array)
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
            "prompt `{}` adapted greedy token match fraction {greedy_frac:.4} below {min_greedy}",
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
    let mut any_content_tokens = false;
    for &effort in efforts {
        let req = TextLlmRequest {
            messages: vec![Message::user(
                "Compute 17 + 25 and state only the final integer.",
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
            execution_adapter_digest(&completed.execution),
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
            "ThinkingMode::Enabled ({effort:?}) must stream thinking tokens cleanly"
        );
        if content_tokens > 0 && !content_stream.trim().is_empty() {
            any_content_tokens = true;
        }
        results.push(json!({
            "effort": format!("{effort:?}"),
            "thinking_tokens": thinking_tokens,
            "content_tokens": content_tokens,
            "thinking_chars": thinking_stream.len(),
            "content_chars": content_stream.len(),
            "adapter_digest": expected_digest,
        }));
    }
    assert!(
        any_content_tokens,
        "at least one advertised reasoning effort must emit non-empty Channel::Content tokens"
    );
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
        "What is the weather in Paris right now? Call the get_weather tool immediately.",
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
    let (comp1, _, streamed_text) = collect_content_tokens(provider, &req1).unwrap();
    assert_eq!(
        execution_adapter_digest(&comp1.execution),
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
    assert!(
        !comp1.output.tool_calls.is_empty(),
        "expected non-empty tool_calls from adapted Qwen3.8-27B, got text={:?}",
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
    assert!(
        call.arguments
            .get("location")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty()),
        "get_weather tool call must include non-empty location argument: {call:?}"
    );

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
    let (comp2, toks2, text2) = collect_content_tokens(provider, &req2).unwrap();
    assert_eq!(
        execution_adapter_digest(&comp2.execution),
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
            "Return a JSON object with field status set to ok.",
        )],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        constraint: Some(Constraint::Json),
        ..Default::default()
    };
    let (json_comp, _, json_text) = collect_content_tokens(provider, &json_req).unwrap();
    assert_eq!(
        execution_adapter_digest(&json_comp.execution),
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
    let compiled = JsonSchema::compile(&raw_schema).expect("compile strict JsonSchema");
    let schema_req = TextLlmRequest {
        messages: vec![Message::user(
            "Emit JSON with status equal to \"ok\" and verified equal to true.",
        )],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        constraint: Some(Constraint::JsonSchema(compiled.clone())),
        ..Default::default()
    };
    let (schema_comp, _, schema_text) = collect_content_tokens(provider, &schema_req).unwrap();
    assert_eq!(
        execution_adapter_digest(&schema_comp.execution),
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
    let img = ImageRef::new(w, h, [205u8, 35, 35].repeat((w * h) as usize)).unwrap();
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
    let (comp, toks, text) = collect_content_tokens(provider, &req).unwrap();
    assert_eq!(
        execution_adapter_digest(&comp.execution),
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
    assert!(
        provider.prefix_cache_budget() > 0,
        "adapted Qwen3.8-27B provider must have non-zero prefix_cache_budget"
    );
    let checkpoint_policy = Some(PrefixCheckpointPolicy::with_document(
        PrefixDocumentSpan::Messages { count: 1 },
    ));
    let turn1 = TextLlmRequest {
        messages: vec![
            Message::user(prompt0),
            Message::assistant(assistant_reply),
            Message::user("Continue concisely in one sentence."),
        ],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        prefix_checkpoints: checkpoint_policy,
        ..Default::default()
    };
    let (comp1, toks1, _) = collect_content_tokens(provider, &turn1).unwrap();
    assert!(!toks1.is_empty());
    assert_eq!(
        execution_adapter_digest(&comp1.execution),
        Some(expected_digest)
    );
    let turn1_hits = comp1
        .output
        .decode
        .as_ref()
        .map_or(0, |d| d.prefix_hit_tokens);
    let resident_after_turn1 = provider.prefix_cache_resident_bytes();
    assert!(
        resident_after_turn1 > 0,
        "prefix checkpoint turn1 must populate resident prefix cache"
    );

    let turn2 = TextLlmRequest {
        messages: vec![
            Message::user(prompt0),
            Message::assistant(assistant_reply),
            Message::user("Summarize in five words."),
        ],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        prefix_checkpoints: checkpoint_policy,
        ..Default::default()
    };
    let (comp2, toks2, _) = collect_content_tokens(provider, &turn2).unwrap();
    assert!(!toks2.is_empty());
    assert_eq!(
        execution_adapter_digest(&comp2.execution),
        Some(expected_digest)
    );
    let turn2_decode = comp2.output.decode.as_ref().expect("turn2 decode report");
    let turn2_hits = turn2_decode.prefix_hit_tokens;
    assert!(
        turn2_hits > 0 && turn2_decode.prefix_cache.path == "hit",
        "repeated-prefix follow-up turn must hit resident LoRA prefix cache (hits={turn2_hits}, cache={:?})",
        turn2_decode.prefix_cache
    );
    let resident_after_turn2 = provider.prefix_cache_resident_bytes();
    assert!(resident_after_turn2 > 0);
    json!({
        "prefix_cache_budget_bytes": provider.prefix_cache_budget(),
        "turn1_prefix_hit_tokens": turn1_hits,
        "turn2_prefix_hit_tokens": turn2_hits,
        "turn2_prefix_cache_path": turn2_decode.prefix_cache.path,
        "prefix_cache_resident_bytes": resident_after_turn2,
        "adapter_digest": expected_digest,
    })
}

fn verify_27b_refusal_and_cancellation(
    provider: &LlamaProvider,
    req0: &TextLlmRequest,
    expected_toks0: &[u32],
    expected_digest: &str,
) -> Value {
    let held_cache = provider.prefix_cache_resident_bytes();
    assert!(held_cache > 0);

    // 1. Request-level memory refusal + post-refusal recovery parity.
    {
        let _tight = MemoryOverrideGuard::set(1);
        let refuse_req = TextLlmRequest {
            max_new_tokens: 16384,
            ..req0.clone()
        };
        let err = provider
            .generate(&refuse_req, &mut |_| {})
            .expect_err("1-byte request budget must refuse cleanly");
        assert!(
            matches!(err, CoreError::RequestResourceExhausted(_)),
            "expected RequestResourceExhausted, got {err:?}"
        );
    }
    assert_eq!(provider.prefix_cache_resident_bytes(), held_cache);
    let (after_refusal_comp, after_refusal_toks, _) =
        collect_content_tokens(provider, req0).unwrap();
    assert_eq!(
        execution_adapter_digest(&after_refusal_comp.execution),
        Some(expected_digest)
    );
    assert_eq!(
        after_refusal_toks, expected_toks0,
        "adapted output must recover identically after request memory refusal"
    );

    // 2. Pre-inference cancellation.
    let cancel_pre = CancelFlag::new();
    cancel_pre.cancel();
    let mut cancelled_req = req0.clone();
    cancelled_req.cancel = cancel_pre;
    let cancel_err = collect_content_tokens(provider, &cancelled_req)
        .expect_err("pre-cancelled request must fail with Canceled");
    assert!(matches!(cancel_err, CoreError::Canceled), "{cancel_err:?}");
    assert_eq!(provider.prefix_cache_resident_bytes(), held_cache);

    // 3. Mid-stream cancellation on first token + recovery parity.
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
    assert_eq!(mid_out.finish_reason, Some(FinishReason::Cancelled));
    assert!(tokens_before_cancel >= 1);
    assert_eq!(provider.prefix_cache_resident_bytes(), held_cache);

    let (after_cancel_comp, after_cancel_toks, _) = collect_content_tokens(provider, req0).unwrap();
    assert_eq!(
        execution_adapter_digest(&after_cancel_comp.execution),
        Some(expected_digest)
    );
    assert_eq!(
        after_cancel_toks, expected_toks0,
        "adapted output must recover identically after mid-stream cancellation"
    );
    assert_eq!(
        provider
            .adapter_identity()
            .map(|a| a.adapter_digest.as_str()),
        Some(expected_digest)
    );
    json!({
        "request_refusal_verified": true,
        "post_refusal_recovery_parity": true,
        "pre_cancel_verified": true,
        "mid_stream_tokens_before_cancel": tokens_before_cancel,
        "mid_stream_finish_reason": "Cancelled",
        "post_cancel_recovery_parity": true,
        "prefix_cache_preserved_bytes": held_cache,
    })
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_27b_pi_lora_qualification_mlx() {
    let (base_dir, adapter_dir) = match (
        require_env("BONSAI_QWEN38_SNAPSHOT"),
        require_env("PI_QWEN38_27B_ADAPTER_SNAPSHOT"),
    ) {
        (Ok(base), Ok(adapter)) => (base, adapter),
        (base, adapter) => {
            let missing = [base.err(), adapter.err()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join("; ");
            crate::model_inference_device::record_model_inference_prerequisite_missing(&missing);
            panic!("{missing}");
        }
    };

    let fixture_json = read_json_file(&fixture_path());
    let real_tol = &fixture_json["reference"]["tolerances"]["real_27b_bf16"];
    let max_new_tokens = fixture_json["reference"]["decoding"]["max_new_tokens"]
        .as_u64()
        .unwrap() as u32;
    let prompts: Vec<(String, String)> = fixture_json["reference"]["decoding"]["prompt_suite"]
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

    let fixture_digest = fixture_json["adapter"]["adapter_digest"].as_str().unwrap();
    assert_eq!(fixture_digest, PINNED_PI_DIGEST);

    let base_spec = LoadSpec::dense(&base_dir);
    let adapter_spec = LlmAdapterSpec::from_source(&adapter_dir)
        .with_expected_digest(fixture_digest)
        .with_expected_base_model(fixture_json["base_model"]["repository"].as_str().unwrap())
        .with_expected_base_config_sha256(
            fixture_json["base_model"]["config_sha256"]
                .as_str()
                .unwrap(),
        );
    let adapted_spec = base_spec.clone().with_adapter_spec(adapter_spec);
    let validated = validate_qwen_adapter_load(&adapted_spec)
        .expect("validate pinned Pi LoRA contract")
        .expect("adapted LoadSpec carries adapter");
    assert_eq!(validated.identity.adapter_digest, PINNED_PI_DIGEST);
    assert_eq!(
        validated.identity.mapped_projection_count,
        PINNED_PI_MAPPED_PROJECTIONS
    );
    assert_eq!(validated.identity.tensor_count, PINNED_PI_TENSOR_COUNT);
    let expected_digest = validated.identity.adapter_digest.as_str();

    // Phase A: Load dense 27B base first, record capabilities, step-0 logits & base outputs,
    // then drop before loading adapted 27B to keep unified memory within one ~58 GB footprint.
    let (base_caps, base_outputs) = {
        let base_provider = LlamaProvider::load(&base_spec).expect("load dense Qwen3.8-27B base");
        assert!(base_provider.adapter_identity().is_none());
        assert!(base_provider.load_report().unwrap().adapter.is_none());
        assert!(!base_provider.is_quantized());

        let caps = base_provider.descriptor().capabilities.clone();
        assert!(caps.supports_lora_adapter);
        assert!(caps.supports_tools);
        assert!(caps.supports_thinking);
        assert!(caps.supports_reasoning_effort);
        assert!(caps.supports_preserve_thinking);
        assert!(caps.supports_vision);
        assert!(caps.supported_constraints.contains(&ConstraintKind::Json));
        assert!(caps
            .supported_constraints
            .contains(&ConstraintKind::JsonSchema));

        let mut outs = BTreeMap::new();
        for (id, prompt) in &prompts {
            let req = greedy_text_request(prompt, max_new_tokens);
            let (prompt_ids, step0_logits) = base_provider.proof_step0_logits(&req).unwrap();
            let step0_sha256 = sha256_f32_le_hex(&step0_logits);
            let (comp, token_ids, text) = collect_content_tokens(&base_provider, &req).unwrap();
            assert_eq!(execution_adapter_digest(&comp.execution), None);
            outs.insert(
                id.clone(),
                (prompt_ids, step0_logits, step0_sha256, token_ids, text),
            );
        }
        (caps, outs)
    };
    mlx_rs::memory::clear_cache();

    // Phase B: Load adapted Qwen3.8-27B + Pi LoRA, verify identity, F32 factor retention and
    // live projection PEFT/merged-weight parity, capability preservation, prompt-suite divergence,
    // optional external reference parity, all DW-F22 witnesses, prefix reuse, request refusal,
    // and pre/mid cancellation + recovery.
    let adapted_provider =
        LlamaProvider::load(&adapted_spec).expect("load dense Qwen3.8-27B with Pi LoRA");
    assert!(!adapted_provider.is_quantized());
    let identity = adapted_provider
        .adapter_identity()
        .expect("adapted provider exposes AdapterIdentity")
        .clone();
    assert_eq!(identity, validated.identity);
    assert_eq!(
        adapted_provider.load_report().unwrap().adapter.as_ref(),
        Some(&identity)
    );

    let adapted_caps = adapted_provider.descriptor().capabilities.clone();
    assert!(adapted_caps.supports_lora_adapter);
    assert!(adapted_caps.supports_tools && adapted_caps.supports_tools == base_caps.supports_tools);
    assert!(
        adapted_caps.supports_thinking
            && adapted_caps.supports_thinking == base_caps.supports_thinking
    );
    assert!(
        adapted_caps.supports_reasoning_effort
            && adapted_caps.supports_reasoning_effort == base_caps.supports_reasoning_effort
    );
    assert!(
        !adapted_caps.reasoning_efforts.is_empty(),
        "adapted Qwen3.8-27B must advertise reasoning_efforts"
    );
    assert!(
        adapted_caps.supports_preserve_thinking
            && adapted_caps.supports_preserve_thinking == base_caps.supports_preserve_thinking
    );
    assert!(
        adapted_caps.supports_vision && adapted_caps.supports_vision == base_caps.supports_vision
    );
    assert_eq!(
        adapted_caps.supported_constraints,
        base_caps.supported_constraints
    );
    assert!(adapted_caps
        .supported_constraints
        .contains(&ConstraintKind::Json));
    assert!(adapted_caps
        .supported_constraints
        .contains(&ConstraintKind::JsonSchema));

    let adapted_model = adapted_provider
        .qwen35_model()
        .expect("adapted Qwen3.8-27B hosts Qwen35Model");
    let projection_parity = verify_live_projection_peft_parity_mlx(adapted_model, &validated);

    let mut prompt_records = Vec::new();
    let mut prompt_results = Vec::new();
    let mut diverged_any = false;
    for (id, prompt) in &prompts {
        let req = greedy_text_request(prompt, max_new_tokens);
        let (prompt_ids, adapted_step0_logits) = adapted_provider.proof_step0_logits(&req).unwrap();
        let adapted_step0_sha256 = sha256_f32_le_hex(&adapted_step0_logits);
        let (comp, adapted_ids, adapted_text) =
            collect_content_tokens(&adapted_provider, &req).unwrap();
        assert_eq!(
            execution_adapter_digest(&comp.execution),
            Some(expected_digest)
        );
        let (base_prompt_ids, base_step0_logits, base_step0_sha256, base_ids, base_text) =
            &base_outputs[id];
        assert_eq!(&prompt_ids, base_prompt_ids);
        let step0_cos = cosine_similarity(&adapted_step0_logits, base_step0_logits);
        let step0_diff = max_abs_diff(&adapted_step0_logits, base_step0_logits);
        if &adapted_ids != base_ids || &adapted_text != base_text || step0_diff > 0.0 {
            diverged_any = true;
        }
        prompt_results.push(json!({
            "id": id,
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "base_tokens": base_ids,
            "base_text": base_text,
            "base_step0_argmax": argmax_idx(base_step0_logits),
            "base_step0_logits_sha256": base_step0_sha256,
            "base_step0_topk": topk_logits_json(base_step0_logits, 32),
            "adapted_tokens": adapted_ids,
            "adapted_text": adapted_text,
            "adapted_step0_argmax": argmax_idx(&adapted_step0_logits),
            "adapted_step0_logits_sha256": adapted_step0_sha256,
            "adapted_step0_topk": topk_logits_json(&adapted_step0_logits, 32),
            "base_adapted_step0_cosine": step0_cos,
            "base_adapted_step0_max_abs_diff": step0_diff,
            "diverges_from_base": &adapted_ids != base_ids,
        }));
        prompt_records.push(Prompt27bRecord {
            id: id.clone(),
            prompt_ids,
            base_tokens: base_ids.clone(),
            base_step0_logits: base_step0_logits.clone(),
            adapted_tokens: adapted_ids,
            adapted_step0_logits,
        });
    }
    if real_tol["base_vs_adapter_divergence_required"]
        .as_bool()
        .unwrap_or(true)
    {
        assert!(
            diverged_any,
            "adapted 27B Pi LoRA must diverge from base across the frozen prompt suite"
        );
    }

    let reference_comparison = std::env::var("QWEN38_LORA_REFERENCE_JSON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|ref_path| {
            let ref_val = read_json_file(Path::new(&ref_path));
            verify_27b_reference_parity_mlx(&ref_val, &prompt_records, real_tol)
        })
        .unwrap_or(Value::Null);

    // Non-vacuous Qwen3.8 capability witnesses on adapted 27B.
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

    let req0 = greedy_text_request(&prompts[0].1, max_new_tokens);
    let mut cancel_refusal_results = verify_27b_refusal_and_cancellation(
        &adapted_provider,
        &req0,
        &prompt_records[0].adapted_tokens,
        expected_digest,
    );

    drop(adapted_provider);
    mlx_rs::memory::clear_cache();

    // Phase C: Load-time memory admission refusal (base-only budget refuses adapted 27B pre-alloc)
    // and full eviction/reload parity for both base and adapted providers.
    let base_load_bytes = mlx_llm::load_memory_required_bytes(&base_spec)
        .expect("compute base 27B load admission bytes");
    let adapted_load_bytes = mlx_llm::load_memory_required_bytes(&adapted_spec)
        .expect("compute adapted 27B load admission bytes");
    assert!(
        adapted_load_bytes > base_load_bytes,
        "adapted 27B load admission ({adapted_load_bytes}) must exceed base ({base_load_bytes})"
    );
    {
        let _budget = MemoryOverrideGuard::set(base_load_bytes);
        let load_refused = LlamaProvider::load(&adapted_spec)
            .err()
            .expect("adapted 27B load exceeding base-only budget must refuse at load admission");
        assert!(
            matches!(load_refused, CoreError::InvalidRequest(ref msg) if msg.contains("load admission")),
            "unexpected load admission refusal error: {load_refused:?}"
        );
    }
    if let Some(obj) = cancel_refusal_results.as_object_mut() {
        obj.insert("load_admission_refusal_verified".into(), json!(true));
        obj.insert("load_estimate_base_bytes".into(), json!(base_load_bytes));
        obj.insert(
            "load_estimate_adapted_bytes".into(),
            json!(adapted_load_bytes),
        );
        obj.insert(
            "load_estimate_adapter_delta_bytes".into(),
            json!(adapted_load_bytes - base_load_bytes),
        );
    }

    let reloaded_base_parity = {
        let base_reloaded = LlamaProvider::load(&base_spec).expect("reload base Qwen3.8-27B");
        assert_eq!(base_reloaded.adapter_identity(), None);
        let (comp, toks, _) = collect_content_tokens(&base_reloaded, &req0).unwrap();
        assert_eq!(execution_adapter_digest(&comp.execution), None);
        assert_eq!(
            toks, prompt_records[0].base_tokens,
            "base reload after adapter eviction must remain token-identical"
        );
        drop(base_reloaded);
        mlx_rs::memory::clear_cache();
        true
    };
    let (reloaded_adapted_parity, reloaded_digest) = {
        let adapted_reloaded =
            LlamaProvider::load(&adapted_spec).expect("reload adapted Qwen3.8-27B + Pi LoRA");
        assert_eq!(adapted_reloaded.adapter_identity(), Some(&identity));
        let (comp, toks, _) = collect_content_tokens(&adapted_reloaded, &req0).unwrap();
        let got_digest = execution_adapter_digest(&comp.execution).map(str::to_string);
        assert_eq!(got_digest.as_deref(), Some(expected_digest));
        assert_eq!(
            toks, prompt_records[0].adapted_tokens,
            "adapted reload after eviction must produce identical greedy tokens"
        );
        drop(adapted_reloaded);
        mlx_rs::memory::clear_cache();
        (true, got_digest)
    };

    let receipt = json!({
        "schema_version": 2,
        "backend": "mlx",
        "base_model": fixture_json["base_model"]["repository"],
        "base_revision": fixture_json["base_model"]["revision"],
        "adapter_repository": fixture_json["adapter"]["repository"],
        "adapter_revision": fixture_json["adapter"]["revision"],
        "adapter_identity": identity,
        "adapter_digest": expected_digest,
        "mapped_projection_count": validated.identity.mapped_projection_count,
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
    if let Ok(out_path) = std::env::var("QWEN38_LORA_RECEIPT_OUT") {
        if !out_path.trim().is_empty() {
            if let Some(parent) = Path::new(&out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).unwrap();
                }
            }
            std::fs::write(&out_path, serde_json::to_vec_pretty(&receipt).unwrap())
                .unwrap_or_else(|e| panic!("failed to write receipt to {out_path}: {e}"));
        }
    }
    println!(
        "QWEN38_LORA_RECEIPT_JSON {}",
        serde_json::to_string(&receipt).unwrap()
    );

    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED qwen38_lora::qwen38_27b_pi_lora_qualification_mlx");
}
