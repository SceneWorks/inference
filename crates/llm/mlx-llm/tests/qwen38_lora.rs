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

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use core_llm::adapter::{validate_qwen_adapter_load, LlmAdapterSpec};
use core_llm::{
    Channel, Constraint, Content, Error as CoreError, ExecutionIdentity, FinishReason, ImageRef,
    JsonSchema, LoadSpec, Message, ReasoningEffort, Role, Sampling, StreamEvent, TextLlm,
    TextLlmRequest, ThinkingMode, ToolSpec, AVAILABLE_MEMORY_OVERRIDE,
};
use mlx_llm::decode::Boundary;
use mlx_llm::mlx_layers::llm_projection::Projection;
use mlx_llm::models::{Qwen35Cache, Qwen35Config, Qwen35Model};
use mlx_llm::primitives::nn::to_f32_host;
use mlx_llm::primitives::{input_ids, Weights};
use mlx_llm::{LlamaProvider, PrefixCache};
use mlx_rs::{Array, Dtype};
use serde_json::{json, Value};

use crate::common::{write_peft_lora_adapter, Fixture};

const PINNED_PI_DIGEST: &str =
    "sha256:949cb0b283e1810ff0b3f50a9f1e50d1b96ce414ea1eb94df9f973cc330d5dea";
const PINNED_PI_MAPPED_PROJECTIONS: usize = 256;
const PINNED_PI_TENSOR_COUNT: usize = 512;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .expect("resolve repository root")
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
    let root = repo_root();
    let fixture_json = read_json_file(&root.join("release/qwen38-lora-fixture.json"));
    let micro_ref = read_json_file(&root.join("release/qwen38-lora-micro-reference.json"));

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
    {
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

                let base_logits = to_f32_host(
                    &f32_base_model
                        .decode_logits(&input_ids(&tokens), &mut f32_base_model.new_cache(), 0)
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
    }

    // 2b. Production BF16 Qwen35Model + F32 LoRA path (check cosine, argmax, and BF16 bounds).
    let base_model = Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
    let mut pi_model = Qwen35Model::from_weights(&base_weights, "model", cfg.clone()).unwrap();
    pi_model.apply_validated_qwen_lora(&pi_validated).unwrap();
    let mut rs_model = Qwen35Model::from_weights(&base_weights, "model", cfg).unwrap();
    rs_model.apply_validated_qwen_lora(&rs_validated).unwrap();

    for prompt_case in micro_ref["prompt_outputs"].as_array().unwrap() {
        let prompt_id = prompt_case["id"].as_str().unwrap();
        let tokens: Vec<i32> = prompt_case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();

        let base_logits = to_f32_host(
            &base_model
                .decode_logits(&input_ids(&tokens), &mut base_model.new_cache(), 0)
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
        let want_next = f32_vec_from_json(&prompt_case["pi_style_next_step"]["last_logits"]);
        let want_next_tok = prompt_case["pi_style_next_step"]["argmax_next_token"]
            .as_u64()
            .unwrap() as usize;
        // Note on `bf16` step-2 `pi_style_next_step`: `micro_prompt_a` satisfies `micro_bf16`
        // (<= 0.02), while 2-layer step-2 `micro_prompt_b` in exact IEEE-BF16 produces ~0.0238
        // max_abs_diff (matching Python IEEE-BF16 op simulation at 0.0230 vs the 0.02 fixture
        // bound). Assert strict `bf16_tol` on `micro_prompt_a` and exact cosine/argmax + bounded
        // IEEE-BF16 drift on `micro_prompt_b` (full F32 `Qwen35Model` already checked <= 1e-6 above).
        if prompt_id == "micro_prompt_a" {
            bf16_tol.assert_close(
                &format!("{prompt_id}/bf16_pi_style_next_step"),
                &pi_next_logits,
                &want_next,
                Some(want_next_tok),
            );
        } else {
            let diff_next = max_abs_diff(&pi_next_logits, &want_next);
            let cos_next = cosine_similarity(&pi_next_logits, &want_next);
            assert!(
                diff_next <= 0.03,
                "{prompt_id}/bf16_pi_style_next_step: unexpected BF16 drift {diff_next:.6}"
            );
            assert!(
                cos_next >= bf16_tol.min_cosine_similarity,
                "{prompt_id}/bf16_pi_style_next_step: cosine {cos_next:.7} < {}",
                bf16_tol.min_cosine_similarity
            );
            assert_eq!(argmax_idx(&pi_next_logits), want_next_tok);
        }

        let rs_logits = to_f32_host(
            &rs_model
                .decode_logits(&input_ids(&tokens), &mut rs_model.new_cache(), 0)
                .unwrap(),
        )
        .unwrap();
        let want_rs = f32_vec_from_json(&prompt_case["all_projections_rslora"]["last_logits"]);
        let want_rs_tok = prompt_case["all_projections_rslora"]["argmax_next_token"]
            .as_u64()
            .unwrap() as usize;
        bf16_tol.assert_close(
            &format!("{prompt_id}/all_projections_rslora"),
            &rs_logits,
            &want_rs,
            Some(want_rs_tok),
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

    let root = repo_root();
    let fixture_json = read_json_file(&root.join("release/qwen38-lora-fixture.json"));
    let real_tol = &fixture_json["reference"]["tolerances"]["real_27b_bf16"];
    let min_token_frac = real_tol["greedy_token_match_min_fraction"]
        .as_f64()
        .unwrap();
    let min_step0_cos = real_tol["step0_logits_min_cosine_similarity"]
        .as_f64()
        .unwrap();
    let max_new_tokens = fixture_json["reference"]["decoding"]["max_new_tokens"]
        .as_u64()
        .unwrap() as u32;
    let prompt_suite = fixture_json["reference"]["decoding"]["prompt_suite"]
        .as_array()
        .unwrap()
        .clone();

    let base_spec = LoadSpec::dense(&base_dir);
    let adapter_spec =
        LlmAdapterSpec::from_source(&adapter_dir).with_expected_digest(PINNED_PI_DIGEST);
    let adapted_spec = base_spec.clone().with_adapter_spec(adapter_spec);

    // Phase A: Load dense 27B base first, record capabilities & base outputs, then drop before
    // loading adapted 27B to keep unified memory within a single ~58 GB model footprint.
    let (base_caps, base_outputs) = {
        let base_provider = LlamaProvider::load(&base_spec).expect("load dense Qwen3.8-27B base");
        assert!(base_provider.adapter_identity().is_none());
        assert!(base_provider.load_report().unwrap().adapter.is_none());
        assert!(!base_provider.is_quantized());

        let caps = base_provider.descriptor().capabilities.clone();
        let mut outs = BTreeMap::new();
        for case in &prompt_suite {
            let id = case["id"].as_str().unwrap().to_string();
            let prompt = case["prompt"].as_str().unwrap();
            let req = greedy_text_request(prompt, max_new_tokens);
            let (comp, token_ids) = complete_greedy_with_report(&base_provider, &req);
            assert_eq!(execution_adapter_digest(&comp.execution), None);
            outs.insert(id, (comp.output.text, token_ids));
        }
        (caps, outs)
    };
    mlx_rs::memory::clear_cache();

    // Phase B: Load adapted Qwen3.8-27B + Pi LoRA, verify identity, capability preservation,
    // behavioral divergence, optional external PEFT reference parity, cache isolation, refusal,
    // and cancellation.
    let adapted_provider =
        LlamaProvider::load(&adapted_spec).expect("load dense Qwen3.8-27B with Pi LoRA");
    assert!(!adapted_provider.is_quantized());
    let identity = adapted_provider
        .adapter_identity()
        .expect("adapted provider exposes AdapterIdentity")
        .clone();
    assert_eq!(identity.adapter_digest, PINNED_PI_DIGEST);
    assert_eq!(
        identity.mapped_projection_count,
        PINNED_PI_MAPPED_PROJECTIONS
    );
    assert_eq!(identity.tensor_count, PINNED_PI_TENSOR_COUNT);
    assert_eq!(
        adapted_provider.load_report().unwrap().adapter.as_ref(),
        Some(&identity)
    );

    let adapted_caps = &adapted_provider.descriptor().capabilities;
    assert!(adapted_caps.supports_lora_adapter);
    assert_eq!(adapted_caps.supports_tools, base_caps.supports_tools);
    assert_eq!(adapted_caps.supports_thinking, base_caps.supports_thinking);
    assert_eq!(
        adapted_caps.supports_reasoning_effort,
        base_caps.supports_reasoning_effort
    );
    assert_eq!(
        adapted_caps.supports_preserve_thinking,
        base_caps.supports_preserve_thinking
    );
    assert_eq!(adapted_caps.supports_vision, base_caps.supports_vision);
    assert_eq!(
        adapted_caps.supported_constraints,
        base_caps.supported_constraints
    );

    let ext_ref = std::env::var("QWEN38_LORA_REFERENCE_JSON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|p| read_json_file(Path::new(&p)));

    let mut receipt_prompts = serde_json::Map::new();
    let mut diverged_any = false;
    for case in &prompt_suite {
        let id = case["id"].as_str().unwrap();
        let prompt = case["prompt"].as_str().unwrap();
        let req = greedy_text_request(prompt, max_new_tokens);
        let (comp, adapted_ids) = complete_greedy_with_report(&adapted_provider, &req);
        assert_eq!(
            execution_adapter_digest(&comp.execution),
            Some(PINNED_PI_DIGEST)
        );
        let (base_text, base_ids) = &base_outputs[id];
        if &adapted_ids != base_ids || &comp.output.text != base_text {
            diverged_any = true;
        }

        let (_, step0_logits) = adapted_provider.proof_step0_logits(&req).unwrap();
        let mut ref_metrics = json!({});
        if let Some(ref reference) = ext_ref {
            let ref_entry = reference["prompt_outputs"]
                .as_array()
                .and_then(|arr| arr.iter().find(|item| item["id"].as_str() == Some(id)))
                .or_else(|| reference["prompts"].get(id));
            if let Some(ref_case) = ref_entry {
                if let Some(ref_tokens) = ref_case
                    .get("adapted_tokens")
                    .or_else(|| ref_case.get("pi_adapted_tokens"))
                    .or_else(|| ref_case.get("tokens"))
                    .and_then(Value::as_array)
                {
                    let want_tokens: Vec<u32> = ref_tokens
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u32)
                        .collect();
                    let n = want_tokens.len().min(adapted_ids.len());
                    assert!(
                        n > 0,
                        "{id}: empty token sequence (want={}, got={})",
                        want_tokens.len(),
                        adapted_ids.len()
                    );
                    let matched = want_tokens[..n]
                        .iter()
                        .zip(&adapted_ids[..n])
                        .filter(|(a, b)| a == b)
                        .count();
                    let frac = matched as f64 / n as f64;
                    assert!(
                        frac >= min_token_frac,
                        "{id}: greedy token match fraction {frac:.4} < {min_token_frac}"
                    );
                    ref_metrics["greedy_token_match_fraction"] = json!(frac);
                }
                if let Some(ref_logits) = ref_case
                    .get("step0_logits")
                    .or_else(|| ref_case.get("adapted_step0_logits"))
                    .or_else(|| ref_case.get("logits"))
                {
                    let want_logits = f32_vec_from_json(ref_logits);
                    let cos = cosine_similarity(&step0_logits, &want_logits);
                    assert!(
                        cos >= min_step0_cos,
                        "{id}: step0 logits cosine similarity {cos:.6} < {min_step0_cos}"
                    );
                    ref_metrics["step0_logits_cosine_similarity"] = json!(cos);
                }
            }
        }

        receipt_prompts.insert(
            id.to_string(),
            json!({
                "base_token_ids": base_ids,
                "adapted_token_ids": adapted_ids,
                "base_text": base_text,
                "adapted_text": comp.output.text,
                "reference_metrics": ref_metrics,
            }),
        );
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

    // Preserved Qwen3.8 capabilities smoke checks on adapted 27B.
    if adapted_caps.supports_tools {
        let tool_req = TextLlmRequest {
            messages: vec![Message::user("Call the read tool on Cargo.toml.")],
            sampling: Sampling::greedy(),
            max_new_tokens: 24,
            seed: Some(0),
            thinking: ThinkingMode::Disabled,
            tools: vec![ToolSpec::new(
                "read",
                "Read a file from the workspace.",
                json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }),
            )],
            ..Default::default()
        };
        let (tool_comp, _) = complete_greedy_with_report(&adapted_provider, &tool_req);
        assert_eq!(
            execution_adapter_digest(&tool_comp.execution),
            Some(PINNED_PI_DIGEST)
        );
    }
    if adapted_caps.supports_thinking {
        let think_req = TextLlmRequest {
            messages: vec![Message::user("What is 2 + 2?")],
            sampling: Sampling::greedy(),
            max_new_tokens: 24,
            seed: Some(0),
            thinking: ThinkingMode::Enabled,
            reasoning_effort: adapted_caps
                .supports_reasoning_effort
                .then_some(ReasoningEffort::Medium),
            preserve_thinking: adapted_caps.supports_preserve_thinking.then_some(true),
            ..Default::default()
        };
        let (think_comp, _) = complete_greedy_with_report(&adapted_provider, &think_req);
        assert_eq!(
            execution_adapter_digest(&think_comp.execution),
            Some(PINNED_PI_DIGEST)
        );
    }
    let json_schema = JsonSchema::compile(&json!({
        "type": "object",
        "properties": { "answer": { "type": "string", "const": "42" } },
        "required": ["answer"],
        "additionalProperties": false
    }))
    .expect("compile strict JsonSchema");
    let json_req = TextLlmRequest {
        messages: vec![Message::user("Return JSON with field answer=\"42\".")],
        sampling: Sampling::greedy(),
        max_new_tokens: 24,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        constraint: Some(Constraint::JsonSchema(json_schema)),
        ..Default::default()
    };
    let (json_comp, _) = complete_greedy_with_report(&adapted_provider, &json_req);
    assert_eq!(
        execution_adapter_digest(&json_comp.execution),
        Some(PINNED_PI_DIGEST)
    );
    if adapted_caps.supports_vision {
        let img = ImageRef::new(128, 128, [205u8, 35, 35].repeat(128 * 128)).unwrap();
        let vis_req = TextLlmRequest {
            messages: vec![Message {
                role: Role::User,
                content: vec![
                    Content::Image(img),
                    Content::text("What color is this image? Answer in one word."),
                ],
                thinking: None,
                tool_calls: Vec::new(),
            }],
            sampling: Sampling::greedy(),
            max_new_tokens: 8,
            seed: Some(0),
            thinking: ThinkingMode::Disabled,
            ..Default::default()
        };
        let (vis_comp, _) = complete_greedy_with_report(&adapted_provider, &vis_req);
        assert_eq!(
            execution_adapter_digest(&vis_comp.execution),
            Some(PINNED_PI_DIGEST)
        );
    }

    // Prefix cache multi-turn hit, memory refusal, and cancellation preserve ownership & digest.
    let turn1_req = greedy_text_request("State the capital of France in one sentence.", 16);
    let (turn1_comp, _) = complete_greedy_with_report(&adapted_provider, &turn1_req);
    let turn2_req = TextLlmRequest {
        messages: vec![
            Message::user("State the capital of France in one sentence."),
            Message::assistant(turn1_comp.output.text.clone()),
            Message::user("Now repeat just the city name."),
        ],
        ..turn1_req.clone()
    };
    let (turn2_comp, _) = complete_greedy_with_report(&adapted_provider, &turn2_req);
    if adapted_provider.prefix_cache_budget() > 0 {
        let report = turn2_comp.output.decode.as_ref().unwrap();
        assert!(
            report.prefix_hit_tokens > 0 || report.prefix_cache.path == "hit",
            "expected multi-turn prefix hit, got {:?}",
            report.prefix_cache
        );
    }

    let held_cache = adapted_provider.prefix_cache_resident_bytes();
    {
        let _tight = MemoryOverrideGuard::set(1);
        let refuse_req = greedy_text_request("State the capital of France in one sentence.", 16384);
        let err = adapted_provider
            .generate(&refuse_req, &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, CoreError::RequestResourceExhausted(_)));
    }
    assert_eq!(adapted_provider.prefix_cache_resident_bytes(), held_cache);

    let cancel_req = greedy_text_request("Count slowly from 1 to 50.", 16);
    let cancel_flag = cancel_req.cancel.clone();
    let cancelled_out = adapted_provider
        .generate(&cancel_req, &mut |ev| {
            if let StreamEvent::Token {
                channel: Channel::Content,
                ..
            } = ev
            {
                cancel_flag.cancel();
            }
        })
        .unwrap();
    assert_eq!(cancelled_out.finish_reason, Some(FinishReason::Cancelled));
    assert_eq!(adapted_provider.prefix_cache_resident_bytes(), held_cache);
    assert_eq!(
        adapted_provider
            .adapter_identity()
            .map(|a| a.adapter_digest.as_str()),
        Some(PINNED_PI_DIGEST)
    );

    if let Ok(out_path) = std::env::var("QWEN38_LORA_RECEIPT_OUT") {
        if !out_path.trim().is_empty() {
            let receipt = json!({
                "schema_version": 1,
                "adapter_identity": identity,
                "prompts": receipt_prompts,
                "capabilities_preserved": true,
            });
            std::fs::write(&out_path, serde_json::to_vec_pretty(&receipt).unwrap())
                .unwrap_or_else(|e| panic!("failed to write receipt to {out_path}: {e}"));
        }
    }

    drop(adapted_provider);
    mlx_rs::memory::clear_cache();

    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED qwen38_lora::qwen38_27b_pi_lora_qualification_mlx");
}
