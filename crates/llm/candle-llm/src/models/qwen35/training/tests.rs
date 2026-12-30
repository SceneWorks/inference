use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use core_llm::adapter::QwenLoraProjection;
use core_llm::training::{
    LoraTrainingSpec, NativeTrainingJobSpec, OptimizerSpec, PeftExportConfig, TemplateIdentity,
    TrainingBaseFamily, TrainingBaseSpec, TrainingObjectiveKind,
    NATIVE_TRAINING_JOB_SCHEMA_VERSION, QWEN38_OFFICIAL_BASE_CONFIG_SHA256,
    QWEN4_OFFICIAL_BASE_CONFIG_SHA256, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::*;
use crate::models::block_draft::tests::proof_device;

fn qwen4_tiny_dir() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/qwen4/tiny"
    ))
}

fn qwen4_tiny_reference() -> HashMap<String, Tensor> {
    let path = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/qwen4/tiny_reference.safetensors"
    ));
    candle_core::safetensors::load(path, &Device::Cpu).unwrap()
}

fn sha256_file(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap();
    format!("{:x}", Sha256::digest(&bytes))
}

fn sample_template() -> TemplateIdentity {
    TemplateIdentity {
        tokenizer_sha256: "1".repeat(64),
        chat_template_sha256: "2".repeat(64),
        renderer_id: "qwen4-chat".to_string(),
        renderer_revision: "v1".to_string(),
    }
}

fn sample_optimizer() -> OptimizerSpec {
    OptimizerSpec {
        lr: 1e-4,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
        grad_accum_steps: 1,
    }
}

fn all_qwen4_lora_spec(rank: u32, alpha: f64, use_rslora: bool) -> LoraTrainingSpec {
    let mut target_modules = Vec::new();
    let mut target_parameters = Vec::new();
    for proj in QwenLoraProjection::QWEN4 {
        if proj.is_expert_parameter() {
            target_parameters.push(proj.peft_suffix().to_string());
        } else {
            target_modules.push(proj.peft_suffix().to_string());
        }
    }
    LoraTrainingSpec {
        rank,
        alpha,
        use_rslora,
        target_modules,
        target_parameters,
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 0x5729_6001,
    }
}

fn all_qwen38_lora_spec(rank: u32, alpha: f64, use_rslora: bool) -> LoraTrainingSpec {
    LoraTrainingSpec {
        rank,
        alpha,
        use_rslora,
        target_modules: QwenLoraProjection::ALL
            .into_iter()
            .map(|p| p.short_name().to_string())
            .collect(),
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 0x5729_6002,
    }
}

fn proof_job_spec(
    family: TrainingBaseFamily,
    config_sha256: String,
    lora: LoraTrainingSpec,
    max_seq_len: usize,
    memory_budget_bytes: u64,
) -> NativeTrainingJobSpec {
    NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw-7296-test-job".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base: TrainingBaseSpec {
            family,
            repo_id: match family {
                TrainingBaseFamily::Glimmer => panic!("Qwen fixture helper received Glimmer"),
                TrainingBaseFamily::Qwen4Moe => "proof/qwen4-tiny".to_string(),
                TrainingBaseFamily::Qwen38Dense => "proof/qwen38-micro".to_string(),
            },
            revision: "proof-rev-1".to_string(),
            config_sha256,
            build_dtype: "bf16".to_string(),
            proof_base: true,
        },
        lora,
        template: sample_template(),
        dataset_digest: "a".repeat(64),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "devworks-proof".to_string(),
        optimizer: sample_optimizer(),
        grpo: None,
        seed: 42,
        max_steps: 10,
        max_seq_len,
        memory_budget_bytes,
    }
}

/// Write a tiny header-only `.safetensors` file declaring arbitrary tensor shapes/offsets without
/// allocating multi-GiB disk payloads (for fast, deterministic full-scale admission unit tests).
fn write_header_only_safetensors(path: &Path, entries: &[(&str, &str, &[usize], u64)]) {
    let mut header = serde_json::Map::new();
    let mut cursor = 0u64;
    for &(name, dtype, shape, byte_len) in entries {
        let start = cursor;
        let end = cursor + byte_len;
        cursor = end;
        header.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut buf = Vec::with_capacity(8 + header_bytes.len());
    buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header_bytes);
    std::fs::write(path, buf).unwrap();
}

/// Independent pure-Rust f64 masked cross-entropy loss reference over `[B, S, V]` logits.
fn reference_masked_cross_entropy_f64(
    logits: &Tensor,
    target_ids: &[Vec<u32>],
    loss_mask: &[Vec<f32>],
) -> f64 {
    let (b, s, vocab) = logits.dims3().unwrap();
    let flat = logits
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mut weighted_nll = 0.0f64;
    let mut total_weight = 0.0f64;
    for bi in 0..b {
        for pos in 0..s {
            let m = f64::from(loss_mask[bi][pos]);
            if m == 0.0 {
                continue;
            }
            let row = &flat[(bi * s + pos) * vocab..(bi * s + pos + 1) * vocab];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
            let log_z = max_v + sum_exp.ln();
            let tgt = target_ids[bi][pos] as usize;
            let log_p = f64::from(row[tgt]) - log_z;
            weighted_nll += -log_p * m;
            total_weight += m;
        }
    }
    weighted_nll / total_weight
}

/// Mutate one flat scalar entry `idx` of a master F32 `Var` by `delta` and restore afterward.
fn central_fd_for_var_entry(
    model: &Qwen35Model,
    lora: &QwenTrainableLora,
    batch: &TrainingBatch,
    var: &Var,
    flat_idx: usize,
    eps: f32,
) -> f64 {
    let shape = var.dims().to_vec();
    let dev = var.device().clone();
    let orig = var
        .as_tensor()
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    let mut plus = orig.clone();
    plus[flat_idx] += eps;
    var.set(&Tensor::from_vec(plus, shape.as_slice(), &dev).unwrap())
        .unwrap();
    let logits_plus = forward_logits(model, lora, &batch.input_ids).unwrap();
    let loss_plus =
        reference_masked_cross_entropy_f64(&logits_plus, &batch.target_ids, &batch.loss_mask);

    let mut minus = orig.clone();
    minus[flat_idx] -= eps;
    var.set(&Tensor::from_vec(minus, shape.as_slice(), &dev).unwrap())
        .unwrap();
    let logits_minus = forward_logits(model, lora, &batch.input_ids).unwrap();
    let loss_minus =
        reference_masked_cross_entropy_f64(&logits_minus, &batch.target_ids, &batch.loss_mask);

    // Restore original exact weights.
    var.set(&Tensor::from_vec(orig, shape.as_slice(), &dev).unwrap())
        .unwrap();
    (loss_plus - loss_minus) / (2.0 * f64::from(eps))
}

fn grad_flat_f32(grads: &GradStore, var: &Var) -> Vec<f32> {
    grads
        .get(var.as_tensor())
        .expect("missing gradient for trainable LoRA Var")
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn max_abs_diff_f32(a: &Tensor, b: &Tensor) -> f32 {
    let a = a
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let b = b
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

// =================================================================================================
// Ordinary CI unit tests (ZERO learned forward/backward compute)
// =================================================================================================

#[test]
fn preload_admission_prices_qwen4_tiny_header_only_and_refuses_insufficient_budgets() {
    let tiny = qwen4_tiny_dir();
    let cfg_sha = sha256_file(&tiny.join("config.json"));
    let job = proof_job_spec(
        TrainingBaseFamily::Qwen4Moe,
        cfg_sha,
        all_qwen4_lora_spec(4, 8.0, false),
        128,
        1u64 << 30,
    );

    let est = estimate_qwen_training_memory(
        &tiny,
        &job,
        1,
        64,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap();

    assert!(est.base_weight_bytes > 0);
    assert!(est.lora_param_bytes > 0);
    assert_eq!(est.lora_grad_bytes, est.lora_param_bytes);
    assert_eq!(est.optimizer_state_bytes, est.lora_param_bytes * 2);
    assert!(est.activation_working_bytes > 0);
    assert!(est.reserve_bytes > 0);
    assert_eq!(
        est.total_device_bytes,
        est.base_weight_bytes
            + est.lora_param_bytes
            + est.lora_grad_bytes
            + est.optimizer_state_bytes
            + est.activation_working_bytes
            + est.reserve_bytes
    );
    // 8 layers: 6 linear_attn (5 proj) + 2 full_attn (4 proj) + 8 * (3 shared + 2 routed) = 30 + 8 + 40 = 78 targets.
    assert_eq!(est.resolved_target_count, 78);

    // Admits when every domain has enough bytes.
    let ok = admit_qwen_training_before_load(
        &tiny,
        &job,
        1,
        64,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: Some(est.total_device_bytes),
            available_host_bytes: est.total_host_bytes,
            job_budget_bytes: est.total_device_bytes,
        },
    )
    .unwrap();
    assert_eq!(ok, est);

    // Refuses insufficient DeviceVram BEFORE loading weights, with exact breakdown.
    let err_vram = admit_qwen_training_before_load(
        &tiny,
        &job,
        1,
        64,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: Some(est.total_device_bytes - 1),
            available_host_bytes: est.total_host_bytes * 2,
            job_budget_bytes: est.total_device_bytes * 2,
        },
    )
    .unwrap_err();
    match err_vram {
        QwenTrainingError::InsufficientMemory {
            domain,
            required_bytes,
            available_bytes,
            breakdown,
        } => {
            assert_eq!(domain, MemoryDomain::DeviceVram);
            assert_eq!(required_bytes, est.total_device_bytes);
            assert_eq!(available_bytes, est.total_device_bytes - 1);
            assert_eq!(breakdown, est);
        }
        other => panic!("expected InsufficientMemory(DeviceVram), got {other:?}"),
    }

    // Refuses insufficient HostRam BEFORE loading weights.
    let err_host = admit_qwen_training_before_load(
        &tiny,
        &job,
        1,
        64,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: Some(est.total_device_bytes * 2),
            available_host_bytes: est.total_host_bytes - 1,
            job_budget_bytes: est.total_device_bytes * 2,
        },
    )
    .unwrap_err();
    assert!(matches!(
        err_host,
        QwenTrainingError::InsufficientMemory {
            domain: MemoryDomain::HostRam,
            ..
        }
    ));

    // Refuses insufficient JobBudget BEFORE loading weights.
    let err_job = admit_qwen_training_before_load(
        &tiny,
        &job,
        1,
        64,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: Some(est.total_device_bytes * 2),
            available_host_bytes: est.total_host_bytes * 2,
            job_budget_bytes: est.total_device_bytes - 1,
        },
    )
    .unwrap_err();
    assert!(matches!(
        err_job,
        QwenTrainingError::InsufficientMemory {
            domain: MemoryDomain::JobBudget,
            ..
        }
    ));
}

#[test]
fn preload_admission_refuses_insufficient_vram_for_full_scale_qwen4_35b_and_qwen38_27b_headers() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Header-only full-scale Qwen4-35B-A3B layout: ~67.7 GiB bf16 language weights + 20 GiB
    //    disk-backed n-gram table (MUST be skipped!) + 2 GiB vision tower (MUST be skipped!).
    let q4_dir = dir.path().join("qwen4_35b");
    std::fs::create_dir_all(&q4_dir).unwrap();
    let q4_cfg_json: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "vocab_size": 248320,
            "eos_token_id": 248044,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 64,
            "indexer_budget": 512,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 500000,
            "make_ngram_vocab_size_divisible_by": 8,
            "heads_per_ngram": 4,
            "split_ngram_parts": 4,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 256,
            "ple_layer_ids": [2],
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "rope_type": "default"
            }
        }
    }"#,
    )
    .unwrap();
    std::fs::write(
        q4_dir.join("config.json"),
        serde_json::to_vec_pretty(&q4_cfg_json).unwrap(),
    )
    .unwrap();
    // 67.7 GiB bf16 language weights split across two header entries (33.85B params * 2 bytes),
    // plus a 20 GiB disk-backed n-gram table and 2 GiB vision tensor that admission must skip.
    let lang_elems: usize = 33_850_000_000;
    let lang_bytes: u64 = (lang_elems as u64) * 2;
    let ngram_elems: usize = 10_000_000_000;
    let ngram_bytes: u64 = (ngram_elems as u64) * 2;
    let vis_elems: usize = 1_000_000_000;
    let vis_bytes: u64 = (vis_elems as u64) * 2;
    write_header_only_safetensors(
        &q4_dir.join("model.safetensors"),
        &[
            (
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "BF16",
                &[lang_elems, 1],
                lang_bytes,
            ),
            (
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight",
                "BF16",
                &[ngram_elems, 1],
                ngram_bytes,
            ),
            (
                "model.visual.blocks.0.attn.qkv.weight",
                "BF16",
                &[vis_elems, 1],
                vis_bytes,
            ),
            (
                "mtp.fc_embedding.weight",
                "BF16",
                &[vis_elems, 1],
                vis_bytes,
            ),
        ],
    );
    let q4_job = proof_job_spec(
        TrainingBaseFamily::Qwen4Moe,
        sha256_file(&q4_dir.join("config.json")),
        all_qwen4_lora_spec(8, 16.0, false),
        2048,
        96u64 << 30,
    );
    let q4_est = estimate_qwen_training_memory(
        &q4_dir,
        &q4_job,
        1,
        256,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap();
    // Base weight bytes must equal ONLY the 67.7 GiB language weights (n-gram, vision, MTP skipped!).
    assert_eq!(q4_est.base_weight_bytes, lang_bytes);
    // Must fit a 96 GiB card (RTX PRO 6000) and refuse a 64 GiB card BEFORE load!
    assert!(
        q4_est.total_device_bytes < (96u64 << 30),
        "Qwen4-35B-A3B checkpointed estimate {} bytes should fit 96 GiB",
        q4_est.total_device_bytes
    );
    let err_64g = admit_qwen_training_before_load(
        &q4_dir,
        &q4_job,
        1,
        256,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: Some(64u64 << 30),
            available_host_bytes: 128u64 << 30,
            job_budget_bytes: 96u64 << 30,
        },
    )
    .unwrap_err();
    assert!(matches!(
        err_64g,
        QwenTrainingError::InsufficientMemory {
            domain: MemoryDomain::DeviceVram,
            ..
        }
    ));

    // 2. Header-only full-scale Qwen3.8-27B dense layout (~54 GiB bf16).
    let q38_dir = dir.path().join("qwen38_27b");
    std::fs::create_dir_all(&q38_dir).unwrap();
    let q38_cfg_json = json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "attn_output_gate": true,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "full_attention_interval": 4
    });
    std::fs::write(
        q38_dir.join("config.json"),
        serde_json::to_vec_pretty(&q38_cfg_json).unwrap(),
    )
    .unwrap();
    let q38_elems: usize = 27_000_000_000;
    let q38_bytes: u64 = (q38_elems as u64) * 2;
    write_header_only_safetensors(
        &q38_dir.join("model.safetensors"),
        &[(
            "model.layers.0.mlp.gate_proj.weight",
            "BF16",
            &[q38_elems, 1],
            q38_bytes,
        )],
    );
    let q38_job = proof_job_spec(
        TrainingBaseFamily::Qwen38Dense,
        sha256_file(&q38_dir.join("config.json")),
        all_qwen38_lora_spec(8, 16.0, false),
        2048,
        96u64 << 30,
    );
    let q38_est = estimate_qwen_training_memory(
        &q38_dir,
        &q38_job,
        1,
        256,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap();
    assert_eq!(q38_est.base_weight_bytes, q38_bytes);
    assert!(q38_est.total_device_bytes < (96u64 << 30));
    let err_48g = admit_qwen_training_before_load(
        &q38_dir,
        &q38_job,
        1,
        256,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: Some(48u64 << 30),
            available_host_bytes: 128u64 << 30,
            job_budget_bytes: 96u64 << 30,
        },
    )
    .unwrap_err();
    assert!(matches!(
        err_48g,
        QwenTrainingError::InsufficientMemory {
            domain: MemoryDomain::DeviceVram,
            ..
        }
    ));
}

#[test]
fn preload_admission_refuses_quantized_gguf_f16_and_non_proof_f32_bases() {
    let dir = tempfile::tempdir().unwrap();
    let tiny = qwen4_tiny_dir();
    let cfg_bytes = std::fs::read(tiny.join("config.json")).unwrap();
    let cfg_val: Value = serde_json::from_slice(&cfg_bytes).unwrap();

    // 1. Refuses GGUF path directly.
    let gguf_path = dir.path().join("model.gguf");
    std::fs::write(&gguf_path, b"GGUF").unwrap();
    let job = proof_job_spec(
        TrainingBaseFamily::Qwen4Moe,
        sha256_file(&tiny.join("config.json")),
        all_qwen4_lora_spec(4, 8.0, false),
        64,
        1u64 << 30,
    );
    let err = estimate_qwen_training_memory(
        &gguf_path,
        &job,
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::NonBf16Base { .. }),
        "{err:?}"
    );

    // 2. Refuses quantized config block.
    let q_dir = dir.path().join("quantized_cfg");
    std::fs::create_dir_all(&q_dir).unwrap();
    let mut q_cfg = cfg_val.clone();
    q_cfg["quantization"] = json!({"bits": 4, "storage": "ggml"});
    std::fs::write(
        q_dir.join("config.json"),
        serde_json::to_vec_pretty(&q_cfg).unwrap(),
    )
    .unwrap();
    write_header_only_safetensors(
        &q_dir.join("model.safetensors"),
        &[(
            "model.language_model.embed_tokens.weight",
            "BF16",
            &[256, 32],
            16384,
        )],
    );
    let q_job = proof_job_spec(
        TrainingBaseFamily::Qwen4Moe,
        sha256_file(&q_dir.join("config.json")),
        all_qwen4_lora_spec(4, 8.0, false),
        64,
        1u64 << 30,
    );
    let err = estimate_qwen_training_memory(
        &q_dir,
        &q_job,
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::NonBf16Base { .. }),
        "{err:?}"
    );

    // 3. Refuses F16 weights, GGML U8 quantized weights, and F32 weights under Bf16Only.
    for (label, tensor_name, dtype, shape, bytes) in [
        (
            "f16",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "F16",
            &[32usize, 32][..],
            2048u64,
        ),
        (
            "ggml_u8",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "U8",
            &[32usize, 1, 34][..],
            1088u64,
        ),
        (
            "mlx_scales",
            "model.language_model.layers.0.linear_attn.out_proj.scales",
            "BF16",
            &[32usize, 1][..],
            64u64,
        ),
        (
            "f32_non_proof",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "F32",
            &[32usize, 32][..],
            4096u64,
        ),
    ] {
        let sub = dir.path().join(label);
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("config.json"), &cfg_bytes).unwrap();
        write_header_only_safetensors(
            &sub.join("model.safetensors"),
            &[(tensor_name, dtype, shape, bytes)],
        );
        let err = estimate_qwen_training_memory(
            &sub,
            &job,
            1,
            12,
            DType::BF16,
            true,
            BaseDtypePolicy::Bf16Only,
        )
        .unwrap_err();
        assert!(
            matches!(err, QwenTrainingError::NonBf16Base { .. }),
            "case {label}: expected NonBf16Base, got {err:?}"
        );
    }

    // 4. Official base spec pins stay enforced when proof_base == false.
    let mut official_q4 = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "official-check".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base: TrainingBaseSpec::official_qwen4(),
        lora: all_qwen4_lora_spec(8, 16.0, false),
        template: sample_template(),
        dataset_digest: "b".repeat(64),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "devworks".to_string(),
        optimizer: sample_optimizer(),
        grpo: None,
        seed: 1,
        max_steps: 1,
        max_seq_len: 128,
        memory_budget_bytes: 96u64 << 30,
    };
    assert_eq!(
        official_q4.base.config_sha256,
        QWEN4_OFFICIAL_BASE_CONFIG_SHA256
    );
    // Tiny config sha256 != official Qwen4 config sha256 -> refused before load.
    let err = estimate_qwen_training_memory(
        &tiny,
        &official_q4,
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            QwenTrainingError::Contract(TrainingContractError::ConflictingBaseIdentity { .. })
        ),
        "{err:?}"
    );
    // Non-bf16 build_dtype in job spec is refused by contract validation.
    official_q4.base.build_dtype = "q4".to_string();
    let err = estimate_qwen_training_memory(
        &tiny,
        &official_q4,
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            QwenTrainingError::Contract(TrainingContractError::InvalidBaseSpec { .. })
        ),
        "{err:?}"
    );
    let _ = QWEN38_OFFICIAL_BASE_CONFIG_SHA256;
}

#[test]
fn target_mapping_honors_job_spec_patterns_and_refuses_forbidden_targets() {
    let tiny = qwen4_tiny_dir();
    let cfg_sha = sha256_file(&tiny.join("config.json"));
    let cfg_raw = std::fs::read_to_string(tiny.join("config.json")).unwrap();
    let cfg_val: Value = serde_json::from_str(&cfg_raw).unwrap();
    let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let geometry = adapter_geometry_from_config(&cfg);

    // Exercise Qwen4 regex `rank_pattern` / `alpha_pattern` overrides across both dense modules
    // (`layers\.[0-2]\.linear_attn\.out_proj`, `layers\.[0-3]\.self_attn\.q_proj`) and routed
    // expert ParamWrapper targets (`mlp\.experts\.gate_up_proj`).
    let mut lora = all_qwen4_lora_spec(4, 8.0, true);
    lora.rank_pattern
        .insert(r"mlp\.experts\.gate_up_proj".to_string(), 8);
    lora.rank_pattern
        .insert(r"layers\.[0-3]\.self_attn\.q_proj".to_string(), 6);
    lora.alpha_pattern
        .insert(r"mlp\.experts\.gate_up_proj".to_string(), 32.0);
    lora.alpha_pattern
        .insert(r"layers\.[0-3]\.self_attn\.q_proj".to_string(), 24.0);
    let job = proof_job_spec(
        TrainingBaseFamily::Qwen4Moe,
        cfg_sha.clone(),
        lora.clone(),
        128,
        1u64 << 30,
    );

    let resolved = lora
        .resolve_target_specs_for_geometry(TrainingBaseFamily::Qwen4Moe, &geometry)
        .unwrap();
    let find_spec = |layer: usize, proj: QwenLoraProjection| {
        resolved
            .iter()
            .find(|s| s.layer == layer && s.projection == proj)
            .cloned()
            .unwrap()
    };
    let s_exp = find_spec(0, QwenLoraProjection::MlpExpertsGateUpProj);
    assert_eq!(s_exp.rank, 8);
    assert_eq!(s_exp.alpha, 32.0);
    assert!((s_exp.scale - 32.0 / 8.0f64.sqrt()).abs() < 1e-12);
    // Layer 3 full_attn q_proj matches `layers\.[0-3]\.self_attn\.q_proj`; layer 7 does NOT!
    let s_q3 = find_spec(3, QwenLoraProjection::SelfAttnQProj);
    assert_eq!(s_q3.rank, 6);
    assert_eq!(s_q3.alpha, 24.0);
    assert!((s_q3.scale - 24.0 / 6.0f64.sqrt()).abs() < 1e-12);
    let s_q7 = find_spec(7, QwenLoraProjection::SelfAttnQProj);
    assert_eq!(s_q7.rank, 4);
    assert_eq!(s_q7.alpha, 8.0);
    assert!((s_q7.scale - 8.0 / 4.0f64.sqrt()).abs() < 1e-12);

    // Admission reflects the higher regex rank_pattern parameter count.
    let est_default = estimate_qwen_training_memory(
        &tiny,
        &proof_job_spec(
            TrainingBaseFamily::Qwen4Moe,
            cfg_sha.clone(),
            all_qwen4_lora_spec(4, 8.0, true),
            128,
            1u64 << 30,
        ),
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap();
    let est_pattern = estimate_qwen_training_memory(
        &tiny,
        &job,
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap();
    assert!(est_pattern.trainable_param_count > est_default.trainable_param_count);

    // Round-trip through `QwenTrainableLora::init_for_spec` -> `export_peft_payloads` ->
    // `core_llm::training::write_peft_adapter` (which validates against serving
    // `resolve_projections`!) proving exact pattern-resolution parity.
    let weights = Weights::from_dir(&tiny, &Device::Cpu).unwrap();
    let model =
        Qwen35Model::from_weights_dtype(&weights, "model.language_model", cfg, None, DType::F32)
            .unwrap();
    let trainable = QwenTrainableLora::init_for_spec(
        &model,
        TrainingBaseFamily::Qwen4Moe,
        &lora,
        BaseDtypePolicy::AllowF32ProofBase,
        false,
    )
    .unwrap();
    let q3_t = trainable
        .targets()
        .iter()
        .find(|t| t.layer == 3 && t.projection == QwenLoraProjection::SelfAttnQProj)
        .unwrap();
    let q7_t = trainable
        .targets()
        .iter()
        .find(|t| t.layer == 7 && t.projection == QwenLoraProjection::SelfAttnQProj)
        .unwrap();
    assert_eq!(q3_t.rank, 6);
    assert_eq!(q7_t.rank, 4);
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("regex_override_peft");
    let payloads = trainable.export_peft_payloads().unwrap();
    let peft_cfg = PeftExportConfig {
        base_family: TrainingBaseFamily::Qwen4Moe,
        base_model_name_or_path: core_llm::training::QWEN4_OFFICIAL_BASE_REPO.to_string(),
        base_revision: Some(core_llm::training::QWEN4_OFFICIAL_BASE_REVISION.to_string()),
        lora: lora.clone(),
    };
    let receipt =
        core_llm::training::write_peft_adapter(&peft_dir, &peft_cfg, &geometry, &payloads).unwrap();
    assert!(receipt.adapter_digest.starts_with("sha256:"));
    assert_eq!(receipt.adapter_digest.len(), 7 + 64);

    // Unmatched `rank_pattern` AND unmatched `alpha_pattern` keys are explicitly refused BEFORE
    // loading weights (matching serving `resolve_projections`).
    let mut unmatched_rank = all_qwen4_lora_spec(4, 8.0, false);
    unmatched_rank
        .rank_pattern
        .insert(r"layers\.99\.self_attn\.q_proj".to_string(), 8);
    let err = estimate_qwen_training_memory(
        &tiny,
        &proof_job_spec(
            TrainingBaseFamily::Qwen4Moe,
            cfg_sha.clone(),
            unmatched_rank,
            128,
            1u64 << 30,
        ),
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            QwenTrainingError::Contract(TrainingContractError::InvalidLoraSpec { .. })
        ),
        "unmatched rank_pattern must be refused with InvalidLoraSpec, got {err:?}"
    );

    let mut unmatched_alpha = all_qwen4_lora_spec(4, 8.0, false);
    unmatched_alpha
        .alpha_pattern
        .insert("nonexistent_projection".to_string(), 16.0);
    let err = estimate_qwen_training_memory(
        &tiny,
        &proof_job_spec(
            TrainingBaseFamily::Qwen4Moe,
            cfg_sha.clone(),
            unmatched_alpha,
            128,
            1u64 << 30,
        ),
        1,
        12,
        DType::BF16,
        true,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            QwenTrainingError::Contract(TrainingContractError::InvalidLoraSpec { .. })
        ),
        "unmatched alpha_pattern must be refused with InvalidLoraSpec, got {err:?}"
    );

    // Forbidden targets (router, indexer, residual hyper_connection, lookup table, mtp, lm_head)
    // are explicitly refused.
    for forbidden in [
        "mlp.gate",
        "self_attn.indexer.index_qk_proj",
        "attn_hyper_connection.input_mix_weight_down",
        "ple.key_proj",
        "ngram_embedding",
        "mtp.fc_embedding",
        "embed_tokens",
        "lm_head",
    ] {
        let mut bad_lora = all_qwen4_lora_spec(4, 8.0, false);
        bad_lora.target_modules.push(forbidden.to_string());
        let bad_job = proof_job_spec(
            TrainingBaseFamily::Qwen4Moe,
            cfg_sha.clone(),
            bad_lora,
            128,
            1u64 << 30,
        );
        let err = estimate_qwen_training_memory(
            &tiny,
            &bad_job,
            1,
            12,
            DType::BF16,
            true,
            BaseDtypePolicy::Bf16Only,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                QwenTrainingError::Contract(TrainingContractError::UnsupportedLoraTarget { .. })
            ),
            "forbidden target `{forbidden}` should fail with UnsupportedLoraTarget, got {err:?}"
        );
    }
}

#[test]
fn memory_budget_probe_fails_closed_on_missing_memory_and_honors_operational_override() {
    // Missing host memory fails closed on BOTH CPU and CUDA (never falls back to u64::MAX!).
    assert!(matches!(
        TrainingMemoryBudget::from_probed(false, None, None, None, 64u64 << 30),
        Err(QwenTrainingError::MemoryProbeFailed { .. })
    ));
    assert!(matches!(
        TrainingMemoryBudget::from_probed(true, None, Some(96u64 << 30), None, 96u64 << 30),
        Err(QwenTrainingError::MemoryProbeFailed { .. })
    ));
    // Missing CUDA VRAM fails closed on CUDA.
    assert!(matches!(
        TrainingMemoryBudget::from_probed(true, Some(128u64 << 30), None, None, 96u64 << 30),
        Err(QwenTrainingError::MemoryProbeFailed { .. })
    ));

    // Operational override caps device VRAM on CUDA without lowering host RAM and never inflates
    // above live probed VRAM.
    let cuda_capped = TrainingMemoryBudget::from_probed(
        true,
        Some(128u64 << 30),
        Some(96u64 << 30),
        Some(48u64 << 30),
        96u64 << 30,
    )
    .unwrap();
    assert_eq!(cuda_capped.available_device_bytes, Some(48u64 << 30));
    assert_eq!(cuda_capped.available_host_bytes, 128u64 << 30);

    let cuda_no_inflate = TrainingMemoryBudget::from_probed(
        true,
        Some(128u64 << 30),
        Some(48u64 << 30),
        Some(96u64 << 30),
        96u64 << 30,
    )
    .unwrap();
    assert_eq!(cuda_no_inflate.available_device_bytes, Some(48u64 << 30));

    // Operational override caps host RAM on CPU and never inflates above live probed host RAM.
    let cpu_capped = TrainingMemoryBudget::from_probed(
        false,
        Some(64u64 << 30),
        None,
        Some(16u64 << 30),
        64u64 << 30,
    )
    .unwrap();
    assert_eq!(cpu_capped.available_device_bytes, None);
    assert_eq!(cpu_capped.available_host_bytes, 16u64 << 30);

    let cpu_no_inflate = TrainingMemoryBudget::from_probed(
        false,
        Some(16u64 << 30),
        None,
        Some(64u64 << 30),
        64u64 << 30,
    )
    .unwrap();
    assert_eq!(cpu_no_inflate.available_host_bytes, 16u64 << 30);

    // Live CPU probe returns positive available host memory.
    let live = TrainingMemoryBudget::probe(&Device::Cpu, 64u64 << 30).unwrap();
    assert_eq!(live.available_device_bytes, None);
    assert!(live.available_host_bytes > 0);
}

#[test]
fn preload_admission_refuses_cpu_bf16_and_non_proof_before_loading_weights() {
    let tiny = qwen4_tiny_dir();
    let cfg_sha = sha256_file(&tiny.join("config.json"));
    let job = proof_job_spec(
        TrainingBaseFamily::Qwen4Moe,
        cfg_sha,
        all_qwen4_lora_spec(4, 8.0, false),
        128,
        1u64 << 30,
    );

    // 1. CPU + BF16 is refused BEFORE reading any snapshot files!
    let tmp = tempfile::tempdir().unwrap();
    let missing_dir = tmp.path().join("never_read_for_cpu_bf16");
    let err = estimate_qwen_training_memory(
        &missing_dir,
        &job,
        1,
        12,
        DType::BF16,
        false,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::UnsupportedDevice { .. }),
        "expected UnsupportedDevice for CPU+BF16, got {err:?}"
    );

    // 2. `load_qwen_for_training` on CPU + `Bf16Only` is refused BEFORE touching disk!
    let Err(err) = load_qwen_for_training(
        &missing_dir,
        &job,
        1,
        12,
        &Device::Cpu,
        BaseDtypePolicy::Bf16Only,
        TrainingMemoryBudget {
            available_device_bytes: None,
            available_host_bytes: 64u64 << 30,
            job_budget_bytes: 1u64 << 30,
        },
    ) else {
        panic!("expected UnsupportedDevice for load_qwen_for_training(CPU, Bf16Only)");
    };
    assert!(
        matches!(err, QwenTrainingError::UnsupportedDevice { .. }),
        "expected UnsupportedDevice for load_qwen_for_training(CPU, Bf16Only), got {err:?}"
    );

    // 3. CPU + F32 under strict `Bf16Only` is also refused before load.
    let err = estimate_qwen_training_memory(
        &tiny,
        &job,
        1,
        12,
        DType::F32,
        false,
        BaseDtypePolicy::Bf16Only,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::UnsupportedDevice { .. }),
        "expected UnsupportedDevice for CPU+F32 under Bf16Only, got {err:?}"
    );

    // 4. CPU + F32 under `AllowF32ProofBase` with `proof_base = true` is admitted cleanly.
    let est = estimate_qwen_training_memory(
        &tiny,
        &job,
        1,
        12,
        DType::F32,
        false,
        BaseDtypePolicy::AllowF32ProofBase,
    )
    .unwrap();
    assert!(est.base_weight_bytes > 0);
}

#[test]
fn batch_and_mask_validation_refuses_empty_masks_short_sequences_and_oob_ids() {
    // Empty batch
    assert!(matches!(
        TrainingBatch::new(vec![], vec![], vec![]),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    // Short causal sequence (< 2)
    assert!(matches!(
        TrainingBatch::from_causal_sequences(&[&[1u32]], &[&[1.0f32]]),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    // All-zero loss mask -> explicit EmptyLossMask
    assert!(matches!(
        TrainingBatch::new(
            vec![vec![1, 2, 3]],
            vec![vec![2, 3, 4]],
            vec![vec![0.0, 0.0, 0.0]]
        ),
        Err(QwenTrainingError::EmptyLossMask { .. })
    ));
    // Negative / NaN loss mask -> InvalidBatch
    assert!(matches!(
        TrainingBatch::new(vec![vec![1, 2]], vec![vec![2, 3]], vec![vec![-1.0, 1.0]]),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    assert!(matches!(
        TrainingBatch::new(
            vec![vec![1, 2]],
            vec![vec![2, 3]],
            vec![vec![f32::NAN, 1.0]]
        ),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    // Shape mismatch
    assert!(matches!(
        TrainingBatch::new(
            vec![vec![1, 2, 3]],
            vec![vec![2, 3]],
            vec![vec![1.0, 1.0, 1.0]]
        ),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    // Out-of-vocab token id & max_seq_len exceeded
    let valid =
        TrainingBatch::from_causal_sequences(&[&[1u32, 2, 3, 10]], &[&[0.0f32, 0.0, 1.0, 1.0]])
            .unwrap();
    assert_eq!(valid.seq_len(), 3);
    assert!(matches!(
        valid.validate_for_model(10, None),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    assert!(matches!(
        valid.validate_for_model(32, Some(2)),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    assert_eq!(valid.validate_for_model(32, Some(3)).unwrap(), (2, 2.0));
}

#[test]
fn model_attachment_refuses_quantized_and_non_bf16_models() {
    let tiny = qwen4_tiny_dir();
    let cfg_raw = std::fs::read_to_string(tiny.join("config.json")).unwrap();
    let cfg_val: Value = serde_json::from_str(&cfg_raw).unwrap();
    let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let weights = Weights::from_dir(&tiny, &Device::Cpu).unwrap();

    // 1. F32 model refused under strict Bf16Only policy!
    let f32_model = Qwen35Model::from_weights_dtype(
        &weights,
        "model.language_model",
        cfg.clone(),
        None,
        DType::F32,
    )
    .unwrap();
    let lora_spec = all_qwen4_lora_spec(2, 4.0, false);
    let err = QwenTrainableLora::init_for_spec(
        &f32_model,
        TrainingBaseFamily::Qwen4Moe,
        &lora_spec,
        BaseDtypePolicy::Bf16Only,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::NonBf16Base { .. }),
        "{err:?}"
    );

    // 2. Quantized (Q8) dense Qwen3.5 model refused even under AllowF32ProofBase!
    let mut q8_model = Qwen35Model::from_weights_dtype(
        &weights,
        "model.language_model",
        cfg.clone(),
        None,
        DType::F32,
    )
    .unwrap();
    q8_model.quantized = true;
    let err = QwenTrainableLora::init_for_spec(
        &q8_model,
        TrainingBaseFamily::Qwen4Moe,
        &lora_spec,
        BaseDtypePolicy::AllowF32ProofBase,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::NonBf16Base { .. }),
        "{err:?}"
    );

    // 3. F16 model refused even under AllowF32ProofBase!
    let f16_model =
        Qwen35Model::from_weights_dtype(&weights, "model.language_model", cfg, None, DType::F16)
            .unwrap();
    let err = QwenTrainableLora::init_for_spec(
        &f16_model,
        TrainingBaseFamily::Qwen4Moe,
        &lora_spec,
        BaseDtypePolicy::AllowF32ProofBase,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::NonBf16Base { .. }),
        "{err:?}"
    );

    // 4. Wrong family refused on F32 proof base.
    let err = QwenTrainableLora::init_for_spec(
        &f32_model,
        TrainingBaseFamily::Qwen38Dense,
        &all_qwen38_lora_spec(2, 4.0, false),
        BaseDtypePolicy::AllowF32ProofBase,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, QwenTrainingError::UnsupportedArchitecture { .. }),
        "{err:?}"
    );
}

// =================================================================================================
// Registered model-inference proof tests (explicit model-proof workflow ONLY)
// =================================================================================================

fn run_qwen4_tiny_parity_case(case: &str) {
    let (_guard, device) = proof_device();
    let tiny = qwen4_tiny_dir();
    let cfg_raw = std::fs::read_to_string(tiny.join("config.json")).unwrap();
    let cfg_val: Value = serde_json::from_str(&cfg_raw).unwrap();
    let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let reference = qwen4_tiny_reference();

    let tokens: Vec<u32> = reference[&format!("{case}.input_ids")]
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap();
    let expected_base_logits = &reference[&format!("{case}.logits")];
    let weights = Weights::from_dir(&tiny, &device).unwrap();
    let mut model = Qwen35Model::from_weights_dtype(
        &weights,
        "model.language_model",
        cfg.clone(),
        None,
        DType::F32,
    )
    .unwrap();

    // Verify native horizontal fusion layout is active on the loaded model!
    if let Qwen35Stack::Resident(layers) = &model.stack {
        assert!(layers.iter().any(|l| matches!(
            &l.mixer,
            Mixer::Attn(a) if matches!(a.qkv, HorizGroup::Fused { .. })
        )));
        assert!(layers.iter().any(|l| matches!(
            &l.mixer,
            Mixer::Delta(d) if matches!(d.in_proj, DeltaInProj::FusedAll(HorizGroup::Fused { .. }))
        )));
    }

    let base_digest_before = frozen_base_sha256_all(&model).unwrap();

    // 1. Zero-B LoRA forward matches the exact Transformers reference logits (`tiny_reference`).
    let lora_spec = all_qwen4_lora_spec(2, 4.0, false);
    let zero_lora = QwenTrainableLora::init_for_spec(
        &model,
        TrainingBaseFamily::Qwen4Moe,
        &lora_spec,
        BaseDtypePolicy::AllowF32ProofBase,
        false,
    )
    .unwrap();
    assert_eq!(zero_lora.targets().len(), 78);
    let zero_logits = forward_logits(&model, &zero_lora, std::slice::from_ref(&tokens)).unwrap();
    let ref_gap = max_abs_diff_f32(&zero_logits.squeeze(0).unwrap(), expected_base_logits);
    println!(
        "[{case}] zero-B differentiable logits vs Transformers reference max_abs = {ref_gap:e}"
    );
    assert!(
        ref_gap < 5e-4,
        "{case}: zero-B differentiable logits diverged from reference: {ref_gap}"
    );

    // 2. Non-zero-B LoRA forward across ALL 14 QwenLoraProjection::QWEN4 targets matches
    //    `Qwen35Model::forward` with exported PEFT 0.22 adapter applied!
    let lora = QwenTrainableLora::init_for_spec(
        &model,
        TrainingBaseFamily::Qwen4Moe,
        &lora_spec,
        BaseDtypePolicy::AllowF32ProofBase,
        true,
    )
    .unwrap();
    let train_logits = forward_logits(&model, &lora, std::slice::from_ref(&tokens)).unwrap();

    // Export via core_llm::training::write_peft_adapter and verify inference serving parity!
    #[cfg(feature = "model-inference-proof")]
    {
        let tmp = tempfile::tempdir().unwrap();
        let base_dir = tmp.path().join("base");
        std::fs::create_dir_all(&base_dir).unwrap();
        for entry in std::fs::read_dir(&tiny).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s == "config.json"
                || s.ends_with(".safetensors")
                || s.ends_with(".safetensors.index.json")
            {
                std::fs::copy(entry.path(), base_dir.join(&name)).unwrap();
            }
        }
        core_llm::adapter::write_qwen4_proof_base(&base_dir, &base_dir).unwrap();
        let base_canon = std::fs::canonicalize(&base_dir).unwrap();
        let peft_dir = tmp.path().join("peft");
        let geometry = adapter_geometry_from_config(&cfg);
        let payloads = lora.export_peft_payloads().unwrap();
        let peft_cfg = PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_name_or_path: base_canon.to_string_lossy().into_owned(),
            base_revision: None,
            lora: lora_spec.clone(),
        };
        core_llm::training::write_peft_adapter(&peft_dir, &peft_cfg, &geometry, &payloads).unwrap();
        let load_spec = core_llm::LoadSpec::dense(base_canon.to_string_lossy().into_owned())
            .with_adapter_spec(
                core_llm::LlmAdapterSpec::from_source(peft_dir.to_string_lossy().into_owned())
                    .with_expected_base_model(base_canon.to_string_lossy().into_owned())
                    .with_expected_base_config_sha256(sha256_file(&base_canon.join("config.json"))),
            );
        let validated = core_llm::adapter::validate_qwen_adapter_load(&load_spec)
            .unwrap()
            .unwrap();
        let peft_weights = Weights::from_file(&validated.weights_path, &device).unwrap();
        model
            .apply_qwen_lora_adapter(&validated, &peft_weights)
            .unwrap();
        let ids_tensor = Tensor::from_slice(&tokens, (1, tokens.len()), &device).unwrap();
        let infer_logits = model
            .forward(&ids_tensor, &mut model.new_cache(), 0)
            .unwrap();
        model.clear_qwen_lora_adapter().unwrap();
        let infer_gap = max_abs_diff_f32(&train_logits, &infer_logits);
        println!("[{case}] non-zero LoRA train vs PEFT inference max_abs = {infer_gap:e}");
        assert!(
            infer_gap < 5e-4,
            "{case}: non-zero LoRA train vs inference diverged: {infer_gap}"
        );
    }
    #[cfg(not(feature = "model-inference-proof"))]
    let _ = &mut model;
    let delta_vs_base = max_abs_diff_f32(&train_logits, &zero_logits);
    assert!(
        delta_vs_base > 1e-3,
        "{case}: non-zero LoRA must visibly move logits ({delta_vs_base})"
    );

    // 3. Causal-LM masked cross-entropy batch (mask first quarter as prompt = 0.0, rest = 1.0).
    let prompt_cut = tokens.len() / 4;
    let mask: Vec<f32> = (0..tokens.len())
        .map(|i| if i >= prompt_cut { 1.0 } else { 0.0 })
        .collect();
    let batch = TrainingBatch::from_causal_sequences(&[&tokens], &[&mask]).unwrap();

    // Check loss against independent pure-Rust f64 reference cross-entropy.
    let batch_logits = forward_logits(&model, &lora, &batch.input_ids).unwrap();
    let ref_loss =
        reference_masked_cross_entropy_f64(&batch_logits, &batch.target_ids, &batch.loss_mask);

    // 4. Compare monolithic backward vs manual per-layer segmented VJP gradient checkpointing!
    let mono = forward_and_backward_monolithic(&model, &lora, &batch).unwrap();
    let ckpt = forward_and_backward_checkpointed(&model, &lora, &batch).unwrap();
    assert!(
        (f64::from(mono.loss) - ref_loss).abs() < 1e-5,
        "{case}: monolithic loss {} vs f64 ref {ref_loss}",
        mono.loss
    );
    assert!(
        (f64::from(ckpt.loss) - ref_loss).abs() < 1e-5,
        "{case}: checkpointed loss {} vs f64 ref {ref_loss}",
        ckpt.loss
    );
    assert!(ckpt.grad_norm.is_finite() && ckpt.grad_norm > 0.0);

    let mut max_ckpt_vs_mono = 0.0f32;
    for t in lora.targets() {
        for (role, var) in [("A", &t.lora_a), ("B", &t.lora_b)] {
            let gm = grad_flat_f32(&mono.grads, var);
            let gc = grad_flat_f32(&ckpt.grads, var);
            assert_eq!(gm.len(), gc.len());
            for (a, b) in gm.iter().zip(&gc) {
                assert!(a.is_finite() && b.is_finite());
                max_ckpt_vs_mono = max_ckpt_vs_mono.max((a - b).abs());
            }
            let norm: f64 = gc
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!(
                norm > 0.0,
                "{case}: zero gradient on layer {} {} {role}",
                t.layer,
                t.projection.peft_suffix()
            );
        }
    }
    println!("[{case}] checkpointed vs monolithic max grad abs diff = {max_ckpt_vs_mono:e}");
    assert!(
        max_ckpt_vs_mono < 1e-4,
        "{case}: checkpointed VJP diverged from monolithic backward: {max_ckpt_vs_mono}"
    );

    // 5. Independent central finite-difference oracle across EVERY single one of the 14
    //    `QwenLoraProjection::QWEN4` target classes (testing both `lora_a` and `lora_b`!).
    //    Scale step size inversely with `|g|` (`|g| * eps ≈ 2e-5`, clamped to `[5e-5, 2e-3]`) so
    //    both small-gradient late projections (clean above f32 noise) and large-gradient early
    //    projections (staying inside the smooth interior of discrete MoE / sparse-indexer top-k
    //    boundaries) are evaluated at optimal F32 central-FD conditioning.
    let mut checked_projections = std::collections::BTreeSet::new();
    let mut max_fd_err = 0.0f64;
    for proj in QwenLoraProjection::QWEN4 {
        // Pick the first layer containing this projection (exercises both early GDN/MoE and
        // layer-3 sparse full-attention layers).
        let target = lora
            .targets()
            .iter()
            .find(|t| t.projection == proj)
            .unwrap_or_else(|| panic!("missing target for {:?}", proj));
        checked_projections.insert(proj);

        for (role, var) in [("A", &target.lora_a), ("B", &target.lora_b)] {
            let g_auto = grad_flat_f32(&ckpt.grads, var);
            let best_idx = g_auto
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(i, _)| i)
                .unwrap();
            let auto_val = f64::from(g_auto[best_idx]);
            assert!(
                auto_val.abs() > 1e-7,
                "{case}: expected non-zero gradient for {:?} {role}, got {auto_val}",
                proj
            );
            let eps = (2e-5 / auto_val.abs()).clamp(5e-5, 2e-3) as f32;
            let fd_val = central_fd_for_var_entry(&model, &lora, &batch, var, best_idx, eps);
            let abs_err = (auto_val - fd_val).abs();
            let denom = auto_val.abs().max(fd_val.abs()).max(1e-4);
            let rel_err = abs_err / denom;
            max_fd_err = max_fd_err.max(abs_err);
            println!(
                "[{case}] FD {:?} layer={} {role}[{best_idx}]: auto={auto_val:+.6e} fd={fd_val:+.6e} abs={abs_err:.2e} rel={rel_err:.2e}",
                proj, target.layer
            );
            assert!(
                abs_err < 2e-3 || rel_err < 3e-2,
                "{case}: FD mismatch for {:?} layer {} {role}[{best_idx}]: auto={auto_val} fd={fd_val} abs={abs_err} rel={rel_err}",
                proj,
                target.layer
            );
        }
    }
    assert_eq!(checked_projections.len(), QwenLoraProjection::QWEN4.len());
    println!("[{case}] all 14 Qwen4 LoRA targets verified vs central FD (max abs err = {max_fd_err:.2e})");

    // 6. Verify frozen base weights are BIT-FOR-BIT unchanged!
    let base_digest_after = frozen_base_sha256_all(&model).unwrap();
    assert_eq!(
        base_digest_before, base_digest_after,
        "{case}: frozen base weights mutated!"
    );

    // 6b. When exercising the long sparse-attention case, ALSO prove multi-chunk LM-head VJP
    //     parity across `S = 72 > LOSS_LM_HEAD_CHUNK_TOKENS (64)` (2 LM-head chunks: 64 + 8) for
    //     BOTH (a) both chunks supervised and (b) chunk 0 completely unmasked (zero-cotangent skip).
    if case == "long" {
        let mut long_seq = tokens.clone();
        long_seq.extend_from_slice(&tokens[..9]); // 64 + 9 = 73 tokens -> S = 72 = 64 + 8
        assert_eq!(long_seq.len(), LOSS_LM_HEAD_CHUNK_TOKENS + 9);

        let mask_both: Vec<f32> = (0..long_seq.len())
            .map(|i| if i >= 16 { 1.0 } else { 0.0 })
            .collect();
        let mask_chunk1_only: Vec<f32> = (0..long_seq.len())
            .map(|i| {
                if i > LOSS_LM_HEAD_CHUNK_TOKENS {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();

        for (label, m) in [
            ("both_chunks", &mask_both),
            ("chunk1_only", &mask_chunk1_only),
        ] {
            let multi_batch = TrainingBatch::from_causal_sequences(&[&long_seq], &[m]).unwrap();
            assert_eq!(multi_batch.seq_len(), LOSS_LM_HEAD_CHUNK_TOKENS + 8);
            let m_mono = forward_and_backward_monolithic(&model, &lora, &multi_batch).unwrap();
            let m_ckpt = forward_and_backward_checkpointed(&model, &lora, &multi_batch).unwrap();
            let loss_diff = (f64::from(m_mono.loss) - f64::from(m_ckpt.loss)).abs();
            assert!(
                loss_diff < 1e-5,
                "multi-chunk ({label}): loss diff {loss_diff} (mono={} ckpt={})",
                m_mono.loss,
                m_ckpt.loss
            );
            let mut max_grad_diff = 0.0f32;
            for t in lora.targets() {
                for var in [&t.lora_a, &t.lora_b] {
                    let gm = grad_flat_f32(&m_mono.grads, var);
                    let gc = grad_flat_f32(&m_ckpt.grads, var);
                    assert_eq!(gm.len(), gc.len());
                    for (a, b) in gm.iter().zip(&gc) {
                        assert!(a.is_finite() && b.is_finite());
                        max_grad_diff = max_grad_diff.max((a - b).abs());
                    }
                }
            }
            println!(
                "[long multi-chunk S={} {label}] checkpointed vs monolithic loss_diff={loss_diff:e} max_grad_diff={max_grad_diff:e}",
                multi_batch.seq_len()
            );
            assert!(
                max_grad_diff < 1e-4,
                "multi-chunk ({label}): checkpointed vs monolithic grad diff {max_grad_diff}"
            );
        }
    }

    // 7. On CUDA, also prove strict BF16 base + master F32 LoRA `Var`s checkpointed step!
    if device.is_cuda() {
        let bf16_model = Qwen35Model::from_weights_dtype(
            &weights,
            "model.language_model",
            cfg,
            None,
            DType::BF16,
        )
        .unwrap();
        let bf16_base_before = frozen_base_sha256_all(&bf16_model).unwrap();
        let bf16_lora = QwenTrainableLora::init_for_spec(
            &bf16_model,
            TrainingBaseFamily::Qwen4Moe,
            &lora_spec,
            BaseDtypePolicy::Bf16Only,
            true,
        )
        .unwrap();
        let bf16_step = forward_and_backward_checkpointed(&bf16_model, &bf16_lora, &batch).unwrap();
        assert!(bf16_step.loss.is_finite() && bf16_step.loss > 0.0);
        assert!(bf16_step.grad_norm.is_finite() && bf16_step.grad_norm > 0.0);
        let bf16_base_after = frozen_base_sha256_all(&bf16_model).unwrap();
        assert_eq!(bf16_base_before, bf16_base_after);
        println!(
            "[{case}] CUDA BF16 base + F32 LoRA checkpointed step OK: loss={:.6} grad_norm={:.6}",
            bf16_step.loss, bf16_step.grad_norm
        );
    }
}

/// AC1 (Qwen4 below sparse attention limit, `S=12 < 48`): exact forward logits, masked CE loss,
/// checkpointed-vs-monolithic VJP parity, central FD gradient oracle across all 14 Qwen4 targets
/// (including routed experts `gate_up_proj`/`down_proj`), and bit-for-bit frozen base check.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_tiny_below_sparse_limit_forward_loss_and_gradient_parity() {
    run_qwen4_tiny_parity_case("text");
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen4_tiny_below_sparse_limit_forward_loss_and_gradient_parity"
    );
}

/// AC1 (Qwen4 above sparse attention limit, `S=64 > 48`): exact forward logits, masked CE loss,
/// checkpointed-vs-monolithic VJP parity, central FD gradient oracle across all 14 Qwen4 targets
/// through selected sparse attention groups, chosen experts, and residual streams, and bit-for-bit
/// frozen base check.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_tiny_above_sparse_limit_forward_loss_and_gradient_parity() {
    run_qwen4_tiny_parity_case("long");
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen4_tiny_above_sparse_limit_forward_loss_and_gradient_parity"
    );
}

/// AC1 (Qwen3.8 dense micro-reference, `release/qwen38-lora-micro-reference.json`): exact forward
/// logits vs independent reference, f64 masked CE loss, checkpointed-vs-monolithic VJP parity,
/// exhaustive central FD gradient oracle over EVERY scalar element of EVERY LoRA `Var` across all
/// `QwenLoraProjection::ALL` targets with native horizontal fusion + rsLoRA, and bit-for-bit frozen
/// base check.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_micro_reference_forward_loss_and_gradient_parity() {
    fn parse_tensor(val: &Value, device: &Device) -> Tensor {
        fn collect(v: &Value, dims: &mut Vec<usize>, flat: &mut Vec<f32>, depth: usize) {
            if let Some(arr) = v.as_array() {
                if dims.len() == depth {
                    dims.push(arr.len());
                }
                for item in arr {
                    collect(item, dims, flat, depth + 1);
                }
            } else {
                flat.push(v.as_f64().unwrap() as f32);
            }
        }
        let mut dims = Vec::new();
        let mut flat = Vec::new();
        collect(val, &mut dims, &mut flat, 0);
        Tensor::from_vec(flat, dims, device).unwrap()
    }

    let (_guard, device) = proof_device();
    let reference: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../release/qwen38-lora-micro-reference.json"
    )))
    .unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    let adp_dir = tmp.path().join("all_projections_rslora");
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::create_dir_all(&adp_dir).unwrap();
    std::fs::write(
        base_dir.join("config.json"),
        serde_json::to_vec_pretty(&reference["config"]).unwrap(),
    )
    .unwrap();
    let base_tensors: HashMap<String, Tensor> = reference["base_weights"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), parse_tensor(v, &Device::Cpu)))
        .collect();
    candle_core::safetensors::save(&base_tensors, base_dir.join("model.safetensors")).unwrap();

    let adp = &reference["adapters"]["all_projections_rslora"];
    std::fs::write(
        adp_dir.join("adapter_config.json"),
        serde_json::to_vec_pretty(&adp["adapter_config"]).unwrap(),
    )
    .unwrap();
    let adp_tensors: HashMap<String, Tensor> = adp["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), parse_tensor(v, &Device::Cpu)))
        .collect();
    candle_core::safetensors::save(&adp_tensors, adp_dir.join("adapter_model.safetensors"))
        .unwrap();

    let cfg = Qwen35Config::from_json(&reference["config"]).unwrap();
    let weights = Weights::from_dir(&base_dir, &device).unwrap();
    let model = Qwen35Model::from_weights_dtype(&weights, "model", cfg, None, DType::F32).unwrap();
    let base_digest_before = frozen_base_sha256_all(&model).unwrap();

    let load_spec = core_llm::LoadSpec::dense(base_dir.to_string_lossy().into_owned())
        .with_adapter_spec(core_llm::LlmAdapterSpec::from_source(
            adp_dir.to_string_lossy().into_owned(),
        ));
    let validated = core_llm::adapter::validate_qwen_adapter_load(&load_spec)
        .unwrap()
        .unwrap();
    let adp_weights = Weights::from_file(&validated.weights_path, &device).unwrap();
    let lora = QwenTrainableLora::from_peft_weights(
        &model,
        &validated,
        &adp_weights,
        BaseDtypePolicy::AllowF32ProofBase,
    )
    .unwrap();

    // Verify all 12 QwenLoraProjection::ALL targets (layer 0 linear_attn: 5+3=8, layer 1 full_attn: 4+3=7 => 15).
    assert_eq!(lora.targets().len(), 15);
    let prompt_outputs = reference["prompt_outputs"].as_array().unwrap();
    assert!(!prompt_outputs.is_empty());

    // 1. Exact forward logits parity against the independent JSON reference on every prompt!
    for po in prompt_outputs {
        let prompt_tokens: Vec<u32> = po["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let expected_last_logits =
            parse_tensor(&po["all_projections_rslora"]["last_logits"], &Device::Cpu);
        let got_logits =
            forward_logits(&model, &lora, std::slice::from_ref(&prompt_tokens)).unwrap();
        let last_logits = got_logits
            .squeeze(0)
            .unwrap()
            .narrow(0, prompt_tokens.len() - 1, 1)
            .unwrap()
            .squeeze(0)
            .unwrap();
        let logit_gap = max_abs_diff_f32(&last_logits, &expected_last_logits);
        println!(
            "[qwen38-micro] prompt={} forward last_logits vs independent reference max_abs = {logit_gap:e}",
            po["id"].as_str().unwrap_or("?")
        );
        assert!(
            logit_gap < 1e-4,
            "qwen38 micro forward logits diverged from reference: {logit_gap}"
        );
    }

    let tokens: Vec<u32> = prompt_outputs[0]["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    // 2. Masked cross-entropy loss & monolithic vs checkpointed VJP parity.
    let mask: Vec<f32> = (0..tokens.len())
        .map(|i| if i >= 2 { 1.0 } else { 0.0 })
        .collect();
    let batch = TrainingBatch::from_causal_sequences(&[&tokens], &[&mask]).unwrap();
    let batch_logits = forward_logits(&model, &lora, &batch.input_ids).unwrap();
    let ref_loss =
        reference_masked_cross_entropy_f64(&batch_logits, &batch.target_ids, &batch.loss_mask);

    let mono = forward_and_backward_monolithic(&model, &lora, &batch).unwrap();
    let ckpt = forward_and_backward_checkpointed(&model, &lora, &batch).unwrap();
    assert!((f64::from(mono.loss) - ref_loss).abs() < 1e-5);
    assert!((f64::from(ckpt.loss) - ref_loss).abs() < 1e-5);

    let mut max_ckpt_diff = 0.0f32;
    for t in lora.targets() {
        for var in [&t.lora_a, &t.lora_b] {
            let gm = grad_flat_f32(&mono.grads, var);
            let gc = grad_flat_f32(&ckpt.grads, var);
            for (a, b) in gm.iter().zip(&gc) {
                max_ckpt_diff = max_ckpt_diff.max((a - b).abs());
            }
        }
    }
    println!("[qwen38-micro] checkpointed vs monolithic max grad abs diff = {max_ckpt_diff:e}");
    assert!(max_ckpt_diff < 1e-5);

    // 3. Exhaustive central finite-difference oracle over EVERY SINGLE scalar element of EVERY
    //    SINGLE LoRA `Var` (`lora_a` and `lora_b`) across all 15 targets!
    let eps = 1e-3f32;
    let mut total_checked = 0usize;
    let mut max_abs_err = 0.0f64;
    for t in lora.targets() {
        for (role, var) in [("A", &t.lora_a), ("B", &t.lora_b)] {
            let g_auto = grad_flat_f32(&ckpt.grads, var);
            for (idx, &auto_f32) in g_auto.iter().enumerate() {
                let auto_val = f64::from(auto_f32);
                let fd_val = central_fd_for_var_entry(&model, &lora, &batch, var, idx, eps);
                let abs_err = (auto_val - fd_val).abs();
                let denom = auto_val.abs().max(fd_val.abs()).max(1e-3);
                let rel_err = abs_err / denom;
                max_abs_err = max_abs_err.max(abs_err);
                total_checked += 1;
                assert!(
                    abs_err < 1e-3 || rel_err < 2e-2,
                    "qwen38 FD mismatch layer={} {:?} {role}[{idx}]: auto={auto_val} fd={fd_val} abs={abs_err} rel={rel_err}",
                    t.layer,
                    t.projection
                );
            }
        }
    }
    println!(
        "[qwen38-micro] verified ALL {total_checked} LoRA scalar gradients vs central FD (max abs err = {max_abs_err:.2e})"
    );
    assert!(total_checked > 0);

    // 4. Frozen base tensors bit-for-bit unchanged.
    let base_digest_after = frozen_base_sha256_all(&model).unwrap();
    assert_eq!(base_digest_before, base_digest_after);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen38_micro_reference_forward_loss_and_gradient_parity");
}

/// Real-weight Qwen4-35B-A3B bf16 CUDA training memory & checkpointed VJP step proof (`SW-7296`).
///
/// Pinned in `scripts/ci/model-inference-proofs.json` via `hub_snapshots` to
/// `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` (`QWEN4_35B_A3B_SNAPSHOT`).
/// Proves pre-load admission, bf16 load (~67.7 GiB without vision/MTP/n-gram tables), master F32
/// LoRA `Var` attachment across all `QwenLoraProjection::QWEN4` targets, full manual per-layer
/// segmented VJP gradient checkpointing fitting a 96 GB CUDA card, finite loss & positive grad
/// norm, and bit-for-bit frozen base weights.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_35b_a3b_bf16_cuda_checkpointed_training_step_proof() {
    let snapshot_env = std::env::var("QWEN4_35B_A3B_SNAPSHOT").ok();
    let Some(snapshot_str) = snapshot_env.filter(|s| !s.trim().is_empty()) else {
        #[cfg(feature = "model-inference-proof")]
        crate::model_proof::missing_required_work(
            "QWEN4_35B_A3B_SNAPSHOT is unset; stage Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920",
        );
        panic!("QWEN4_35B_A3B_SNAPSHOT must point to Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920");
    };
    let snapshot_dir = PathBuf::from(&snapshot_str);
    let (_guard, device) = proof_device();
    assert!(device.is_cuda(), "real-weight Qwen4 proof requires CUDA");

    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw-7296-qwen4-35b-a3b-cuda-proof".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base: TrainingBaseSpec::official_qwen4(),
        lora: all_qwen4_lora_spec(8, 16.0, false),
        template: sample_template(),
        dataset_digest: "c".repeat(64),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "sw-7296-proof".to_string(),
        optimizer: sample_optimizer(),
        grpo: None,
        seed: 7296,
        max_steps: 1,
        max_seq_len: 256,
        memory_budget_bytes: 96u64 << 30,
    };

    let vram_before = CudaMemorySnapshot::query(&device).unwrap().unwrap();
    let budget = TrainingMemoryBudget::probe(&device, job.memory_budget_bytes).unwrap();
    let seq_len = 64usize;
    let (model, estimate) = load_qwen_for_training(
        &snapshot_dir,
        &job,
        1,
        seq_len,
        &device,
        BaseDtypePolicy::Bf16Only,
        budget,
    )
    .unwrap();
    let vram_after_load = CudaMemorySnapshot::query(&device).unwrap().unwrap();
    let weight_delta_bytes = vram_after_load
        .driver_used_bytes
        .saturating_sub(vram_before.driver_used_bytes);
    println!(
        "[qwen4-35b-cuda] pre-load estimate: base={:.2} GiB lora={:.2} MiB act={:.2} MiB total={:.2} GiB (targets={}, params={})",
        estimate.base_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        estimate.lora_param_bytes as f64 / (1024.0 * 1024.0),
        estimate.activation_working_bytes as f64 / (1024.0 * 1024.0),
        estimate.total_device_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        estimate.resolved_target_count,
        estimate.trainable_param_count,
    );
    println!(
        "[qwen4-35b-cuda] VRAM after bf16 load: used={:.2} GiB (delta={:.2} GiB) / total={:.2} GiB",
        vram_after_load.driver_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        weight_delta_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_after_load.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let lora = QwenTrainableLora::init_for_spec(
        &model,
        TrainingBaseFamily::Qwen4Moe,
        &job.lora,
        BaseDtypePolicy::Bf16Only,
        true,
    )
    .unwrap();
    let vram_after_lora = CudaMemorySnapshot::query(&device).unwrap().unwrap();

    let frozen_before = frozen_base_sha256_sampled(&model, 128).unwrap();

    // Deterministic 65-token causal sequence -> S=64 aligned training batch (last 48 tokens supervised).
    let seq: Vec<u32> = (0..=seq_len)
        .map(|i| ((i * 131 + 17) % (model.cfg.vocab_size as usize - 16) + 1) as u32)
        .collect();
    let mask: Vec<f32> = (0..=seq_len)
        .map(|i| if i >= 17 { 1.0 } else { 0.0 })
        .collect();
    let batch = TrainingBatch::from_causal_sequences(&[&seq], &[&mask]).unwrap();

    let out = forward_and_backward_checkpointed(&model, &lora, &batch).unwrap();
    let vram_after_step = CudaMemorySnapshot::query(&device).unwrap().unwrap();

    assert!(out.loss.is_finite() && out.loss > 0.0, "loss={}", out.loss);
    assert!(
        out.grad_norm.is_finite() && out.grad_norm > 0.0,
        "grad_norm={}",
        out.grad_norm
    );
    let mut nonzero_targets = 0usize;
    for t in lora.targets() {
        let ga = out.grads.get(t.lora_a.as_tensor());
        let gb = out.grads.get(t.lora_b.as_tensor());
        if ga.is_some() && gb.is_some() {
            nonzero_targets += 1;
        }
    }
    assert_eq!(nonzero_targets, lora.targets().len());

    let frozen_after = frozen_base_sha256_sampled(&model, 128).unwrap();
    assert_eq!(
        frozen_before, frozen_after,
        "real-weight Qwen4-35B-A3B frozen base weights mutated!"
    );

    println!(
        "[qwen4-35b-cuda] checkpointed step OK: loss={:.6} grad_norm={:.6} supervised={} targets={} \
         vram_after_lora_gib={:.2} vram_after_step_gib={:.2} pool_used_gib={:?} pool_peak_gib={:?}",
        out.loss,
        out.grad_norm,
        out.supervised_tokens,
        nonzero_targets,
        vram_after_lora.driver_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_after_step.driver_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_after_step
            .pool_used_bytes
            .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0)),
        vram_after_step
            .pool_high_water_bytes
            .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0)),
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen4_35b_a3b_bf16_cuda_checkpointed_training_step_proof");
}

#[path = "../../../../../test-support/training_audit.rs"]
mod training_audit;

/// SW-7706 (Qwen4 Candle): Independent two-update SFT & GRPO audit against SW-7705 fixtures,
/// directional derivatives, per-target gradients, AdamW moments & FP32 masters, config sensitivity
/// without silent clamps, KL beta=0 vs nonzero gradient sensitivity & defect rejection, and all
/// AC3 mutation rejections (shifted labels, wrong LoRA scale, skipped target, reversed gradient
/// with coherent moments, missing bias correction, ignored decay, wrong clip direction).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_qwen4_tiny_independent_two_step_audit_proof() {
    use core_llm::adapter::SafetensorsDType;
    use core_llm::training::{
        checkpoint_artifact_dirs, decode_adamw_state_safetensors, grpo_reference_group_loss_f64,
        GrpoJobOptions, GrpoJobStatus, GrpoTurnReferenceInput, SupervisedJobOptions,
        SupervisedJobStatus, TrainingBaseFamily, TrainingBaseSpec, TrainingCancelFlag,
        TrainingObjectiveKind, RESUME_OPTIMIZER_FILENAME,
    };
    use std::cell::RefCell;
    use std::fs;
    use training_audit::{
        audit_permission_authority, audit_permissions, audit_template, build_fixed_support_plan,
        check_scalar, grade_observed_update, independent_adamw_step_f64,
        logprobs_with_fixed_support_f64, verify_ac3_mutation_rejections, verify_kl_directional_fd,
        verify_kl_gradient_sensitivity_and_defects, AuditFixture, AuditTolerances, ObservedUpdate,
    };

    let fixture = AuditFixture::load("qwen4");
    let device = crate::select_device().unwrap_or(Device::Cpu);
    let (dtype, policy, tol) = if device.is_cuda() {
        (
            DType::BF16,
            BaseDtypePolicy::Bf16Only,
            AuditTolerances::bf16_strict(),
        )
    } else {
        (
            DType::F32,
            BaseDtypePolicy::AllowF32ProofBase,
            AuditTolerances::f32_strict(),
        )
    };

    let cfg_val: Value =
        serde_json::from_slice(&fs::read(fixture.tiny_dir.join("config.json")).unwrap()).unwrap();
    let cfg = crate::models::Qwen35Config::from_json(&cfg_val).unwrap();
    let weights = Weights::from_dir(&fixture.tiny_dir, &device).unwrap();
    let model = Qwen35Model::from_weights_dtype(&weights, "model.language_model", cfg, None, dtype)
        .unwrap();
    let config_sha = sha256_file(&fixture.tiny_dir.join("config.json"));
    let base_spec = TrainingBaseSpec {
        family: TrainingBaseFamily::Qwen4Moe,
        repo_id: "proof/qwen4-tiny".to_string(),
        revision: "sw-7706-audit".to_string(),
        config_sha256: config_sha.clone(),
        build_dtype: "bf16".to_string(),
        proof_base: !device.is_cuda(),
    };
    let template = audit_template();
    let permissions = audit_permissions();
    let lora_spec = fixture.lora_spec();
    let active_keys = fixture.active_keys();
    let init_master: BTreeMap<String, Vec<f32>> = fixture
        .initial_adapter
        .iter()
        .map(|(k, (_, v))| (k.clone(), v.clone()))
        .collect();
    let expected_shapes: BTreeMap<String, Vec<usize>> = fixture
        .initial_adapter
        .iter()
        .map(|(k, (s, _))| (k.clone(), s.clone()))
        .collect();

    let extract_expected = |map: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                            prefix: &str|
     -> BTreeMap<String, Vec<f32>> {
        active_keys
            .iter()
            .map(|k| (k.clone(), map[&format!("{prefix}.{k}")].1.clone()))
            .collect()
    };

    let tmp = tempfile::tempdir().unwrap();

    // -------------------------------------------------------------------------
    // AC1 (Supervised): Two production updates against independent expectations
    // -------------------------------------------------------------------------
    let sft_dataset = fixture.supervised_dataset(&template, &permissions);
    let sft_dataset_digest = sft_dataset
        .validate(Some(&template))
        .unwrap()
        .dataset_digest;
    let sft_job = NativeTrainingJobSpec {
        schema_version: "sceneworks.llm_lora_job.v1".to_string(),
        job_id: "sw-7706-qwen4-sft".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base: base_spec.clone(),
        lora: lora_spec.clone(),
        template: template.clone(),
        dataset_digest: sft_dataset_digest,
        interchange_schema_version: core_llm::training::ROLLOUT_INTERCHANGE_SCHEMA_VERSION
            .to_string(),
        producer_revision: "sw-7706".to_string(),
        optimizer: fixture.manifest.supervised.optimizer.to_spec(),
        grpo: None,
        seed: fixture.manifest.supervised.seed,
        max_steps: 2,
        max_seq_len: 128,
        memory_budget_bytes: 16 * 1024 * 1024 * 1024,
    };
    let sft_peft_dir = tmp.path().join("sft-peft");
    let sft_resume_dir = tmp.path().join("sft-resume");
    let sft_step_grads: RefCell<BTreeMap<u32, BTreeMap<String, Vec<f32>>>> =
        RefCell::new(BTreeMap::new());
    let sft_report = super::supervised::run_supervised_lora_job_for_audit(
        &model,
        &sft_job,
        &sft_dataset,
        &SupervisedJobOptions {
            peft_output_dir: sft_peft_dir.clone(),
            resume_output_dir: sft_resume_dir.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
        &fixture.initial_adapter,
        &mut |step, grads| {
            sft_step_grads.borrow_mut().insert(step, grads.clone());
        },
    )
    .unwrap();
    assert_eq!(sft_report.status, SupervisedJobStatus::Completed);
    assert_eq!(sft_report.optimizer_steps_completed, 2);
    assert_eq!(
        sft_report.frozen_base_digest_before, sft_report.frozen_base_digest_after,
        "Qwen4 Candle SFT mutated frozen base weights"
    );

    let zero_moments: BTreeMap<String, Vec<f32>> = init_master
        .iter()
        .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
        .collect();
    let mut sft_prev_master = init_master.clone();
    let mut sft_prev_m = zero_moments.clone();
    let mut sft_prev_v = zero_moments.clone();
    let mut sft_obs_step1: Option<ObservedUpdate> = None;
    for (idx, exp_upd) in fixture.manifest.supervised.updates.iter().enumerate() {
        let step = exp_upd.update;
        let rec = &sft_report.step_records[idx];
        assert_eq!(rec.step, exp_upd.counters.step);
        assert_eq!(rec.rng_draw_counter, exp_upd.counters.rng_draw_counter);
        let (_, rdir) =
            checkpoint_artifact_dirs(&sft_peft_dir, &sft_resume_dir, step, sft_job.max_steps)
                .unwrap();
        let opt_bytes = fs::read(rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let decoded =
            decode_adamw_state_safetensors(&opt_bytes, &expected_shapes, Some(step)).unwrap();
        let m_map: BTreeMap<String, Vec<f32>> = decoded
            .moments
            .iter()
            .map(|(k, v)| (k.clone(), v.m.clone()))
            .collect();
        let v_map: BTreeMap<String, Vec<f32>> = decoded
            .moments
            .iter()
            .map(|(k, v)| (k.clone(), v.v.clone()))
            .collect();
        let master_map = decoded.master_params.clone().unwrap();
        let obs = ObservedUpdate {
            loss: rec.loss,
            policy_loss: None,
            mean_kl: None,
            clipped_fraction: None,
            grad_norm: rec.grad_norm,
            clipped_grad_norm: rec.clipped_grad_norm,
            grads: sft_step_grads.borrow()[&step].clone(),
            m: m_map.clone(),
            v: v_map.clone(),
            master: master_map.clone(),
        };
        let exp_grads = extract_expected(&fixture.expected_sft, &format!("u{step}.grad"));
        let exp_m = extract_expected(&fixture.expected_sft, &format!("u{step}.m"));
        let exp_v = extract_expected(&fixture.expected_sft, &format!("u{step}.v"));
        let exp_master = extract_expected(&fixture.expected_sft, &format!("u{step}.master"));
        grade_observed_update(
            &obs,
            &sft_prev_master,
            &sft_prev_m,
            &sft_prev_v,
            step,
            &sft_job.optimizer,
            exp_upd.loss,
            None,
            None,
            None,
            exp_upd.grad_norm,
            exp_upd.clipped_grad_norm,
            &exp_grads,
            &exp_m,
            &exp_v,
            &exp_master,
            &tol,
            &format!("candle.qwen4.sft.u{step}"),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        if step == 1 {
            sft_obs_step1 = Some(obs);
        }
        sft_prev_master = master_map;
        sft_prev_m = m_map;
        sft_prev_v = v_map;
    }

    let mut first_cd_pair: Option<(f64, f64)> = None;
    let kl_grad_diff_pair: Option<(Vec<f32>, Vec<f32>)>;

    // AC1: Directional derivatives on native SFT forward pass vs manifest central_differences.
    {
        let sft_lora = QwenTrainableLora::init_from_job(&model, &sft_job, policy).unwrap();
        for (target, (ka, kb)) in sft_lora.targets().iter().zip(sft_lora.peft_keys()) {
            for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                let (shape, vals) = &fixture.initial_adapter[&key];
                var.set(&Tensor::from_slice(vals, shape.as_slice(), &device).unwrap())
                    .unwrap();
            }
        }
        let ex0 = &fixture.manifest.supervised.examples[0];
        let batch0 = TrainingBatch {
            input_ids: vec![ex0.token_ids[..ex0.token_ids.len() - 1].to_vec()],
            target_ids: vec![ex0.token_ids[1..].to_vec()],
            loss_mask: vec![ex0.loss_mask[1..].iter().map(|&m| f32::from(m)).collect()],
        };
        let step0 = forward_and_backward_checkpointed(&model, &sft_lora, &batch0).unwrap();
        for probe in &fixture.manifest.central_differences.supervised {
            let var = sft_lora
                .targets()
                .iter()
                .zip(sft_lora.peft_keys())
                .find_map(|(t, (ka, kb))| {
                    if ka == probe.param_key {
                        Some(&t.lora_a)
                    } else if kb == probe.param_key {
                        Some(&t.lora_b)
                    } else {
                        None
                    }
                })
                .expect("probe param_key in active targets");
            let cols = var.dims()[1];
            let flat_idx = probe.coord[0] * cols + probe.coord[1];
            let h = if device.is_cuda() {
                (probe.step_size as f32).max(1e-2)
            } else {
                probe.step_size as f32
            };
            let native_fd = central_fd_for_var_entry(&model, &sft_lora, &batch0, var, flat_idx, h);
            let native_grad = f64::from(grad_flat_f32(&step0.grads, var)[flat_idx]);
            if first_cd_pair.is_none() {
                first_cd_pair = Some((native_grad, native_fd));
            }
            check_scalar(
                native_fd,
                probe.central_diff,
                tol.fd_abs,
                tol.fd_rel,
                &format!("candle.qwen4.sft.fd_vs_manifest.{}", probe.param_key),
            )
            .unwrap();
            check_scalar(
                native_grad,
                native_fd,
                tol.fd_abs,
                tol.fd_rel,
                &format!("candle.qwen4.sft.grad_vs_fd.{}", probe.param_key),
            )
            .unwrap();
        }
    }

    // AC1: Inactive target invariance — omit one target module and verify it is excluded & untouched.
    {
        let mut subset_lora = lora_spec.clone();
        let omitted = subset_lora.target_modules.pop().unwrap();
        let mut subset_job = sft_job.clone();
        subset_job.lora = subset_lora;
        subset_job.max_steps = 1;
        let subset_report = super::supervised::run_supervised_lora_job_on_model(
            &model,
            &subset_job,
            &sft_dataset,
            &SupervisedJobOptions {
                peft_output_dir: tmp.path().join("sft-subset-peft"),
                resume_output_dir: tmp.path().join("sft-subset-resume"),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            policy,
        )
        .unwrap();
        assert_eq!(
            subset_report.frozen_base_digest_before,
            subset_report.frozen_base_digest_after
        );
        let peft_weights = training_audit::load_f32_safetensors(
            &tmp.path()
                .join("sft-subset-peft")
                .join("adapter_model.safetensors"),
        );
        assert!(
            !peft_weights.keys().any(|k| k.contains(&omitted)),
            "omitted inactive target `{omitted}` must not appear in exported adapter"
        );
    }

    // -------------------------------------------------------------------------
    // AC1 (GRPO): Two production updates + flat-reward skip against independent expectations
    // -------------------------------------------------------------------------
    let grpo_spec = fixture.manifest.grpo.config.to_spec();
    let grpo_job = NativeTrainingJobSpec {
        schema_version: "sceneworks.llm_lora_job.v1".to_string(),
        job_id: "sw-7706-qwen4-grpo".to_string(),
        objective: TrainingObjectiveKind::Grpo,
        base: base_spec.clone(),
        lora: lora_spec.clone(),
        template: template.clone(),
        dataset_digest: "a".repeat(64),
        interchange_schema_version: core_llm::training::ROLLOUT_INTERCHANGE_SCHEMA_VERSION
            .to_string(),
        producer_revision: "sw-7706".to_string(),
        optimizer: fixture.manifest.grpo.optimizer.to_spec(),
        grpo: Some(grpo_spec.clone()),
        seed: fixture.manifest.grpo.seed,
        max_steps: 2,
        max_seq_len: 128,
        memory_budget_bytes: 16 * 1024 * 1024 * 1024,
    };
    let grpo_peft_dir = tmp.path().join("grpo-peft");
    let grpo_resume_dir = tmp.path().join("grpo-resume");
    let grpo_step_grads: RefCell<BTreeMap<u32, BTreeMap<String, Vec<f32>>>> =
        RefCell::new(BTreeMap::new());
    let mut group_cursor = 0usize;
    let grpo_report = super::grpo::run_grpo_job_for_audit(
        &model,
        &grpo_job,
        &GrpoJobOptions {
            permission_authority: audit_permission_authority(),
            peft_output_dir: grpo_peft_dir.clone(),
            resume_output_dir: grpo_resume_dir.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: fixture.manifest.grpo.initial_policy_version.clone(),
        },
        policy,
        |pol, _rng, _ordinal| {
            if group_cursor >= fixture.manifest.grpo.groups.len() {
                return Ok(None);
            }
            let b = fixture.grpo_bundle(group_cursor, pol, &permissions);
            group_cursor += 1;
            Ok(Some(b))
        },
        &fixture.initial_adapter,
        &mut |step, grads| {
            grpo_step_grads.borrow_mut().insert(step, grads.clone());
        },
    )
    .unwrap();
    assert_eq!(grpo_report.status, GrpoJobStatus::Completed);
    assert_eq!(grpo_report.optimizer_steps_completed, 2);
    assert_eq!(grpo_report.policy_state.accepted_groups, 2);
    assert_eq!(grpo_report.policy_state.flat_reward_groups, 1);
    assert_eq!(
        grpo_report.frozen_base_digest_before, grpo_report.frozen_base_digest_after,
        "Qwen4 Candle GRPO mutated frozen base weights"
    );

    let mut grpo_prev_master = init_master.clone();
    let mut grpo_prev_m = zero_moments.clone();
    let mut grpo_prev_v = zero_moments.clone();
    let mut grpo_obs_step1: Option<ObservedUpdate> = None;
    for (g_idx, exp_grp) in fixture.manifest.grpo.groups.iter().enumerate() {
        let rec = &grpo_report.step_records[g_idx];
        assert_eq!(rec.skipped_flat_reward, exp_grp.skipped_flat_reward);
        if exp_grp.skipped_flat_reward {
            assert_eq!(rec.grad_norm, 0.0);
            assert_eq!(rec.step, exp_grp.counters.step);
            continue;
        }
        let opt_step = exp_grp.counters.optimizer_step;
        let (_, rdir) = checkpoint_artifact_dirs(
            &grpo_peft_dir,
            &grpo_resume_dir,
            opt_step,
            grpo_job.max_steps,
        )
        .unwrap();
        let opt_bytes = fs::read(rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let decoded =
            decode_adamw_state_safetensors(&opt_bytes, &expected_shapes, Some(opt_step)).unwrap();
        let m_map: BTreeMap<String, Vec<f32>> = decoded
            .moments
            .iter()
            .map(|(k, v)| (k.clone(), v.m.clone()))
            .collect();
        let v_map: BTreeMap<String, Vec<f32>> = decoded
            .moments
            .iter()
            .map(|(k, v)| (k.clone(), v.v.clone()))
            .collect();
        let master_map = decoded.master_params.clone().unwrap();
        let obs = ObservedUpdate {
            loss: rec.total_loss,
            policy_loss: Some(rec.policy_loss),
            mean_kl: Some(rec.mean_kl),
            clipped_fraction: Some(rec.clipped_fraction),
            grad_norm: rec.grad_norm,
            clipped_grad_norm: rec.clipped_grad_norm,
            grads: grpo_step_grads.borrow()[&opt_step].clone(),
            m: m_map.clone(),
            v: v_map.clone(),
            master: master_map.clone(),
        };
        let exp_grads = extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.grad"));
        let exp_m = extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.m"));
        let exp_v = extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.v"));
        let exp_master = extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.master"));
        grade_observed_update(
            &obs,
            &grpo_prev_master,
            &grpo_prev_m,
            &grpo_prev_v,
            opt_step,
            &grpo_job.optimizer,
            exp_grp.total_loss.unwrap(),
            exp_grp.policy_loss,
            exp_grp.mean_kl,
            exp_grp.clipped_fraction,
            exp_grp.grad_norm.unwrap(),
            exp_grp.clipped_grad_norm.unwrap(),
            &exp_grads,
            &exp_m,
            &exp_v,
            &exp_master,
            &tol,
            &format!("candle.qwen4.grpo.g{g_idx}"),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        if opt_step == 1 {
            grpo_obs_step1 = Some(obs);
        }
        grpo_prev_master = master_map;
        grpo_prev_m = m_map;
        grpo_prev_v = v_map;
    }

    // -------------------------------------------------------------------------
    // AC1: Optimizer config sensitivity (LR, beta1, beta2, eps, decay, clip)
    //      & rejection of silent configuration clamps
    // -------------------------------------------------------------------------
    {
        let base_opt = fixture.manifest.supervised.optimizer.to_spec();
        let sft_g1 = &sft_step_grads.borrow()[&1];
        let sft_g2 = &sft_step_grads.borrow()[&2];
        let zero_moments: BTreeMap<String, Vec<f32>> = init_master
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
            .collect();
        let run_opt_two_steps =
            |opt_cfg: &OptimizerSpec| -> (BTreeMap<String, Vec<f32>>, BTreeMap<String, Vec<f32>>) {
                let mut vars = BTreeMap::new();
                let mut g1_tensors = BTreeMap::new();
                let mut g2_tensors = BTreeMap::new();
                for (k, (shape, vals)) in &fixture.initial_adapter {
                    vars.insert(
                        k.clone(),
                        Var::from_slice(vals, shape.as_slice(), &device).unwrap(),
                    );
                    g1_tensors.insert(
                        k.clone(),
                        Tensor::from_slice(&sft_g1[k], shape.as_slice(), &device).unwrap(),
                    );
                    g2_tensors.insert(
                        k.clone(),
                        Tensor::from_slice(&sft_g2[k], shape.as_slice(), &device).unwrap(),
                    );
                }
                let mut opt = super::supervised::CandleAdamW::from_shapes(
                    &expected_shapes,
                    opt_cfg.clone(),
                    &device,
                )
                .unwrap();
                opt.apply_step_to_vars(&vars, &g1_tensors).unwrap();
                opt.apply_step_to_vars(&vars, &g2_tensors).unwrap();
                let bytes = opt.to_safetensors_bytes().unwrap();
                let decoded =
                    decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(2)).unwrap();
                let masters = vars
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            v.as_tensor()
                                .to_device(&Device::Cpu)
                                .unwrap()
                                .flatten_all()
                                .unwrap()
                                .to_vec1::<f32>()
                                .unwrap(),
                        )
                    })
                    .collect();
                let m2 = decoded.moments.into_iter().map(|(k, v)| (k, v.m)).collect();
                (masters, m2)
            };
        let (base_masters, base_m2) = run_opt_two_steps(&base_opt);
        let variants: Vec<(&str, OptimizerSpec)> = vec![
            (
                "lr",
                OptimizerSpec {
                    lr: base_opt.lr * 0.5,
                    ..base_opt.clone()
                },
            ),
            (
                "beta1",
                OptimizerSpec {
                    beta1: 0.7,
                    ..base_opt.clone()
                },
            ),
            (
                "beta2",
                OptimizerSpec {
                    beta2: 0.9,
                    ..base_opt.clone()
                },
            ),
            (
                "eps",
                OptimizerSpec {
                    eps: 1e-2,
                    ..base_opt.clone()
                },
            ),
            (
                "weight_decay",
                OptimizerSpec {
                    weight_decay: 0.2,
                    ..base_opt.clone()
                },
            ),
            (
                "max_grad_norm",
                OptimizerSpec {
                    max_grad_norm: 0.25,
                    ..base_opt.clone()
                },
            ),
        ];
        for (name, v_opt) in variants {
            let (got_masters, got_m2) = run_opt_two_steps(&v_opt);
            let s1 = independent_adamw_step_f64(
                &init_master,
                sft_g1,
                &zero_moments,
                &zero_moments,
                1,
                &v_opt,
            );
            let s2 = independent_adamw_step_f64(&s1.master, sft_g2, &s1.m, &s1.v, 2, &v_opt);
            let mut max_err = 0.0f64;
            let mut max_diff_from_base = 0.0f64;
            for k in &active_keys {
                max_err = max_err
                    .max(training_audit::max_abs_diff(&got_masters[k], &s2.master[k]))
                    .max(training_audit::max_abs_diff(&got_m2[k], &s2.m[k]));
                max_diff_from_base = max_diff_from_base
                    .max(training_audit::max_abs_diff(
                        &got_masters[k],
                        &base_masters[k],
                    ))
                    .max(training_audit::max_abs_diff(&got_m2[k], &base_m2[k]));
            }
            assert!(
                max_err < 1e-4,
                "Candle Qwen4 config sensitivity `{name}` disagreed with independent f64 AdamW: {max_err}"
            );
            assert!(
                max_diff_from_base > 1e-5,
                "Candle Qwen4 config `{name}` was silently clamped or ignored (diff={max_diff_from_base})"
            );
        }
    }

    // -------------------------------------------------------------------------
    // AC2: KL beta=0 vs nonzero gradient difference & defect rejection
    // -------------------------------------------------------------------------
    {
        let eval_grpo_g0_grads = |kl_beta: f64,
                                  advantage_scale: f64|
         -> BTreeMap<String, Vec<f32>> {
            let lora = QwenTrainableLora::init_from_job(&model, &grpo_job, policy).unwrap();
            for (target, (ka, kb)) in lora.targets().iter().zip(lora.peft_keys()) {
                for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                    let (shape, vals) = &fixture.initial_adapter[&key];
                    var.set(&Tensor::from_slice(vals, shape.as_slice(), &device).unwrap())
                        .unwrap();
                }
            }
            let grp0 = &fixture.manifest.grpo.groups[0];
            let denom: usize = grp0
                .episodes
                .iter()
                .map(|ep| {
                    ep.action_mask[ep.prompt_token_ids.len()..]
                        .iter()
                        .filter(|&&m| m > 0)
                        .count()
                })
                .sum();
            let mut accum: BTreeMap<String, Vec<f32>> = active_keys
                .iter()
                .map(|k| (k.clone(), vec![0.0f32; init_master[k].len()]))
                .collect();
            for (ep, &adv) in grp0.episodes.iter().zip(grp0.advantages.iter()) {
                let mut input_ids =
                    Vec::with_capacity(ep.prompt_token_ids.len() + ep.sampled_token_ids.len() - 1);
                input_ids.extend_from_slice(&ep.prompt_token_ids);
                input_ids
                    .extend_from_slice(&ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]);
                let sampled_mask: Vec<f32> = ep.action_mask[ep.prompt_token_ids.len()..]
                    .iter()
                    .map(|&m| f32::from(m))
                    .collect();
                let sup = ep.sampling_support.to_core();
                let ref_lps = if kl_beta > 0.0 {
                    Some(
                        grpo_turn_ref_logprobs(
                            &model,
                            &lora,
                            &input_ids,
                            ep.prompt_token_ids.len(),
                            &ep.sampled_token_ids,
                            &sup,
                        )
                        .unwrap(),
                    )
                } else {
                    None
                };
                let turn_out = grpo_turn_forward_and_backward_checkpointed(
                    &model,
                    &lora,
                    &CandleGrpoTurnInput {
                        input_ids: &input_ids,
                        prompt_len: ep.prompt_token_ids.len(),
                        sampled_ids: &ep.sampled_token_ids,
                        behavior_logprobs: &ep.behavior_logprobs,
                        ref_logprobs: ref_lps.as_deref(),
                        sampled_action_mask: &sampled_mask,
                        sampling_support: &sup,
                        advantage: adv * advantage_scale,
                        clip_eps_low: grpo_spec.clip_eps_low,
                        clip_eps_high: grpo_spec.clip_eps_high,
                        kl_beta,
                        group_token_denom: denom as f64,
                    },
                )
                .unwrap();
                for (target, (ka, kb)) in lora.targets().iter().zip(lora.peft_keys()) {
                    for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                        if let Some(g) = turn_out.grads.get(var.as_tensor()) {
                            let gv = g
                                .to_device(&Device::Cpu)
                                .unwrap()
                                .to_dtype(DType::F32)
                                .unwrap()
                                .flatten_all()
                                .unwrap()
                                .to_vec1::<f32>()
                                .unwrap();
                            for (dst, src) in accum.get_mut(&key).unwrap().iter_mut().zip(gv) {
                                *dst += src;
                            }
                        }
                    }
                }
            }
            accum
        };

        let grads_beta0 = eval_grpo_g0_grads(0.0, 1.0);
        let grads_beta_pos = eval_grpo_g0_grads(grpo_spec.kl_beta, 1.0);
        // Independent KL-only derivative (advantage = 0, kl_beta = 1.0).
        let kl_only_grads = eval_grpo_g0_grads(1.0, 0.0);

        // Shared forward-only evaluator for GRPO group-0 (total_loss, mean_kl) under arbitrary
        // adapter perturbations. Used for both AC1 GRPO central differences and AC2 non-circular
        // KL directional derivatives.
        {
            let grp0 = &fixture.manifest.grpo.groups[0];
            let base_lora = QwenTrainableLora::init_from_job(&model, &grpo_job, policy).unwrap();
            let mut ref_all = Vec::with_capacity(grp0.episodes.len());
            let mut old_all = Vec::with_capacity(grp0.episodes.len());
            let mut mask_all = Vec::with_capacity(grp0.episodes.len());
            let mut input_ids_all = Vec::with_capacity(grp0.episodes.len());
            let mut plans_all = Vec::with_capacity(grp0.episodes.len());
            for (target, (ka, kb)) in base_lora.targets().iter().zip(base_lora.peft_keys()) {
                for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                    let (shape, vals) = &fixture.initial_adapter[&key];
                    var.set(&Tensor::from_slice(vals, shape.as_slice(), &device).unwrap())
                        .unwrap();
                }
            }
            let v_size = model.cfg.vocab_size as usize;
            for ep in &grp0.episodes {
                let mut input_ids = Vec::new();
                input_ids.extend_from_slice(&ep.prompt_token_ids);
                input_ids
                    .extend_from_slice(&ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]);
                let sup = ep.sampling_support.to_core();
                let p_len = ep.prompt_token_ids.len();
                let ref_lps: Vec<f64> = grpo_turn_ref_logprobs(
                    &model,
                    &base_lora,
                    &input_ids,
                    p_len,
                    &ep.sampled_token_ids,
                    &sup,
                )
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect();
                let logits0 = forward_logits(&model, &base_lora, &[input_ids.clone()]).unwrap();
                let flat0 = logits0
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let rows0: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                    .map(|j| &flat0[(p_len - 1 + j) * v_size..(p_len + j) * v_size])
                    .collect();
                plans_all.push(build_fixed_support_plan(
                    &rows0,
                    &ep.sampled_token_ids,
                    &sup,
                ));
                ref_all.push(ref_lps);
                old_all.push(
                    ep.behavior_logprobs
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect::<Vec<_>>(),
                );
                mask_all.push(ep.action_mask[p_len..].to_vec());
                input_ids_all.push(input_ids);
            }
            let eval_grpo_g0_loss_and_kl = |perturb: &BTreeMap<String, Vec<f32>>| -> (f64, f64) {
                for (target, (ka, kb)) in base_lora.targets().iter().zip(base_lora.peft_keys()) {
                    for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                        let (shape, mut vals) = fixture.initial_adapter[&key].clone();
                        if let Some(delta) = perturb.get(&key) {
                            for (dst, &d) in vals.iter_mut().zip(delta.iter()) {
                                *dst += d;
                            }
                        }
                        var.set(&Tensor::from_slice(&vals, shape.as_slice(), &device).unwrap())
                            .unwrap();
                    }
                }
                let mut cur_all = Vec::with_capacity(grp0.episodes.len());
                for (idx, (ep, input_ids)) in
                    grp0.episodes.iter().zip(input_ids_all.iter()).enumerate()
                {
                    let sup = ep.sampling_support.to_core();
                    let p_len = ep.prompt_token_ids.len();
                    let logits =
                        forward_logits(&model, &base_lora, std::slice::from_ref(input_ids))
                            .unwrap();
                    let flat = logits
                        .to_device(&Device::Cpu)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                        .map(|j| &flat[(p_len - 1 + j) * v_size..(p_len + j) * v_size])
                        .collect();
                    cur_all.push(logprobs_with_fixed_support_f64(
                        &rows,
                        &ep.sampled_token_ids,
                        &sup,
                        plans_all[idx].as_ref(),
                    ));
                }
                let inputs: Vec<GrpoTurnReferenceInput<'_>> = (0..cur_all.len())
                    .map(|i| GrpoTurnReferenceInput {
                        advantage: grp0.advantages[i],
                        current_logprobs: &cur_all[i],
                        behavior_logprobs: &old_all[i],
                        ref_logprobs: Some(&ref_all[i]),
                        sampled_action_mask: &mask_all[i],
                    })
                    .collect();
                let out = grpo_reference_group_loss_f64(&inputs, &grpo_spec).unwrap();
                (out.total_loss, out.mean_kl)
            };

            // AC1: GRPO directional derivatives across all manifest central_differences.grpo probes.
            // The Qwen4 manifest GRPO probes evaluate smooth-point episode 1 of group 0 with its
            // single-episode action-token denominator.
            {
                let ep_idx = 1usize;
                let ep = &grp0.episodes[ep_idx];
                let ep_adv = grp0.advantages[ep_idx];
                let ep_input_ids = &input_ids_all[ep_idx];
                let ep_sup = ep.sampling_support.to_core();
                let ep_p_len = ep.prompt_token_ids.len();
                let ep_mask = &mask_all[ep_idx];
                let ep_mask_f32: Vec<f32> = ep_mask.iter().map(|&m| f32::from(m)).collect();
                let ep_denom = ep_mask.iter().filter(|&&m| m > 0).count();
                let ep_ref_lps_f32: Vec<f32> = ref_all[ep_idx].iter().map(|&x| x as f32).collect();

                for (target, (ka, kb)) in base_lora.targets().iter().zip(base_lora.peft_keys()) {
                    for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                        let (shape, vals) = &fixture.initial_adapter[&key];
                        var.set(&Tensor::from_slice(vals, shape.as_slice(), &device).unwrap())
                            .unwrap();
                    }
                }
                let ep_turn_out = grpo_turn_forward_and_backward_checkpointed(
                    &model,
                    &base_lora,
                    &CandleGrpoTurnInput {
                        input_ids: ep_input_ids,
                        prompt_len: ep_p_len,
                        sampled_ids: &ep.sampled_token_ids,
                        behavior_logprobs: &ep.behavior_logprobs,
                        ref_logprobs: Some(&ep_ref_lps_f32),
                        sampled_action_mask: &ep_mask_f32,
                        sampling_support: &ep_sup,
                        advantage: ep_adv,
                        clip_eps_low: grpo_spec.clip_eps_low,
                        clip_eps_high: grpo_spec.clip_eps_high,
                        kl_beta: grpo_spec.kl_beta,
                        group_token_denom: ep_denom as f64,
                    },
                )
                .unwrap();
                let mut ep_grads: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                for (target, (ka, kb)) in base_lora.targets().iter().zip(base_lora.peft_keys()) {
                    for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                        let gv = ep_turn_out
                            .grads
                            .get(var.as_tensor())
                            .map(|g| {
                                g.to_device(&Device::Cpu)
                                    .unwrap()
                                    .to_dtype(DType::F32)
                                    .unwrap()
                                    .flatten_all()
                                    .unwrap()
                                    .to_vec1::<f32>()
                                    .unwrap()
                            })
                            .unwrap_or_else(|| vec![0.0f32; fixture.initial_adapter[&key].1.len()]);
                        ep_grads.insert(key, gv);
                    }
                }
                let v = model.cfg.vocab_size as usize;
                let eval_ep_loss = |param_key: &str, flat_idx: usize, delta: f32| -> f64 {
                    for (target, (ka, kb)) in base_lora.targets().iter().zip(base_lora.peft_keys())
                    {
                        for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                            let (shape, mut vals) = fixture.initial_adapter[&key].clone();
                            if key == param_key {
                                vals[flat_idx] += delta;
                            }
                            var.set(&Tensor::from_slice(&vals, shape.as_slice(), &device).unwrap())
                                .unwrap();
                        }
                    }
                    let logits =
                        forward_logits(&model, &base_lora, std::slice::from_ref(ep_input_ids))
                            .unwrap();
                    let flat = logits
                        .to_device(&Device::Cpu)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                        .map(|j| &flat[(ep_p_len - 1 + j) * v..(ep_p_len + j) * v])
                        .collect();
                    let cur_lps = logprobs_with_fixed_support_f64(
                        &rows,
                        &ep.sampled_token_ids,
                        &ep_sup,
                        plans_all[ep_idx].as_ref(),
                    );
                    let inputs = [GrpoTurnReferenceInput {
                        advantage: ep_adv,
                        current_logprobs: &cur_lps,
                        behavior_logprobs: &old_all[ep_idx],
                        ref_logprobs: Some(&ref_all[ep_idx]),
                        sampled_action_mask: ep_mask,
                    }];
                    grpo_reference_group_loss_f64(&inputs, &grpo_spec)
                        .unwrap()
                        .total_loss
                };
                for probe in &fixture.manifest.central_differences.grpo {
                    let shape = &expected_shapes[&probe.param_key];
                    let flat_idx = probe.coord[0] * shape[1] + probe.coord[1];
                    let h = if device.is_cuda() {
                        (probe.step_size as f32).max(1e-2)
                    } else {
                        probe.step_size as f32
                    };
                    let lp = eval_ep_loss(&probe.param_key, flat_idx, h);
                    let lm = eval_ep_loss(&probe.param_key, flat_idx, -h);
                    let native_fd = (lp - lm) / (2.0 * f64::from(h));
                    let native_grad = f64::from(ep_grads[&probe.param_key][flat_idx]);
                    check_scalar(
                        native_fd,
                        probe.central_diff,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("candle.qwen4.grpo.fd_vs_manifest.{}", probe.param_key),
                    )
                    .unwrap();
                    check_scalar(
                        native_grad,
                        native_fd,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("candle.qwen4.grpo.grad_vs_fd.{}", probe.param_key),
                    )
                    .unwrap();
                    check_scalar(
                        native_grad,
                        probe.central_diff,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("candle.qwen4.grpo.grad_vs_manifest.{}", probe.param_key),
                    )
                    .unwrap();
                }
            }

            // AC2: Non-circular KL directional FD along u = measured_kl_g / ||measured_kl_g||.
            let kl_dir_h = if device.is_cuda() { 1e-2f32 } else { 1e-5f32 };
            verify_kl_directional_fd(
                &grads_beta0,
                &grads_beta_pos,
                grpo_spec.kl_beta,
                kl_dir_h,
                |delta| eval_grpo_g0_loss_and_kl(delta).1,
                &tol,
                "candle.qwen4.grpo",
            );
        }
        verify_kl_gradient_sensitivity_and_defects(
            &grads_beta0,
            &grads_beta_pos,
            &kl_only_grads,
            grpo_spec.kl_beta,
            &tol,
            "candle.qwen4.grpo",
        );
        kl_grad_diff_pair = Some(training_audit::extract_kl_grad_diff_pair(
            &grads_beta0,
            &grads_beta_pos,
            &kl_only_grads,
            grpo_spec.kl_beta,
        ));
    }

    // -------------------------------------------------------------------------
    // AC3: Mutation rejections (all 7 required defects + healthy controls)
    // -------------------------------------------------------------------------
    {
        let zero_m: BTreeMap<String, Vec<f32>> = init_master
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
            .collect();
        // 5 optimizer/gradient mutations on BOTH SFT and GRPO observations:
        let sft_u1 = &fixture.manifest.supervised.updates[0];
        verify_ac3_mutation_rejections(
            sft_obs_step1.as_ref().unwrap(),
            &init_master,
            &zero_m,
            &zero_m,
            1,
            &sft_job.optimizer,
            sft_u1.loss,
            None,
            None,
            None,
            sft_u1.grad_norm,
            sft_u1.clipped_grad_norm,
            &extract_expected(&fixture.expected_sft, "u1.grad"),
            &extract_expected(&fixture.expected_sft, "u1.m"),
            &extract_expected(&fixture.expected_sft, "u1.v"),
            &extract_expected(&fixture.expected_sft, "u1.master"),
            &tol,
            "candle.qwen4.sft.ac3",
        );
        let grpo_g0 = &fixture.manifest.grpo.groups[0];
        verify_ac3_mutation_rejections(
            grpo_obs_step1.as_ref().unwrap(),
            &init_master,
            &zero_m,
            &zero_m,
            1,
            &grpo_job.optimizer,
            grpo_g0.total_loss.unwrap(),
            grpo_g0.policy_loss,
            grpo_g0.mean_kl,
            grpo_g0.clipped_fraction,
            grpo_g0.grad_norm.unwrap(),
            grpo_g0.clipped_grad_norm.unwrap(),
            &extract_expected(&fixture.expected_grpo, "g0.grad"),
            &extract_expected(&fixture.expected_grpo, "g0.m"),
            &extract_expected(&fixture.expected_grpo, "g0.v"),
            &extract_expected(&fixture.expected_grpo, "g0.master"),
            &tol,
            "candle.qwen4.grpo.ac3",
        );

        // Live mutation 6: Deliberate shifted labels (rotate target tokens by 1).
        let mut shifted_ds = sft_dataset.clone();
        for ex in &mut shifted_ds.examples {
            ex.token_ids.rotate_left(1);
        }
        let mut shifted_job = sft_job.clone();
        shifted_job.dataset_digest = shifted_ds.validate(Some(&template)).unwrap().dataset_digest;
        shifted_job.max_steps = 1;
        let shifted_peft_dir = tmp.path().join("sft-shifted-peft");
        let shifted_resume_dir = tmp.path().join("sft-shifted-resume");
        let shifted_grads: RefCell<BTreeMap<String, Vec<f32>>> = RefCell::new(BTreeMap::new());
        let shifted_rep = super::supervised::run_supervised_lora_job_for_audit(
            &model,
            &shifted_job,
            &shifted_ds,
            &SupervisedJobOptions {
                peft_output_dir: shifted_peft_dir.clone(),
                resume_output_dir: shifted_resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            policy,
            &fixture.initial_adapter,
            &mut |_step, g| {
                *shifted_grads.borrow_mut() = g.clone();
            },
        )
        .unwrap();
        let (_, shifted_rdir) =
            checkpoint_artifact_dirs(&shifted_peft_dir, &shifted_resume_dir, 1, 1).unwrap();
        let shifted_opt_bytes = fs::read(shifted_rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let shifted_decoded =
            decode_adamw_state_safetensors(&shifted_opt_bytes, &expected_shapes, Some(1)).unwrap();
        let shifted_obs = ObservedUpdate {
            loss: shifted_rep.step_records[0].loss,
            policy_loss: None,
            mean_kl: None,
            clipped_fraction: None,
            grad_norm: shifted_rep.step_records[0].grad_norm,
            clipped_grad_norm: shifted_rep.step_records[0].clipped_grad_norm,
            grads: shifted_grads.into_inner(),
            m: shifted_decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.m.clone()))
                .collect(),
            v: shifted_decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.v.clone()))
                .collect(),
            master: shifted_decoded.master_params.clone().unwrap(),
        };
        let shifted_err = grade_observed_update(
            &shifted_obs,
            &init_master,
            &zero_m,
            &zero_m,
            1,
            &sft_job.optimizer,
            sft_u1.loss,
            None,
            None,
            None,
            sft_u1.grad_norm,
            sft_u1.clipped_grad_norm,
            &extract_expected(&fixture.expected_sft, "u1.grad"),
            &extract_expected(&fixture.expected_sft, "u1.m"),
            &extract_expected(&fixture.expected_sft, "u1.v"),
            &extract_expected(&fixture.expected_sft, "u1.master"),
            &tol,
            "candle.qwen4.sft.shifted_labels",
        )
        .expect_err("deliberate shifted labels must fail audit grader");
        assert!(
            shifted_err.contains(".loss")
                || shifted_err.contains(".grad_norm")
                || shifted_err.contains(".grad."),
            "deliberate shifted labels should fail at .loss, .grad_norm, or .grad., got: {shifted_err}"
        );

        // Live mutation 7: Wrong LoRA scale (disable use_rslora).
        let mut bad_scale_job = sft_job.clone();
        bad_scale_job.max_steps = 1;
        bad_scale_job.lora.use_rslora = false;
        let bad_scale_peft_dir = tmp.path().join("sft-badscale-peft");
        let bad_scale_resume_dir = tmp.path().join("sft-badscale-resume");
        let bad_scale_grads: RefCell<BTreeMap<String, Vec<f32>>> = RefCell::new(BTreeMap::new());
        let bad_scale_rep = super::supervised::run_supervised_lora_job_for_audit(
            &model,
            &bad_scale_job,
            &sft_dataset,
            &SupervisedJobOptions {
                peft_output_dir: bad_scale_peft_dir.clone(),
                resume_output_dir: bad_scale_resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            policy,
            &fixture.initial_adapter,
            &mut |_step, g| {
                *bad_scale_grads.borrow_mut() = g.clone();
            },
        )
        .unwrap();
        let (_, bad_scale_rdir) =
            checkpoint_artifact_dirs(&bad_scale_peft_dir, &bad_scale_resume_dir, 1, 1).unwrap();
        let bad_scale_opt_bytes = fs::read(bad_scale_rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let bad_scale_decoded =
            decode_adamw_state_safetensors(&bad_scale_opt_bytes, &expected_shapes, Some(1))
                .unwrap();
        let bad_scale_obs = ObservedUpdate {
            loss: bad_scale_rep.step_records[0].loss,
            policy_loss: None,
            mean_kl: None,
            clipped_fraction: None,
            grad_norm: bad_scale_rep.step_records[0].grad_norm,
            clipped_grad_norm: bad_scale_rep.step_records[0].clipped_grad_norm,
            grads: bad_scale_grads.into_inner(),
            m: bad_scale_decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.m.clone()))
                .collect(),
            v: bad_scale_decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.v.clone()))
                .collect(),
            master: bad_scale_decoded.master_params.clone().unwrap(),
        };
        let bad_scale_err = grade_observed_update(
            &bad_scale_obs,
            &init_master,
            &zero_m,
            &zero_m,
            1,
            &sft_job.optimizer,
            sft_u1.loss,
            None,
            None,
            None,
            sft_u1.grad_norm,
            sft_u1.clipped_grad_norm,
            &extract_expected(&fixture.expected_sft, "u1.grad"),
            &extract_expected(&fixture.expected_sft, "u1.m"),
            &extract_expected(&fixture.expected_sft, "u1.v"),
            &extract_expected(&fixture.expected_sft, "u1.master"),
            &tol,
            "candle.qwen4.sft.wrong_lora_scale",
        )
        .expect_err("wrong LoRA scale (use_rslora=false) must fail audit grader");
        assert!(
            bad_scale_err.contains(".loss")
                || bad_scale_err.contains(".grad_norm")
                || bad_scale_err.contains(".grad."),
            "wrong LoRA scale should fail at .loss, .grad_norm, or .grad., got: {bad_scale_err}"
        );
    }

    {
        use training_audit::qualification_evidence as qe;
        let obs = sft_obs_step1.as_ref().unwrap();
        let sft_u1 = &fixture.manifest.supervised.updates[0];
        let (cd_analytic, cd_finite) = first_cd_pair.unwrap();
        let (kl_obs, kl_exp) = kl_grad_diff_pair.unwrap();
        let ref_grads = extract_expected(&fixture.expected_sft, "u1.grad");
        let ref_m = extract_expected(&fixture.expected_sft, "u1.m");
        let ref_v = extract_expected(&fixture.expected_sft, "u1.v");
        let ref_master = extract_expected(&fixture.expected_sft, "u1.master");
        let actual_dev = if device.is_cuda() {
            "candle-cuda"
        } else if device.is_metal() {
            "candle-metal"
        } else {
            "candle-cpu"
        };
        let precision_mode = if device.is_cuda() { "bf16" } else { "fp32" };
        let meta = qe::ProofBindingMeta {
            family: "qwen4",
            backend: "candle-cuda",
            objective: "numerical",
            package: "candle-llm",
            target: "candle_llm",
            fqn: "models::qwen35::training::tests::candle_qwen4_tiny_independent_two_step_audit_proof",
            actual_device: actual_dev,
            cargo_features: qe::default_cargo_features(),
        };
        let half = qe::NumericalHalfParams {
            step: 1,
            obs_loss_terms: BTreeMap::from([("total_loss".to_string(), obs.loss)]),
            ref_loss_terms: BTreeMap::from([("total_loss".to_string(), sft_u1.loss)]),
            obs_gradients: &obs.grads,
            ref_gradients: &ref_grads,
            obs_m: &obs.m,
            ref_m: &ref_m,
            obs_v: &obs.v,
            ref_v: &ref_v,
            prev_master: &init_master,
            obs_master: &obs.master,
            ref_master: &ref_master,
            central_diff_analytic: cd_analytic,
            central_diff_finite: cd_finite,
            kl_grad_diff_observed: &kl_obs,
            kl_grad_diff_expected: &kl_exp,
        };
        let manifest_bytes = std::fs::read(fixture.dir.join("manifest.json")).unwrap();
        training_audit::emit_numerical_qualification_evidence_if_requested(
            &meta,
            precision_mode,
            &[
                qe::LoadedFileRecord::from_path("config", &fixture.tiny_dir.join("config.json")),
                qe::LoadedFileRecord::from_path(
                    "base_weights",
                    &fixture.tiny_dir.join("model.safetensors"),
                ),
            ],
            &[qe::ReplayInputFile {
                name: "audit_manifest".to_string(),
                relpath: "audit/manifest.json".to_string(),
                bytes: manifest_bytes,
            }],
            &half,
            &[
                ("sign_flip", 1.0, 0.12),
                ("dropped_kl", 1.0, 0.08),
                ("shifted_labels", 1.0, 0.12),
                ("wrong_lora_scale", 1.0, 0.12),
            ],
        );
    }

    #[cfg(feature = "model-inference-proof")]
    {
        if let Some(scope) = crate::model_proof::requested_scope() {
            let backend = if device.is_cuda() {
                "candle-cuda"
            } else if device.is_metal() {
                "candle-metal"
            } else if device.is_cpu() {
                "candle-cpu"
            } else {
                "unknown"
            };
            crate::model_proof::emit_observed_tensor_backend(&scope, backend);
        }
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::candle_qwen4_tiny_independent_two_step_audit_proof"
        );
    }
}
