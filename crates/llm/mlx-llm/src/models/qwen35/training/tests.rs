use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use core_llm::adapter::{
    canonical_adapter_digest, inspect_safetensors_header, AdapterIdentity, QwenAdapterGeometry,
    QwenLoraProjection, ResolvedLoraProjection, SafetensorsDType, ValidatedLlmAdapter,
};
use core_llm::training::{
    write_peft_adapter, LoraTrainingSpec, NativeTrainingJobSpec, OptimizerSpec, PeftExportConfig,
    TemplateIdentity, TrainingBaseFamily, TrainingBaseSpec, TrainingObjectiveKind,
    NATIVE_TRAINING_JOB_SCHEMA_VERSION, QWEN38_OFFICIAL_BASE_CONFIG_SHA256,
    QWEN4_OFFICIAL_BASE_CONFIG_SHA256, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use mlx_rs::{Array, Dtype};
use serde_json::{json, Value};

use super::*;
use crate::models::qwen35::qwen4::tests as qwen4_tests;
use crate::models::qwen35::{with_compute_dtype, Qwen35Config, Qwen35Model};
use crate::primitives::kv_cache::testing::{host, on_cpu};
use crate::primitives::nn::to_f32_host;
use crate::primitives::{input_ids, Weights};

const DUMMY_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const QWEN4_PREFIX: &str = "model.language_model";

// Exercise the real checkpoint and marker codecs without a model or optimizer.
pub(super) fn glimmer_boundary_commit(
    job: &NativeTrainingJobSpec,
    dir: &Path,
    cancel: &core_llm::training::TrainingCancelFlag,
) -> (
    core_llm::training::PeftExportReceipt,
    core_llm::training::CommittedResumeReceipt,
    core_llm::training::ResumeWriteInput,
) {
    use core_llm::training::{
        encode_adamw_state_safetensors, write_committed_resume, AdamWMomentEntry,
        PeftExportReceipt, ResumeState, ResumeWriteInput,
    };
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../testdata/glimmer/training/checkpoint.json"
    ))
    .unwrap();
    let state: ResumeState = serde_json::from_value(fixture["state"].clone()).unwrap();
    let receipt = PeftExportReceipt {
        peft_dir: dir.join("peft"),
        config_sha256: state.peft_config_sha256,
        weights_sha256: state.peft_weights_sha256,
        adapter_digest: state.adapter_digest,
    };
    let input = ResumeWriteInput {
        step: state.step,
        optimizer_step: state.optimizer_step,
        policy_state: serde_json::from_value(fixture["policy_state"].clone()).unwrap(),
        rng_state: state.rng_state,
        metrics: state.metrics,
        optimizer_state_safetensors: encode_adamw_state_safetensors(
            1,
            &[AdamWMomentEntry {
                param_key: "boundary".into(),
                shape: vec![1],
                m: vec![0.0],
                v: vec![0.0],
            }],
        )
        .unwrap(),
    };
    assert_eq!(job.max_steps, input.step);
    assert!(!cancel.is_cancelled());
    cancel.cancel(); // The update is already final, but the resume has yet to publish.
    let committed = write_committed_resume(&dir.join("resume"), job, &receipt, &input).unwrap();
    (receipt, committed, input)
}

pub(super) fn verify_glimmer_boundary_marker(
    marker: &Path,
    job: &NativeTrainingJobSpec,
    committed: &core_llm::training::CommittedResumeReceipt,
) {
    use core_llm::training::{
        read_and_validate_resume, CheckpointStatus, ResumeState, RESUME_OPTIMIZER_FILENAME,
        RESUME_STATE_FILENAME,
    };
    let original = read_and_validate_resume(&committed.resume_dir, job).unwrap();
    assert_eq!(
        original.manifest.checkpoint_digest,
        committed.checkpoint_digest
    );
    let state: ResumeState =
        serde_json::from_slice(&std::fs::read(marker.join(RESUME_STATE_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(state.status, CheckpointStatus::Cancelled);
    assert_eq!(state.step, committed.step);
    assert_eq!(state.optimizer_step, committed.optimizer_step);
    assert_eq!(state.job_identity_digest, committed.job_identity_digest);
    assert_eq!(state.adapter_digest, committed.adapter_digest);
    assert_eq!(state.rng_state, original.state.rng_state);
    assert_eq!(
        std::fs::read(marker.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
        std::fs::read(committed.resume_dir.join(RESUME_OPTIMIZER_FILENAME)).unwrap()
    );
    if job.grpo.is_some() {
        let policy: core_llm::training::PolicyResumeState = serde_json::from_slice(
            &std::fs::read(marker.join(core_llm::training::RESUME_POLICY_FILENAME)).unwrap(),
        )
        .unwrap();
        let mut expected = original.policy_state;
        expected.policy_version.push_str("-cancelled");
        assert_eq!(policy, expected);
        assert_eq!(state.policy_version, expected.policy_version);
    }
    assert!(matches!(
        read_and_validate_resume(marker, job),
        Err(TrainingContractError::NonResumableCheckpointStatus {
            status: CheckpointStatus::Cancelled,
            ..
        })
    ));
}

fn tiny_qwen4_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4/tiny")
}

fn qwen38_micro_reference_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../release/qwen38-lora-micro-reference.json")
}

fn default_template() -> TemplateIdentity {
    TemplateIdentity {
        tokenizer_sha256: DUMMY_SHA.to_string(),
        chat_template_sha256: DUMMY_SHA.to_string(),
        renderer_id: "qwen4-chat".to_string(),
        renderer_revision: "1".to_string(),
    }
}

fn default_optimizer() -> OptimizerSpec {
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

fn qwen4_all_targets_lora(rank: u32, alpha: f64, use_rslora: bool) -> LoraTrainingSpec {
    LoraTrainingSpec {
        rank,
        alpha,
        use_rslora,
        target_modules: vec![
            "self_attn.q_proj".into(),
            "self_attn.k_proj".into(),
            "self_attn.v_proj".into(),
            "self_attn.o_proj".into(),
            "linear_attn.in_proj_qkv".into(),
            "linear_attn.in_proj_z".into(),
            "linear_attn.in_proj_a".into(),
            "linear_attn.in_proj_b".into(),
            "linear_attn.out_proj".into(),
            "mlp.shared_expert.gate_proj".into(),
            "mlp.shared_expert.up_proj".into(),
            "mlp.shared_expert.down_proj".into(),
        ],
        target_parameters: vec![
            "mlp.experts.gate_up_proj".into(),
            "mlp.experts.down_proj".into(),
        ],
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 42,
    }
}

fn qwen38_all_targets_lora(rank: u32, alpha: f64, use_rslora: bool) -> LoraTrainingSpec {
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
        init_seed: 7,
    }
}

fn make_job_spec(
    base: TrainingBaseSpec,
    lora: LoraTrainingSpec,
    max_seq_len: usize,
    memory_budget_bytes: u64,
) -> NativeTrainingJobSpec {
    NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw-7295-test-job".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base,
        lora,
        template: default_template(),
        dataset_digest: DUMMY_SHA.to_string(),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "sw-7295-unit".to_string(),
        optimizer: default_optimizer(),
        grpo: None,
        seed: 1337,
        max_steps: 10,
        max_seq_len,
        memory_budget_bytes,
    }
}

fn proof_base_from_dir(family: TrainingBaseFamily, dir: &Path) -> TrainingBaseSpec {
    let config_bytes = std::fs::read(dir.join("config.json")).expect("read config.json");
    TrainingBaseSpec {
        family,
        repo_id: format!("sceneworks-proof/{family:?}"),
        revision: "proof-rev-1".to_string(),
        config_sha256: core_llm::training::sha256_bytes_hex(&config_bytes),
        build_dtype: "bf16".to_string(),
        proof_base: true,
    }
}

/// Write a tiny header-only `.safetensors` file whose JSON header declares arbitrary tensor
/// shapes/dtypes without allocating multi-GB payloads (for fast header-only admission unit tests).
fn write_header_only_safetensors(path: &Path, header: &Value) {
    let header_bytes = serde_json::to_vec(header).expect("serialize safetensors header");
    let mut raw = Vec::with_capacity(8 + header_bytes.len());
    raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&header_bytes);
    std::fs::write(path, raw).expect("write header-only safetensors");
}

fn synthetic_qwen4_35b_config() -> Value {
    let mut layer_types = Vec::with_capacity(40);
    for i in 0..40 {
        layer_types.push(if i % 4 == 3 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    let mut v: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "bos_token_id": 248044,
            "eos_token_id": 248044,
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
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 64,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 250000,
            "heads_per_ngram": 8,
            "split_ngram_parts": 4,
            "make_ngram_vocab_size_divisible_by": 8,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 1024,
            "ple_layer_ids": [1, 15],
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "rope_type": "default"
            },
            "tie_word_embeddings": false
        }
    }"#,
    )
    .expect("parse synthetic qwen4 config");
    v["text_config"]["layer_types"] = json!(layer_types);
    v
}

fn synthetic_qwen38_27b_config() -> Value {
    let mut layer_types = Vec::with_capacity(64);
    for i in 0..64 {
        layer_types.push(if i % 4 == 3 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    json!({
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
        "full_attention_interval": 4,
        "layer_types": layer_types,
        "tie_word_embeddings": false
    })
}

fn f64_masked_cross_entropy_reference(
    logits: &[f32],
    batch: usize,
    seq_len: usize,
    vocab: usize,
    target_ids: &[Vec<i32>],
    loss_mask: &[Vec<f32>],
) -> f64 {
    let mut weighted_nll = 0.0f64;
    let mut total_weight = 0.0f64;
    for b in 0..batch {
        for s in 0..seq_len {
            let w = f64::from(loss_mask[b][s]);
            if w == 0.0 {
                continue;
            }
            let row_start = (b * seq_len + s) * vocab;
            let row = &logits[row_start..row_start + vocab];
            let max_v = row
                .iter()
                .map(|&v| f64::from(v))
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
            let lse = max_v + sum_exp.ln();
            let tgt = target_ids[b][s] as usize;
            let nll = lse - f64::from(row[tgt]);
            weighted_nll += w * nll;
            total_weight += w;
        }
    }
    weighted_nll / total_weight
}

// -------------------------------------------------------------------------------------------------
// Non-inference unit tests (run in ordinary CI; ZERO learned forward/backward compute)
// -------------------------------------------------------------------------------------------------

#[test]
fn pre_load_admission_refuses_insufficient_memory_on_full_qwen4_and_qwen38_headers() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Header-only synthetic Qwen4-35B-A3B bf16 snapshot (~70 GB decoder + 41 GB disk lookup table).
    let q4_dir = tmp.path().join("qwen4_35b_hdr");
    std::fs::create_dir(&q4_dir).unwrap();
    let q4_cfg = synthetic_qwen4_35b_config();
    std::fs::write(
        q4_dir.join("config.json"),
        serde_json::to_vec(&q4_cfg).unwrap(),
    )
    .unwrap();

    // Represent ~35B bf16 decoder weights (~70 GB) plus a 41 GB disk-backed lookup table (must be
    // excluded!) plus vision & MTP (must be excluded!).
    let mut q4_hdr = serde_json::Map::new();
    q4_hdr.insert(
        "model.language_model.embed_tokens.weight".into(),
        json!({"dtype": "BF16", "shape": [248320, 2048], "data_offsets": [0, 1]}),
    );
    q4_hdr.insert(
        "lm_head.weight".into(),
        json!({"dtype": "BF16", "shape": [248320, 2048], "data_offsets": [0, 1]}),
    );
    for layer in 0..40 {
        q4_hdr.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
            json!({"dtype": "BF16", "shape": [256, 1024, 2048], "data_offsets": [0, 1]}),
        );
        q4_hdr.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
            json!({"dtype": "BF16", "shape": [256, 2048, 512], "data_offsets": [0, 1]}),
        );
        q4_hdr.insert(
            format!("model.language_model.layers.{layer}.linear_attn.A_log"),
            json!({"dtype": "F32", "shape": [32], "data_offsets": [0, 1]}),
        );
    }
    // 41 GB disk-backed lookup table (must NOT be counted toward resident base weights!)
    q4_hdr.insert(
        "model.language_model.layers.1.ple.ple_embedding.weight".into(),
        json!({"dtype": "BF16", "shape": [20_000_000, 1024], "data_offsets": [0, 1]}),
    );
    // Vision tower + MTP (must NOT be counted toward text LoRA training!)
    q4_hdr.insert(
        "model.visual.blocks.0.attn.qkv.weight".into(),
        json!({"dtype": "BF16", "shape": [10_000, 10_000], "data_offsets": [0, 1]}),
    );
    q4_hdr.insert(
        "mtp.layers.0.self_attn.q_proj.weight".into(),
        json!({"dtype": "BF16", "shape": [10_000, 10_000], "data_offsets": [0, 1]}),
    );
    write_header_only_safetensors(&q4_dir.join("model.safetensors"), &Value::Object(q4_hdr));

    let q4_base = proof_base_from_dir(TrainingBaseFamily::Qwen4Moe, &q4_dir);
    let q4_job = make_job_spec(
        q4_base,
        qwen4_all_targets_lora(8, 16.0, false),
        2048,
        128u64 << 30,
    );

    // Must succeed within 128 GiB (disk-backed 41 GB lookup table was excluded!).
    let admitted = admit_qwen_training_before_load(&q4_dir, &q4_job, 1, 512, 128u64 << 30)
        .expect("Qwen4-35B-A3B bf16 checkpointed training must admit within 128 GiB");
    assert!(
        admitted.base_weights_bytes > (60u64 << 30) && admitted.base_weights_bytes < (80u64 << 30),
        "expected ~65-75 GiB resident base weights (lookup table excluded), got {} bytes",
        admitted.base_weights_bytes
    );
    assert!(admitted.lora_params_bytes > 0);
    assert_eq!(admitted.lora_grads_bytes, admitted.lora_params_bytes);
    assert_eq!(
        admitted.optimizer_state_bytes,
        2 * admitted.lora_params_bytes
    );
    assert!(admitted.total_required_bytes <= (128u64 << 30));

    // Must fail closed on a 64 GiB host BEFORE loading any weights, with concrete byte breakdown.
    let refused = admit_qwen_training_before_load(&q4_dir, &q4_job, 1, 512, 64u64 << 30)
        .expect_err("64 GiB host must refuse Qwen4-35B-A3B bf16 training before load");
    match refused {
        QwenTrainingError::InsufficientMemory {
            required_bytes,
            effective_budget_bytes,
            base_weights_bytes,
            lora_params_bytes,
            lora_grads_bytes,
            optimizer_state_bytes,
            activation_working_set_bytes,
            runtime_reserve_bytes,
        } => {
            assert_eq!(effective_budget_bytes, 64u64 << 30);
            assert_eq!(required_bytes, admitted.total_required_bytes);
            assert_eq!(base_weights_bytes, admitted.base_weights_bytes);
            assert_eq!(
                base_weights_bytes
                    + lora_params_bytes
                    + lora_grads_bytes
                    + optimizer_state_bytes
                    + activation_working_set_bytes
                    + runtime_reserve_bytes,
                required_bytes
            );
        }
        other => panic!("expected InsufficientMemory, got {other:?}"),
    }

    // 2. Header-only synthetic Qwen3.8-27B bf16 snapshot (~54 GB decoder).
    let q38_dir = tmp.path().join("qwen38_27b_hdr");
    std::fs::create_dir(&q38_dir).unwrap();
    let q38_cfg = synthetic_qwen38_27b_config();
    std::fs::write(
        q38_dir.join("config.json"),
        serde_json::to_vec(&q38_cfg).unwrap(),
    )
    .unwrap();
    let mut q38_hdr = serde_json::Map::new();
    q38_hdr.insert(
        "model.embed_tokens.weight".into(),
        json!({"dtype": "BF16", "shape": [248320, 5120], "data_offsets": [0, 1]}),
    );
    q38_hdr.insert(
        "lm_head.weight".into(),
        json!({"dtype": "BF16", "shape": [248320, 5120], "data_offsets": [0, 1]}),
    );
    for layer in 0..64 {
        q38_hdr.insert(
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            json!({"dtype": "BF16", "shape": [17408, 5120], "data_offsets": [0, 1]}),
        );
        q38_hdr.insert(
            format!("model.layers.{layer}.mlp.up_proj.weight"),
            json!({"dtype": "BF16", "shape": [17408, 5120], "data_offsets": [0, 1]}),
        );
        q38_hdr.insert(
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            json!({"dtype": "BF16", "shape": [5120, 17408], "data_offsets": [0, 1]}),
        );
    }
    write_header_only_safetensors(&q38_dir.join("model.safetensors"), &Value::Object(q38_hdr));
    let q38_base = proof_base_from_dir(TrainingBaseFamily::Qwen38Dense, &q38_dir);
    let q38_job = make_job_spec(
        q38_base,
        qwen38_all_targets_lora(16, 32.0, true),
        2048,
        96u64 << 30,
    );
    let q38_admitted = admit_qwen_training_before_load(&q38_dir, &q38_job, 1, 512, 96u64 << 30)
        .expect("Qwen3.8-27B bf16 checkpointed training must admit within 96 GiB");
    assert!(q38_admitted.base_weights_bytes > (35u64 << 30));
    assert!(matches!(
        admit_qwen_training_before_load(&q38_dir, &q38_job, 1, 512, 32u64 << 30),
        Err(QwenTrainingError::InsufficientMemory { .. })
    ));
}

#[test]
fn pre_load_admission_on_checked_in_tiny_qwen4_accepts_and_refuses_tight_budget() {
    let dir = tiny_qwen4_dir();
    let base = proof_base_from_dir(TrainingBaseFamily::Qwen4Moe, &dir);
    let job = make_job_spec(base, qwen4_all_targets_lora(4, 8.0, false), 128, 1u64 << 30);

    let breakdown = admit_qwen_training_before_load(&dir, &job, 1, 64, 1u64 << 30)
        .expect("tiny Qwen4 bf16 must admit within 1 GiB");
    assert!(breakdown.base_weights_bytes > 0);
    // 8 layers: 6 linear (5 projs each = 30) + 2 full attn (4 projs each = 8)
    // + 8 layers * (3 shared expert + 2 routed expert = 5) = 40 -> 78 total targets.
    assert_eq!(breakdown.target_projection_count, 78);

    let err =
        admit_qwen_training_before_load(&dir, &job, 1, 64, breakdown.total_required_bytes - 1)
            .expect_err("budget 1 byte below required must refuse");
    assert!(matches!(err, QwenTrainingError::InsufficientMemory { .. }));
}

#[test]
fn pre_load_admission_refuses_quantized_and_non_bf16_bases() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. GGUF refused.
    let gguf_path = tmp.path().join("model.gguf");
    std::fs::write(&gguf_path, b"GGUF").unwrap();
    let official_q4 = make_job_spec(
        TrainingBaseSpec::official_qwen4(),
        qwen4_all_targets_lora(4, 8.0, false),
        64,
        128u64 << 30,
    );
    assert!(matches!(
        admit_qwen_training_before_load(&gguf_path, &official_q4, 1, 16, 128u64 << 30),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));

    // Helper to build a tiny valid Qwen3.8 header snapshot with custom config & shard header.
    let run_case = |name: &str, cfg: Value, hdr: Value| {
        let d = tmp.path().join(name);
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        write_header_only_safetensors(&d.join("model.safetensors"), &hdr);
        let base = proof_base_from_dir(TrainingBaseFamily::Qwen38Dense, &d);
        let job = make_job_spec(base, qwen38_all_targets_lora(2, 4.0, false), 64, 1u64 << 30);
        admit_qwen_training_before_load(&d, &job, 1, 16, 1u64 << 30)
    };

    let base_cfg = json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "attn_output_gate": true,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 24,
        "rms_norm_eps": 1e-6,
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
        "full_attention_interval": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": false
    });

    // 2. Config with quantization block refused.
    let mut quant_cfg = base_cfg.clone();
    quant_cfg["quantization"] = json!({"bits": 4, "group_size": 64});
    assert!(matches!(
        run_case(
            "quant_cfg",
            quant_cfg,
            json!({"model.embed_tokens.weight": {"dtype": "BF16", "shape": [24, 8], "data_offsets": [0, 1]}})
        ),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));

    // 3. Config with float16 dtype refused.
    let mut f16_cfg = base_cfg.clone();
    f16_cfg["dtype"] = json!("float16");
    assert!(matches!(
        run_case(
            "f16_cfg",
            f16_cfg,
            json!({"model.embed_tokens.weight": {"dtype": "F16", "shape": [24, 8], "data_offsets": [0, 1]}})
        ),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));

    // 4. Affine quantized shard (.scales / .biases) refused.
    assert!(matches!(
        run_case(
            "affine_scales",
            base_cfg.clone(),
            json!({
                "model.layers.0.mlp.gate_proj.weight": {"dtype": "U32", "shape": [16, 1], "data_offsets": [0, 1]},
                "model.layers.0.mlp.gate_proj.scales": {"dtype": "BF16", "shape": [16, 1], "data_offsets": [0, 1]},
                "model.layers.0.mlp.gate_proj.biases": {"dtype": "BF16", "shape": [16, 1], "data_offsets": [0, 1]}
            })
        ),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));

    // 5. FP8 shard refused.
    assert!(matches!(
        run_case(
            "fp8_shard",
            base_cfg.clone(),
            json!({
                "model.layers.0.mlp.gate_proj.weight": {"dtype": "F8_E4M3", "shape": [16, 8], "data_offsets": [0, 1]}
            })
        ),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));

    // 6. F32 2-D weight refused (native training is bf16-base-only).
    assert!(matches!(
        run_case(
            "f32_weight",
            base_cfg.clone(),
            json!({
                "model.embed_tokens.weight": {"dtype": "F32", "shape": [24, 8], "data_offsets": [0, 1]}
            })
        ),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));

    // 7. F16 2-D weight refused.
    assert!(matches!(
        run_case(
            "f16_weight",
            base_cfg,
            json!({
                "model.embed_tokens.weight": {"dtype": "F16", "shape": [24, 8], "data_offsets": [0, 1]}
            })
        ),
        Err(QwenTrainingError::NonBf16BaseRefused { .. })
    ));
}

#[test]
fn target_plan_honors_serving_contract_and_refuses_forbidden_targets() {
    let q4_cfg: Value = serde_json::from_str(
        &std::fs::read_to_string(tiny_qwen4_dir().join("config.json")).unwrap(),
    )
    .unwrap();
    let q4_geom = QwenAdapterGeometry::from_json_value(&q4_cfg).unwrap();

    // All Qwen4 targets resolve with exact PEFT 0.22 ParamWrapper stems and packed expert ranks.
    let plan = QwenLoraTargetPlan::resolve(
        TrainingBaseFamily::Qwen4Moe,
        &qwen4_all_targets_lora(4, 12.0, true),
        &q4_geom,
    )
    .expect("all Qwen4 targets must resolve");
    assert_eq!(plan.entries().len(), 78);
    let l0_gate_up = plan
        .entries()
        .iter()
        .find(|e| e.layer == 0 && e.projection == QwenLoraProjection::MlpExpertsGateUpProj)
        .expect("layer 0 gate_up_proj");
    assert_eq!(
        l0_gate_up.lora_a_key.as_ref(),
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"
    );
    assert_eq!(l0_gate_up.lora_a_shape(), [16, 32]); // rank 4 * 4 experts = 16, hidden = 32
    assert_eq!(l0_gate_up.lora_b_shape(), [32, 16]); // 2 * moe_inter (16) = 32
    assert!((l0_gate_up.scale - 6.0).abs() < 1e-6); // rslora: 12 / sqrt(4) = 6

    let l0_down = plan
        .entries()
        .iter()
        .find(|e| e.layer == 0 && e.projection == QwenLoraProjection::MlpExpertsDownProj)
        .expect("layer 0 down_proj");
    assert_eq!(
        l0_down.lora_a_key.as_ref(),
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight"
    );
    assert_eq!(l0_down.lora_a_shape(), [16, 16]);
    assert_eq!(l0_down.lora_b_shape(), [32, 16]);

    // Forbidden targets MUST be refused with concrete contract errors.
    for forbidden in [
        "mlp.gate",
        "self_attn.indexer.index_qk_proj",
        "attn_hyper_connection.input_mix_weight_down",
        "ple.ple_embedding",
        "mtp.layers.0.self_attn.q_proj",
        "model.visual.blocks.0.attn.qkv",
        "embed_tokens",
        "lm_head",
        "mlp.gate_proj", // dense MLP target forbidden on Qwen4 MoE
    ] {
        let mut bad_lora = qwen4_all_targets_lora(4, 8.0, false);
        bad_lora.target_modules.push(forbidden.to_string());
        let err = QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen4Moe, &bad_lora, &q4_geom)
            .expect_err(&format!("forbidden target `{forbidden}` must be refused"));
        assert!(
            matches!(err, QwenTrainingError::Contract(_)),
            "expected Contract error for `{forbidden}`, got {err:?}"
        );
    }

    // Fused expert parameter target refused on dense Qwen3.8.
    let q38_geom = QwenAdapterGeometry::from_json_value(&synthetic_qwen38_27b_config()).unwrap();
    let mut bad_q38 = qwen38_all_targets_lora(8, 16.0, false);
    bad_q38
        .target_parameters
        .push("mlp.experts.gate_up_proj".into());
    assert!(matches!(
        QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &bad_q38, &q38_geom),
        Err(QwenTrainingError::Contract(_))
    ));
}

#[test]
fn target_plan_delegates_pattern_resolution_and_refuses_unmatched_keys() {
    let q4_dir = tiny_qwen4_dir();
    let q4_cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(q4_dir.join("config.json")).unwrap())
            .unwrap();
    let q4_geom = QwenAdapterGeometry::from_json_value(&q4_cfg).unwrap();
    let q4_base = proof_base_from_dir(TrainingBaseFamily::Qwen4Moe, &q4_dir);

    // 1. Unmatched / typoed `rank_pattern` key MUST be refused immediately on Qwen4.
    let mut bad_rank = qwen4_all_targets_lora(4, 8.0, false);
    bad_rank
        .rank_pattern
        .insert(r"layers\.99\.self_attn\.q_proj".to_string(), 2);
    let bad_rank_job = make_job_spec(q4_base.clone(), bad_rank, 64, 1u64 << 30);
    let err = QwenLoraTargetPlan::from_job_spec(&bad_rank_job, &q4_geom)
        .expect_err("unmatched Qwen4 rank_pattern key must be refused");
    assert!(
        matches!(err, QwenTrainingError::Contract(_)),
        "expected Contract error for unmatched Qwen4 rank_pattern, got {err:?}"
    );

    // 2. Unmatched / typoed `alpha_pattern` key MUST be refused immediately on Qwen4.
    let mut bad_alpha = qwen4_all_targets_lora(4, 8.0, false);
    bad_alpha
        .alpha_pattern
        .insert("typo_not_a_projection".to_string(), 16.0);
    let bad_alpha_job = make_job_spec(q4_base.clone(), bad_alpha, 64, 1u64 << 30);
    let err = QwenLoraTargetPlan::from_job_spec(&bad_alpha_job, &q4_geom)
        .expect_err("unmatched Qwen4 alpha_pattern key must be refused");
    assert!(
        matches!(err, QwenTrainingError::Contract(_)),
        "expected Contract error for unmatched Qwen4 alpha_pattern, got {err:?}"
    );

    // 3. Unmatched `rank_pattern` / `alpha_pattern` keys MUST be refused on Qwen3.8 too.
    let q38_geom = QwenAdapterGeometry::from_json_value(&synthetic_qwen38_27b_config()).unwrap();
    let mut q38_bad_rank = qwen38_all_targets_lora(8, 16.0, false);
    q38_bad_rank
        .rank_pattern
        .insert("layers.999.self_attn.q_proj".to_string(), 4);
    assert!(matches!(
        QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &q38_bad_rank, &q38_geom),
        Err(QwenTrainingError::Contract(_))
    ));
    let mut q38_bad_alpha = qwen38_all_targets_lora(8, 16.0, false);
    q38_bad_alpha
        .alpha_pattern
        .insert("layers.999.mlp.down_proj".to_string(), 32.0);
    assert!(matches!(
        QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &q38_bad_alpha, &q38_geom),
        Err(QwenTrainingError::Contract(_))
    ));

    // 4. Qwen4 PEFT 0.22 regex pattern (`layers\.[0-3]\.self_attn\.q_proj`) MUST resolve
    //    identically in `QwenLoraTargetPlan` AND in `write_peft_adapter` round-trip!
    let mut regex_lora = qwen4_all_targets_lora(4, 8.0, false);
    regex_lora
        .rank_pattern
        .insert(r"layers\.[0-3]\.self_attn\.q_proj".to_string(), 2);
    regex_lora
        .alpha_pattern
        .insert(r"layers\.[0-3]\.self_attn\.q_proj".to_string(), 6.0);
    let regex_job = make_job_spec(q4_base, regex_lora.clone(), 64, 1u64 << 30);
    let plan = QwenLoraTargetPlan::from_job_spec(&regex_job, &q4_geom)
        .expect("valid Qwen4 regex rank_pattern/alpha_pattern must resolve");

    let l3_q = plan
        .entries()
        .iter()
        .find(|e| e.layer == 3 && e.projection == QwenLoraProjection::SelfAttnQProj)
        .expect("layer 3 q_proj");
    assert_eq!(l3_q.rank, 2);
    assert!((l3_q.alpha - 6.0).abs() < 1e-12);
    assert!((l3_q.scale - 3.0).abs() < 1e-6);

    let l7_q = plan
        .entries()
        .iter()
        .find(|e| e.layer == 7 && e.projection == QwenLoraProjection::SelfAttnQProj)
        .expect("layer 7 q_proj");
    assert_eq!(l7_q.rank, 4);
    assert!((l7_q.alpha - 8.0).abs() < 1e-12);
    assert!((l7_q.scale - 2.0).abs() < 1e-6);

    // Round-trip through `write_peft_adapter` (which validates every tensor rank & shape against
    // `PeftLoraConfig::parse_for_family` + `resolve_rank_for`) and verify exported safetensors!
    on_cpu(|| {
        let params = plan.init_params(Dtype::Float32).expect("init regex params");
        let payloads = plan
            .export_peft_payloads(&params, SafetensorsDType::F32)
            .expect("export regex payloads");
        let tmp = tempfile::tempdir().expect("tempdir");
        let peft_dir = tmp.path().join("q4_regex_peft");
        let receipt = write_peft_adapter(
            &peft_dir,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen4Moe,
                base_model_name_or_path: "sceneworks-proof/tiny-qwen4".to_string(),
                base_revision: None,
                lora: regex_lora,
            },
            &q4_geom,
            &payloads,
        )
        .expect("write_peft_adapter must agree 100% with QwenLoraTargetPlan regex resolution");
        let validated = validate_exported_peft_dir(
            &peft_dir,
            &plan,
            &receipt.adapter_digest,
            SafetensorsDType::F32,
        );
        let exported_l3 = validated
            .projections
            .iter()
            .find(|p| p.layer == 3 && p.projection == QwenLoraProjection::SelfAttnQProj)
            .expect("exported layer 3 q_proj");
        assert_eq!(exported_l3.rank, 2);
        assert!((exported_l3.lora_alpha - 6.0).abs() < 1e-12);
    });
}

#[test]
fn session_refuses_headless_model_and_ignores_thread_local_compute_dtype() {
    on_cpu(|| {
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(qwen38_micro_reference_path()).unwrap())
                .unwrap();
        let cfg_val = &doc["config"];
        let mut base_map = HashMap::new();
        for (k, v) in doc["base_weights"].as_object().unwrap() {
            let (vals, sh) = flatten_json_f32(v);
            base_map.insert(k.clone(), Array::from_slice(&vals, &sh));
        }
        let weights = Weights::from_map(base_map);
        let cfg_bytes = serde_json::to_vec(cfg_val).unwrap();
        let base_spec = TrainingBaseSpec {
            family: TrainingBaseFamily::Qwen38Dense,
            repo_id: "sceneworks-micro/Qwen3.8-micro".to_string(),
            revision: "micro-ref-1".to_string(),
            config_sha256: core_llm::training::sha256_bytes_hex(&cfg_bytes),
            build_dtype: "bf16".to_string(),
            proof_base: true,
        };
        let job_spec = make_job_spec(
            base_spec,
            qwen38_all_targets_lora(2, 4.0, false),
            64,
            1u64 << 30,
        );

        // 1. Headless model (`lm_head == None`) MUST be refused by both production and proof ctors.
        let headless = with_compute_dtype(Dtype::Bfloat16, || {
            let cfg = Qwen35Config::from_json(cfg_val).unwrap();
            Qwen35Model::from_weights_headless(&weights, "model", cfg).unwrap()
        });
        assert!(headless.lm_head.is_none());
        assert!(matches!(
            QwenTrainingSession::new(&headless, &job_spec, QwenDifferentiableOptions::default()),
            Err(QwenTrainingError::Unsupported { .. })
        ));
        assert!(matches!(
            QwenTrainingSession::new_for_reference_proof(
                &headless,
                &job_spec,
                QwenDifferentiableOptions::default()
            ),
            Err(QwenTrainingError::Unsupported { .. })
        ));

        // 2. Dense F32 model MUST be refused by production `new()` even under BF16 thread-local
        //    `compute_dtype`, and proof ctor MUST inspect `base_dtype() == Dtype::Float32`.
        let f32_model = with_compute_dtype(Dtype::Float32, || {
            let cfg = Qwen35Config::from_json(cfg_val).unwrap();
            Qwen35Model::build_lazy(&weights, "model", cfg, None).unwrap()
        });
        with_compute_dtype(Dtype::Bfloat16, || {
            assert!(matches!(
                QwenTrainingSession::new(
                    &f32_model,
                    &job_spec,
                    QwenDifferentiableOptions::default()
                ),
                Err(QwenTrainingError::NonBf16BaseRefused { .. })
            ));
            let proof_session = QwenTrainingSession::new_for_reference_proof(
                &f32_model,
                &job_spec,
                QwenDifferentiableOptions::default(),
            )
            .expect("proof session must accept F32 model under BF16 thread-local compute_dtype");
            assert_eq!(proof_session.base_dtype(), Dtype::Float32);
        });

        // 3. Dense BF16 model MUST be accepted by production `new()` even under F32 thread-local
        //    `compute_dtype`, inspecting `base_dtype() == Dtype::Bfloat16`.
        let mut bf16_model = with_compute_dtype(Dtype::Bfloat16, || {
            let cfg = Qwen35Config::from_json(cfg_val).unwrap();
            Qwen35Model::build_lazy(&weights, "model", cfg, None).unwrap()
        });
        with_compute_dtype(Dtype::Float32, || {
            let prod_session = QwenTrainingSession::new(
                &bf16_model,
                &job_spec,
                QwenDifferentiableOptions::default(),
            )
            .expect(
                "production session must accept BF16 model under F32 thread-local compute_dtype",
            );
            assert_eq!(prod_session.base_dtype(), Dtype::Bfloat16);
        });

        // 4. Non-BF16 `lm_head` on an otherwise-BF16 model MUST be refused.
        let vocab = bf16_model.cfg.vocab_size;
        let hidden = bf16_model.cfg.hidden_size;
        bf16_model.lm_head =
            Some(Projection::load(Array::zeros::<f32>(&[vocab, hidden]).unwrap(), None).unwrap());
        assert!(matches!(
            QwenTrainingSession::new(&bf16_model, &job_spec, QwenDifferentiableOptions::default()),
            Err(QwenTrainingError::NonBf16BaseRefused { .. })
        ));
    });
}

#[test]
fn activation_estimator_reflects_attention_sparsity_batch_and_gdn_vjp_scaling() {
    // 1. Batch-size linear scaling & quadratic dense full-attention scaling.
    let mut dense_attn_geom =
        QwenAdapterGeometry::from_json_value(&synthetic_qwen38_27b_config()).unwrap();
    dense_attn_geom.layer_types =
        vec![QwenLayerKind::FullAttention; dense_attn_geom.num_hidden_layers];

    let act_b1 = estimate_checkpointed_activation_bytes(&dense_attn_geom, None, 1, 1024).unwrap();
    let act_b2 = estimate_checkpointed_activation_bytes(&dense_attn_geom, None, 2, 1024).unwrap();
    assert_eq!(
        act_b2,
        act_b1 * 2,
        "activation estimate must scale linearly with batch size B"
    );

    let act_1024 = estimate_checkpointed_activation_bytes(&dense_attn_geom, None, 1, 1024).unwrap();
    let act_2048 = estimate_checkpointed_activation_bytes(&dense_attn_geom, None, 1, 2048).unwrap();
    let act_4096 = estimate_checkpointed_activation_bytes(&dense_attn_geom, None, 1, 4096).unwrap();
    let delta_1k_to_2k = act_2048 - act_1024;
    let delta_2k_to_4k = act_4096 - act_2048;
    // Eliminating the linear terms leaves the exact quadratic attention score/softmax/VJP term:
    // (f(4096) - f(2048)) - 2 * (f(2048) - f(1024)) == 6 * (B * H * 8) * 1024^2.
    let expected_quad_excess = 6 * (dense_attn_geom.num_attention_heads as u64) * 8 * 1024 * 1024;
    assert_eq!(
        delta_2k_to_4k - 2 * delta_1k_to_2k,
        expected_quad_excess,
        "dense full-attention activation estimate must include exact quadratic B*H*S^2*8 VJP term"
    );

    // 2. Qwen4 sparse-capped attention scales linearly O(S) above sparse_limit (NOT quadratic S^2).
    let mut q4_cfg_val = synthetic_qwen4_35b_config();
    q4_cfg_val["text_config"]["indexer_budget"] = json!(128);
    q4_cfg_val["text_config"]["indexer_compress_ratio"] = json!(4);
    let q4_moe = Qwen4Moe::from_config(&q4_cfg_val).unwrap().unwrap();
    let mut q4_attn_geom = QwenAdapterGeometry::from_json_value(&q4_cfg_val).unwrap();
    q4_attn_geom.layer_types = vec![QwenLayerKind::FullAttention; q4_attn_geom.num_hidden_layers];

    // Sparse limit = (128/4 + 1) * 4 - 1 = 131. Above 131, both score VJP and sparse K/V gather
    // scale linearly in S (and tail logits are capped at DEFAULT_TAIL_CHUNK_TOKENS = 128).
    let q4_512 =
        estimate_checkpointed_activation_bytes(&q4_attn_geom, Some(&q4_moe), 1, 512).unwrap();
    let q4_1024 =
        estimate_checkpointed_activation_bytes(&q4_attn_geom, Some(&q4_moe), 1, 1024).unwrap();
    let q4_2048 =
        estimate_checkpointed_activation_bytes(&q4_attn_geom, Some(&q4_moe), 1, 2048).unwrap();
    let q4_delta_1 = q4_1024 - q4_512;
    let q4_delta_2 = q4_2048 - q4_1024;
    assert_eq!(
        q4_delta_2,
        q4_delta_1 * 2,
        "Qwen4 sparse attention activation estimate must scale strictly linearly above sparse_limit"
    );
    // At S = 8192, dense attention on the exact same geometry must exceed Qwen4 sparse attention.
    let q4_sparse_8k =
        estimate_checkpointed_activation_bytes(&q4_attn_geom, Some(&q4_moe), 1, 8192).unwrap();
    let q4_dense_8k = estimate_checkpointed_activation_bytes(&q4_attn_geom, None, 1, 8192).unwrap();
    assert!(
        q4_sparse_8k < q4_dense_8k,
        "Qwen4 sparse attention at S=8192 ({q4_sparse_8k}) must cost less than dense attention ({q4_dense_8k})"
    );

    // 3. Sequence-length-dependent GDN VJP working-set scaling:
    //    `ops_recurrence` for S < 64 vs `gated_delta_chunked` for S >= 64.
    let mut gdn_only_geom =
        QwenAdapterGeometry::from_json_value(&synthetic_qwen38_27b_config()).unwrap();
    gdn_only_geom.layer_types =
        vec![QwenLayerKind::LinearAttention; gdn_only_geom.num_hidden_layers];

    // Below CHUNKED_PREFILL_MIN_TOKENS (64): per-step F32 state tape scales linearly with S.
    let gdn_16 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 16).unwrap();
    let gdn_32 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 32).unwrap();
    let gdn_48 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 48).unwrap();
    assert_eq!(
        gdn_32 - gdn_16,
        gdn_48 - gdn_32,
        "ops_recurrence GDN VJP working set must grow linearly with S for S < 64"
    );
    let gdn_state_bytes = (gdn_only_geom.linear_num_value_heads as u64)
        * (gdn_only_geom.linear_value_head_dim as u64)
        * (gdn_only_geom.linear_key_head_dim as u64)
        * 4;
    assert!(
        gdn_32 - gdn_16 > 16 * gdn_state_bytes * 2,
        "ops_recurrence increment for +16 tokens must include 16 * 2 * gdn_state_bytes"
    );

    // At S = 64 (`gated_delta_chunked` 1 chunk) vs S = 63 (`ops_recurrence` 63 states):
    let gdn_63 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 63).unwrap();
    let gdn_64 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 64).unwrap();
    let gdn_72 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 72).unwrap();
    let gdn_128 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 128).unwrap();
    let gdn_192 = estimate_checkpointed_activation_bytes(&gdn_only_geom, None, 1, 192).unwrap();
    assert!(
        gdn_64 < gdn_63,
        "gated_delta_chunked (1 chunk at S=64: {gdn_64}) must use less GDN VJP state than ops_recurrence (63 steps at S=63: {gdn_63})"
    );
    assert!(
        gdn_72 > gdn_64,
        "S=72 (2 padded chunks) must price strictly more GDN VJP working set than S=64 (1 chunk)"
    );
    assert!(
        gdn_192 > gdn_128 && gdn_128 > gdn_64,
        "chunked GDN VJP working set must increase monotonically with chunk count"
    );
}

#[test]
fn batch_validation_refuses_invalid_shapes_tokens_and_empty_masks() {
    // Empty batch.
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![],
            target_ids: vec![],
            loss_mask: vec![],
        }
        .validate(100, 64),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));

    // Empty loss mask (all zeros) -> EmptyLossMask.
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![vec![1, 2, 3]],
            target_ids: vec![vec![2, 3, 4]],
            loss_mask: vec![vec![0.0, 0.0, 0.0]],
        }
        .validate(100, 64),
        Err(QwenTrainingError::EmptyLossMask)
    ));

    // Negative or NaN loss mask -> InvalidBatch.
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![vec![1, 2]],
            target_ids: vec![vec![2, 3]],
            loss_mask: vec![vec![-1.0, 1.0]],
        }
        .validate(100, 64),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![vec![1, 2]],
            target_ids: vec![vec![2, 3]],
            loss_mask: vec![vec![f32::NAN, 1.0]],
        }
        .validate(100, 64),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));

    // Sequence longer than max_seq_len -> InvalidBatch.
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![vec![1, 2, 3, 4, 5]],
            target_ids: vec![vec![2, 3, 4, 5, 6]],
            loss_mask: vec![vec![1.0; 5]],
        }
        .validate(100, 4),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));

    // Ragged batch -> InvalidBatch.
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![vec![1, 2], vec![1, 2, 3]],
            target_ids: vec![vec![2, 3], vec![2, 3, 4]],
            loss_mask: vec![vec![1.0, 1.0], vec![1.0, 1.0, 1.0]],
        }
        .validate(100, 64),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));

    // Out-of-vocab supervised target -> InvalidBatch, whereas masked-out -100 target is accepted.
    assert!(matches!(
        QwenTrainingBatch {
            input_ids: vec![vec![1, 2]],
            target_ids: vec![vec![2, 100]],
            loss_mask: vec![vec![1.0, 1.0]],
        }
        .validate(100, 64),
        Err(QwenTrainingError::InvalidBatch { .. })
    ));
    let ok = QwenTrainingBatch {
        input_ids: vec![vec![1, 2, 3]],
        target_ids: vec![vec![-100, 3, 4]],
        loss_mask: vec![vec![0.0, 1.0, 1.0]],
    }
    .validate(100, 64)
    .expect("masked -100 target must be accepted");
    assert_eq!(ok.mask_weight_sum, 2.0);
}

fn validate_exported_peft_dir(
    peft_dir: &Path,
    plan: &QwenLoraTargetPlan,
    expected_digest: &str,
    expected_dtype: SafetensorsDType,
) -> ValidatedLlmAdapter {
    let config_path = peft_dir.join("adapter_config.json");
    let weights_path = peft_dir.join("adapter_model.safetensors");
    let config_bytes = std::fs::read(&config_path).expect("read adapter_config.json");
    let weights_bytes = std::fs::read(&weights_path).expect("read adapter_model.safetensors");
    let config_sha256 = core_llm::training::sha256_bytes_hex(&config_bytes);
    let weights_sha256 = core_llm::training::sha256_bytes_hex(&weights_bytes);
    let adapter_digest = canonical_adapter_digest(&config_sha256, &weights_sha256).unwrap();
    assert_eq!(adapter_digest, expected_digest, "adapter digest mismatch");
    let header = inspect_safetensors_header(&weights_path).expect("inspect safetensors header");
    assert_eq!(header.tensors.len(), plan.entries().len() * 2);

    let mut projections = Vec::with_capacity(plan.entries().len());
    for entry in plan.entries() {
        let a_meta = header
            .tensors
            .get(entry.lora_a_key.as_ref())
            .expect("lora_A in exported safetensors");
        let b_meta = header
            .tensors
            .get(entry.lora_b_key.as_ref())
            .expect("lora_B in exported safetensors");
        assert_eq!(a_meta.dtype, expected_dtype);
        assert_eq!(b_meta.dtype, expected_dtype);
        assert_eq!(a_meta.shape, vec![entry.packed_rank, entry.in_features]);
        assert_eq!(b_meta.shape, vec![entry.out_features, entry.packed_rank]);
        projections.push(ResolvedLoraProjection {
            layer: entry.layer,
            projection: entry.projection,
            lora_a_key: entry.lora_a_key.to_string(),
            lora_b_key: entry.lora_b_key.to_string(),
            dtype: expected_dtype,
            rank: entry.rank,
            lora_alpha: entry.alpha,
            scale: f64::from(entry.scale),
            in_features: entry.in_features,
            out_features: entry.out_features,
        });
    }
    let mapped_bytes = header.tensors.values().map(|t| t.payload_bytes()).sum();
    ValidatedLlmAdapter {
        identity: AdapterIdentity {
            adapter_digest,
            config_sha256,
            weights_sha256,
            base_config_sha256: DUMMY_SHA.to_string(),
            base_model_name_or_path: "sceneworks-proof/tiny-qwen4".to_string(),
            peft_type: "LORA".to_string(),
            default_rank: plan.entries()[0].rank,
            default_lora_alpha: plan.entries()[0].alpha,
            use_rslora: false,
            default_scale: f64::from(plan.entries()[0].scale),
            target_modules: projections
                .iter()
                .map(|p| p.projection.peft_suffix().to_string())
                .collect(),
            mapped_projection_count: projections.len(),
            tensor_count: projections.len() * 2,
            adapter_weight_bytes: mapped_bytes,
        },
        config_path,
        weights_path,
        geometry: plan.geometry.clone(),
        projections,
    }
}

#[test]
fn peft_export_round_trips_through_core_llm_writer_and_serving_validator() {
    on_cpu(|| {
        let dir = tiny_qwen4_dir();
        let cfg_val: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let geom = QwenAdapterGeometry::from_json_value(&cfg_val).unwrap();
        let lora = qwen4_all_targets_lora(4, 8.0, false);
        let plan = QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen4Moe, &lora, &geom).unwrap();
        let params = plan.init_params(Dtype::Float32).unwrap();
        let payloads = plan
            .export_peft_payloads(&params, SafetensorsDType::BF16)
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let out_dir = tmp.path().join("exported_qwen4_peft");
        let receipt = write_peft_adapter(
            &out_dir,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen4Moe,
                base_model_name_or_path: "Qwen/Qwen4-35B-A3B".to_string(),
                base_revision: None,
                lora,
            },
            &geom,
            &payloads,
        )
        .expect("write_peft_adapter must accept exported Qwen4 payloads");

        // Directory must contain ONLY adapter_config.json and adapter_model.safetensors.
        let mut filenames: Vec<String> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        filenames.sort();
        assert_eq!(
            filenames,
            vec!["adapter_config.json", "adapter_model.safetensors"]
        );

        let validated = validate_exported_peft_dir(
            &out_dir,
            &plan,
            &receipt.adapter_digest,
            SafetensorsDType::BF16,
        );
        assert_eq!(validated.projections.len(), 78);
    });
}

#[test]
fn masked_cross_entropy_loss_matches_f64_reference_math() {
    on_cpu(|| {
        let logits_vals: Vec<f32> = (0..(2 * 4 * 7))
            .map(|i| ((i as f32) * 0.37 - 1.5).sin() * 2.3)
            .collect();
        let logits = Array::from_slice(&logits_vals, &[2, 4, 7]);
        let target_rows = vec![vec![-100, 3, 0, 6], vec![2, -100, 5, 1]];
        let safe_targets = vec![0, 3, 0, 6, 2, 0, 5, 1];
        let mask_rows = vec![vec![0.0, 1.0, 2.0, 0.5], vec![1.0, 0.0, 1.5, 1.0]];
        let flat_mask: Vec<f32> = mask_rows.iter().flatten().copied().collect();

        let loss = masked_cross_entropy_loss(
            &logits,
            &Array::from_slice(&safe_targets, &[2, 4]),
            &Array::from_slice(&flat_mask, &[2, 4]),
        )
        .unwrap();
        MlxExecPolicy::new().materialize(&loss).unwrap();
        let got = f64::from(loss.item::<f32>());
        let expected =
            f64_masked_cross_entropy_reference(&logits_vals, 2, 4, 7, &target_rows, &mask_rows);
        assert!(
            (got - expected).abs() < 1e-6,
            "masked CE mismatch: got {got}, expected {expected}"
        );
    });
}

// -------------------------------------------------------------------------------------------------
// Finite-difference & reference helpers for registered model-inference proofs
// -------------------------------------------------------------------------------------------------

/// Populate deterministic non-zero LoRA parameters (both `lora_A` AND `lora_B` non-zero!) so
/// gradients into BOTH `lora_A` and `lora_B` are strictly non-trivial for numerical oracle checks.
fn init_nonzero_lora_params(plan: &QwenLoraTargetPlan, seed: u64, scale_b: f32) -> QwenLoraParams {
    let mut rng = SplitMix64::new(seed);
    let mut params = HashMap::with_capacity(plan.entries().len() * 2);
    for entry in plan.entries() {
        let a_len = entry.packed_rank * entry.in_features;
        let b_len = entry.out_features * entry.packed_rank;
        let a_bound = (0.5f64 / (entry.in_features.max(1) as f64)).sqrt() as f32;
        let b_bound = scale_b * (0.5f64 / (entry.packed_rank.max(1) as f64)).sqrt() as f32;
        let a_vals: Vec<f32> = (0..a_len).map(|_| rng.uniform_signed() * a_bound).collect();
        let b_vals: Vec<f32> = (0..b_len).map(|_| rng.uniform_signed() * b_bound).collect();
        params.insert(
            Rc::clone(&entry.lora_a_key),
            Array::from_slice(&a_vals, &entry.lora_a_shape()),
        );
        params.insert(
            Rc::clone(&entry.lora_b_key),
            Array::from_slice(&b_vals, &entry.lora_b_shape()),
        );
    }
    MlxExecPolicy::new()
        .materialize_all(params.values())
        .unwrap();
    params
}

/// Independent central finite-difference f64 directional-derivative oracle over EVERY LoRA tensor
/// in `plan`: for each tensor `key`, samples a unit direction `d` spanning every element of the
/// tensor and checks `dot(grad[key], d)` against `(L(θ + eps*d) - L(θ - eps*d)) / (2*eps)`.
///
/// For models with piecewise-smooth discrete selections (MoE top-k routing and Qwen4 sparse
/// attention group selection), a wide `eps` can cross a discrete selection boundary between
/// `-eps` and `+eps`; `eps_schedule` halves `eps` only when a coarser step crosses such a
/// boundary (never masking an analytic gradient bug, which diverges at every `eps`).
#[allow(clippy::too_many_arguments)]
fn assert_central_fd_oracle_every_tensor(
    session: &QwenTrainingSession<'_>,
    batch: &QwenTrainingBatch,
    params: &QwenLoraParams,
    grads: &QwenLoraParams,
    eps_schedule: &[f32],
    abs_tol: f64,
    rel_tol: f64,
    require_nonzero_count: usize,
) {
    let mut rng = SplitMix64::new(0xfeed_face_cafe_babe);
    let mut keys: Vec<&Rc<str>> = params.keys().collect();
    keys.sort();
    let mut nonzero_tensors = 0usize;
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut refined_count = 0usize;
    let vocab = session.model.cfg.vocab_size as usize;
    let b_len = batch.input_ids.len();
    let s_len = batch.input_ids[0].len();

    for key in &keys {
        let base_arr = &params[*key];
        let grad_arr = &grads[*key];
        assert_eq!(
            grad_arr.shape(),
            base_arr.shape(),
            "grad shape mismatch for `{key}`"
        );
        let grad_vals = to_f32_host(grad_arr).unwrap();
        assert!(
            grad_vals.iter().all(|v| v.is_finite()),
            "non-finite gradient in `{key}`"
        );
        let grad_norm_sq: f64 = grad_vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if grad_norm_sq > 0.0 {
            nonzero_tensors += 1;
        }

        // Build deterministic unit direction `d` across every element of this tensor.
        let n = grad_vals.len();
        let mut dir: Vec<f32> = (0..n).map(|_| rng.uniform_signed()).collect();
        let norm = dir
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        for v in &mut dir {
            *v = (f64::from(*v) / norm) as f32;
        }
        let analytic_dd: f64 = grad_vals
            .iter()
            .zip(dir.iter())
            .map(|(&g, &d)| f64::from(g) * f64::from(d))
            .sum();

        let base_vals = to_f32_host(base_arr).unwrap();
        let mut best: Option<(f32, f64, f64, f64)> = None;
        let mut passed = false;

        for (step_idx, &eps) in eps_schedule.iter().enumerate() {
            let plus_vals: Vec<f32> = base_vals
                .iter()
                .zip(dir.iter())
                .map(|(&b, &d)| b + eps * d)
                .collect();
            let minus_vals: Vec<f32> = base_vals
                .iter()
                .zip(dir.iter())
                .map(|(&b, &d)| b - eps * d)
                .collect();

            let mut p_plus = params.clone();
            p_plus.insert(
                Rc::clone(key),
                Array::from_slice(&plus_vals, base_arr.shape()),
            );
            let mut p_minus = params.clone();
            p_minus.insert(
                Rc::clone(key),
                Array::from_slice(&minus_vals, base_arr.shape()),
            );

            let logits_plus =
                to_f32_host(&session.forward_logits(batch, &p_plus).unwrap()).unwrap();
            let logits_minus =
                to_f32_host(&session.forward_logits(batch, &p_minus).unwrap()).unwrap();
            let l_plus = f64_masked_cross_entropy_reference(
                &logits_plus,
                b_len,
                s_len,
                vocab,
                &batch.target_ids,
                &batch.loss_mask,
            );
            let l_minus = f64_masked_cross_entropy_reference(
                &logits_minus,
                b_len,
                s_len,
                vocab,
                &batch.target_ids,
                &batch.loss_mask,
            );
            let fd_dd = (l_plus - l_minus) / (2.0 * f64::from(eps));

            let abs_err = (analytic_dd - fd_dd).abs();
            let denom = analytic_dd.abs().max(fd_dd.abs()).max(1e-8);
            let rel_err = abs_err / denom;
            if best.is_none_or(|(_, _, b_abs, _)| abs_err < b_abs) {
                best = Some((eps, fd_dd, abs_err, rel_err));
            }
            if abs_err <= abs_tol || rel_err <= rel_tol {
                if step_idx > 0 {
                    refined_count += 1;
                }
                max_abs_err = max_abs_err.max(abs_err);
                if analytic_dd.abs().max(fd_dd.abs()) > abs_tol {
                    max_rel_err = max_rel_err.max(rel_err);
                }
                passed = true;
                break;
            }
        }
        if !passed {
            let (eps, fd_dd, abs_err, rel_err) = best.expect("non-empty eps_schedule");
            panic!(
                "central FD gradient oracle mismatch on `{key}` (best eps={eps:.2e}): analytic={analytic_dd:.8e}, fd={fd_dd:.8e}, abs_err={abs_err:.3e}, rel_err={rel_err:.3e}"
            );
        }
    }
    assert!(
        nonzero_tensors >= require_nonzero_count,
        "expected at least {require_nonzero_count} tensors with non-zero gradients, got {nonzero_tensors}/{}",
        keys.len()
    );
    eprintln!(
        "[central-fd-oracle] verified {} LoRA tensors ({nonzero_tensors} non-zero, {refined_count} step-refined past discrete boundary): max_abs_err={max_abs_err:.3e}, max_rel_err={max_rel_err:.3e}",
        keys.len()
    );
}

fn assert_grad_maps_close(a: &QwenLoraParams, b: &QwenLoraParams, tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: grad map length mismatch");
    let mut keys: Vec<&Rc<str>> = a.keys().collect();
    keys.sort();
    for key in keys {
        let va = to_f32_host(&a[key]).unwrap();
        let vb = to_f32_host(&b[key]).unwrap();
        assert_eq!(va.len(), vb.len(), "{label}: `{key}` len mismatch");
        let max_diff = va
            .iter()
            .zip(vb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= tol,
            "{label}: `{key}` max_diff={max_diff:.3e} exceeds tol={tol:.3e}"
        );
    }
}

fn flatten_json_f32(value: &Value) -> (Vec<f32>, Vec<i32>) {
    match value {
        Value::Array(items) => {
            if items.is_empty() {
                return (Vec::new(), vec![0]);
            }
            if items[0].is_number() {
                let vals: Vec<f32> = items
                    .iter()
                    .map(|v| v.as_f64().expect("numeric element") as f32)
                    .collect();
                let n = vals.len() as i32;
                (vals, vec![n])
            } else {
                let mut flat = Vec::new();
                let mut inner = None;
                for row in items {
                    let (sub, sh) = flatten_json_f32(row);
                    if let Some(exp) = &inner {
                        assert_eq!(&sh, exp);
                    } else {
                        inner = Some(sh);
                    }
                    flat.extend(sub);
                }
                let mut full = vec![items.len() as i32];
                full.extend(inner.unwrap_or_default());
                (flat, full)
            }
        }
        other => panic!("expected JSON array tensor, got {other}"),
    }
}

// -------------------------------------------------------------------------------------------------
// Registered model-inference proofs (`#[ignore = "model inference; explicit model-proof workflow"]`)
// -------------------------------------------------------------------------------------------------

/// AC1 + AC2: Tiny Qwen4 differentiable forward, masked CE loss, checkpointed vs whole-graph
/// backward, and central finite-difference f64 gradient oracle BELOW the sparse attention limit
/// (`S = 12 < dense = 15`), plus BF16 base step and non-BF16 / quantized session refusal checks.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_tiny_differentiable_parity_below_sparse_limit_mlx() {
    on_cpu(|| {
        let dir = tiny_qwen4_dir();
        let cfg_val: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let base_spec = proof_base_from_dir(TrainingBaseFamily::Qwen4Moe, &dir);
        let job_spec = make_job_spec(
            base_spec,
            qwen4_all_targets_lora(4, 8.0, false),
            128,
            1u64 << 30,
        );

        // 1. Exact numerical reference parity in Float32 (S = 12, below sparse limit).
        with_compute_dtype(Dtype::Float32, || {
            let weights = Weights::from_lookup_dir(&dir).unwrap();
            let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
            let model = Qwen35Model::build_lazy(&weights, QWEN4_PREFIX, cfg, None).unwrap();

            // Production constructor MUST refuse non-BF16 (F32) base!
            assert!(
                matches!(
                    QwenTrainingSession::new(
                        &model,
                        &job_spec,
                        QwenDifferentiableOptions::default()
                    ),
                    Err(QwenTrainingError::NonBf16BaseRefused { .. })
                ),
                "QwenTrainingSession::new must enforce bf16-base-only"
            );

            let session_ckpt = QwenTrainingSession::new_for_reference_proof(
                &model,
                &job_spec,
                QwenDifferentiableOptions {
                    gradient_checkpointing: true,
                    tail_chunk_tokens: 4,
                },
            )
            .unwrap();
            let session_whole = QwenTrainingSession::new_for_reference_proof(
                &model,
                &job_spec,
                QwenDifferentiableOptions {
                    gradient_checkpointing: false,
                    tail_chunk_tokens: 0,
                },
            )
            .unwrap();

            let digest_before = session_ckpt.frozen_base_digest().unwrap();

            // Use the exact 12-token sequence from tiny_reference.safetensors (below sparse limit).
            let reference = qwen4_tests::Reference::open();
            let ref_ids = reference.ids("text.input_ids");
            assert_eq!(
                ref_ids.len(),
                12,
                "tiny Qwen4 reference text prompt is 12 tokens"
            );
            let ref_logits = reference.floats("text.logits");

            // (a) Zero-LoRA forward matches exact HF Transformers reference logits!
            let zero_params = session_ckpt.init_params(Dtype::Float32).unwrap();
            let full_batch = QwenTrainingBatch {
                input_ids: vec![ref_ids.clone()],
                target_ids: vec![ref_ids
                    .iter()
                    .skip(1)
                    .copied()
                    .chain(std::iter::once(ref_ids[0]))
                    .collect()],
                loss_mask: vec![vec![
                    0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
                ]],
            };
            let zero_logits = to_f32_host(
                &session_ckpt
                    .forward_logits(&full_batch, &zero_params)
                    .unwrap(),
            )
            .unwrap();
            let max_ref_diff = zero_logits
                .iter()
                .zip(ref_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_ref_diff <= qwen4_tests::TOLERANCE,
                "zero-LoRA differentiable forward disagrees with HF tiny reference: max_diff={max_ref_diff:.3e}"
            );

            // (b) Non-zero LoRA (both A and B non-zero) forward matches serving PEFT adapter!
            let params = init_nonzero_lora_params(session_ckpt.plan(), 9001, 0.15);
            let diff_logits =
                to_f32_host(&session_ckpt.forward_logits(&full_batch, &params).unwrap()).unwrap();

            // Export our LoRA params via core_llm::training::write_peft_adapter and serve through
            // Qwen35Model::apply_qwen_lora_adapter to prove 100% serving-vs-training forward identity!
            let tmp = tempfile::tempdir().unwrap();
            let peft_dir = tmp.path().join("q4_below_sparse_peft");
            let payloads = session_ckpt
                .export_peft_payloads(&params, SafetensorsDType::F32)
                .unwrap();
            let receipt = write_peft_adapter(
                &peft_dir,
                &PeftExportConfig {
                    base_family: TrainingBaseFamily::Qwen4Moe,
                    base_model_name_or_path: "sceneworks-proof/tiny-qwen4".to_string(),
                    base_revision: None,
                    lora: job_spec.lora.clone(),
                },
                &session_ckpt.plan().geometry,
                &payloads,
            )
            .unwrap();
            let validated = validate_exported_peft_dir(
                &peft_dir,
                session_ckpt.plan(),
                &receipt.adapter_digest,
                SafetensorsDType::F32,
            );
            let mut serve_model = Qwen35Model::build_lazy(
                &weights,
                QWEN4_PREFIX,
                Qwen35Config::from_json(&cfg_val).unwrap(),
                None,
            )
            .unwrap();
            let adapter_weights = Weights::from_file(&validated.weights_path).unwrap();
            let _ = serve_model
                .apply_qwen_lora_adapter(&validated, &adapter_weights)
                .unwrap();
            let mut cache = serve_model.new_cache();
            let serve_logits = host(
                &serve_model
                    .forward(&input_ids(&ref_ids), &mut cache, 0)
                    .unwrap(),
            );
            let max_serve_diff = diff_logits
                .iter()
                .zip(serve_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_serve_diff <= 1e-4,
                "differentiable vs serving PEFT logits mismatch (S=12): max_diff={max_serve_diff:.3e}"
            );

            // (c) Masked CE loss matches independent pure-Rust f64 calculation.
            let step_ckpt = session_ckpt.value_and_grad(&full_batch, &params).unwrap();
            let step_whole = session_whole.value_and_grad(&full_batch, &params).unwrap();
            let expected_loss = f64_masked_cross_entropy_reference(
                &diff_logits,
                1,
                ref_ids.len(),
                model.cfg.vocab_size as usize,
                &full_batch.target_ids,
                &full_batch.loss_mask,
            );
            assert!(
                (f64::from(step_ckpt.loss) - expected_loss).abs() <= 1e-5,
                "loss mismatch: got {}, expected {expected_loss}",
                step_ckpt.loss
            );
            assert!((step_ckpt.loss - step_whole.loss).abs() <= 1e-5);

            // (d) Checkpointed (per-layer fallible_vjp + chunked tail) == whole-graph gradients!
            assert_grad_maps_close(
                &step_ckpt.grads,
                &step_whole.grads,
                2e-5,
                "qwen4 S=12 checkpointed vs whole-graph",
            );

            // (e) Central finite-difference f64 oracle over EVERY LoRA parameter tensor (all 156 tensors)!
            assert_central_fd_oracle_every_tensor(
                &session_ckpt,
                &full_batch,
                &params,
                &step_ckpt.grads,
                &[4e-3, 1e-3, 2.5e-4, 6e-5],
                3e-4,
                1.5e-2,
                156,
            );

            // (f) Frozen base weights are bit-for-bit unchanged!
            let digest_after = session_ckpt.frozen_base_digest().unwrap();
            assert_eq!(
                digest_before, digest_after,
                "frozen base tensors mutated during differentiable step!"
            );
        });

        // 2. Native BF16 base test (`QwenTrainingSession::new` with bf16-only enforcement).
        with_compute_dtype(Dtype::Bfloat16, || {
            let weights = Weights::from_lookup_dir(&dir).unwrap();
            let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
            let bf16_model = Qwen35Model::build_lazy(&weights, QWEN4_PREFIX, cfg, None).unwrap();
            let session = QwenTrainingSession::new(
                &bf16_model,
                &job_spec,
                QwenDifferentiableOptions::default(),
            )
            .expect("bf16 tiny Qwen4 must be accepted by production QwenTrainingSession::new");
            let digest_before = session.frozen_base_digest().unwrap();
            let params = init_nonzero_lora_params(session.plan(), 77, 0.1);
            let batch = QwenTrainingBatch::from_causal_sequence(
                &[1, 5, 11, 19, 23, 31, 41, 53, 61, 71, 83, 97, 101],
                &[
                    false, false, true, true, true, true, true, true, true, true, true, true,
                ],
            )
            .unwrap();
            let step = session.value_and_grad(&batch, &params).unwrap();
            let gnorm = global_grad_norm(&step.grads).unwrap();
            assert!(step.loss.is_finite() && step.loss > 0.0);
            assert!(
                gnorm.is_finite() && gnorm > 0.0,
                "bf16 grad norm must be > 0, got {gnorm}"
            );
            assert_eq!(
                digest_before,
                session.frozen_base_digest().unwrap(),
                "bf16 frozen base mutated"
            );
        });

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen4_tiny_differentiable_parity_below_sparse_limit_mlx");
    });
}

/// AC1: Tiny Qwen4 differentiable forward, masked CE loss, checkpointed vs whole-graph backward,
/// and central finite-difference f64 gradient oracle ABOVE the sparse attention limit (`S = 64`,
/// exceeding `dense = 15` and `indexer_budget * indexer_compress_ratio = 48`, and exercising
/// sorted MoE expert dispatch `64 * 2 = 128 >= SORT_THRESHOLD`).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_tiny_differentiable_parity_above_sparse_limit_mlx() {
    on_cpu(|| {
        let dir = tiny_qwen4_dir();
        let cfg_val: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let base_spec = proof_base_from_dir(TrainingBaseFamily::Qwen4Moe, &dir);
        let job_spec = make_job_spec(
            base_spec,
            qwen4_all_targets_lora(4, 8.0, false),
            128,
            1u64 << 30,
        );

        with_compute_dtype(Dtype::Float32, || {
            let weights = Weights::from_lookup_dir(&dir).unwrap();
            let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
            let model = Qwen35Model::build_lazy(&weights, QWEN4_PREFIX, cfg, None).unwrap();

            let session_ckpt = QwenTrainingSession::new_for_reference_proof(
                &model,
                &job_spec,
                QwenDifferentiableOptions {
                    gradient_checkpointing: true,
                    tail_chunk_tokens: 16,
                },
            )
            .unwrap();
            let session_whole = QwenTrainingSession::new_for_reference_proof(
                &model,
                &job_spec,
                QwenDifferentiableOptions {
                    gradient_checkpointing: false,
                    tail_chunk_tokens: 0,
                },
            )
            .unwrap();

            let digest_before = session_ckpt.frozen_base_digest().unwrap();

            // Use the exact 64-token HF reference sequence from tiny_reference.safetensors
            // strictly above sparse limit (dense=15, indexer_budget * indexer_compress_ratio=48).
            let reference = qwen4_tests::Reference::open();
            let ref_ids = reference.ids("long.input_ids");
            let ref_logits = reference.floats("long.logits");
            let seq_len = ref_ids.len();
            assert_eq!(seq_len, 64, "tiny Qwen4 long reference is 64 tokens");
            let batch = QwenTrainingBatch {
                input_ids: vec![ref_ids.clone()],
                target_ids: vec![ref_ids
                    .iter()
                    .skip(1)
                    .copied()
                    .chain(std::iter::once(ref_ids[0]))
                    .collect()],
                loss_mask: vec![(0..seq_len)
                    .map(|i| {
                        if (20..60).contains(&i) {
                            1.0f32
                        } else {
                            0.0f32
                        }
                    })
                    .collect()],
            };

            // (a) Zero-LoRA forward matches BOTH independent HF Transformers reference (`long.logits`)
            // AND Qwen35Model::forward at S = 64 (above sparse limit!).
            let zero_params = session_ckpt.init_params(Dtype::Float32).unwrap();
            let diff_zero =
                to_f32_host(&session_ckpt.forward_logits(&batch, &zero_params).unwrap()).unwrap();
            let max_hf_diff = diff_zero
                .iter()
                .zip(ref_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_hf_diff <= qwen4_tests::TOLERANCE,
                "S=64 zero-LoRA differentiable forward disagrees with HF Transformers reference: max_diff={max_hf_diff:.3e}"
            );
            let mut ref_cache = model.new_cache();
            let ref_zero = host(
                &model
                    .forward(&input_ids(&batch.input_ids[0]), &mut ref_cache, 0)
                    .unwrap(),
            );
            let max_zero_diff = diff_zero
                .iter()
                .zip(ref_zero.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_zero_diff <= 1e-4,
                "S=64 zero-LoRA differentiable vs serving forward mismatch: max_diff={max_zero_diff:.3e}"
            );

            // (b) Non-zero LoRA across ALL 78 Qwen4 targets (156 tensors) matches serving PEFT!
            let params = init_nonzero_lora_params(session_ckpt.plan(), 202604, 0.12);
            let diff_logits =
                to_f32_host(&session_ckpt.forward_logits(&batch, &params).unwrap()).unwrap();

            let tmp = tempfile::tempdir().unwrap();
            let peft_dir = tmp.path().join("q4_above_sparse_peft");
            let payloads = session_ckpt
                .export_peft_payloads(&params, SafetensorsDType::F32)
                .unwrap();
            let receipt = write_peft_adapter(
                &peft_dir,
                &PeftExportConfig {
                    base_family: TrainingBaseFamily::Qwen4Moe,
                    base_model_name_or_path: "sceneworks-proof/tiny-qwen4".to_string(),
                    base_revision: None,
                    lora: job_spec.lora.clone(),
                },
                &session_ckpt.plan().geometry,
                &payloads,
            )
            .unwrap();
            let validated = validate_exported_peft_dir(
                &peft_dir,
                session_ckpt.plan(),
                &receipt.adapter_digest,
                SafetensorsDType::F32,
            );
            let mut serve_model = Qwen35Model::build_lazy(
                &weights,
                QWEN4_PREFIX,
                Qwen35Config::from_json(&cfg_val).unwrap(),
                None,
            )
            .unwrap();
            let adapter_weights = Weights::from_file(&validated.weights_path).unwrap();
            let _ = serve_model
                .apply_qwen_lora_adapter(&validated, &adapter_weights)
                .unwrap();
            let mut serve_cache = serve_model.new_cache();
            let serve_logits = host(
                &serve_model
                    .forward(&input_ids(&batch.input_ids[0]), &mut serve_cache, 0)
                    .unwrap(),
            );
            let max_serve_diff = diff_logits
                .iter()
                .zip(serve_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_serve_diff <= 2e-4,
                "S=64 non-zero LoRA differentiable vs serving PEFT mismatch: max_diff={max_serve_diff:.3e}"
            );

            // (c) Loss matches independent f64 reference, `gated_delta_chunked` actually executes at
            // S = 64 (`t >= CHUNKED_PREFILL_MIN_TOKENS`), checkpointed == whole-graph == `ops_recurrence`!
            let (step_ckpt_res, routes_ckpt) =
                crate::primitives::gated_delta::recording_routes(|| {
                    session_ckpt.value_and_grad(&batch, &params)
                });
            let step_ckpt = step_ckpt_res.unwrap();
            assert!(
                !routes_ckpt.is_empty()
                    && routes_ckpt
                        .iter()
                        .all(|r| *r == crate::primitives::gated_delta::Route::Chunked),
                "S=64 differentiable step must run gated_delta_chunked, saw routes={routes_ckpt:?}"
            );
            let (step_whole_res, routes_whole) =
                crate::primitives::gated_delta::recording_routes(|| {
                    session_whole.value_and_grad(&batch, &params)
                });
            let step_whole = step_whole_res.unwrap();
            assert!(
                !routes_whole.is_empty()
                    && routes_whole
                        .iter()
                        .all(|r| *r == crate::primitives::gated_delta::Route::Chunked),
                "S=64 whole-graph step must run gated_delta_chunked, saw routes={routes_whole:?}"
            );
            let (step_ops_res, routes_ops) =
                crate::primitives::gated_delta::with_ops_reference(|| {
                    crate::primitives::gated_delta::recording_routes(|| {
                        session_ckpt.value_and_grad(&batch, &params)
                    })
                });
            let step_ops = step_ops_res.unwrap();
            assert!(
                !routes_ops.is_empty()
                    && routes_ops
                        .iter()
                        .all(|r| *r == crate::primitives::gated_delta::Route::Ops),
                "ops_reference control must run Route::Ops, saw routes={routes_ops:?}"
            );
            let expected_loss = f64_masked_cross_entropy_reference(
                &diff_logits,
                1,
                seq_len,
                model.cfg.vocab_size as usize,
                &batch.target_ids,
                &batch.loss_mask,
            );
            assert!((f64::from(step_ckpt.loss) - expected_loss).abs() <= 1e-5);
            assert!((step_ckpt.loss - step_whole.loss).abs() <= 1e-5);
            assert!((step_ckpt.loss - step_ops.loss).abs() <= 1e-4);
            assert_grad_maps_close(
                &step_ckpt.grads,
                &step_whole.grads,
                5e-5,
                "qwen4 S=64 checkpointed vs whole-graph",
            );
            assert_grad_maps_close(
                &step_ckpt.grads,
                &step_ops.grads,
                2e-4,
                "qwen4 S=64 gated_delta_chunked vs ops_recurrence",
            );

            // (d) Central finite-difference f64 gradient oracle over EVERY LoRA tensor (all 156 tensors)!
            // Proves gradients flow cleanly through gated_delta_chunked at S=64, selected sparse
            // groups (layers 3 & 7 at S=64), sorted routed experts, shared experts, and residual streams!
            assert_central_fd_oracle_every_tensor(
                &session_ckpt,
                &batch,
                &params,
                &step_ckpt.grads,
                &[4e-3, 1e-3, 2.5e-4, 6e-5],
                3e-4,
                1.5e-2,
                156,
            );

            // (e) Non-multiple-of-64 multi-chunk length (S = 72 = 1 full 64-token chunk + 8-token
            // padded tail chunk): prove `gated_delta_chunked` composable backward matches
            // `ops_recurrence` across all 156 tensors AND passes the central FD f64 oracle!
            let seq_len_72 = 72usize;
            let ids_72: Vec<i32> = ref_ids
                .iter()
                .copied()
                .chain(ref_ids.iter().take(seq_len_72 - seq_len).copied())
                .collect();
            let batch_72 = QwenTrainingBatch {
                input_ids: vec![ids_72.clone()],
                target_ids: vec![ids_72
                    .iter()
                    .skip(1)
                    .copied()
                    .chain(std::iter::once(ids_72[0]))
                    .collect()],
                loss_mask: vec![(0..seq_len_72)
                    .map(|i| {
                        if (20..71).contains(&i) {
                            1.0f32
                        } else {
                            0.0f32
                        }
                    })
                    .collect()],
            };
            let (step_72_chunked_res, routes_72_chunked) =
                crate::primitives::gated_delta::recording_routes(|| {
                    session_ckpt.value_and_grad(&batch_72, &params)
                });
            let step_72_chunked = step_72_chunked_res.unwrap();
            assert!(
                !routes_72_chunked.is_empty()
                    && routes_72_chunked
                        .iter()
                        .all(|r| *r == crate::primitives::gated_delta::Route::Chunked),
                "S=72 differentiable step must run gated_delta_chunked, saw routes={routes_72_chunked:?}"
            );
            let (step_72_ops_res, routes_72_ops) =
                crate::primitives::gated_delta::with_ops_reference(|| {
                    crate::primitives::gated_delta::recording_routes(|| {
                        session_ckpt.value_and_grad(&batch_72, &params)
                    })
                });
            let step_72_ops = step_72_ops_res.unwrap();
            assert!(
                !routes_72_ops.is_empty()
                    && routes_72_ops
                        .iter()
                        .all(|r| *r == crate::primitives::gated_delta::Route::Ops),
                "S=72 ops_reference control must run Route::Ops, saw routes={routes_72_ops:?}"
            );
            assert!(
                (step_72_chunked.loss - step_72_ops.loss).abs() <= 1e-4,
                "S=72 gated_delta_chunked vs ops_recurrence loss mismatch: {} vs {}",
                step_72_chunked.loss,
                step_72_ops.loss
            );
            assert_grad_maps_close(
                &step_72_chunked.grads,
                &step_72_ops.grads,
                2e-4,
                "qwen4 S=72 multi-chunk gated_delta_chunked vs ops_recurrence",
            );
            assert_central_fd_oracle_every_tensor(
                &session_ckpt,
                &batch_72,
                &params,
                &step_72_chunked.grads,
                &[4e-3, 1e-3, 2.5e-4, 6e-5],
                3e-4,
                1.5e-2,
                156,
            );

            // (f) Frozen base tensors are bit-for-bit unchanged!
            assert_eq!(digest_before, session_ckpt.frozen_base_digest().unwrap());
        });

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen4_tiny_differentiable_parity_above_sparse_limit_mlx");
    });
}

/// AC1: Small Qwen 3.8 (`release/qwen38-lora-micro-reference.json`) differentiable forward,
/// exact reference logits parity on `all_projections_rslora` (all 12 `QwenLoraProjection::ALL`
/// targets + `use_rslora = true` + `rank_pattern` + `alpha_pattern`), masked CE loss,
/// checkpointed vs whole-graph backward, central finite-difference f64 gradient oracle over every
/// LoRA tensor, and frozen base immutability.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_micro_differentiable_parity_mlx() {
    on_cpu(|| {
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(qwen38_micro_reference_path()).unwrap())
                .unwrap();
        let cfg_val = &doc["config"];
        let mut base_map = HashMap::new();
        for (k, v) in doc["base_weights"].as_object().unwrap() {
            let (vals, sh) = flatten_json_f32(v);
            base_map.insert(k.clone(), Array::from_slice(&vals, &sh));
        }
        let weights = Weights::from_map(base_map);

        let adapter_doc = &doc["adapters"]["all_projections_rslora"];
        let acfg = &adapter_doc["adapter_config"];
        let mut rank_pattern = BTreeMap::new();
        for (k, v) in acfg["rank_pattern"].as_object().unwrap() {
            rank_pattern.insert(k.clone(), v.as_u64().unwrap() as u32);
        }
        let mut alpha_pattern = BTreeMap::new();
        for (k, v) in acfg["alpha_pattern"].as_object().unwrap() {
            alpha_pattern.insert(k.clone(), v.as_f64().unwrap());
        }
        let lora = LoraTrainingSpec {
            rank: acfg["r"].as_u64().unwrap() as u32,
            alpha: acfg["lora_alpha"].as_f64().unwrap(),
            use_rslora: acfg["use_rslora"].as_bool().unwrap(),
            target_modules: acfg["target_modules"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect(),
            target_parameters: Vec::new(),
            rank_pattern,
            alpha_pattern,
            init_seed: 123,
        };
        let cfg_bytes = serde_json::to_vec(cfg_val).unwrap();
        let base_spec = TrainingBaseSpec {
            family: TrainingBaseFamily::Qwen38Dense,
            repo_id: "sceneworks-micro/Qwen3.8-micro".to_string(),
            revision: "micro-ref-1".to_string(),
            config_sha256: core_llm::training::sha256_bytes_hex(&cfg_bytes),
            build_dtype: "bf16".to_string(),
            proof_base: true,
        };
        let job_spec = make_job_spec(base_spec, lora, 64, 1u64 << 30);

        with_compute_dtype(Dtype::Float32, || {
            let cfg = Qwen35Config::from_json(cfg_val).unwrap();
            let model = Qwen35Model::build_lazy(&weights, "model", cfg, None).unwrap();

            let session_ckpt = QwenTrainingSession::new_for_reference_proof(
                &model,
                &job_spec,
                QwenDifferentiableOptions {
                    gradient_checkpointing: true,
                    tail_chunk_tokens: 2,
                },
            )
            .unwrap();
            let session_whole = QwenTrainingSession::new_for_reference_proof(
                &model,
                &job_spec,
                QwenDifferentiableOptions {
                    gradient_checkpointing: false,
                    tail_chunk_tokens: 0,
                },
            )
            .unwrap();
            let digest_before = session_ckpt.frozen_base_digest().unwrap();

            // Load the exact `all_projections_rslora` adapter tensors from the independent Python
            // reference into our canonical `QwenLoraParams` map!
            let raw_tensors = adapter_doc["tensors"].as_object().unwrap();
            let mut params: QwenLoraParams = HashMap::new();
            for entry in session_ckpt.plan().entries() {
                let short_prefix = format!(
                    "base_model.model.model.layers.{}.{}",
                    entry.layer,
                    entry.projection.peft_suffix()
                );
                let alt_prefix = format!(
                    "base_model.model.model.language_model.layers.{}.{}",
                    entry.layer,
                    entry.projection.peft_suffix()
                );
                let a_val = raw_tensors
                    .get(&format!("{alt_prefix}.lora_A.weight"))
                    .or_else(|| raw_tensors.get(&format!("{short_prefix}.lora_A.weight")))
                    .expect("reference lora_A tensor");
                let b_val = raw_tensors
                    .get(&format!("{alt_prefix}.lora_B.weight"))
                    .or_else(|| raw_tensors.get(&format!("{short_prefix}.lora_B.weight")))
                    .expect("reference lora_B tensor");
                let (a_data, a_sh) = flatten_json_f32(a_val);
                let (b_data, b_sh) = flatten_json_f32(b_val);
                params.insert(
                    Rc::clone(&entry.lora_a_key),
                    Array::from_slice(&a_data, &a_sh),
                );
                params.insert(
                    Rc::clone(&entry.lora_b_key),
                    Array::from_slice(&b_data, &b_sh),
                );
            }
            MlxExecPolicy::new()
                .materialize_all(params.values())
                .unwrap();

            // (a) Verify exact forward parity against EVERY prompt in `qwen38-lora-micro-reference.json`!
            let prompts = doc["prompt_outputs"].as_array().unwrap();
            assert!(!prompts.is_empty());
            for prompt in prompts {
                let toks: Vec<i32> = prompt["tokens"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap() as i32)
                    .collect();
                let batch = QwenTrainingBatch {
                    input_ids: vec![toks.clone()],
                    target_ids: vec![toks
                        .iter()
                        .skip(1)
                        .copied()
                        .chain(std::iter::once(toks[0]))
                        .collect()],
                    loss_mask: vec![vec![1.0; toks.len()]],
                };
                let logits =
                    to_f32_host(&session_ckpt.forward_logits(&batch, &params).unwrap()).unwrap();
                let vocab = model.cfg.vocab_size as usize;
                let last_row = &logits[(toks.len() - 1) * vocab..toks.len() * vocab];
                let expected_last: Vec<f32> = prompt["all_projections_rslora"]["last_logits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                let max_diff = last_row
                    .iter()
                    .zip(expected_last.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= 1e-4,
                    "Qwen3.8 micro reference logits mismatch on tokens {toks:?}: max_diff={max_diff:.3e}"
                );
            }

            // (b) Masked CE loss + checkpointed vs whole-graph + central FD gradient oracle over
            // ALL 15 targets (30 LoRA tensors: layer 0 linear_attn(5)+mlp(3)=8, layer 1 self_attn(4)+mlp(3)=7).
            assert_eq!(session_ckpt.plan().entries().len(), 15);
            let toks = vec![1, 5, 11, 19, 7, 13];
            let mask = vec![false, true, true, true, true];
            let batch = QwenTrainingBatch::from_causal_sequence(&toks, &mask).unwrap();
            let logits =
                to_f32_host(&session_ckpt.forward_logits(&batch, &params).unwrap()).unwrap();
            let expected_loss = f64_masked_cross_entropy_reference(
                &logits,
                1,
                batch.input_ids[0].len(),
                model.cfg.vocab_size as usize,
                &batch.target_ids,
                &batch.loss_mask,
            );
            let step_ckpt = session_ckpt.value_and_grad(&batch, &params).unwrap();
            let step_whole = session_whole.value_and_grad(&batch, &params).unwrap();
            assert!((f64::from(step_ckpt.loss) - expected_loss).abs() <= 1e-5);
            assert!((step_ckpt.loss - step_whole.loss).abs() <= 1e-5);
            assert_grad_maps_close(
                &step_ckpt.grads,
                &step_whole.grads,
                1e-5,
                "qwen38 micro checkpointed vs whole-graph",
            );

            assert_central_fd_oracle_every_tensor(
                &session_ckpt,
                &batch,
                &params,
                &step_ckpt.grads,
                &[4e-3, 1e-3, 2.5e-4, 6e-5],
                3e-4,
                1.5e-2,
                30,
            );

            // (c) Frozen base tensors are bit-for-bit unchanged!
            assert_eq!(digest_before, session_ckpt.frozen_base_digest().unwrap());
        });

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen38_micro_differentiable_parity_mlx");
    });
}

/// Real-weight Qwen4-35B-A3B bf16 training memory & step proof on Apple Silicon Metal (`SW-7295`).
///
/// Pinned to `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` via
/// `MLX_LLM_QWEN4_TRAINING_SNAPSHOT`. Verifies:
/// 1. Pre-load admission refuses a 64 GiB budget BEFORE loading weights and admits within 128 GiB.
/// 2. Per-layer gradient checkpointed forward + masked CE loss + backward over `QwenLoraProjection::QWEN4`
///    (including routed experts `mlp.experts.gate_up_proj` & `mlp.experts.down_proj`) fits within
///    128 GB Mac unified memory.
/// 3. Records measured base/active/peak/cache memory, finite loss, non-zero global grad norm, and
///    bit-for-bit frozen base verification.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_35b_a3b_bf16_training_memory_and_step_proof_mlx() {
    let snapshot_str = match std::env::var("MLX_LLM_QWEN4_TRAINING_SNAPSHOT") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => {
            crate::model_inference_device::record_model_inference_prerequisite_missing(
                "MLX_LLM_QWEN4_TRAINING_SNAPSHOT not set (needs Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920)",
            );
            panic!(
                "MLX_LLM_QWEN4_TRAINING_SNAPSHOT must be set for real-weight Qwen4-35B-A3B proof"
            );
        }
    };
    let snapshot_dir = PathBuf::from(&snapshot_str);
    let seq_len: usize = std::env::var("MLX_LLM_QWEN4_TRAIN_SEQ_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);

    let job_spec = make_job_spec(
        TrainingBaseSpec::official_qwen4(),
        qwen4_all_targets_lora(8, 16.0, false),
        2048,
        128u64 << 30,
    );

    // 1. Pre-load admission MUST refuse a 64 GiB host BEFORE loading any weights.
    let refused =
        admit_qwen_training_before_load(&snapshot_dir, &job_spec, 1, seq_len, 64u64 << 30)
            .expect_err("64 GiB budget must refuse Qwen4-35B-A3B bf16 training before weight load");
    assert!(
        matches!(refused, QwenTrainingError::InsufficientMemory { .. }),
        "expected InsufficientMemory on 64 GiB host, got {refused:?}"
    );

    // 2. Pre-load admission MUST admit within 128 GiB and report exact byte breakdown.
    let estimate =
        admit_qwen_training_before_load(&snapshot_dir, &job_spec, 1, seq_len, 128u64 << 30)
            .expect("Qwen4-35B-A3B bf16 training must admit within 128 GiB");
    println!(
        "QWEN4_35B_PRELOAD_ESTIMATE base_bytes={} lora_bytes={} grad_bytes={} opt_bytes={} act_bytes={} reserve_bytes={} total_bytes={} targets={} params={}",
        estimate.base_weights_bytes,
        estimate.lora_params_bytes,
        estimate.lora_grads_bytes,
        estimate.optimizer_state_bytes,
        estimate.activation_working_set_bytes,
        estimate.runtime_reserve_bytes,
        estimate.total_required_bytes,
        estimate.target_projection_count,
        estimate.trainable_parameter_count,
    );

    // 3. Load bf16 text decoder (disk-backed lookup tables stay on disk; vision/MTP skipped).
    let cfg_val: Value = serde_json::from_str(
        &std::fs::read_to_string(snapshot_dir.join("config.json")).expect("read config.json"),
    )
    .expect("parse config.json");
    let model = with_compute_dtype(Dtype::Bfloat16, || {
        let mut weights = Weights::from_lookup_dir_without(&snapshot_dir, is_non_decoder_tensor)
            .expect("open lookup weights");
        let cfg = Qwen35Config::from_json(&cfg_val).expect("parse Qwen35Config");
        let model =
            Qwen35Model::build_lazy(&weights, QWEN4_PREFIX, cfg, None).expect("build Qwen4");
        let groups = model.param_groups();
        weights
            .materialize_groups(&groups)
            .expect("materialize Qwen4 bf16 decoder weights");
        model
    });
    mlx_rs::memory::clear_cache();
    let weights_active_bytes = mlx_rs::memory::get_active_memory() as u64;
    mlx_rs::memory::reset_peak_memory();

    let session = QwenTrainingSession::new(
        &model,
        &job_spec,
        QwenDifferentiableOptions {
            gradient_checkpointing: true,
            tail_chunk_tokens: 64,
        },
    )
    .expect("construct bf16 Qwen4-35B-A3B training session");

    // Hash representative frozen tensors across all layers (embeddings, stream mixers, lookup
    // projections, sparse indexers, routers, shared experts, output mixer, lm_head) before step.
    let frozen_before = sample_frozen_checksum(&model);

    let params = init_nonzero_lora_params(session.plan(), 20261214, 0.01);
    let tokens: Vec<i32> = (0..=seq_len)
        .map(|i| 100 + ((i * 53 + 7) % 10_000) as i32)
        .collect();
    let mask: Vec<bool> = (0..seq_len).map(|i| i >= 8).collect();
    let batch = QwenTrainingBatch::from_causal_sequence(&tokens, &mask).unwrap();

    let step = session
        .value_and_grad(&batch, &params)
        .expect("checkpointed Qwen4-35B-A3B bf16 training step must succeed");
    let gnorm = global_grad_norm(&step.grads).expect("compute global grad norm");
    let peak_bytes = mlx_rs::memory::get_peak_memory() as u64;
    let active_bytes = mlx_rs::memory::get_active_memory() as u64;
    let cache_bytes = mlx_rs::memory::get_cache_memory() as u64;

    let frozen_after = sample_frozen_checksum(&model);
    assert_eq!(
        frozen_before, frozen_after,
        "frozen base tensors changed during Qwen4-35B-A3B step!"
    );
    assert!(
        step.loss.is_finite() && step.loss > 0.0,
        "loss must be finite and positive, got {}",
        step.loss
    );
    assert!(
        gnorm.is_finite() && gnorm > 0.0,
        "global grad norm must be finite and positive, got {gnorm}"
    );
    assert!(
        peak_bytes < (124u64 << 30),
        "peak memory {peak_bytes} exceeded 124 GiB unified memory envelope"
    );

    println!(
        "QWEN4_35B_MEASURED seq_len={seq_len} weights_active_bytes={weights_active_bytes} active_bytes={active_bytes} peak_bytes={peak_bytes} cache_bytes={cache_bytes} loss={:.6} grad_norm={:.6} frozen_base_sha256={frozen_after}",
        step.loss, gnorm
    );

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::qwen4_35b_a3b_bf16_training_memory_and_step_proof_mlx");
}

/// Fast deterministic checksum over key frozen tensors on the 35B model (norms, routers, stream
/// mixers, lookup projections, sparse indexers, and leading rows of every expert bank + embed/head)
/// so real-weight proof verifies frozen base immutability in < 1 second without stalling on 70 GB SHA.
fn sample_frozen_checksum(model: &Qwen35Model) -> String {
    let mut hasher = Sha256::new();
    let mut hash_slice = |arr: &Array| {
        let flat = arr.flatten(None, None).unwrap();
        let take = flat.shape()[0].min(1024);
        let head = flat.try_index(..take).unwrap();
        let c = contiguous(&head.as_dtype(Dtype::Float32).unwrap()).unwrap();
        MlxExecPolicy::new().materialize(&c).unwrap();
        for &v in c.as_slice::<f32>() {
            hasher.update(v.to_le_bytes());
        }
    };
    let mut head_arrays = Vec::new();
    model.embed_tokens.push_arrays(&mut head_arrays);
    if let Some(streams) = &model.streams {
        streams.push_arrays(&mut head_arrays);
    }
    for arr in &head_arrays {
        hash_slice(arr);
    }
    if let Qwen35Stack::Resident(layers) = &model.stack {
        let mut groups = Vec::new();
        for layer in layers {
            layer.push_param_groups(&mut groups);
        }
        for g in &groups {
            for arr in g {
                hash_slice(arr);
            }
        }
    }
    format!("sha256:{:x}", hasher.finalize())
}

#[test]
fn official_base_config_constants_are_wired() {
    assert_eq!(QWEN4_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
    assert_eq!(QWEN38_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
}

#[path = "../../../../../test-support/training_audit.rs"]
pub(super) mod training_audit;

/// SW-7706 (Qwen4 MLX): Independent two-update SFT & GRPO audit against SW-7705 fixtures,
/// directional derivatives, per-target gradients, AdamW moments & FP32 masters, config sensitivity
/// without silent clamps, KL beta=0 vs nonzero gradient sensitivity & defect rejection, and all
/// AC3 mutation rejections (shifted labels, wrong LoRA scale, skipped target, reversed gradient
/// with coherent moments, missing bias correction, ignored decay, wrong clip direction).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_qwen4_tiny_independent_two_step_audit_proof() {
    use core_llm::adapter::SafetensorsDType;
    use core_llm::training::{
        checkpoint_artifact_dirs, compute_grpo_reference_token_logprobs_f64,
        decode_adamw_state_safetensors, grpo_reference_group_loss_f64, GrpoJobOptions,
        GrpoJobStatus, GrpoTurnReferenceInput, SupervisedJobOptions, SupervisedJobPlan,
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
    let tol = AuditTolerances::f32_strict();
    let cfg_val: Value =
        serde_json::from_slice(&fs::read(fixture.tiny_dir.join("config.json")).unwrap()).unwrap();
    let model = with_compute_dtype(Dtype::Float32, || {
        let mut weights =
            Weights::from_lookup_dir_without(&fixture.tiny_dir, is_non_decoder_tensor).unwrap();
        let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let model = Qwen35Model::build_lazy(&weights, "model.language_model", cfg, None).unwrap();
        let groups = model.param_groups();
        weights.materialize_groups(&groups).unwrap();
        model
    });
    let config_sha =
        core_llm::training::sha256_file_hex(&fixture.tiny_dir.join("config.json")).unwrap();
    let base_spec = TrainingBaseSpec {
        family: TrainingBaseFamily::Qwen4Moe,
        repo_id: "proof/qwen4-tiny".to_string(),
        revision: "sw-7706-audit".to_string(),
        config_sha256: config_sha,
        build_dtype: "bf16".to_string(),
        proof_base: true,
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
    let zero_moments: BTreeMap<String, Vec<f32>> = init_master
        .iter()
        .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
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
    let diff_opts = QwenDifferentiableOptions::default();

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
        job_id: "sw-7706-mlx-qwen4-sft".to_string(),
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
    let sft_session =
        QwenTrainingSession::new_for_reference_proof(&model, &sft_job, diff_opts).unwrap();
    let sft_plan = SupervisedJobPlan::build(&sft_job, &sft_dataset).unwrap();
    let sft_report = super::supervised::run_session_for_audit(
        &sft_session,
        &sft_job,
        sft_plan,
        &SupervisedJobOptions {
            peft_output_dir: sft_peft_dir.clone(),
            resume_output_dir: sft_resume_dir.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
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
        "Qwen4 MLX SFT mutated frozen base weights"
    );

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
            &format!("mlx.qwen4.sft.u{step}"),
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
        let mut init_params = sft_session.init_params(Dtype::Float32).unwrap();
        for (k, arr) in init_params.iter_mut() {
            let (shape, vals) = &fixture.initial_adapter[k.as_ref()];
            let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            *arr = Array::from_slice(vals, &shape_i32);
        }
        MlxExecPolicy::new()
            .materialize_all(init_params.values())
            .unwrap();
        let ex0 = &fixture.manifest.supervised.examples[0];
        let batch0 = QwenTrainingBatch {
            input_ids: vec![ex0.token_ids[..ex0.token_ids.len() - 1]
                .iter()
                .map(|&t| t as i32)
                .collect()],
            target_ids: vec![ex0.token_ids[1..].iter().map(|&t| t as i32).collect()],
            loss_mask: vec![ex0.loss_mask[1..].iter().map(|&m| f32::from(m)).collect()],
        };
        let step0 = super::NativeSession::microbatch(&sft_session, &batch0, &init_params).unwrap();
        for probe in &fixture.manifest.central_differences.supervised {
            let key_rc = init_params
                .keys()
                .find(|k| k.as_ref() == probe.param_key)
                .cloned()
                .expect("probe key in MLX params");
            let (shape, base_vals) = &fixture.initial_adapter[&probe.param_key];
            let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            let flat_idx = probe.coord[0] * shape[1] + probe.coord[1];
            let h = probe.step_size as f32;
            let eval_loss = |delta: f32| -> f64 {
                let mut p = init_params.clone();
                let mut vals = base_vals.clone();
                vals[flat_idx] += delta;
                p.insert(Rc::clone(&key_rc), Array::from_slice(&vals, &shape_i32));
                MlxExecPolicy::new().materialize(&p[&key_rc]).unwrap();
                f64::from(
                    super::NativeSession::microbatch(&sft_session, &batch0, &p)
                        .unwrap()
                        .loss,
                )
            };
            let native_fd = (eval_loss(h) - eval_loss(-h)) / (2.0 * f64::from(h));
            let g_arr =
                contiguous(&step0.grads[&key_rc].as_dtype(Dtype::Float32).unwrap()).unwrap();
            MlxExecPolicy::new().materialize(&g_arr).unwrap();
            let native_grad = f64::from(g_arr.as_slice::<f32>()[flat_idx]);
            if first_cd_pair.is_none() {
                first_cd_pair = Some((native_grad, native_fd));
            }
            check_scalar(
                native_grad,
                probe.central_diff,
                tol.fd_abs,
                tol.fd_rel,
                &format!("mlx.qwen4.sft.grad_vs_manifest.{}", probe.param_key),
            )
            .unwrap();
            check_scalar(
                native_fd,
                probe.central_diff,
                tol.fd_abs,
                tol.fd_rel,
                &format!("mlx.qwen4.sft.fd_vs_manifest.{}", probe.param_key),
            )
            .unwrap();
        }
    }

    // AC1: Inactive target invariance — omit one target module and verify exclusion + frozen base.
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
            diff_opts,
            false,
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
        job_id: "sw-7706-mlx-qwen4-grpo".to_string(),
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
    let grpo_session =
        QwenTrainingSession::new_for_reference_proof(&model, &grpo_job, diff_opts).unwrap();
    let mut group_cursor = 0usize;
    let grpo_report = super::grpo::run_session_for_audit(
        &grpo_session,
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
        "Qwen4 MLX GRPO mutated frozen base weights"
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
            &format!("mlx.qwen4.grpo.g{g_idx}"),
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
        let run_opt_two_steps =
            |opt_cfg: &OptimizerSpec| -> (BTreeMap<String, Vec<f32>>, BTreeMap<String, Vec<f32>>) {
                let mut params = sft_session.init_params(Dtype::Float32).unwrap();
                let mut g1_map: QwenLoraParams = HashMap::new();
                let mut g2_map: QwenLoraParams = HashMap::new();
                for (k, arr) in params.iter_mut() {
                    let (shape, vals) = &fixture.initial_adapter[k.as_ref()];
                    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    *arr = Array::from_slice(vals, &shape_i32);
                    g1_map.insert(
                        Rc::clone(k),
                        Array::from_slice(&sft_g1[k.as_ref()], &shape_i32),
                    );
                    g2_map.insert(
                        Rc::clone(k),
                        Array::from_slice(&sft_g2[k.as_ref()], &shape_i32),
                    );
                }
                let mut opt =
                    super::supervised::MlxAdamW::new(sft_session.plan(), opt_cfg.clone()).unwrap();
                opt.apply_step(sft_session.plan(), &mut params, &g1_map)
                    .unwrap();
                opt.apply_step(sft_session.plan(), &mut params, &g2_map)
                    .unwrap();
                let bytes = opt.to_safetensors_bytes(sft_session.plan()).unwrap();
                let decoded =
                    decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(2)).unwrap();
                let mut masters = BTreeMap::new();
                for (k, arr) in &params {
                    let c = contiguous(&arr.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&c).unwrap();
                    masters.insert(k.to_string(), c.as_slice::<f32>().to_vec());
                }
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
                "MLX Qwen4 config sensitivity `{name}` disagreed with independent f64 AdamW: {max_err}"
            );
            assert!(
                max_diff_from_base > 1e-5,
                "MLX Qwen4 config `{name}` was silently clamped or ignored (diff={max_diff_from_base})"
            );
        }
    }

    // -------------------------------------------------------------------------
    // AC2: KL beta=0 vs nonzero gradient difference & defect rejection
    // -------------------------------------------------------------------------
    {
        let mut init_params = grpo_session.init_params(Dtype::Float32).unwrap();
        for (k, arr) in init_params.iter_mut() {
            let (shape, vals) = &fixture.initial_adapter[k.as_ref()];
            let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            *arr = Array::from_slice(vals, &shape_i32);
        }
        MlxExecPolicy::new()
            .materialize_all(init_params.values())
            .unwrap();
        let eval_grpo_g0_grads =
            |kl_beta: f64, advantage_scale: f64| -> BTreeMap<String, Vec<f32>> {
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
                    let mut input_ids: Vec<i32> =
                        ep.prompt_token_ids.iter().map(|&t| t as i32).collect();
                    input_ids.extend(
                        ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]
                            .iter()
                            .map(|&t| t as i32),
                    );
                    let sampled_mask: Vec<f32> = ep.action_mask[ep.prompt_token_ids.len()..]
                        .iter()
                        .map(|&m| f32::from(m))
                        .collect();
                    let sup = ep.sampling_support.to_core();
                    let sampled_ids_i32: Vec<i32> =
                        ep.sampled_token_ids.iter().map(|&t| t as i32).collect();
                    let mut turn_in = vec![super::MlxGrpoTurnInput {
                        input_ids: &input_ids,
                        prompt_len: ep.prompt_token_ids.len(),
                        sampled_ids: &sampled_ids_i32,
                        behavior_logprobs: &ep.behavior_logprobs,
                        ref_logprobs: None,
                        sampled_action_mask: &sampled_mask,
                        sampling_support: &sup,
                        advantage: (adv * advantage_scale) as f32,
                        clip_eps_low: grpo_spec.clip_eps_low as f32,
                        clip_eps_high: grpo_spec.clip_eps_high as f32,
                        kl_beta,
                        group_token_denom: denom as f32,
                    }];
                    let (_outs, grads) = super::NativeSession::grpo_history_value_and_grad(
                        &grpo_session,
                        &mut turn_in,
                        &init_params,
                    )
                    .unwrap();
                    for (k, g) in grads {
                        let gf = contiguous(&g.as_dtype(Dtype::Float32).unwrap()).unwrap();
                        MlxExecPolicy::new().materialize(&gf).unwrap();
                        for (dst, &src) in accum
                            .get_mut(k.as_ref())
                            .unwrap()
                            .iter_mut()
                            .zip(gf.as_slice::<f32>())
                        {
                            *dst += src;
                        }
                    }
                }
                accum
            };

        let grads_beta0 = eval_grpo_g0_grads(0.0, 1.0);
        let grads_beta_pos = eval_grpo_g0_grads(grpo_spec.kl_beta, 1.0);
        let kl_only_grads = eval_grpo_g0_grads(1.0, 0.0);

        // Shared forward-only evaluator for GRPO group-0 (total_loss, mean_kl) under arbitrary
        // adapter perturbations. Used for both AC1 GRPO central differences and AC2 non-circular
        // KL directional derivatives.
        {
            let grp0 = &fixture.manifest.grpo.groups[0];
            let v = model.cfg.vocab_size as usize;
            let mut ref_all = Vec::with_capacity(grp0.episodes.len());
            let mut old_all = Vec::with_capacity(grp0.episodes.len());
            let mut mask_all = Vec::with_capacity(grp0.episodes.len());
            let mut input_ids_all = Vec::with_capacity(grp0.episodes.len());
            let mut plans_all = Vec::with_capacity(grp0.episodes.len());
            for ep in &grp0.episodes {
                let mut input_ids: Vec<i32> =
                    ep.prompt_token_ids.iter().map(|&t| t as i32).collect();
                input_ids.extend(
                    ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]
                        .iter()
                        .map(|&t| t as i32),
                );
                let sup = ep.sampling_support.to_core();
                let p_len = ep.prompt_token_ids.len();
                let tape = super::NativeSession::stash(&grpo_session, &input_ids, None).unwrap();
                let h_ref = tape.saved.last().unwrap();
                let logits = super::NativeSession::logits(&grpo_session, h_ref).unwrap();
                let lf = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize(&lf).unwrap();
                let flat = lf.as_slice::<f32>();
                let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                    .map(|j| &flat[(p_len - 1 + j) * v..(p_len + j) * v])
                    .collect();
                ref_all.push(
                    compute_grpo_reference_token_logprobs_f64(&rows, &ep.sampled_token_ids, &sup)
                        .unwrap(),
                );
                let tape0 =
                    super::NativeSession::stash(&grpo_session, &input_ids, Some(&init_params))
                        .unwrap();
                let h0 = tape0.saved.last().unwrap();
                let logits0 = super::NativeSession::logits(&grpo_session, h0).unwrap();
                let lf0 = contiguous(&logits0.as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize(&lf0).unwrap();
                let flat0 = lf0.as_slice::<f32>();
                let rows0: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                    .map(|j| &flat0[(p_len - 1 + j) * v..(p_len + j) * v])
                    .collect();
                plans_all.push(build_fixed_support_plan(
                    &rows0,
                    &ep.sampled_token_ids,
                    &sup,
                ));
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
                let mut p = init_params.clone();
                for (key_str, delta) in perturb {
                    let key_rc = init_params
                        .keys()
                        .find(|k| k.as_ref() == key_str.as_str())
                        .cloned()
                        .unwrap();
                    let (shape, base_vals) = &fixture.initial_adapter[key_str];
                    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    let vals: Vec<f32> = base_vals
                        .iter()
                        .zip(delta.iter())
                        .map(|(&b, &d)| b + d)
                        .collect();
                    p.insert(Rc::clone(&key_rc), Array::from_slice(&vals, &shape_i32));
                }
                MlxExecPolicy::new().materialize_all(p.values()).unwrap();
                let mut cur_all = Vec::with_capacity(grp0.episodes.len());
                for (idx, (ep, input_ids)) in
                    grp0.episodes.iter().zip(input_ids_all.iter()).enumerate()
                {
                    let sup = ep.sampling_support.to_core();
                    let p_len = ep.prompt_token_ids.len();
                    let tape =
                        super::NativeSession::stash(&grpo_session, input_ids, Some(&p)).unwrap();
                    let h = tape.saved.last().unwrap();
                    let logits = super::NativeSession::logits(&grpo_session, h).unwrap();
                    let lf = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&lf).unwrap();
                    let flat = lf.as_slice::<f32>();
                    let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                        .map(|j| &flat[(p_len - 1 + j) * v..(p_len + j) * v])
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
                let ep_sampled_i32: Vec<i32> =
                    ep.sampled_token_ids.iter().map(|&t| t as i32).collect();
                let mut turn_in = vec![super::MlxGrpoTurnInput {
                    input_ids: ep_input_ids,
                    prompt_len: ep_p_len,
                    sampled_ids: &ep_sampled_i32,
                    behavior_logprobs: &ep.behavior_logprobs,
                    ref_logprobs: None,
                    sampled_action_mask: &ep_mask_f32,
                    sampling_support: &ep_sup,
                    advantage: ep_adv as f32,
                    clip_eps_low: grpo_spec.clip_eps_low as f32,
                    clip_eps_high: grpo_spec.clip_eps_high as f32,
                    kl_beta: grpo_spec.kl_beta,
                    group_token_denom: ep_denom as f32,
                }];
                let (_outs, raw_grads) = super::NativeSession::grpo_history_value_and_grad(
                    &grpo_session,
                    &mut turn_in,
                    &init_params,
                )
                .unwrap();
                let mut ep_grads: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                for (k, g) in raw_grads {
                    let gf = contiguous(&g.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&gf).unwrap();
                    ep_grads.insert(k.to_string(), gf.as_slice::<f32>().to_vec());
                }
                let eval_ep_loss = |param_key: &str, flat_idx: usize, delta: f32| -> f64 {
                    let key_rc = init_params
                        .keys()
                        .find(|k| k.as_ref() == param_key)
                        .cloned()
                        .unwrap();
                    let (shape, base_vals) = &fixture.initial_adapter[param_key];
                    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    let mut vals = base_vals.clone();
                    vals[flat_idx] += delta;
                    let mut p = init_params.clone();
                    p.insert(Rc::clone(&key_rc), Array::from_slice(&vals, &shape_i32));
                    MlxExecPolicy::new().materialize(&p[&key_rc]).unwrap();
                    let tape =
                        super::NativeSession::stash(&grpo_session, ep_input_ids, Some(&p)).unwrap();
                    let h = tape.saved.last().unwrap();
                    let logits = super::NativeSession::logits(&grpo_session, h).unwrap();
                    let lf = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&lf).unwrap();
                    let flat = lf.as_slice::<f32>();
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
                    let (shape, _) = &fixture.initial_adapter[&probe.param_key];
                    let flat_idx = probe.coord[0] * shape[1] + probe.coord[1];
                    let h = probe.step_size as f32;
                    let lp = eval_ep_loss(&probe.param_key, flat_idx, h);
                    let lm = eval_ep_loss(&probe.param_key, flat_idx, -h);
                    let native_fd = (lp - lm) / (2.0 * f64::from(h));
                    let native_grad = f64::from(ep_grads[&probe.param_key][flat_idx]);
                    check_scalar(
                        native_fd,
                        probe.central_diff,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("mlx.qwen4.grpo.fd_vs_manifest.{}", probe.param_key),
                    )
                    .unwrap();
                    check_scalar(
                        native_grad,
                        native_fd,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("mlx.qwen4.grpo.grad_vs_fd.{}", probe.param_key),
                    )
                    .unwrap();
                    check_scalar(
                        native_grad,
                        probe.central_diff,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("mlx.qwen4.grpo.grad_vs_manifest.{}", probe.param_key),
                    )
                    .unwrap();
                }
            }

            // AC2: Non-circular KL directional FD along u = measured_kl_g / ||measured_kl_g||.
            // Use h = 1e-5 in F32 to stay below MoE top-k router switching thresholds under
            // simultaneous all-parameter perturbation.
            verify_kl_directional_fd(
                &grads_beta0,
                &grads_beta_pos,
                grpo_spec.kl_beta,
                1e-5f32,
                |delta| eval_grpo_g0_loss_and_kl(delta).1,
                &tol,
                "mlx.qwen4.grpo",
            );
        }
        verify_kl_gradient_sensitivity_and_defects(
            &grads_beta0,
            &grads_beta_pos,
            &kl_only_grads,
            grpo_spec.kl_beta,
            &tol,
            "mlx.qwen4.grpo",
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
        let sft_u1 = &fixture.manifest.supervised.updates[0];
        verify_ac3_mutation_rejections(
            sft_obs_step1.as_ref().unwrap(),
            &init_master,
            &zero_moments,
            &zero_moments,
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
            "mlx.qwen4.sft.ac3",
        );
        let grpo_g0 = &fixture.manifest.grpo.groups[0];
        verify_ac3_mutation_rejections(
            grpo_obs_step1.as_ref().unwrap(),
            &init_master,
            &zero_moments,
            &zero_moments,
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
            "mlx.qwen4.grpo.ac3",
        );

        // Live mutation 6: Deliberate shifted labels.
        let mut shifted_ds = sft_dataset.clone();
        for ex in &mut shifted_ds.examples {
            ex.token_ids.rotate_left(1);
        }
        let mut shifted_job = sft_job.clone();
        shifted_job.dataset_digest = shifted_ds.validate(Some(&template)).unwrap().dataset_digest;
        shifted_job.max_steps = 1;
        let shifted_plan = SupervisedJobPlan::build(&shifted_job, &shifted_ds).unwrap();
        let shifted_peft_dir = tmp.path().join("sft-shifted-peft");
        let shifted_resume_dir = tmp.path().join("sft-shifted-resume");
        let shifted_grads: RefCell<BTreeMap<String, Vec<f32>>> = RefCell::new(BTreeMap::new());
        let shifted_rep = super::supervised::run_session_for_audit(
            &sft_session,
            &shifted_job,
            shifted_plan,
            &SupervisedJobOptions {
                peft_output_dir: shifted_peft_dir.clone(),
                resume_output_dir: shifted_resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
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
            &zero_moments,
            &zero_moments,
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
            "mlx.qwen4.sft.shifted_labels",
        )
        .expect_err("deliberate shifted labels must fail audit grader");
        assert!(
            shifted_err.contains(".loss")
                || shifted_err.contains(".grad_norm")
                || shifted_err.contains(".grad."),
            "deliberate shifted labels should fail at .loss, .grad_norm, or .grad., got: {shifted_err}"
        );

        // Live mutation 7: Wrong LoRA scale (use_rslora = false).
        let mut bad_scale_job = sft_job.clone();
        bad_scale_job.max_steps = 1;
        bad_scale_job.lora.use_rslora = false;
        let bad_scale_session =
            QwenTrainingSession::new_for_reference_proof(&model, &bad_scale_job, diff_opts)
                .unwrap();
        let bad_scale_plan = SupervisedJobPlan::build(&bad_scale_job, &sft_dataset).unwrap();
        let bad_scale_peft_dir = tmp.path().join("sft-badscale-peft");
        let bad_scale_resume_dir = tmp.path().join("sft-badscale-resume");
        let bad_scale_grads: RefCell<BTreeMap<String, Vec<f32>>> = RefCell::new(BTreeMap::new());
        let bad_scale_rep = super::supervised::run_session_for_audit(
            &bad_scale_session,
            &bad_scale_job,
            bad_scale_plan,
            &SupervisedJobOptions {
                peft_output_dir: bad_scale_peft_dir.clone(),
                resume_output_dir: bad_scale_resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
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
            &zero_moments,
            &zero_moments,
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
            "mlx.qwen4.sft.wrong_lora_scale",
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
        let actual_dev = match mlx_rs::Stream::task_local_or_default()
            .get_device()
            .and_then(|d| d.get_type())
        {
            Ok(mlx_rs::DeviceType::Gpu) => "mlx-metal",
            Ok(mlx_rs::DeviceType::Cpu) => "mlx-cpu",
            Err(_) => "mlx-unknown",
        };
        let meta = qe::ProofBindingMeta {
            family: "qwen4",
            backend: "mlx",
            objective: "numerical",
            package: "mlx-llm",
            target: "mlx_llm",
            fqn: "models::qwen35::training::tests::mlx_qwen4_tiny_independent_two_step_audit_proof",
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
            "fp32",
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

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::tests::mlx_qwen4_tiny_independent_two_step_audit_proof"
    );
}
