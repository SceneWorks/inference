//! Dedicated model-inference proofs for native Candle (CPU & CUDA) RL policy sample capture
//! (`SW-7298`).
//!
//! Every test in this module runs real tiny Qwen4 MoE (multi-turn filtered/penalized/compacted)
//! and tiny Qwen3.8 dense (JSON-constrained + PEFT LoRA adapter) generation, and is therefore
//! `#[ignore = "model inference; explicit model-proof workflow"]` and registered in
//! `scripts/ci/model-inference-proofs.json`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use candle_core::Tensor;
use core_llm::{
    processed_token_logprob_f64, sha256_file_hex, write_peft_adapter, Constraint,
    DataPermissionBinding, DatasetSplitKind, EpisodeOutcomeKind, JsonConstraint, LlmAdapterSpec,
    LoadSpec, LoraTrainingSpec, Message, PeftExportConfig, PeftTensorPayload, PolicyIdentity,
    PolicyTraceContext, QwenAdapterGeometry, QwenLoraProjection, RewardRecord, Role,
    RolloutEpisode, RolloutInterchangeBundle, SafetensorsDType, Sampling, SamplingSupportKind,
    Speculative, TaskIdentity, TextLlm, TextLlmRequest, ThinkingMode, ToolReceiptRef,
    TrainingBaseFamily, TrainingContractError, TrainingDestinationKind,
    ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use serde_json::{json, Value};

use super::super::LlamaProvider;
use crate::decode::stream::Decode;
use crate::models::qwen35::Qwen35Config;

fn hex64(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn sha_ref(ch: char) -> String {
    format!("sha256:{}", hex64(ch))
}

fn copy_qwen4_tiny_snapshot() -> tempfile::TempDir {
    let base = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4"));
    let dir = tempfile::Builder::new()
        .prefix("candle-sw7298-qwen4-")
        .tempdir()
        .unwrap();
    for file in std::fs::read_dir(base.join("tiny")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.path().join(file.file_name())).unwrap();
    }
    std::fs::write(
        dir.path().join("generation_config.json"),
        json!({"eos_token_id": [241, 250]}).to_string(),
    )
    .unwrap();
    let tokenizer = dir.path().join("tokenizer-compat");
    std::fs::create_dir(&tokenizer).unwrap();
    std::fs::copy(
        base.join("tiny_tokenizer.json"),
        tokenizer.join("tokenizer.json"),
    )
    .unwrap();
    dir
}

fn write_tiny_qwen38_peft_adapter(base_dir: &Path) -> (tempfile::TempDir, std::path::PathBuf) {
    let adapter_root = tempfile::Builder::new()
        .prefix("candle-sw7298-qwen38-peft-")
        .tempdir()
        .unwrap();
    let adapter_dir = adapter_root.path().join("adapter");
    let cfg_val: Value =
        serde_json::from_slice(&std::fs::read(base_dir.join("config.json")).unwrap()).unwrap();
    let geom = QwenAdapterGeometry::from_json_value(&cfg_val).unwrap();
    let rank = 4u32;
    let in_features = 32usize; // 2 attention heads * 16 head_dim on full_attention layer 1
    let out_features = 32usize; // hidden_size
    let a_vals: Vec<f32> = (0..(rank as usize * in_features))
        .map(|i| ((i % 11) as f32 - 5.0) * 0.04)
        .collect();
    let b_vals: Vec<f32> = (0..(out_features * rank as usize))
        .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
        .collect();
    let to_le = |vals: &[f32]| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    };
    let payload = PeftTensorPayload {
        layer: 1,
        projection: QwenLoraProjection::SelfAttnOProj,
        dtype: SafetensorsDType::F32,
        rank,
        in_features,
        out_features,
        lora_a_bytes: to_le(&a_vals),
        lora_b_bytes: to_le(&b_vals),
    };
    let export_cfg = PeftExportConfig {
        base_family: TrainingBaseFamily::Qwen38Dense,
        base_model_name_or_path: "local/tiny-qwen38-dense".to_string(),
        base_revision: None,
        lora: LoraTrainingSpec {
            rank,
            alpha: 8.0,
            use_rslora: false,
            target_modules: vec!["self_attn.o_proj".to_string()],
            target_parameters: Vec::new(),
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 7298,
        },
    };
    write_peft_adapter(&adapter_dir, &export_cfg, &geom, &[payload]).unwrap();
    (adapter_root, adapter_dir)
}

fn json_friendly_tokenizer_json(vocab_size: usize) -> String {
    let mut vocab = serde_json::Map::new();
    let fixed: &[(usize, &str)] = &[
        (0, "<unk>"),
        (1, "<|im_start|>"),
        (2, "<|im_end|>"),
        (3, "{"),
        (4, "}"),
        (5, "\""),
        (6, ":"),
        (7, ","),
        (8, " "),
        (9, "a"),
        (10, "b"),
        (11, "1"),
        (12, "2"),
        (13, "true"),
        (14, "false"),
        (15, "null"),
        (16, "["),
        (17, "]"),
        (18, "hello"),
        (19, "world"),
        (20, "tool"),
        (21, "ok"),
    ];
    let mut used = std::collections::HashSet::new();
    for &(id, tok) in fixed {
        vocab.insert(tok.to_string(), json!(id));
        used.insert(id);
    }
    for i in 0..vocab_size {
        if !used.contains(&i) {
            vocab.insert(format!("w{i}"), json!(i));
        }
    }
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

fn write_tiny_qwen38_text_snapshot() -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix("candle-sw7298-qwen38-")
        .tempdir()
        .unwrap();
    let vocab_size = 64usize;
    let cfg_val = json!({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": true
            },
            "max_position_embeddings": 256,
            "tie_word_embeddings": false,
            "full_attention_interval": 2,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4
        }
    });
    std::fs::write(dir.path().join("config.json"), cfg_val.to_string()).unwrap();
    std::fs::write(
        dir.path().join("generation_config.json"),
        json!({"eos_token_id": [2]}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        json_friendly_tokenizer_json(vocab_size),
    )
    .unwrap();

    let qcfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let base = crate::models::qwen35::tests::synthetic_weights(&qcfg);
    let tensors: HashMap<String, Tensor> = base
        .keys()
        .map(|k| (k.to_owned(), base.require(k).unwrap().clone()))
        .collect();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    dir
}

fn replay_incremental_decode_logits(
    provider: &LlamaProvider,
    prompt_ids: &[u32],
    sampled_ids: &[u32],
) -> Vec<Vec<f32>> {
    let crate::provider::Decoder::Qwen35(model) = &provider.model else {
        panic!("expected Qwen35 decoder in policy trace proof");
    };
    let mut cache = model.new_cache();
    let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
    cache.set_prompt_ids(&prompt_i32);
    let prompt_t =
        Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), model.device()).unwrap();
    let prefill = model.forward(&prompt_t, &mut cache, 0).unwrap();
    let mut rows = Vec::with_capacity(sampled_ids.len());
    if !sampled_ids.is_empty() {
        let row0 = prefill
            .narrow(1, prompt_ids.len() - 1, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        rows.push(row0);
        for (j, &tok) in sampled_ids.iter().take(sampled_ids.len() - 1).enumerate() {
            let step_t = Tensor::from_vec(vec![tok], (1, 1), model.device()).unwrap();
            let logits = model
                .forward(&step_t, &mut cache, (prompt_ids.len() + j) as i32)
                .unwrap();
            let row = logits
                .flatten_all()
                .unwrap()
                .to_dtype(candle_core::DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            rows.push(row);
        }
    }
    rows
}

fn verify_sequence_logits_parity(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    trace: &core_llm::PolicySampleTrace,
    tol: f64,
    label: &str,
) {
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let seq = provider
        .sequence_logits(req, &trace.sampled_token_ids, &mut |row| {
            rows.push(row.to_vec());
        })
        .unwrap();
    let prompt_len = trace.prompt_token_ids.len();
    assert_eq!(
        seq.ids.len(),
        prompt_len + trace.sampled_token_ids.len(),
        "{label}: sequence_logits length mismatch"
    );
    let expected_prompt: Vec<i32> = trace.prompt_token_ids.iter().map(|&t| t as i32).collect();
    assert_eq!(
        &seq.ids[..prompt_len],
        expected_prompt.as_slice(),
        "{label}: prompt token ids mismatch"
    );

    let mut history: Vec<i32> = expected_prompt;
    let mut max_err = 0.0f64;
    for (j, (&tok, &recorded_lp)) in trace
        .sampled_token_ids
        .iter()
        .zip(&trace.processed_logprobs)
        .enumerate()
    {
        let row_idx = prompt_len - 1 + j;
        let ref_lp = processed_token_logprob_f64(
            &rows[row_idx],
            tok,
            &history,
            &req.sampling,
            prompt_len,
            None,
        )
        .unwrap();
        let err = (f64::from(recorded_lp) - ref_lp).abs();
        max_err = max_err.max(err);
        assert!(
            err < tol,
            "{label} step {j} tok={tok}: recorded {recorded_lp} vs ref {ref_lp} (err {err} >= {tol})"
        );
        history.push(tok as i32);
    }
    eprintln!(
        "{label}: {} sampled tokens verified against sequence_logits (max_abs_err={max_err:.3e})",
        trace.sampled_token_ids.len()
    );
}

fn sample_task(case_identity: &str) -> TaskIdentity {
    TaskIdentity {
        task_id: "sw-7298-proof".to_string(),
        case_identity: case_identity.to_string(),
        lineage_id: "lin-sw7298".to_string(),
        suite_id: "suite-native-rl".to_string(),
        suite_revision: "v1".to_string(),
        grader_digest: sha_ref('a'),
        fixture_digest: sha_ref('b'),
        repo_state_digest: sha_ref('c'),
        harness_revision: "rev-1".to_string(),
        role_digest: sha_ref('d'),
        tool_schema_digest: sha_ref('e'),
    }
}

fn sample_permissions() -> DataPermissionBinding {
    DataPermissionBinding {
        training_authorized: true,
        derived_data_authorized: true,
        destination: TrainingDestinationKind::LocalNativeTraining,
        external_use_approved: false,
        permission_digest: sha_ref('f'),
        denied_or_quarantined: false,
    }
}

fn run_policy_trace_proof(label: &str, cuda_graphs: bool, expect_cuda: bool) {
    // 1. Tiny Qwen4 MoE: base + multi-turn tool continuation + context compaction + PEFT adapter.
    let q4_dir = copy_qwen4_tiny_snapshot();
    let mut base_spec = LoadSpec::dense(q4_dir.path().to_string_lossy().into_owned());
    base_spec.prefix_cache_bytes = Some(8 << 20);
    base_spec.cuda_graphs = Some(cuda_graphs);
    let base_provider = LlamaProvider::load(&base_spec).unwrap();
    if expect_cuda {
        assert!(
            base_provider.model.device().is_cuda(),
            "CUDA proof must execute on a CUDA device"
        );
    }

    // Ordinary serving (capture_policy_trace == false) must leave policy_trace == None.
    let ordinary = TextLlmRequest {
        messages: vec![Message::user("hello")],
        sampling: Sampling::greedy(),
        max_new_tokens: 3,
        seed: Some(7),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    };
    let ordinary_out = base_provider.generate(&ordinary, &mut |_| {}).unwrap();
    assert!(ordinary_out.policy_trace.is_none());

    let filtered_sampling = Sampling {
        temperature: 0.75,
        top_p: 0.9,
        top_k: 8,
        presence_penalty: 0.25,
        presence_penalty_generated_only: true,
        repetition_penalty: 1.15,
        repetition_context: 16,
    };

    // Turn 0: filtered + penalized sampling with Speculative::Auto (must cleanly disable draft).
    let req0 = TextLlmRequest {
        messages: vec![Message::user("hello")],
        sampling: filtered_sampling,
        max_new_tokens: 6,
        seed: Some(7298),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Auto),
        ..Default::default()
    }
    .with_capture_policy_trace(true)
    .with_policy_trace_context(PolicyTraceContext {
        policy_version: Some("qwen4-base-v1".to_string()),
        attempt_id: Some(format!("{label}-att-0")),
        turn_index: 0,
        context_epoch: 0,
        template: None,
        tool_receipts: Vec::new(),
    });
    let out0 = base_provider.generate(&req0, &mut |_| {}).unwrap();
    let trace0 = out0.policy_trace.as_ref().expect("policy trace captured");
    assert_eq!(
        trace0.sampling_support.support_kind,
        SamplingSupportKind::TopKTopPFiltered
    );
    assert_eq!(
        trace0.action_mask.len(),
        trace0.prompt_token_ids.len() + trace0.sampled_token_ids.len()
    );
    assert!(trace0.action_mask[..trace0.prompt_token_ids.len()]
        .iter()
        .all(|&m| m == 0));
    assert!(trace0.action_mask[trace0.prompt_token_ids.len()..]
        .iter()
        .all(|&m| m == 1));
    let expected_base_policy: PolicyIdentity = trace0
        .policy_identity
        .clone()
        .expect("qwen4 observed policy_identity");
    assert_eq!(
        expected_base_policy.base_family,
        TrainingBaseFamily::Qwen4Moe
    );
    assert_eq!(expected_base_policy.adapter_digest, None);
    assert_eq!(expected_base_policy.policy_version, "qwen4-base-v1");
    verify_sequence_logits_parity(
        &base_provider,
        &req0,
        trace0,
        1e-3,
        &format!("{label}-qwen4-turn0"),
    );
    let turn0 = trace0
        .to_rollout_turn_from_context(Some(&expected_base_policy))
        .unwrap();

    // Turn 1: multi-turn tool continuation (same context_epoch=0, prompt grows with tool output).
    let req1 = TextLlmRequest {
        messages: vec![
            Message::user("hello"),
            Message::assistant(out0.text.clone()),
            Message::text(Role::Tool, "ok"),
        ],
        sampling: filtered_sampling,
        max_new_tokens: 5,
        seed: Some(7299),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
    .with_capture_policy_trace(true)
    .with_policy_trace_context(PolicyTraceContext {
        policy_version: Some("qwen4-base-v1".to_string()),
        attempt_id: Some(format!("{label}-att-1")),
        turn_index: 1,
        context_epoch: 0,
        template: None,
        tool_receipts: vec![ToolReceiptRef {
            call_id: "call-0".to_string(),
            tool_name: "inspect".to_string(),
            receipt_digest: sha_ref('7'),
            outcome: "ok".to_string(),
        }],
    });
    let out1 = base_provider.generate(&req1, &mut |_| {}).unwrap();
    let trace1 = out1.policy_trace.as_ref().expect("turn1 policy trace");
    assert!(
        trace1.prompt_token_ids.len() > trace0.prompt_token_ids.len(),
        "tool continuation must expand prompt token sequence"
    );
    assert!(trace1.action_mask[..trace1.prompt_token_ids.len()]
        .iter()
        .all(|&m| m == 0));
    verify_sequence_logits_parity(
        &base_provider,
        &req1,
        trace1,
        1e-3,
        &format!("{label}-qwen4-turn1"),
    );
    let turn1 = trace1
        .to_rollout_turn_from_context(Some(&expected_base_policy))
        .unwrap();

    // Turn 2: context compaction / rewrite (shorter history, context_epoch=1).
    let req2 = TextLlmRequest {
        messages: vec![Message::user("ok")],
        sampling: filtered_sampling,
        max_new_tokens: 4,
        seed: Some(7300),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
    .with_capture_policy_trace(true)
    .with_policy_trace_context(PolicyTraceContext {
        policy_version: Some("qwen4-base-v1".to_string()),
        attempt_id: Some(format!("{label}-att-2")),
        turn_index: 2,
        context_epoch: 1,
        template: None,
        tool_receipts: Vec::new(),
    });
    let out2 = base_provider.generate(&req2, &mut |_| {}).unwrap();
    let trace2 = out2.policy_trace.as_ref().expect("turn2 policy trace");
    verify_sequence_logits_parity(
        &base_provider,
        &req2,
        trace2,
        1e-3,
        &format!("{label}-qwen4-turn2"),
    );
    let turn2 = trace2
        .to_rollout_turn_from_context(Some(&expected_base_policy))
        .unwrap();
    assert_eq!(turn2.context_epoch, 1);

    // Assemble RolloutEpisode + RolloutInterchangeBundle and validate.
    let task = sample_task(label);
    let episode = RolloutEpisode {
        episode_id: format!("{label}-ep-qwen4"),
        attempt_id: format!("{label}-ep-att-1"),
        group_id: format!("{label}-grp-1"),
        retry_index: 0,
        policy: expected_base_policy.clone(),
        turns: vec![turn0, turn1, turn2],
        reward: RewardRecord {
            score: 1.0,
            passed: true,
            grader_digest: task.grader_digest.clone(),
            evidence_digest: sha_ref('8'),
            reproducible: true,
            outcome_kind: EpisodeOutcomeKind::Completed,
        },
        task,
    };
    let bundle = RolloutInterchangeBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_repo: "SceneWorks/inference".to_string(),
        producer_revision: format!("sw-7298-{label}"),
        dataset_manifest_digest: sha_ref('3'),
        fixture_digest: sha_ref('4'),
        split: DatasetSplitKind::Training,
        permissions: sample_permissions(),
        episodes: vec![episode],
    };
    let validated = bundle.validate(Some(&expected_base_policy)).unwrap();
    assert_eq!(validated.turn_count, 3);
    assert!(validated.trainable_token_count >= 3);

    // Wrong template digest must be explicitly refused by the interchange validator.
    let mut wrong_tpl = expected_base_policy.clone();
    wrong_tpl.template.chat_template_sha256 = hex64('9');
    assert!(matches!(
        bundle.validate(Some(&wrong_tpl)).unwrap_err(),
        TrainingContractError::ConflictingTemplateIdentity { .. }
    ));

    // 2. Tiny Qwen3.8 dense: filtered + JSON-constrained + PEFT LoRA adapter identity binding!
    let q38_dir = write_tiny_qwen38_text_snapshot();
    let mut q38_spec = LoadSpec::dense(q38_dir.path().to_string_lossy().into_owned());
    q38_spec.cuda_graphs = Some(cuda_graphs);
    let q38_provider = LlamaProvider::load(&q38_spec).unwrap();
    let req_q38_constrained = TextLlmRequest {
        messages: vec![Message::user("hello")],
        sampling: Sampling {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 12,
            presence_penalty: 0.2,
            presence_penalty_generated_only: false,
            repetition_penalty: 1.1,
            repetition_context: 8,
        },
        max_new_tokens: 6,
        seed: Some(7302),
        constraint: Some(Constraint::Json),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
    .with_capture_policy_trace(true)
    .with_policy_trace_context(PolicyTraceContext {
        policy_version: Some("qwen38-v1".to_string()),
        attempt_id: Some(format!("{label}-q38-json")),
        turn_index: 0,
        context_epoch: 0,
        template: None,
        tool_receipts: Vec::new(),
    });
    let out_q38 = q38_provider
        .generate(&req_q38_constrained, &mut |_| {})
        .unwrap();
    let trace_q38 = out_q38.policy_trace.as_ref().expect("qwen38 policy trace");
    assert_eq!(
        trace_q38.sampling_support.support_kind,
        SamplingSupportKind::Constrained
    );
    assert_eq!(
        trace_q38.sampling_support.constraint_digest.as_deref(),
        Some(Constraint::Json.digest_sha256().as_str())
    );
    let q38_policy = trace_q38
        .policy_identity
        .as_ref()
        .expect("qwen38 policy_identity");
    assert_eq!(q38_policy.base_family, TrainingBaseFamily::Qwen38Dense);
    assert_eq!(q38_policy.adapter_digest, None);
    trace_q38
        .to_rollout_turn_from_context(Some(q38_policy))
        .unwrap();

    // Independently replay JsonConstraint masks against BOTH:
    // 1. Exact incremental decode logits (prefill prompt + 1-token-at-a-time decode, matching
    //    `generate()`'s exact BF16 GEMV/kernel path on CUDA): must match to F32 precision (< 1e-5).
    // 2. Full-sequence `sequence_logits` (batched prefill GEMM): exact to < 1e-4 in F32 (CPU),
    //    and bounded within BF16 GEMM-vs-GEMV rounding (< 5e-3) on CUDA.
    let mut q38_rows: Vec<Vec<f32>> = Vec::new();
    let _ = q38_provider
        .sequence_logits(
            &req_q38_constrained,
            &trace_q38.sampled_token_ids,
            &mut |r| {
                q38_rows.push(r.to_vec());
            },
        )
        .unwrap();
    let inc_rows = replay_incremental_decode_logits(
        &q38_provider,
        &trace_q38.prompt_token_ids,
        &trace_q38.sampled_token_ids,
    );
    let seq_tol = if expect_cuda { 5e-3 } else { 1e-4 };
    let tok_table = q38_provider.tokenizer.constraint_decode_table();
    let stop_u32: Vec<u32> = q38_provider.stop_tokens.iter().map(|&t| t as u32).collect();
    let mut jc = JsonConstraint::new(&tok_table, stop_u32);
    let q38_prompt_len = trace_q38.prompt_token_ids.len();
    let mut q38_history: Vec<i32> = trace_q38
        .prompt_token_ids
        .iter()
        .map(|&t| t as i32)
        .collect();
    for (j, (&tok, &recorded_lp)) in trace_q38
        .sampled_token_ids
        .iter()
        .zip(&trace_q38.processed_logprobs)
        .enumerate()
    {
        let allowed = jc.allowed().to_vec();
        assert!(
            allowed[tok as usize],
            "{label}-qwen38-json step {j}: sampled disallowed token {tok}"
        );
        let inc_ref_lp = processed_token_logprob_f64(
            &inc_rows[j],
            tok,
            &q38_history,
            &req_q38_constrained.sampling,
            q38_prompt_len,
            Some(&allowed),
        )
        .unwrap();
        let inc_err = (f64::from(recorded_lp) - inc_ref_lp).abs();
        assert!(
            inc_err < 1e-5,
            "{label}-qwen38-json incremental step {j} tok={tok}: recorded {recorded_lp} vs inc_ref {inc_ref_lp} (err {inc_err})"
        );
        let ref_lp = processed_token_logprob_f64(
            &q38_rows[q38_prompt_len - 1 + j],
            tok,
            &q38_history,
            &req_q38_constrained.sampling,
            q38_prompt_len,
            Some(&allowed),
        )
        .unwrap();
        let err = (f64::from(recorded_lp) - ref_lp).abs();
        assert!(
            err < seq_tol,
            "{label}-qwen38-json step {j} tok={tok}: recorded {recorded_lp} vs ref {ref_lp} (err {err} >= {seq_tol})"
        );
        jc.accept(tok);
        q38_history.push(tok as i32);
    }

    // 3. Tiny Qwen3.8 dense WITH PEFT LoRA adapter: verifies adapter_digest binding & mismatch refusal.
    let (_adapter_root, adapter_dir) = write_tiny_qwen38_peft_adapter(q38_dir.path());
    let base_cfg_sha = sha256_file_hex(&q38_dir.path().join("config.json")).unwrap();
    let mut adapted_spec = LoadSpec::dense(q38_dir.path().to_string_lossy().into_owned())
        .with_adapter_spec(
            LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().into_owned())
                .with_expected_base_config_sha256(base_cfg_sha)
                .with_expected_base_model("local/tiny-qwen38-dense"),
        );
    adapted_spec.cuda_graphs = Some(cuda_graphs);
    let adapted_provider = LlamaProvider::load(&adapted_spec).unwrap();
    let active_adapter_digest = adapted_provider
        .adapter_identity()
        .expect("adapter installed")
        .adapter_digest
        .clone();
    let req_adapted = TextLlmRequest {
        messages: vec![Message::user("hello")],
        sampling: filtered_sampling,
        max_new_tokens: 5,
        seed: Some(7301),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    }
    .with_capture_policy_trace(true)
    .with_policy_trace_context(PolicyTraceContext {
        policy_version: Some("qwen38-lora-v1".to_string()),
        attempt_id: Some(format!("{label}-lora-0")),
        turn_index: 0,
        context_epoch: 0,
        template: None,
        tool_receipts: Vec::new(),
    });
    let out_adapted = adapted_provider
        .generate(&req_adapted, &mut |_| {})
        .unwrap();
    let trace_adapted = out_adapted
        .policy_trace
        .as_ref()
        .expect("adapted policy trace");
    let adapted_policy = trace_adapted
        .policy_identity
        .as_ref()
        .expect("adapted policy_identity");
    assert_eq!(
        adapted_policy.adapter_digest.as_deref(),
        Some(active_adapter_digest.as_str())
    );
    let adapted_inc = replay_incremental_decode_logits(
        &adapted_provider,
        &trace_adapted.prompt_token_ids,
        &trace_adapted.sampled_token_ids,
    );
    let mut adapted_history: Vec<i32> = trace_adapted
        .prompt_token_ids
        .iter()
        .map(|&t| t as i32)
        .collect();
    let adapted_prompt_len = trace_adapted.prompt_token_ids.len();
    for (j, (&tok, &recorded_lp)) in trace_adapted
        .sampled_token_ids
        .iter()
        .zip(&trace_adapted.processed_logprobs)
        .enumerate()
    {
        let inc_ref_lp = processed_token_logprob_f64(
            &adapted_inc[j],
            tok,
            &adapted_history,
            &req_adapted.sampling,
            adapted_prompt_len,
            None,
        )
        .unwrap();
        let inc_err = (f64::from(recorded_lp) - inc_ref_lp).abs();
        assert!(
            inc_err < 1e-5,
            "{label}-qwen38-lora incremental step {j} tok={tok}: recorded {recorded_lp} vs inc_ref {inc_ref_lp} (err {inc_err})"
        );
        adapted_history.push(tok as i32);
    }
    verify_sequence_logits_parity(
        &adapted_provider,
        &req_adapted,
        trace_adapted,
        seq_tol,
        &format!("{label}-qwen38-lora"),
    );
    trace_adapted
        .to_rollout_turn_from_context(Some(adapted_policy))
        .unwrap();
    let mut base_same_ver = q38_policy.clone();
    base_same_ver.policy_version = "qwen38-lora-v1".to_string();
    assert!(matches!(
        trace_adapted
            .to_rollout_turn_from_context(Some(&base_same_ver))
            .unwrap_err(),
        TrainingContractError::ConflictingAdapterDigest { .. }
    ));
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_policy_trace_qwen4_and_qwen38_filtered_multiturn_and_adapter_proof() {
    run_policy_trace_proof("candle-cpu", false, false);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::policy_trace_proofs::candle_policy_trace_qwen4_and_qwen38_filtered_multiturn_and_adapter_proof");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_cuda_policy_trace_qwen4_and_qwen38_filtered_multiturn_and_adapter_proof() {
    let _device = crate::device::new_cuda_for_test()
        .expect("CUDA device 0 required for CUDA policy trace proof");
    run_policy_trace_proof("candle-cuda", true, true);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::policy_trace_proofs::candle_cuda_policy_trace_qwen4_and_qwen38_filtered_multiturn_and_adapter_proof");
}
