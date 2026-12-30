//! SW-7707: Preregistered supervised and GRPO learning, export, serving reload,
//! cancel/resume parity, and defect-control verification for Qwen4 on Candle (CPU/CUDA),
//! plus pure non-model contract/scorer/defect-control unit tests for ordinary CI.

#[path = "../../test-support/learning_and_resume.rs"]
mod lr;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use candle_core::{DType, Device};
use core_llm::adapter::{LlmAdapterSpec, QwenLoraProjection, SafetensorsDType};
use core_llm::training::{
    checkpoint_artifact_dirs, sha256_bytes_hex, write_peft_adapter, GrpoJobOptions, GrpoJobStatus,
    GrpoSpec, LoraTrainingSpec, NativeTrainingJobSpec, OptimizerSpec, PeftExportConfig,
    PolicyIdentity, ResumeSource, SupervisedJobOptions, SupervisedJobStatus, TrainingBaseFamily,
    TrainingCancelFlag, TrainingObjectiveKind, TrainingRngCursor,
    NATIVE_TRAINING_JOB_SCHEMA_VERSION, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use core_llm::{LoadSpec, Message, Speculative, TextLlm, TextLlmRequest, ThinkingMode};
use serde_json::Value;

use crate::models::qwen35::training::grpo::run_grpo_job_on_model_with_provider_and_state_observer;
use crate::models::qwen35::training::supervised::{
    load_lora_from_peft_dir, run_supervised_lora_job_on_model,
    run_supervised_lora_job_on_model_with_hook,
};
use crate::models::qwen35::training::{
    adapter_geometry_from_config, forward_and_backward_checkpointed,
    run_grpo_job_on_model_with_provider, BaseDtypePolicy, QwenTrainableLora, TrainingBatch,
};
use crate::models::{Qwen35Config, Qwen35Model};
use crate::primitives::Weights;
use crate::LlamaProvider;

// ---------------------------------------------------------------------------
// Pure non-model CI unit tests (no learned model execution; always run in CI)
// ---------------------------------------------------------------------------

#[test]
fn sw7707_preregistered_split_and_independent_scorer_reject_defect_controls() {
    lr::assert_disjoint_split();
    let heldout = lr::heldout_examples();
    let train = lr::train_examples();
    let support = lr::grpo_sampling_support();

    // 1. Independent f64 log-softmax & filtered-support sanity + NaN rejection.
    let uniform = vec![0.0f32; 256];
    let lps = lr::independent_log_softmax_f64(&uniform);
    assert!((lps[0] - -(256.0f64.ln())).abs() < 1e-12);
    let filtered = lr::independent_filtered_logprobs_f64(&uniform, &support);
    let mass: f64 = filtered.iter().map(|&(_, lp)| lp.exp()).sum();
    assert!((mass - 1.0).abs() < 1e-10);
    assert!(
        std::panic::catch_unwind(|| lr::independent_log_softmax_f64(&[0.0f32, f32::NAN])).is_err(),
        "mixed finite/NaN logits must be rejected before f64::max"
    );
    assert!(
        std::panic::catch_unwind(|| {
            lr::independent_filtered_logprobs_f64(&[0.0f32, f32::NAN], &support)
        })
        .is_err(),
        "mixed finite/NaN logits must be rejected in filtered logprobs"
    );
    let heldout_for_nan = heldout.clone();
    assert!(
        std::panic::catch_unwind(move || {
            lr::score_supervised_split(&heldout_for_nan, |seq| {
                let mut rows = vec![vec![0.0f32; 256]; seq.len()];
                rows[3][1] = f32::NAN;
                rows
            })
        })
        .is_err(),
        "score_supervised_split must reject mixed finite/NaN logits"
    );
    let heldout_for_grpo_nan = heldout.clone();
    let support_for_nan = support.clone();
    assert!(
        std::panic::catch_unwind(move || {
            lr::score_grpo_heldout_split(&heldout_for_grpo_nan, &support_for_nan, |_| {
                let mut row = vec![0.0f32; 256];
                row[1] = f32::NAN;
                row
            })
        })
        .is_err(),
        "score_grpo_heldout_split must reject mixed finite/NaN logits"
    );

    // 2. Supervised verifier: accepts genuine improvement, rejects no-op, reversed,
    //    train-only memorization, drifted frozen control, and < 3 updates.
    let base_logits = |seq: &[u32]| -> Vec<Vec<f32>> { vec![vec![0.0f32; 256]; seq.len()] };
    let trained_logits = |seq: &[u32]| -> Vec<Vec<f32>> {
        let cue = seq[2];
        let tgt = if cue == lr::CUE_ALPHA {
            lr::ANS_ALPHA
        } else {
            lr::ANS_BETA
        };
        let mut rows = vec![vec![0.0f32; 256]; seq.len()];
        rows[3][tgt[0] as usize] = 3.0;
        rows[4][tgt[1] as usize] = 3.0;
        rows
    };
    let reversed_logits = |seq: &[u32]| -> Vec<Vec<f32>> {
        let cue = seq[2];
        let tgt = if cue == lr::CUE_ALPHA {
            lr::ANS_ALPHA
        } else {
            lr::ANS_BETA
        };
        let mut rows = vec![vec![0.0f32; 256]; seq.len()];
        rows[3][tgt[0] as usize] = -2.0;
        rows[4][tgt[1] as usize] = -2.0;
        rows
    };
    // Train-only memorization: high logits ONLY on training prefixes, flat on held-out!
    let train_prefixes: std::collections::BTreeSet<[u32; 2]> =
        lr::TRAIN_SPEC.iter().map(|&(p, _, _, _)| p).collect();
    let memorizer_logits = |seq: &[u32]| -> Vec<Vec<f32>> {
        if train_prefixes.contains(&[seq[0], seq[1]]) {
            trained_logits(seq)
        } else {
            base_logits(seq)
        }
    };

    let base_eval = lr::score_supervised_split(&heldout, base_logits);
    let frozen_eval = lr::score_supervised_split(&heldout, base_logits);
    let trained_eval = lr::score_supervised_split(&heldout, trained_logits);
    let reversed_eval = lr::score_supervised_split(&heldout, reversed_logits);
    let mem_train_eval = lr::score_supervised_split(&train, memorizer_logits);
    let mem_heldout_eval = lr::score_supervised_split(&heldout, memorizer_logits);

    lr::verify_supervised_learning(
        &lr::SUPERVISED_PREREG,
        4,
        &base_eval,
        &frozen_eval,
        &trained_eval,
    )
    .expect("genuine held-out improvement must pass");
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            4,
            &base_eval,
            &frozen_eval,
            &base_eval
        )
        .is_err(),
        "no-op control must fail"
    );
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            4,
            &base_eval,
            &frozen_eval,
            &reversed_eval
        )
        .is_err(),
        "reversed-update control must fail"
    );
    // Memorizer beats baseline on train split, yet MUST fail on held-out split.
    assert!(
        base_eval.mean_ce - mem_train_eval.mean_ce > lr::SUPERVISED_PREREG.min_ce_drop,
        "memorizer control should improve train split"
    );
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            4,
            &base_eval,
            &frozen_eval,
            &mem_heldout_eval
        )
        .is_err(),
        "train-only memorization control must fail on held-out split"
    );
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            2,
            &base_eval,
            &frozen_eval,
            &trained_eval
        )
        .is_err(),
        "< 3 updates must fail"
    );
    let mut nan_sup_ce = trained_eval.clone();
    nan_sup_ce.mean_ce = f64::NAN;
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            4,
            &base_eval,
            &frozen_eval,
            &nan_sup_ce
        )
        .is_err(),
        "NaN mean_ce must fail verify_supervised_learning"
    );
    let mut nan_sup_pref = trained_eval.clone();
    nan_sup_pref.mean_preference = f64::NAN;
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            4,
            &base_eval,
            &frozen_eval,
            &nan_sup_pref
        )
        .is_err(),
        "NaN mean_preference must fail verify_supervised_learning"
    );

    // 3. GRPO verifier & independent replay: accepts valid group, rejects stale policy,
    //    permuted rewards, tampered logprobs, and zero updates.
    let grpo_base = lr::score_grpo_heldout_split(&heldout, &support, |_| vec![0.0f32; 256]);
    let grpo_trained = lr::score_grpo_heldout_split(&heldout, &support, |prompt| {
        let cue = prompt[prompt.len() - 2];
        let mut row = vec![0.0f32; 256];
        for tok in 0..248u32 {
            if lr::is_rewarded_action(cue, tok) {
                row[tok as usize] = 1.5;
            }
        }
        row
    });
    lr::verify_grpo_learning(&lr::GRPO_PREREG, 3, &grpo_base, &grpo_base, &grpo_trained)
        .expect("genuine GRPO held-out improvement must pass");
    assert!(
        lr::verify_grpo_learning(&lr::GRPO_PREREG, 3, &grpo_base, &grpo_base, &grpo_base).is_err(),
        "zero-update GRPO control must fail"
    );
    let mut nan_grpo_rew = grpo_trained.clone();
    nan_grpo_rew.mean_expected_reward = f64::NAN;
    assert!(
        lr::verify_grpo_learning(&lr::GRPO_PREREG, 3, &grpo_base, &grpo_base, &nan_grpo_rew)
            .is_err(),
        "NaN mean_expected_reward must fail verify_grpo_learning"
    );
    let mut nan_grpo_odds = grpo_trained.clone();
    nan_grpo_odds.mean_rewarded_odds = f64::NAN;
    assert!(
        lr::verify_grpo_learning(&lr::GRPO_PREREG, 3, &grpo_base, &grpo_base, &nan_grpo_odds)
            .is_err(),
        "NaN mean_rewarded_odds must fail verify_grpo_learning"
    );

    let policy = PolicyIdentity {
        policy_version: "grpo-step-1".to_string(),
        base_family: TrainingBaseFamily::Qwen4Moe,
        base_model_repo: "synthetic/qwen4".to_string(),
        base_model_revision: "rev1".to_string(),
        base_config_sha256: sha256_bytes_hex(b"cfg"),
        adapter_digest: Some(format!("sha256:{}", sha256_bytes_hex(b"adapter-1"))),
        template: lr::synthetic_template_identity("unit"),
    };
    let mut rng = TrainingRngCursor::new(lr::GRPO_SEED);
    let mut good_bundle = None;
    for ord in 0..16u32 {
        let b = lr::sample_fresh_grpo_group(
            &train[0],
            &policy,
            &support,
            lr::GRPO_GROUP_SIZE,
            ord,
            &mut rng,
            |_| vec![0.0f32; 256],
        );
        if lr::make_permuted_reward_bundle(&b).is_some() {
            good_bundle = Some(b);
            break;
        }
    }
    let good_bundle = good_bundle.expect("mixed-reward group sampled");
    lr::independently_replay_grpo_group(
        &good_bundle,
        &policy,
        lr::GRPO_PREREG.max_replay_logprob_err,
        |_| vec![0.0f32; 256],
    )
    .expect("valid group must pass independent replay");

    let mut stale_policy = policy.clone();
    stale_policy.policy_version = "grpo-step-0".to_string();
    assert!(
        lr::independently_replay_grpo_group(
            &good_bundle,
            &stale_policy,
            lr::GRPO_PREREG.max_replay_logprob_err,
            |_| vec![0.0f32; 256],
        )
        .is_err(),
        "stale policy must fail independent replay"
    );

    let permuted = lr::make_permuted_reward_bundle(&good_bundle).unwrap();
    assert!(
        lr::independently_replay_grpo_group(
            &permuted,
            &policy,
            lr::GRPO_PREREG.max_replay_logprob_err,
            |_| vec![0.0f32; 256],
        )
        .is_err(),
        "permuted reward association must fail independent replay"
    );

    let mut bad_lp = good_bundle.clone();
    bad_lp.episodes[0].turns[0].processed_logprobs[0] += 0.25;
    assert!(
        lr::independently_replay_grpo_group(
            &bad_lp,
            &policy,
            lr::GRPO_PREREG.max_replay_logprob_err,
            |_| vec![0.0f32; 256],
        )
        .is_err(),
        "tampered logprob must fail independent replay"
    );

    // 4. Resume trajectory parity verifier rejects reset moments, reset RNG, and stale adapter.
    let snap = lr::ResumeTrajectorySnapshot {
        step: 3,
        optimizer_step: 3,
        next_sample_id: "sample-3".to_string(),
        loss: 1.25,
        grad_norm: 0.42,
        clipped_grad_norm: 0.42,
        rng_draw_counter: 12,
        rng_step_cursor: 3,
        adapter_digest: format!("sha256:{}", sha256_bytes_hex(b"step3")),
        optimizer_tensors: BTreeMap::from([("m.w".to_string(), vec![0.1, -0.2])]),
        serving_heldout_logits: vec![vec![0.5, -0.5]],
    };
    lr::verify_resume_parity(&snap, &snap, 1e-6, 1e-6).expect("identical snapshot passes");

    let mut reset_moments = snap.clone();
    reset_moments
        .optimizer_tensors
        .insert("m.w".to_string(), vec![0.0, 0.0]);
    assert!(lr::verify_resume_parity(&snap, &reset_moments, 1e-6, 1e-6).is_err());

    let mut reset_rng = snap.clone();
    reset_rng.rng_draw_counter = 4;
    assert!(lr::verify_resume_parity(&snap, &reset_rng, 1e-6, 1e-6).is_err());

    let mut stale_adapter = snap.clone();
    stale_adapter.adapter_digest = format!("sha256:{}", sha256_bytes_hex(b"step1"));
    assert!(lr::verify_resume_parity(&snap, &stale_adapter, 1e-6, 1e-6).is_err());
}

#[test]
fn sw_f413_qualification_evidence_emitter_emits_sealed_bundles() {
    use lr::qualification_evidence as qe;

    let tmp = tempfile::tempdir().expect("tempdir");
    let peft_dir = tmp.path().join("peft");
    fs::create_dir_all(&peft_dir).unwrap();
    fs::write(peft_dir.join("adapter_config.json"), b"{\"r\":4}\n").unwrap();
    fs::write(peft_dir.join("adapter_model.safetensors"), b"fake-adapter").unwrap();
    let cfg_path = tmp.path().join("config.json");
    fs::write(&cfg_path, b"{\"model_type\":\"qwen4\"}\n").unwrap();

    let heldout = lr::heldout_examples();
    let base_eval = lr::score_supervised_split(&heldout, |seq| vec![vec![0.0f32; 256]; seq.len()]);
    let trained_eval = lr::score_supervised_split(&heldout, |seq| {
        let cue = seq[2];
        let tgt = if cue == lr::CUE_ALPHA {
            lr::ANS_ALPHA
        } else {
            lr::ANS_BETA
        };
        let mut rows = vec![vec![0.0f32; 256]; seq.len()];
        rows[3][tgt[0] as usize] = 3.0;
        rows[4][tgt[1] as usize] = 3.0;
        rows
    });
    let opt_tensors = BTreeMap::from([
        ("master.w".to_string(), vec![0.1f32, 0.2]),
        ("m.w".to_string(), vec![0.01f32, 0.02]),
        ("v.w".to_string(), vec![0.001f32, 0.002]),
    ]);
    let resume = qe::ResumeEvidenceParams {
        cancel_after_step: 2,
        checkpoint_sha256: sha256_bytes_hex(b"ckpt"),
        uninterrupted_rng_cursor_sha256: qe::rng_cursor_sha256(12, 6),
        resumed_rng_cursor_sha256: qe::rng_cursor_sha256(12, 6),
        uninterrupted_next_sample_id: "rng-4".to_string(),
        resumed_next_sample_id: "rng-4".to_string(),
        uninterrupted_step_losses: &[2.4, 2.2, 2.1, 2.0],
        resumed_step_losses: &[2.4, 2.2, 2.1, 2.0],
        uninterrupted_adapter_sha256: sha256_bytes_hex(b"adp"),
        resumed_adapter_sha256: sha256_bytes_hex(b"adp"),
        uninterrupted_optimizer_sha256: sha256_bytes_hex(b"opt"),
        resumed_optimizer_sha256: sha256_bytes_hex(b"opt"),
        uninterrupted_optimizer_tensors: &opt_tensors,
        resumed_optimizer_tensors: &opt_tensors,
    };
    let meta = qe::ProofBindingMeta {
        family: "qwen4",
        backend: "candle-cuda",
        objective: "supervised",
        package: "candle-llm",
        target: "candle_llm",
        fqn: "learning_and_resume_tests::candle_qwen4_supervised_learning_export_resume_and_controls_proof",
        actual_device: "candle-cuda",
        cargo_features: &["model-inference-proof"],
    };
    let out_root = tmp.path().join("out");
    let emitted = lr::emit_supervised_qualification_evidence_to_dir(
        &out_root,
        &meta,
        &[qe::LoadedFileRecord::from_path("config", &cfg_path)],
        6,
        &base_eval,
        &base_eval,
        &trained_eval,
        &peft_dir,
        &format!("sha256:{}", sha256_bytes_hex(b"adp")),
        true,
        &resume,
    );
    assert!(emitted.is_file());
    assert!(emitted
        .parent()
        .unwrap()
        .join("replay_inputs/splits/heldout.json")
        .is_file());
    let parsed: Value = serde_json::from_slice(&fs::read(&emitted).unwrap()).unwrap();
    assert_eq!(parsed["schema"], qe::EVIDENCE_SCHEMA);
    assert_eq!(parsed["rule_version"], qe::RULE_VERSION);
    assert!(parsed["binding_digest"].as_str().unwrap().len() == 64);
    assert_eq!(
        parsed["resume_evidence"]["uninterrupted"]["rng_cursor_sha256"],
        parsed["resume_evidence"]["resumed"]["rng_cursor_sha256"]
    );
    assert_eq!(
        parsed["resume_evidence"]["uninterrupted"]["next_sample_id"],
        parsed["resume_evidence"]["resumed"]["next_sample_id"]
    );
    // Verify Python float formatting edge cases match CPython json.dumps
    assert_eq!(qe::format_python_f64(0.0), "0.0");
    assert_eq!(qe::format_python_f64(1.0), "1.0");
    assert_eq!(qe::format_python_f64(1e-5), "1e-05");
    assert_eq!(qe::format_python_f64(1.25e-5), "1.25e-05");
    assert_eq!(qe::format_python_f64(1e-4), "0.0001");
    assert_eq!(qe::format_python_f64(1e16), "1e+16");

    // If an external caller sets TRAINER_QUALIFICATION_OUTPUT_DIR, also emit there for cross-language verification.
    lr::emit_supervised_qualification_evidence_if_requested(
        &meta,
        &[qe::LoadedFileRecord::from_path("config", &cfg_path)],
        6,
        &base_eval,
        &base_eval,
        &trained_eval,
        &peft_dir,
        &format!("sha256:{}", sha256_bytes_hex(b"adp")),
        true,
        &resume,
    );
}

// ---------------------------------------------------------------------------
// Helpers for Candle Qwen4 model-inference proofs
// ---------------------------------------------------------------------------

fn synthetic_tokenizer_json(vocab_size: usize) -> String {
    let special = ["<think>", "</think>", "<tool_call>", "</tool_call>"];
    let special_start = vocab_size - special.len() - 1;
    let mut vocab = serde_json::Map::new();
    for i in 0..vocab_size {
        if i >= special_start && i < special_start + special.len() {
            vocab.insert(special[i - special_start].to_string(), serde_json::json!(i));
        } else {
            vocab.insert(format!("t{i}"), serde_json::json!(i));
        }
    }
    let added_tokens: Vec<serde_json::Value> = special
        .iter()
        .enumerate()
        .map(|(offset, tok)| {
            serde_json::json!({
                "id": special_start + offset,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
    })
    .to_string()
}

fn stage_qwen4_tiny_for_serving(dst: &Path) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4/tiny");
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file() {
            fs::copy(&path, dst.join(entry.file_name())).unwrap();
        }
    }
    fs::write(dst.join("tokenizer.json"), synthetic_tokenizer_json(256)).unwrap();
    fs::write(
        dst.join("tokenizer_config.json"),
        serde_json::json!({
            "bos_token": "",
            "eos_token": "t250",
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        dst.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": [250] }).to_string(),
    )
    .unwrap();
    #[cfg(feature = "model-inference-proof")]
    core_llm::adapter::write_qwen4_proof_base(dst, dst).unwrap();
}

fn load_tiny_qwen4_model(dir: &Path, device: &Device) -> (Qwen35Model, BaseDtypePolicy) {
    let cfg_val: Value =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let (dtype, policy) = if device.is_cuda() {
        (DType::BF16, BaseDtypePolicy::Bf16Only)
    } else {
        (DType::F32, BaseDtypePolicy::AllowF32ProofBase)
    };
    let weights = Weights::from_dir(dir, device).unwrap();
    let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    };
    let model = Qwen35Model::from_weights_dtype(&weights, prefix, cfg, None, dtype).unwrap();
    (model, policy)
}

fn qwen4_lora_spec() -> LoraTrainingSpec {
    let target_modules: Vec<String> = QwenLoraProjection::QWEN4
        .iter()
        .filter(|p| !p.is_expert_parameter())
        .map(|p| p.peft_suffix().to_string())
        .collect();
    let target_parameters: Vec<String> = QwenLoraProjection::QWEN4
        .iter()
        .filter(|p| p.is_expert_parameter())
        .map(|p| p.peft_suffix().to_string())
        .collect();
    LoraTrainingSpec {
        rank: 4,
        alpha: 8.0,
        use_rslora: true,
        target_modules,
        target_parameters,
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: lr::LORA_INIT_SEED,
    }
}

fn tokens_prompt(ids: &[u32]) -> String {
    ids.iter()
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn load_serving_provider(
    snapshot_dir: &Path,
    config_sha256: &str,
    peft_dir: Option<&Path>,
) -> LlamaProvider {
    let mut spec = LoadSpec::dense(snapshot_dir.to_string_lossy());
    if let Some(peft) = peft_dir {
        spec = spec.with_adapter_spec(
            LlmAdapterSpec::from_source(peft.to_string_lossy())
                .with_expected_base_model(snapshot_dir.to_string_lossy())
                .with_expected_base_config_sha256(config_sha256.to_string()),
        );
    }
    LlamaProvider::load(&spec).expect("LlamaProvider::load must succeed")
}

fn provider_prompt_next_logits(provider: &LlamaProvider, prompt: &[u32]) -> Vec<f32> {
    let req = TextLlmRequest {
        messages: vec![Message::user(tokens_prompt(prompt))],
        max_new_tokens: 1,
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        ..Default::default()
    };
    let mut last = Vec::new();
    provider
        .sequence_logits(&req, &[], &mut |row| last = row.to_vec())
        .expect("LlamaProvider::sequence_logits must succeed");
    assert!(!last.is_empty());
    last
}

fn reloaded_qwen4_sequence_logits(
    snap: &Path,
    device: &Device,
    job: &NativeTrainingJobSpec,
    peft_dir: Option<&Path>,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    let (fresh_model, policy) = load_tiny_qwen4_model(snap, device);
    let lora = if let Some(dir) = peft_dir {
        load_lora_from_peft_dir(&fresh_model, job, dir, policy)
            .expect("reload exported Qwen4 PEFT adapter")
    } else {
        QwenTrainableLora::init_from_job(&fresh_model, job, policy).unwrap()
    };
    crate::models::qwen35::training::forward_logits(&fresh_model, &lora, &[tokens.to_vec()])
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap()
}

fn reloaded_qwen4_prompt_next_logits(
    snap: &Path,
    device: &Device,
    job: &NativeTrainingJobSpec,
    peft_dir: Option<&Path>,
    prompt: &[u32],
) -> Vec<f32> {
    reloaded_qwen4_sequence_logits(snap, device, job, peft_dir, prompt)
        .into_iter()
        .last()
        .unwrap()
}

// ---------------------------------------------------------------------------
// Explicit model-inference proofs (registered in scripts/ci/model-inference-proofs.json)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_qwen4_supervised_learning_export_resume_and_controls_proof() {
    lr::assert_disjoint_split();
    let (_cuda_guard, device) = crate::models::block_draft::tests::proof_device();
    let tmp = tempfile::tempdir().unwrap();
    let snap = tmp.path().join("qwen4-tiny");
    stage_qwen4_tiny_for_serving(&snap);
    let base_spec = lr::qwen4_tiny_base_spec(&snap);
    let template = lr::synthetic_template_identity("candle-qwen4-sft");
    let dataset = lr::build_supervised_dataset_bundle("candle-qwen4-sft", template.clone());
    let heldout = lr::heldout_examples();
    let train = lr::train_examples();

    let dataset_digest = dataset.validate(Some(&template)).unwrap().dataset_digest;
    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-candle-qwen4-sft".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base: base_spec.clone(),
        lora: qwen4_lora_spec(),
        template,
        dataset_digest,
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "sw-7707-v1".to_string(),
        optimizer: OptimizerSpec {
            lr: 5e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            grad_accum_steps: lr::SUPERVISED_GRAD_ACCUM_STEPS,
        },
        grpo: None,
        seed: lr::SUPERVISED_SEED,
        max_steps: lr::SUPERVISED_MAX_STEPS,
        max_seq_len: 32,
        memory_budget_bytes: 16u64 << 30,
    };

    // Baseline evaluated on starting policy (fresh model, zero-B initial adapter).
    let baseline_eval = lr::score_supervised_split(&heldout, |seq| {
        reloaded_qwen4_sequence_logits(&snap, &device, &job, None, seq)
    });

    // Uninterrupted 4-step supervised training with checkpoint at step 2 and step 4.
    let (model, policy) = load_tiny_qwen4_model(&snap, &device);
    let unint_peft = tmp.path().join("sft-unint-peft");
    let unint_resume = tmp.path().join("sft-unint-resume");
    let unint_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: unint_peft.clone(),
            resume_output_dir: unint_resume.clone(),
            resume_from: None,
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
    )
    .expect("uninterrupted Qwen4 supervised job must succeed");
    assert_eq!(unint_report.status, SupervisedJobStatus::Completed);
    assert_eq!(unint_report.steps_completed, lr::SUPERVISED_MAX_STEPS);
    assert_eq!(
        unint_report.frozen_base_digest_before,
        unint_report.frozen_base_digest_after
    );

    // Reload exported adapter in fresh public serving LlamaProvider + verify digest & generation.
    let final_peft_receipt = unint_report.peft_receipt.as_ref().unwrap();
    let final_resume_receipt = unint_report.resume_receipt.as_ref().unwrap();
    let trained_provider = load_serving_provider(
        &snap,
        &base_spec.config_sha256,
        Some(&final_peft_receipt.peft_dir),
    );
    assert_eq!(
        trained_provider
            .adapter_identity()
            .expect("adapter_identity")
            .adapter_digest,
        final_peft_receipt.adapter_digest
    );
    let gen_out = trained_provider
        .generate(
            &TextLlmRequest {
                messages: vec![Message::user(tokens_prompt(&heldout[0].prompt_tokens))],
                max_new_tokens: 2,
                seed: Some(lr::SUPERVISED_SEED),
                thinking: ThinkingMode::Disabled,
                speculative: Some(Speculative::Off),
                ..Default::default()
            },
            &mut |_| {},
        )
        .expect("serving generation with reloaded supervised PEFT must succeed");
    assert!(gen_out.usage.generated_tokens > 0);

    // Frozen control: fresh base model after training (proves base weights untouched).
    let frozen_eval = lr::score_supervised_split(&heldout, |seq| {
        reloaded_qwen4_sequence_logits(&snap, &device, &job, None, seq)
    });
    let trained_eval = lr::score_supervised_split(&heldout, |seq| {
        reloaded_qwen4_sequence_logits(
            &snap,
            &device,
            &job,
            Some(&final_peft_receipt.peft_dir),
            seq,
        )
    });
    lr::verify_supervised_learning(
        &lr::SUPERVISED_PREREG,
        unint_report.steps_completed,
        &baseline_eval,
        &frozen_eval,
        &trained_eval,
    )
    .unwrap_or_else(|e| {
        panic!(
            "Candle Qwen4 supervised learning failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
        )
    });

    // AC1 Defect controls on the real model:
    // (a) No-op control fails.
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            unint_report.steps_completed,
            &baseline_eval,
            &frozen_eval,
            &frozen_eval,
        )
        .is_err(),
        "no-op control must fail"
    );
    // (b) Reversed-update control (stepping in +grad direction) fails.
    let rev_lora = QwenTrainableLora::init_from_job(&model, &job, policy).unwrap();
    let seq0 = train[0].full_target_sequence();
    let batch0 = TrainingBatch {
        input_ids: vec![seq0[..seq0.len() - 1].to_vec()],
        target_ids: vec![seq0[1..].to_vec()],
        loss_mask: vec![vec![0.0, 0.0, 0.0, 1.0, 1.0]],
    };
    let rev_step = forward_and_backward_checkpointed(&model, &rev_lora, &batch0).unwrap();
    for var in rev_lora.trainable_vars() {
        if let Some(g) = rev_step.grads.get(var.as_tensor()) {
            let updated =
                (var.as_tensor() + (g.to_dtype(DType::F32).unwrap() * 0.2).unwrap()).unwrap();
            var.set(&updated).unwrap();
        }
    }
    let rev_eval = lr::score_supervised_split(&heldout, |seq| {
        crate::models::qwen35::training::forward_logits(&model, &rev_lora, &[seq.to_vec()])
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
    });
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            unint_report.steps_completed,
            &baseline_eval,
            &frozen_eval,
            &rev_eval,
        )
        .is_err(),
        "reversed-update control must fail"
    );
    // (c) Train-only memorization control (genuine adapter trained on mismatched target mapping:
    //     improves training split over baseline while failing preregistered held-out verification).
    let mem_train = lr::memorization_control_train_examples();
    let mem_dataset = lr::build_supervised_dataset_bundle_from_examples(
        "candle-qwen4-sft-mem",
        job.template.clone(),
        &mem_train,
    );
    let mem_dataset_digest = mem_dataset
        .validate(Some(&job.template))
        .unwrap()
        .dataset_digest;
    let mem_job = NativeTrainingJobSpec {
        job_id: "sw7707-candle-qwen4-sft-mem".to_string(),
        dataset_digest: mem_dataset_digest,
        ..job.clone()
    };
    let baseline_mem_train_eval = lr::score_supervised_split(&mem_train, |seq| {
        reloaded_qwen4_sequence_logits(&snap, &device, &job, None, seq)
    });
    let mem_report = run_supervised_lora_job_on_model(
        &model,
        &mem_job,
        &mem_dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-mem-peft"),
            resume_output_dir: tmp.path().join("sft-mem-resume"),
            resume_from: None,
            checkpoint_every_steps: lr::SUPERVISED_MAX_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
    )
    .expect("train-only memorization control job must run");
    let mem_peft = mem_report.peft_receipt.as_ref().unwrap();
    let memorizer_on_train = lr::score_supervised_split(&mem_train, |seq| {
        reloaded_qwen4_sequence_logits(&snap, &device, &mem_job, Some(&mem_peft.peft_dir), seq)
    });
    let memorizer_on_heldout = lr::score_supervised_split(&heldout, |seq| {
        reloaded_qwen4_sequence_logits(&snap, &device, &mem_job, Some(&mem_peft.peft_dir), seq)
    });
    assert!(
        baseline_mem_train_eval.mean_ce - memorizer_on_train.mean_ce
            > lr::SUPERVISED_PREREG.min_ce_drop,
        "memorization control must genuinely improve its training split: baseline={:?} mem_train={:?}",
        baseline_mem_train_eval,
        memorizer_on_train
    );
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            mem_report.steps_completed,
            &baseline_eval,
            &frozen_eval,
            &memorizer_on_heldout,
        )
        .is_err(),
        "train-only memorization control must fail held-out verification"
    );

    // AC3: Run an interrupted job that cancels after committed step 2, then resume from THAT
    // cancelled run's step-2 checkpoint to step 6.
    let cancel_flag = TrainingCancelFlag::new();
    let cancel_flag_hook = cancel_flag.clone();
    let mut cancel_hook = move |step: u32, micro_idx: usize| {
        if step == lr::SUPERVISED_CANCEL_AFTER_STEP + 1 && micro_idx == 0 {
            cancel_flag_hook.cancel();
        }
    };
    let cancelled_report = run_supervised_lora_job_on_model_with_hook(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-cancelled-peft"),
            resume_output_dir: tmp.path().join("sft-cancelled-resume"),
            resume_from: None,
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: cancel_flag,
        },
        policy,
        0,
        Some(&mut cancel_hook),
    )
    .expect("cancelled Qwen4 supervised job must return Cancelled report");
    assert!(
        matches!(
            cancelled_report.status,
            SupervisedJobStatus::Cancelled {
                last_committed_step,
                cancelled_resume_dir: Some(_),
            } if last_committed_step == lr::SUPERVISED_CANCEL_AFTER_STEP
        ),
        "expected Cancelled status at step {}, got {:?}",
        lr::SUPERVISED_CANCEL_AFTER_STEP,
        cancelled_report.status
    );
    assert_eq!(
        cancelled_report.steps_completed,
        lr::SUPERVISED_CANCEL_AFTER_STEP
    );
    let step2_peft = cancelled_report
        .peft_receipt
        .as_ref()
        .unwrap()
        .peft_dir
        .clone();
    let step2_resume = cancelled_report
        .resume_receipt
        .as_ref()
        .unwrap()
        .resume_dir
        .clone();
    assert!(step2_peft.is_dir() && step2_resume.is_dir());

    let resumed_peft = tmp.path().join("sft-resumed-peft");
    let resumed_resume = tmp.path().join("sft-resumed-resume");
    let resumed_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: resumed_peft.clone(),
            resume_output_dir: resumed_resume.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
    )
    .expect("resumed Qwen4 supervised job must succeed");
    assert_eq!(resumed_report.status, SupervisedJobStatus::Completed);
    assert_eq!(resumed_report.steps_completed, lr::SUPERVISED_MAX_STEPS);

    let resumed_peft_receipt = resumed_report.peft_receipt.as_ref().unwrap();
    let resumed_resume_receipt = resumed_report.resume_receipt.as_ref().unwrap();
    let resumed_provider = load_serving_provider(
        &snap,
        &base_spec.config_sha256,
        Some(&resumed_peft_receipt.peft_dir),
    );

    let unint_last = unint_report.step_records.last().unwrap();
    let resumed_last = resumed_report.step_records.last().unwrap();
    let unint_snap = lr::ResumeTrajectorySnapshot {
        step: unint_last.step,
        optimizer_step: unint_report.optimizer_steps_completed,
        next_sample_id: format!("rng-{}", unint_report.step_records[2].rng_draw_counter),
        loss: unint_last.loss,
        grad_norm: unint_last.grad_norm,
        clipped_grad_norm: unint_last.clipped_grad_norm,
        rng_draw_counter: unint_last.rng_draw_counter,
        rng_step_cursor: u64::from(unint_last.step),
        adapter_digest: final_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &final_resume_receipt.resume_dir,
        ),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| provider_prompt_next_logits(&trained_provider, &ex.prompt_tokens))
            .collect(),
    };
    let resumed_snap = lr::ResumeTrajectorySnapshot {
        step: resumed_last.step,
        optimizer_step: resumed_report.optimizer_steps_completed,
        next_sample_id: format!("rng-{}", resumed_report.step_records[0].rng_draw_counter),
        loss: resumed_last.loss,
        grad_norm: resumed_last.grad_norm,
        clipped_grad_norm: resumed_last.clipped_grad_norm,
        rng_draw_counter: resumed_last.rng_draw_counter,
        rng_step_cursor: u64::from(resumed_last.step),
        adapter_digest: resumed_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &resumed_resume_receipt.resume_dir,
        ),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| provider_prompt_next_logits(&resumed_provider, &ex.prompt_tokens))
            .collect(),
    };
    lr::verify_resume_parity(&unint_snap, &resumed_snap, 1e-4, 1e-4)
        .expect("resumed Qwen4 supervised trajectory must match uninterrupted");

    // AC3 Resume defect controls:
    // (1) Resetting moments after step 2 fails frozen comparison.
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zero_moment_resume = tmp.path().join("sft-zero-moment-resume");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zero_moment_resume, &zeroed_opt);
    let zm_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-zm-peft"),
            resume_output_dir: tmp.path().join("sft-zm-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: zero_moment_resume,
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
    )
    .expect("re-sealed zero-moment resume runs so we can observe divergence");
    let zm_peft = zm_report.peft_receipt.as_ref().unwrap();
    let zm_res = zm_report.resume_receipt.as_ref().unwrap();
    let zm_last = zm_report.step_records.last().unwrap();
    let zm_snap = lr::ResumeTrajectorySnapshot {
        step: zm_last.step,
        optimizer_step: zm_report.optimizer_steps_completed,
        next_sample_id: format!("rng-{}", zm_report.step_records[0].rng_draw_counter),
        loss: zm_last.loss,
        grad_norm: zm_last.grad_norm,
        clipped_grad_norm: zm_last.clipped_grad_norm,
        rng_draw_counter: zm_last.rng_draw_counter,
        rng_step_cursor: u64::from(zm_last.step),
        adapter_digest: zm_peft.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&zm_res.resume_dir),
        serving_heldout_logits: unint_snap.serving_heldout_logits.clone(),
    };
    assert!(
        lr::verify_resume_parity(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err(),
        "resetting moments after step 2 must fail frozen comparison"
    );

    // (2) Resetting RNG after step 2 fails frozen comparison.
    let reset_rng_resume = tmp.path().join("sft-reset-rng-resume");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &reset_rng_resume);
    let rr_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-rr-peft"),
            resume_output_dir: tmp.path().join("sft-rr-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: reset_rng_resume,
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
    )
    .expect("re-sealed reset-rng resume runs so we can observe divergence");
    let rr_last = rr_report.step_records.last().unwrap();
    let rr_snap = lr::ResumeTrajectorySnapshot {
        step: rr_last.step,
        optimizer_step: rr_report.optimizer_steps_completed,
        next_sample_id: format!("rng-{}", rr_report.step_records[0].rng_draw_counter),
        loss: rr_last.loss,
        grad_norm: rr_last.grad_norm,
        clipped_grad_norm: rr_last.clipped_grad_norm,
        rng_draw_counter: rr_last.rng_draw_counter,
        rng_step_cursor: u64::from(rr_last.step),
        adapter_digest: rr_report
            .peft_receipt
            .as_ref()
            .unwrap()
            .adapter_digest
            .clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &rr_report.resume_receipt.as_ref().unwrap().resume_dir,
        ),
        serving_heldout_logits: unint_snap.serving_heldout_logits.clone(),
    };
    assert!(
        lr::verify_resume_parity(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err(),
        "resetting RNG after step 2 must fail frozen comparison"
    );

    // (3) Loading a stale adapter with step-2 resume is refused by verify_resume_peft_binding.
    let stale_err = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-stale-peft"),
            resume_output_dir: tmp.path().join("sft-stale-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: final_peft_receipt.peft_dir.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        policy,
    );
    assert!(
        stale_err.is_err(),
        "loading mismatched/stale adapter with step-2 resume must fail"
    );

    // Sanity: verify load_lora_from_peft_dir reloads cleanly too.
    let _reloaded_lora =
        load_lora_from_peft_dir(&model, &job, &final_peft_receipt.peft_dir, policy)
            .expect("load_lora_from_peft_dir must succeed");

    {
        use lr::qualification_evidence as qe;
        let actual_dev = if device.is_cuda() {
            "candle-cuda"
        } else if device.is_metal() {
            "candle-metal"
        } else {
            "candle-cpu"
        };
        let unint_losses: Vec<f64> = unint_report.step_records.iter().map(|r| r.loss).collect();
        let mut resumed_losses: Vec<f64> = cancelled_report
            .step_records
            .iter()
            .map(|r| r.loss)
            .collect();
        resumed_losses.extend(resumed_report.step_records.iter().map(|r| r.loss));
        let meta = qe::ProofBindingMeta {
            family: "qwen4",
            backend: "candle-cuda",
            objective: "supervised",
            package: "candle-llm",
            target: "candle_llm",
            fqn: "learning_and_resume_tests::candle_qwen4_supervised_learning_export_resume_and_controls_proof",
            actual_device: actual_dev,
            cargo_features: qe::default_cargo_features(),
        };
        let resume_params = qe::ResumeEvidenceParams {
            cancel_after_step: lr::SUPERVISED_CANCEL_AFTER_STEP,
            checkpoint_sha256: qe::file_sha256_or_hash(
                &step2_resume.join(core_llm::training::RESUME_COMPLETE_FILENAME),
                "step2-complete",
            ),
            uninterrupted_rng_cursor_sha256: qe::rng_cursor_sha256(
                unint_snap.rng_draw_counter,
                unint_snap.rng_step_cursor,
            ),
            resumed_rng_cursor_sha256: qe::rng_cursor_sha256(
                resumed_snap.rng_draw_counter,
                resumed_snap.rng_step_cursor,
            ),
            uninterrupted_next_sample_id: unint_snap.next_sample_id.clone(),
            resumed_next_sample_id: resumed_snap.next_sample_id.clone(),
            uninterrupted_step_losses: &unint_losses,
            resumed_step_losses: &resumed_losses,
            uninterrupted_adapter_sha256: unint_snap.adapter_digest.clone(),
            resumed_adapter_sha256: resumed_snap.adapter_digest.clone(),
            uninterrupted_optimizer_sha256: qe::file_sha256_or_hash(
                &final_resume_receipt
                    .resume_dir
                    .join(core_llm::training::RESUME_OPTIMIZER_FILENAME),
                "unint-opt",
            ),
            resumed_optimizer_sha256: qe::file_sha256_or_hash(
                &resumed_resume_receipt
                    .resume_dir
                    .join(core_llm::training::RESUME_OPTIMIZER_FILENAME),
                "resumed-opt",
            ),
            uninterrupted_optimizer_tensors: &unint_snap.optimizer_tensors,
            resumed_optimizer_tensors: &resumed_snap.optimizer_tensors,
        };
        lr::emit_supervised_qualification_evidence_if_requested(
            &meta,
            &[
                qe::LoadedFileRecord::from_path("config", &snap.join("config.json")),
                qe::LoadedFileRecord::from_path("base_weights", &snap.join("model.safetensors")),
            ],
            unint_report.steps_completed,
            &baseline_eval,
            &frozen_eval,
            &trained_eval,
            &final_peft_receipt.peft_dir,
            &final_peft_receipt.adapter_digest,
            true,
            &resume_params,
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
            "\nMODEL_INFERENCE_BODY_COMPLETED learning_and_resume_tests::candle_qwen4_supervised_learning_export_resume_and_controls_proof"
        );
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_qwen4_grpo_learning_export_resume_and_controls_proof() {
    lr::assert_disjoint_split();
    let (_cuda_guard, device) = crate::models::block_draft::tests::proof_device();
    let tmp = tempfile::tempdir().unwrap();
    let snap = tmp.path().join("qwen4-tiny");
    stage_qwen4_tiny_for_serving(&snap);
    let base_spec = lr::qwen4_tiny_base_spec(&snap);
    let template = lr::synthetic_template_identity("candle-qwen4-grpo");
    let support = lr::grpo_sampling_support();
    let train = lr::train_examples();
    let heldout = lr::heldout_examples();

    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-candle-qwen4-grpo".to_string(),
        objective: TrainingObjectiveKind::Grpo,
        base: base_spec.clone(),
        lora: qwen4_lora_spec(),
        template,
        dataset_digest: lr::grpo_shared_dataset_digest(),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "sw-7707-v1".to_string(),
        optimizer: OptimizerSpec {
            lr: 1.5e-1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 4.0,
            grad_accum_steps: 1,
        },
        grpo: Some(GrpoSpec {
            group_size: lr::GRPO_GROUP_SIZE,
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_beta: 0.01,
            reward_std_eps: 1e-8,
            allow_budget_exhausted: false,
        }),
        seed: lr::GRPO_SEED,
        max_steps: lr::GRPO_MAX_STEPS,
        max_seq_len: 32,
        memory_budget_bytes: 16u64 << 30,
    };

    let baseline_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        reloaded_qwen4_prompt_next_logits(&snap, &device, &job, None, p)
    });

    let (model, policy_dtype) = load_tiny_qwen4_model(&snap, &device);
    let unint_peft = tmp.path().join("grpo-unint-peft");
    let unint_resume = tmp.path().join("grpo-unint-resume");

    let mut seen_policies: Vec<PolicyIdentity> = Vec::new();
    let mut step0_bundle: Option<core_llm::training::RolloutInterchangeBundle> = None;
    let mut sample_ids_unint: Vec<String> = Vec::new();

    let unint_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: unint_peft.clone(),
            resume_output_dir: unint_resume.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |expected_policy, rng, ordinal| {
            // Reload the EXACT preceding exported adapter in a fresh serving provider!
            let adapter_dir = if expected_policy.adapter_digest.is_some() {
                let prev_step = seen_policies.len() as u32;
                let (dir, _) = checkpoint_artifact_dirs(
                    &unint_peft,
                    &unint_resume,
                    prev_step,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                assert!(
                    dir.is_dir(),
                    "expected preceding export at {}",
                    dir.display()
                );
                Some(dir)
            } else {
                None
            };
            let serving =
                load_serving_provider(&snap, &base_spec.config_sha256, adapter_dir.as_deref());
            if let Some(expected_digest) = &expected_policy.adapter_digest {
                assert_eq!(
                    &serving.adapter_identity().unwrap().adapter_digest,
                    expected_digest
                );
            }
            let ex = &train[rng.next_usize_bound(train.len())];
            let bundle = lr::sample_fresh_grpo_group(
                ex,
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |p| {
                    reloaded_qwen4_prompt_next_logits(
                        &snap,
                        &device,
                        &job,
                        adapter_dir.as_deref(),
                        p,
                    )
                },
            );
            // Independently replay policy identity, filtered-support token logprobs, and rewards!
            lr::independently_replay_grpo_group(
                &bundle,
                expected_policy,
                lr::GRPO_PREREG.max_replay_logprob_err,
                |p| {
                    reloaded_qwen4_prompt_next_logits(
                        &snap,
                        &device,
                        &job,
                        adapter_dir.as_deref(),
                        p,
                    )
                },
            )
            .expect("independent GRPO replay must pass");

            // Permuted reward association must fail independent replay when mixed rewards occur.
            if let Some(permuted) = lr::make_permuted_reward_bundle(&bundle) {
                assert!(
                    lr::independently_replay_grpo_group(
                        &permuted,
                        expected_policy,
                        lr::GRPO_PREREG.max_replay_logprob_err,
                        |p| reloaded_qwen4_prompt_next_logits(
                            &snap,
                            &device,
                            &job,
                            adapter_dir.as_deref(),
                            p
                        ),
                    )
                    .is_err(),
                    "permuted reward association must fail independent replay"
                );
            }

            if step0_bundle.is_none() {
                step0_bundle = Some(bundle.clone());
            }
            let toks: Vec<u32> = bundle
                .episodes
                .iter()
                .map(|e| e.turns[0].sampled_token_ids[0])
                .collect();
            sample_ids_unint.push(format!("{}:{toks:?}", bundle.episodes[0].group_id));
            // Only advance seen_policies when this group has non-flat rewards.
            let r0 = bundle.episodes[0].reward.score;
            if bundle
                .episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                seen_policies.push(expected_policy.clone());
            }
            Ok(Some(bundle))
        },
    )
    .expect("uninterrupted Qwen4 GRPO job must succeed");

    assert_eq!(unint_report.status, GrpoJobStatus::Completed);
    assert_eq!(unint_report.optimizer_steps_completed, lr::GRPO_MAX_STEPS);
    assert_eq!(
        unint_report.frozen_base_digest_before,
        unint_report.frozen_base_digest_after
    );

    // Reload final exported GRPO adapter and verify held-out expected reward & odds improve!
    let final_peft = unint_report.peft_receipt.as_ref().unwrap();
    let final_resume = unint_report.resume_receipt.as_ref().unwrap();
    let trained_provider =
        load_serving_provider(&snap, &base_spec.config_sha256, Some(&final_peft.peft_dir));
    assert_eq!(
        trained_provider.adapter_identity().unwrap().adapter_digest,
        final_peft.adapter_digest
    );
    let frozen_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        reloaded_qwen4_prompt_next_logits(&snap, &device, &job, None, p)
    });
    let trained_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        reloaded_qwen4_prompt_next_logits(&snap, &device, &job, Some(&final_peft.peft_dir), p)
    });
    lr::verify_grpo_learning(
        &lr::GRPO_PREREG,
        unint_report.optimizer_steps_completed,
        &baseline_eval,
        &frozen_eval,
        &trained_eval,
    )
    .unwrap_or_else(|e| {
        panic!(
            "Candle Qwen4 GRPO failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
        )
    });

    // AC2 Controls:
    // (a) Zero updates fail.
    assert!(
        lr::verify_grpo_learning(
            &lr::GRPO_PREREG,
            unint_report.optimizer_steps_completed,
            &baseline_eval,
            &frozen_eval,
            &frozen_eval,
        )
        .is_err(),
        "zero-update GRPO control must fail"
    );

    // (b) Flat-reward group leaves live LoRA weights AND AdamW moments (m, v) unchanged.
    let (step1_peft, _) =
        checkpoint_artifact_dirs(&unint_peft, &unint_resume, 1, lr::GRPO_MAX_STEPS).unwrap();
    let (unint_step2_peft, unint_step2_resume) =
        checkpoint_artifact_dirs(&unint_peft, &unint_resume, 2, lr::GRPO_MAX_STEPS).unwrap();
    let step2_lora_tensors = lr::decode_f32_safetensors_bytes(
        &fs::read(unint_step2_peft.join("adapter_model.safetensors")).unwrap(),
    );
    let step2_opt_tensors = lr::decode_optimizer_tensors_from_resume(&unint_step2_resume);
    assert!(!step2_lora_tensors.is_empty());
    assert!(step2_opt_tensors.keys().any(|k| k.starts_with("m.")));
    assert!(step2_opt_tensors.keys().any(|k| k.starts_with("v.")));

    let flat_cancel = TrainingCancelFlag::new();
    let flat_cancel_clone = flat_cancel.clone();
    let mut flat_fed = false;
    let step2_serving =
        load_serving_provider(&snap, &base_spec.config_sha256, Some(&unint_step2_peft));
    let cfg_val: Value =
        serde_json::from_slice(&fs::read(snap.join("config.json")).unwrap()).unwrap();
    let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
    let geometry = adapter_geometry_from_config(&cfg);
    let peft_export_cfg = PeftExportConfig {
        base_family: job.base.family,
        base_model_name_or_path: job.base.repo_id.clone(),
        base_revision: Some(job.base.revision.clone()),
        lora: job.lora.clone(),
    };
    let post_flat_peft_dir = tmp.path().join("grpo-flat-live-peft");
    let mut post_flat_lora_tensors: Option<BTreeMap<String, Vec<f32>>> = None;
    let mut post_flat_opt_tensors: Option<BTreeMap<String, Vec<f32>>> = None;
    let flat_report = run_grpo_job_on_model_with_provider_and_state_observer(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: tmp.path().join("grpo-flat-peft"),
            resume_output_dir: tmp.path().join("grpo-flat-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: unint_step2_peft.clone(),
                resume_dir: unint_step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: flat_cancel,
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |expected_policy, rng, ordinal| {
            if !flat_fed {
                flat_fed = true;
                let b = lr::sample_fresh_grpo_group(
                    &train[0],
                    expected_policy,
                    &support,
                    lr::GRPO_GROUP_SIZE,
                    ordinal,
                    rng,
                    |p| provider_prompt_next_logits(&step2_serving, p),
                );
                Ok(Some(lr::make_flat_reward_bundle(&b)))
            } else {
                flat_cancel_clone.cancel();
                Ok(None)
            }
        },
        |live_lora, live_opt| {
            let payloads = live_lora.export_peft_payloads_with_dtype(SafetensorsDType::F32)?;
            write_peft_adapter(&post_flat_peft_dir, &peft_export_cfg, &geometry, &payloads)?;
            post_flat_lora_tensors = Some(lr::decode_f32_safetensors_bytes(
                &fs::read(post_flat_peft_dir.join("adapter_model.safetensors")).unwrap(),
            ));
            let opt_bytes = live_opt.to_safetensors_bytes_with_master_params(live_lora)?;
            post_flat_opt_tensors = Some(lr::decode_f32_safetensors_bytes(&opt_bytes));
            Ok(())
        },
    )
    .expect("flat-reward GRPO group must be accepted as no-op");
    assert_eq!(flat_report.optimizer_steps_completed, 2);
    assert!(flat_report.policy_state.flat_reward_groups >= 1);
    assert_eq!(
        post_flat_lora_tensors.expect("live post-flat LoRA weights captured"),
        step2_lora_tensors,
        "flat-reward group must leave live LoRA weights unchanged"
    );
    assert_eq!(
        post_flat_opt_tensors.expect("live post-flat AdamW moments captured"),
        step2_opt_tensors,
        "flat-reward group must leave live AdamW moments (m, v) unchanged"
    );

    // (c) Stale-policy draw (step-0 bundle presented at step 2) is rejected by trainer!
    let stale_bundle = step0_bundle.expect("step0 bundle captured");
    let stale_res = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: tmp.path().join("grpo-stale-pol-peft"),
            resume_output_dir: tmp.path().join("grpo-stale-pol-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: unint_step2_peft.clone(),
                resume_dir: unint_step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |_pol, _rng, _ord| Ok(Some(stale_bundle.clone())),
    );
    assert!(
        stale_res.is_err(),
        "stale-policy GRPO draw must be rejected"
    );

    // AC3: Run an interrupted GRPO job that cancels after committed step 2, verify Cancelled
    // status and steps_completed == 2, then resume from THAT cancelled run's step-2 checkpoint!
    let cancel_peft_out = tmp.path().join("grpo-cancelled-peft");
    let cancel_resume_out = tmp.path().join("grpo-cancelled-resume");
    let cancel_flag = TrainingCancelFlag::new();
    let cancel_flag_cb = cancel_flag.clone();
    let mut cancel_steps_seen = 0u32;
    let cancelled_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: cancel_peft_out.clone(),
            resume_output_dir: cancel_resume_out.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: cancel_flag,
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |expected_policy, rng, ordinal| {
            let adapter_dir = if expected_policy.adapter_digest.is_some() {
                let (dir, _) = checkpoint_artifact_dirs(
                    &cancel_peft_out,
                    &cancel_resume_out,
                    cancel_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                Some(dir)
            } else {
                None
            };
            let ex = &train[rng.next_usize_bound(train.len())];
            let bundle = lr::sample_fresh_grpo_group(
                ex,
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |p| {
                    reloaded_qwen4_prompt_next_logits(
                        &snap,
                        &device,
                        &job,
                        adapter_dir.as_deref(),
                        p,
                    )
                },
            );
            if cancel_steps_seen >= lr::GRPO_CANCEL_AFTER_STEP {
                cancel_flag_cb.cancel();
                return Ok(Some(bundle));
            }
            let r0 = bundle.episodes[0].reward.score;
            if bundle
                .episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                cancel_steps_seen += 1;
            }
            Ok(Some(bundle))
        },
    )
    .expect("cancelled Qwen4 GRPO job must return Cancelled report");
    assert!(
        matches!(
            cancelled_report.status,
            GrpoJobStatus::Cancelled {
                last_committed_step,
                cancelled_resume_dir: Some(_),
            } if last_committed_step == lr::GRPO_CANCEL_AFTER_STEP
        ),
        "expected GRPO Cancelled status at step {}, got {:?}",
        lr::GRPO_CANCEL_AFTER_STEP,
        cancelled_report.status
    );
    assert_eq!(cancelled_report.steps_completed, lr::GRPO_CANCEL_AFTER_STEP);
    assert_eq!(
        cancelled_report.optimizer_steps_completed,
        lr::GRPO_CANCEL_AFTER_STEP
    );
    let step2_peft = cancelled_report
        .peft_receipt
        .as_ref()
        .unwrap()
        .peft_dir
        .clone();
    let step2_resume = cancelled_report
        .resume_receipt
        .as_ref()
        .unwrap()
        .resume_dir
        .clone();

    let resumed_peft = tmp.path().join("grpo-resumed-peft");
    let resumed_resume = tmp.path().join("grpo-resumed-resume");
    let mut sample_ids_resumed: Vec<String> = Vec::new();
    let mut resumed_steps_seen = 2u32;
    let resumed_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: resumed_peft.clone(),
            resume_output_dir: resumed_resume.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |expected_policy, rng, ordinal| {
            let cur_peft = if resumed_steps_seen == 2 {
                step2_peft.clone()
            } else {
                checkpoint_artifact_dirs(
                    &resumed_peft,
                    &resumed_resume,
                    resumed_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap()
                .0
            };
            let ex = &train[rng.next_usize_bound(train.len())];
            let bundle = lr::sample_fresh_grpo_group(
                ex,
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |p| reloaded_qwen4_prompt_next_logits(&snap, &device, &job, Some(&cur_peft), p),
            );
            let toks: Vec<u32> = bundle
                .episodes
                .iter()
                .map(|e| e.turns[0].sampled_token_ids[0])
                .collect();
            sample_ids_resumed.push(format!("{}:{toks:?}", bundle.episodes[0].group_id));
            let r0 = bundle.episodes[0].reward.score;
            if bundle
                .episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                resumed_steps_seen += 1;
            }
            Ok(Some(bundle))
        },
    )
    .expect("resumed Qwen4 GRPO job must succeed");
    assert_eq!(resumed_report.status, GrpoJobStatus::Completed);
    assert_eq!(resumed_report.optimizer_steps_completed, lr::GRPO_MAX_STEPS);

    let res_peft = resumed_report.peft_receipt.as_ref().unwrap();
    let res_resume = resumed_report.resume_receipt.as_ref().unwrap();
    let resumed_provider =
        load_serving_provider(&snap, &base_spec.config_sha256, Some(&res_peft.peft_dir));

    let unint_last = unint_report.step_records.last().unwrap();
    let res_last = resumed_report.step_records.last().unwrap();
    let unint_snap = lr::ResumeTrajectorySnapshot {
        step: unint_last.step,
        optimizer_step: unint_report.optimizer_steps_completed,
        next_sample_id: sample_ids_unint.last().unwrap().clone(),
        loss: unint_last.total_loss,
        grad_norm: unint_last.grad_norm,
        clipped_grad_norm: unint_last.clipped_grad_norm,
        rng_draw_counter: unint_last.rng_draw_counter,
        rng_step_cursor: u64::from(unint_last.step),
        adapter_digest: final_peft.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&final_resume.resume_dir),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| provider_prompt_next_logits(&trained_provider, &ex.prompt_tokens))
            .collect(),
    };
    let res_snap = lr::ResumeTrajectorySnapshot {
        step: res_last.step,
        optimizer_step: resumed_report.optimizer_steps_completed,
        next_sample_id: sample_ids_resumed.last().unwrap().clone(),
        loss: res_last.total_loss,
        grad_norm: res_last.grad_norm,
        clipped_grad_norm: res_last.clipped_grad_norm,
        rng_draw_counter: res_last.rng_draw_counter,
        rng_step_cursor: u64::from(res_last.step),
        adapter_digest: res_peft.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&res_resume.resume_dir),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| provider_prompt_next_logits(&resumed_provider, &ex.prompt_tokens))
            .collect(),
    };
    lr::verify_resume_parity(&unint_snap, &res_snap, 1e-4, 1e-4)
        .expect("resumed Qwen4 GRPO trajectory must match uninterrupted");

    // AC3 Defect controls on GRPO resume:
    // (1) Resetting moments after step 2 fails frozen comparison (reloading step-3 export identically).
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_resume_src = tmp.path().join("grpo-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zm_resume_src, &zeroed_opt);
    let zm_peft_out = tmp.path().join("grpo-zm-peft");
    let zm_resume_out = tmp.path().join("grpo-zm-resume");
    let mut zm_steps_seen = 2u32;
    let mut zm_sample = String::new();
    let zm_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: zm_peft_out.clone(),
            resume_output_dir: zm_resume_out.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: zm_resume_src,
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |expected_policy, rng, ordinal| {
            let cur_peft = if zm_steps_seen == 2 {
                step2_peft.clone()
            } else {
                checkpoint_artifact_dirs(
                    &zm_peft_out,
                    &zm_resume_out,
                    zm_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap()
                .0
            };
            let ex = &train[rng.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(
                ex,
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |p| reloaded_qwen4_prompt_next_logits(&snap, &device, &job, Some(&cur_peft), p),
            );
            let toks: Vec<u32> = b
                .episodes
                .iter()
                .map(|e| e.turns[0].sampled_token_ids[0])
                .collect();
            zm_sample = format!("{}:{toks:?}", b.episodes[0].group_id);
            let r0 = b.episodes[0].reward.score;
            if b.episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                zm_steps_seen += 1;
            }
            Ok(Some(b))
        },
    )
    .expect("zero-moment GRPO resume runs so we can observe divergence");
    let zm_last = zm_report.step_records.last().unwrap();
    let zm_peft_receipt = zm_report.peft_receipt.as_ref().unwrap();
    let zm_provider = load_serving_provider(
        &snap,
        &base_spec.config_sha256,
        Some(&zm_peft_receipt.peft_dir),
    );
    let zm_snap = lr::ResumeTrajectorySnapshot {
        step: zm_last.step,
        optimizer_step: zm_report.optimizer_steps_completed,
        next_sample_id: zm_sample,
        loss: zm_last.total_loss,
        grad_norm: zm_last.grad_norm,
        clipped_grad_norm: zm_last.clipped_grad_norm,
        rng_draw_counter: zm_last.rng_draw_counter,
        rng_step_cursor: u64::from(zm_last.step),
        adapter_digest: zm_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &zm_report.resume_receipt.as_ref().unwrap().resume_dir,
        ),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| provider_prompt_next_logits(&zm_provider, &ex.prompt_tokens))
            .collect(),
    };
    assert!(
        lr::verify_resume_parity(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err(),
        "resetting GRPO moments after step 2 must fail frozen comparison"
    );

    // (2) Resetting RNG after step 2 fails frozen comparison (reloading step-3 export identically).
    let rr_resume_src = tmp.path().join("grpo-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &rr_resume_src);
    let rr_peft_out = tmp.path().join("grpo-rr-peft");
    let rr_resume_out = tmp.path().join("grpo-rr-resume");
    let mut rr_steps_seen = 2u32;
    let mut rr_sample = String::new();
    let rr_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: rr_peft_out.clone(),
            resume_output_dir: rr_resume_out.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: rr_resume_src,
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |expected_policy, rng, ordinal| {
            let cur_peft = if rr_steps_seen == 2 {
                step2_peft.clone()
            } else {
                checkpoint_artifact_dirs(
                    &rr_peft_out,
                    &rr_resume_out,
                    rr_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap()
                .0
            };
            let ex = &train[rng.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(
                ex,
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |p| reloaded_qwen4_prompt_next_logits(&snap, &device, &job, Some(&cur_peft), p),
            );
            let toks: Vec<u32> = b
                .episodes
                .iter()
                .map(|e| e.turns[0].sampled_token_ids[0])
                .collect();
            rr_sample = format!("{}:{toks:?}", b.episodes[0].group_id);
            let r0 = b.episodes[0].reward.score;
            if b.episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                rr_steps_seen += 1;
            }
            Ok(Some(b))
        },
    )
    .expect("reset-rng GRPO resume runs so we can observe divergence");
    let rr_last = rr_report.step_records.last().unwrap();
    let rr_peft_receipt = rr_report.peft_receipt.as_ref().unwrap();
    let rr_provider = load_serving_provider(
        &snap,
        &base_spec.config_sha256,
        Some(&rr_peft_receipt.peft_dir),
    );
    let rr_snap = lr::ResumeTrajectorySnapshot {
        step: rr_last.step,
        optimizer_step: rr_report.optimizer_steps_completed,
        next_sample_id: rr_sample,
        loss: rr_last.total_loss,
        grad_norm: rr_last.grad_norm,
        clipped_grad_norm: rr_last.clipped_grad_norm,
        rng_draw_counter: rr_last.rng_draw_counter,
        rng_step_cursor: u64::from(rr_last.step),
        adapter_digest: rr_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &rr_report.resume_receipt.as_ref().unwrap().resume_dir,
        ),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| provider_prompt_next_logits(&rr_provider, &ex.prompt_tokens))
            .collect(),
    };
    assert!(
        lr::verify_resume_parity(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err(),
        "resetting GRPO RNG after step 2 must fail frozen comparison"
    );

    // (3) Loading stale step-1 adapter with step-2 resume is refused.
    let stale_adapter_err = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: tmp.path().join("grpo-stale-adp-peft"),
            resume_output_dir: tmp.path().join("grpo-stale-adp-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step1_peft,
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        policy_dtype,
        0,
        |_p, _r, _o| Ok(None),
    );
    assert!(
        stale_adapter_err.is_err(),
        "loading stale step-1 adapter with step-2 resume must fail"
    );

    {
        use lr::qualification_evidence as qe;
        let actual_dev = if device.is_cuda() {
            "candle-cuda"
        } else if device.is_metal() {
            "candle-metal"
        } else {
            "candle-cpu"
        };
        let unint_losses: Vec<f64> = unint_report
            .step_records
            .iter()
            .map(|r| r.total_loss)
            .collect();
        let mut resumed_losses: Vec<f64> = cancelled_report
            .step_records
            .iter()
            .map(|r| r.total_loss)
            .collect();
        resumed_losses.extend(resumed_report.step_records.iter().map(|r| r.total_loss));
        let traces: Vec<lr::GrpoPolicyTraceRecord> = unint_report
            .step_records
            .iter()
            .enumerate()
            .map(|(i, rec)| {
                let step = (i + 1) as u32;
                let (pdir, _) =
                    checkpoint_artifact_dirs(&unint_peft, &unint_resume, step, lr::GRPO_MAX_STEPS)
                        .unwrap();
                lr::GrpoPolicyTraceRecord {
                    step,
                    policy_adapter_sha256: qe::file_sha256_or_hash(
                        &pdir.join("adapter_model.safetensors"),
                        &format!("qwen4-grpo-step-{step}"),
                    ),
                    rollout_bundle_sha256: sha256_bytes_hex(
                        sample_ids_unint
                            .get(i)
                            .map(String::as_bytes)
                            .unwrap_or_else(|| b"rollout"),
                    ),
                    group_size: lr::GRPO_GROUP_SIZE,
                    mean_reward: rec.mean_reward,
                    reward_std: rec.std_reward,
                    kl_term: rec.mean_kl,
                    policy_loss: rec.policy_loss,
                    fresh_rollout: true,
                }
            })
            .collect();
        let meta = qe::ProofBindingMeta {
            family: "qwen4",
            backend: "candle-cuda",
            objective: "grpo",
            package: "candle-llm",
            target: "candle_llm",
            fqn: "learning_and_resume_tests::candle_qwen4_grpo_learning_export_resume_and_controls_proof",
            actual_device: actual_dev,
            cargo_features: qe::default_cargo_features(),
        };
        let resume_params = qe::ResumeEvidenceParams {
            cancel_after_step: lr::GRPO_CANCEL_AFTER_STEP,
            checkpoint_sha256: qe::file_sha256_or_hash(
                &step2_resume.join(core_llm::training::RESUME_COMPLETE_FILENAME),
                "step2-complete",
            ),
            uninterrupted_rng_cursor_sha256: qe::rng_cursor_sha256(
                unint_snap.rng_draw_counter,
                unint_snap.rng_step_cursor,
            ),
            resumed_rng_cursor_sha256: qe::rng_cursor_sha256(
                res_snap.rng_draw_counter,
                res_snap.rng_step_cursor,
            ),
            uninterrupted_next_sample_id: unint_snap.next_sample_id.clone(),
            resumed_next_sample_id: res_snap.next_sample_id.clone(),
            uninterrupted_step_losses: &unint_losses,
            resumed_step_losses: &resumed_losses,
            uninterrupted_adapter_sha256: unint_snap.adapter_digest.clone(),
            resumed_adapter_sha256: res_snap.adapter_digest.clone(),
            uninterrupted_optimizer_sha256: qe::file_sha256_or_hash(
                &final_resume
                    .resume_dir
                    .join(core_llm::training::RESUME_OPTIMIZER_FILENAME),
                "unint-opt",
            ),
            resumed_optimizer_sha256: qe::file_sha256_or_hash(
                &res_resume
                    .resume_dir
                    .join(core_llm::training::RESUME_OPTIMIZER_FILENAME),
                "resumed-opt",
            ),
            uninterrupted_optimizer_tensors: &unint_snap.optimizer_tensors,
            resumed_optimizer_tensors: &res_snap.optimizer_tensors,
        };
        lr::emit_grpo_qualification_evidence_if_requested(
            &meta,
            &[
                qe::LoadedFileRecord::from_path("config", &snap.join("config.json")),
                qe::LoadedFileRecord::from_path("base_weights", &snap.join("model.safetensors")),
            ],
            unint_report.optimizer_steps_completed,
            &baseline_eval,
            &frozen_eval,
            &trained_eval,
            &traces,
            &final_peft.peft_dir,
            &final_peft.adapter_digest,
            true,
            &resume_params,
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
            "\nMODEL_INFERENCE_BODY_COMPLETED learning_and_resume_tests::candle_qwen4_grpo_learning_export_resume_and_controls_proof"
        );
    }
}
