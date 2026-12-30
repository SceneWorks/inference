//! SW-7707: Preregistered supervised and GRPO learning, export, serving reload,
//! cancel/resume parity, and defect-control verification for Qwen4 on MLX (CPU/Metal).

#[path = "../../test-support/learning_and_resume.rs"]
mod lr;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use core_llm::adapter::{LlmAdapterSpec, QwenLoraProjection, SafetensorsDType};
use core_llm::training::{
    checkpoint_artifact_dirs, GrpoJobOptions, GrpoJobStatus, GrpoSpec, LoraTrainingSpec,
    NativeTrainingJobSpec, OptimizerSpec, PolicyIdentity, ResumeSource, SupervisedJobOptions,
    SupervisedJobStatus, TrainingCancelFlag, TrainingObjectiveKind,
    NATIVE_TRAINING_JOB_SCHEMA_VERSION, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use core_llm::{LoadSpec, Message, Speculative, TextLlm, TextLlmRequest, ThinkingMode};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::{ops, Array, Dtype};
use serde_json::Value;

use crate::models::qwen35::training::grpo::run_grpo_job_on_model_with_provider_and_state_observer;
use crate::models::qwen35::training::supervised::run_supervised_lora_job_on_model_with_hook;
use crate::models::qwen35::training::{
    load_lora_params_from_peft_dir, run_grpo_job_on_model_with_provider,
    run_supervised_lora_job_on_model, QwenDifferentiableOptions, QwenTrainingBatch,
    QwenTrainingSession,
};
use crate::models::qwen35::{with_compute_dtype, Qwen35Config, Qwen35Model};
use crate::primitives::nn::to_f32_host;
use crate::primitives::Weights;
use crate::provider::LlamaProvider;

fn is_non_decoder_tensor(name: &str) -> bool {
    name.starts_with("model.visual.")
        || name.starts_with("visual.")
        || name.starts_with("mtp.")
        || name.contains(".ngram_embeddings.")
}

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

fn load_tiny_bf16_qwen4(dir: &Path) -> Qwen35Model {
    let cfg_val: Value =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    with_compute_dtype(Dtype::Bfloat16, || {
        let mut weights = Weights::from_lookup_dir_without(dir, is_non_decoder_tensor).unwrap();
        let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };
        let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let model = Qwen35Model::build_lazy(&weights, prefix, cfg, None).unwrap();
        let groups = model.param_groups();
        weights.materialize_groups(&groups).unwrap();
        model
    })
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
    LlamaProvider::load(&spec).expect("mlx LlamaProvider::load must succeed")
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
        .expect("mlx LlamaProvider::sequence_logits must succeed");
    assert!(!last.is_empty());
    last
}

fn reloaded_mlx_qwen4_sequence_logits(
    snap: &Path,
    job: &NativeTrainingJobSpec,
    peft_dir: Option<&Path>,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    let fresh_model = load_tiny_bf16_qwen4(snap);
    let session =
        QwenTrainingSession::new(&fresh_model, job, QwenDifferentiableOptions::default()).unwrap();
    let params = if let Some(dir) = peft_dir {
        load_lora_params_from_peft_dir(session.plan(), dir).expect("reload exported MLX Qwen4 PEFT")
    } else {
        session.init_params(Dtype::Float32).unwrap()
    };
    let ids_i32: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
    let batch = QwenTrainingBatch {
        input_ids: vec![ids_i32.clone()],
        target_ids: vec![ids_i32],
        loss_mask: vec![vec![1.0; tokens.len()]],
    };
    let logits = session.forward_logits(&batch, &params).unwrap();
    let vocab = *logits.shape().last().unwrap() as usize;
    let flat = to_f32_host(&logits).unwrap();
    flat.chunks_exact(vocab).map(|c| c.to_vec()).collect()
}

fn reloaded_mlx_qwen4_prompt_next_logits(
    snap: &Path,
    job: &NativeTrainingJobSpec,
    peft_dir: Option<&Path>,
    prompt: &[u32],
) -> Vec<f32> {
    reloaded_mlx_qwen4_sequence_logits(snap, job, peft_dir, prompt)
        .into_iter()
        .last()
        .unwrap()
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_qwen4_supervised_learning_export_resume_and_controls_proof() {
    lr::assert_disjoint_split();
    let tmp = tempfile::tempdir().unwrap();
    let snap = tmp.path().join("qwen4-tiny");
    stage_qwen4_tiny_for_serving(&snap);
    let base_spec = lr::qwen4_tiny_base_spec(&snap);
    let template = lr::synthetic_template_identity("mlx-qwen4-sft");
    let dataset = lr::build_supervised_dataset_bundle("mlx-qwen4-sft", template.clone());
    let heldout = lr::heldout_examples();
    let train = lr::train_examples();

    let dataset_digest = dataset.validate(Some(&template)).unwrap().dataset_digest;
    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-mlx-qwen4-sft".to_string(),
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

    let baseline_eval = lr::score_supervised_split(&heldout, |seq| {
        reloaded_mlx_qwen4_sequence_logits(&snap, &job, None, seq)
    });

    let model = load_tiny_bf16_qwen4(&snap);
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
        QwenDifferentiableOptions::default(),
        true,
    )
    .expect("uninterrupted MLX Qwen4 supervised job must succeed");
    assert_eq!(unint_report.status, SupervisedJobStatus::Completed);
    assert_eq!(unint_report.steps_completed, lr::SUPERVISED_MAX_STEPS);
    assert_eq!(
        unint_report.frozen_base_digest_before,
        unint_report.frozen_base_digest_after
    );

    let final_peft_receipt = unint_report.peft_receipt.as_ref().unwrap();
    let final_resume_receipt = unint_report.resume_receipt.as_ref().unwrap();
    let trained_provider = load_serving_provider(
        &snap,
        &base_spec.config_sha256,
        Some(&final_peft_receipt.peft_dir),
    );
    assert_eq!(
        trained_provider.adapter_identity().unwrap().adapter_digest,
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
        .expect("MLX serving generation with reloaded supervised PEFT must succeed");
    assert!(gen_out.usage.generated_tokens > 0);

    let frozen_eval = lr::score_supervised_split(&heldout, |seq| {
        reloaded_mlx_qwen4_sequence_logits(&snap, &job, None, seq)
    });
    let trained_eval = lr::score_supervised_split(&heldout, |seq| {
        reloaded_mlx_qwen4_sequence_logits(&snap, &job, Some(&final_peft_receipt.peft_dir), seq)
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
            "MLX Qwen4 supervised learning failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
        )
    });

    // AC1 Controls: no-op, reversed-update, train-only memorization all fail.
    assert!(lr::verify_supervised_learning(
        &lr::SUPERVISED_PREREG,
        unint_report.steps_completed,
        &baseline_eval,
        &frozen_eval,
        &frozen_eval,
    )
    .is_err());
    let rev_session =
        QwenTrainingSession::new(&model, &job, QwenDifferentiableOptions::default()).unwrap();
    let mut rev_params = rev_session.init_params(Dtype::Float32).unwrap();
    let seq0 = train[0].full_target_sequence();
    let batch0 = QwenTrainingBatch {
        input_ids: vec![seq0[..seq0.len() - 1].iter().map(|&x| x as i32).collect()],
        target_ids: vec![seq0[1..].iter().map(|&x| x as i32).collect()],
        loss_mask: vec![vec![0.0, 0.0, 0.0, 1.0, 1.0]],
    };
    let rev_out = rev_session.value_and_grad(&batch0, &rev_params).unwrap();
    let step_scale = Array::from_f32(0.2);
    for (k, g) in &rev_out.grads {
        let p = rev_params.get(k).unwrap();
        let next = ops::add(p, ops::multiply(g, &step_scale).unwrap()).unwrap();
        MlxExecPolicy::new().materialize(&next).unwrap();
        rev_params.insert(k.clone(), next);
    }
    let rev_eval = lr::score_supervised_split(&heldout, |seq| {
        let ids_i32: Vec<i32> = seq.iter().map(|&x| x as i32).collect();
        let batch = QwenTrainingBatch {
            input_ids: vec![ids_i32.clone()],
            target_ids: vec![ids_i32],
            loss_mask: vec![vec![1.0; seq.len()]],
        };
        let logits = rev_session.forward_logits(&batch, &rev_params).unwrap();
        let vocab = *logits.shape().last().unwrap() as usize;
        let flat = to_f32_host(&logits).unwrap();
        flat.chunks_exact(vocab).map(|c| c.to_vec()).collect()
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
        "reversed-update MLX Qwen4 control must fail"
    );
    // (c) Train-only memorization control (genuine adapter trained on mismatched target mapping:
    //     improves training split over baseline while failing preregistered held-out verification).
    let mem_train = lr::memorization_control_train_examples();
    let mem_dataset = lr::build_supervised_dataset_bundle_from_examples(
        "mlx-qwen4-sft-mem",
        job.template.clone(),
        &mem_train,
    );
    let mem_dataset_digest = mem_dataset
        .validate(Some(&job.template))
        .unwrap()
        .dataset_digest;
    let mem_job = NativeTrainingJobSpec {
        job_id: "sw7707-mlx-qwen4-sft-mem".to_string(),
        dataset_digest: mem_dataset_digest,
        ..job.clone()
    };
    let baseline_mem_train_eval = lr::score_supervised_split(&mem_train, |seq| {
        reloaded_mlx_qwen4_sequence_logits(&snap, &job, None, seq)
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
        QwenDifferentiableOptions::default(),
        true,
    )
    .expect("MLX Qwen4 train-only memorization control job must run");
    let mem_peft = mem_report.peft_receipt.as_ref().unwrap();
    let memorizer_on_train = lr::score_supervised_split(&mem_train, |seq| {
        reloaded_mlx_qwen4_sequence_logits(&snap, &mem_job, Some(&mem_peft.peft_dir), seq)
    });
    let memorizer_on_heldout = lr::score_supervised_split(&heldout, |seq| {
        reloaded_mlx_qwen4_sequence_logits(&snap, &mem_job, Some(&mem_peft.peft_dir), seq)
    });
    assert!(
        baseline_mem_train_eval.mean_ce - memorizer_on_train.mean_ce
            > lr::SUPERVISED_PREREG.min_ce_drop,
        "MLX Qwen4 memorization control must genuinely improve its training split: baseline={:?} mem_train={:?}",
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
        "MLX Qwen4 train-only memorization control must fail held-out verification"
    );

    // AC3: Run an interrupted job that cancels after committed step 2, verify Cancelled status
    // and steps_completed == 2, then resume from THAT cancelled run's step-2 checkpoint to step 6.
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
        QwenDifferentiableOptions::default(),
        true,
        0,
        Some(&mut cancel_hook),
    )
    .expect("cancelled MLX Qwen4 supervised job must return Cancelled report");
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
    let resumed_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-resumed-peft"),
            resume_output_dir: tmp.path().join("sft-resumed-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        QwenDifferentiableOptions::default(),
        true,
    )
    .expect("resumed MLX Qwen4 supervised job must succeed");
    assert_eq!(resumed_report.status, SupervisedJobStatus::Completed);

    let res_peft = resumed_report.peft_receipt.as_ref().unwrap();
    let res_resume = resumed_report.resume_receipt.as_ref().unwrap();
    let resumed_provider =
        load_serving_provider(&snap, &base_spec.config_sha256, Some(&res_peft.peft_dir));

    let unint_last = unint_report.step_records.last().unwrap();
    let res_last = resumed_report.step_records.last().unwrap();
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
    let res_snap = lr::ResumeTrajectorySnapshot {
        step: res_last.step,
        optimizer_step: resumed_report.optimizer_steps_completed,
        next_sample_id: format!("rng-{}", resumed_report.step_records[0].rng_draw_counter),
        loss: res_last.loss,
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
    lr::verify_resume_parity_numerical(&unint_snap, &res_snap, 1e-4, 1e-4)
        .expect("resumed MLX Qwen4 supervised trajectory must match uninterrupted");

    // AC3 Defect controls:
    // (1) Resetting moments after step 2 fails.
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_src = tmp.path().join("sft-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zm_src, &zeroed_opt);
    let zm_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-zm-peft"),
            resume_output_dir: tmp.path().join("sft-zm-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: zm_src,
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        QwenDifferentiableOptions::default(),
        true,
    )
    .unwrap();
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
        adapter_digest: zm_report
            .peft_receipt
            .as_ref()
            .unwrap()
            .adapter_digest
            .clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &zm_report.resume_receipt.as_ref().unwrap().resume_dir,
        ),
        serving_heldout_logits: unint_snap.serving_heldout_logits.clone(),
    };
    assert!(lr::verify_resume_parity_numerical(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err());

    // (2) Resetting RNG after step 2 fails.
    let rr_src = tmp.path().join("sft-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &rr_src);
    let rr_report = run_supervised_lora_job_on_model(
        &model,
        &job,
        &dataset,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("sft-rr-peft"),
            resume_output_dir: tmp.path().join("sft-rr-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: rr_src,
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        QwenDifferentiableOptions::default(),
        true,
    )
    .unwrap();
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
    assert!(lr::verify_resume_parity_numerical(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err());

    // (3) Loading stale adapter with step-2 resume is refused.
    assert!(run_supervised_lora_job_on_model(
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
        QwenDifferentiableOptions::default(),
        true,
    )
    .is_err());

    let _reloaded =
        load_lora_params_from_peft_dir(rev_session.plan(), &final_peft_receipt.peft_dir)
            .expect("reload peft");

    {
        use lr::qualification_evidence as qe;
        let actual_dev = match mlx_rs::Stream::task_local_or_default()
            .get_device()
            .and_then(|d| d.get_type())
        {
            Ok(mlx_rs::DeviceType::Gpu) => "mlx-metal",
            Ok(mlx_rs::DeviceType::Cpu) => "mlx-cpu",
            Err(_) => "mlx-unknown",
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
            backend: "mlx",
            objective: "supervised",
            package: "mlx-llm",
            target: "mlx_llm",
            fqn: "learning_and_resume_tests::mlx_qwen4_supervised_learning_export_resume_and_controls_proof",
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
                &final_resume_receipt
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

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED learning_and_resume_tests::mlx_qwen4_supervised_learning_export_resume_and_controls_proof"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_qwen4_grpo_learning_export_resume_and_controls_proof() {
    lr::assert_disjoint_split();
    let tmp = tempfile::tempdir().unwrap();
    let snap = tmp.path().join("qwen4-tiny");
    stage_qwen4_tiny_for_serving(&snap);
    let base_spec = lr::qwen4_tiny_base_spec(&snap);
    let template = lr::synthetic_template_identity("mlx-qwen4-grpo");
    let support = lr::grpo_sampling_support();
    let train = lr::train_examples();
    let heldout = lr::heldout_examples();

    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-mlx-qwen4-grpo".to_string(),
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
        reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, None, p)
    });

    let model = load_tiny_bf16_qwen4(&snap);
    let unint_peft = tmp.path().join("grpo-unint-peft");
    let unint_resume = tmp.path().join("grpo-unint-resume");
    let mut seen_policies: Vec<PolicyIdentity> = Vec::new();
    let mut step0_bundle = None;
    let mut sample_ids_unint = Vec::new();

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
        QwenDifferentiableOptions::default(),
        true,
        0,
        |expected_policy, rng, ordinal| {
            let adapter_dir = if expected_policy.adapter_digest.is_some() {
                let prev_step = seen_policies.len() as u32;
                let (dir, _) = checkpoint_artifact_dirs(
                    &unint_peft,
                    &unint_resume,
                    prev_step,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                assert!(dir.is_dir());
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
                |p| reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, adapter_dir.as_deref(), p),
            );
            lr::independently_replay_grpo_group(
                &bundle,
                expected_policy,
                lr::GRPO_PREREG.max_replay_logprob_err,
                |p| reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, adapter_dir.as_deref(), p),
            )
            .expect("independent MLX Qwen4 GRPO replay must pass");
            if let Some(permuted) = lr::make_permuted_reward_bundle(&bundle) {
                assert!(lr::independently_replay_grpo_group(
                    &permuted,
                    expected_policy,
                    lr::GRPO_PREREG.max_replay_logprob_err,
                    |p| reloaded_mlx_qwen4_prompt_next_logits(
                        &snap,
                        &job,
                        adapter_dir.as_deref(),
                        p
                    ),
                )
                .is_err());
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
    .expect("uninterrupted MLX Qwen4 GRPO job must succeed");
    assert_eq!(unint_report.status, GrpoJobStatus::Completed);
    assert_eq!(unint_report.optimizer_steps_completed, lr::GRPO_MAX_STEPS);

    let final_peft = unint_report.peft_receipt.as_ref().unwrap();
    let final_resume = unint_report.resume_receipt.as_ref().unwrap();
    let trained_provider =
        load_serving_provider(&snap, &base_spec.config_sha256, Some(&final_peft.peft_dir));
    let frozen_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, None, p)
    });
    let trained_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, Some(&final_peft.peft_dir), p)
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
            "MLX Qwen4 GRPO failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
        )
    });

    // AC2 Controls: zero-update, flat-reward, stale-policy.
    assert!(lr::verify_grpo_learning(
        &lr::GRPO_PREREG,
        unint_report.optimizer_steps_completed,
        &baseline_eval,
        &frozen_eval,
        &frozen_eval,
    )
    .is_err());
    let (step1_peft, _) =
        checkpoint_artifact_dirs(&unint_peft, &unint_resume, 1, lr::GRPO_MAX_STEPS).unwrap();
    let (unint_step2_peft, unint_step2_resume) =
        checkpoint_artifact_dirs(&unint_peft, &unint_resume, 2, lr::GRPO_MAX_STEPS).unwrap();
    let step2_session =
        QwenTrainingSession::new(&model, &job, QwenDifferentiableOptions::default()).unwrap();
    let step2_lora_tensors: BTreeMap<String, Vec<f32>> =
        load_lora_params_from_peft_dir(step2_session.plan(), &unint_step2_peft)
            .unwrap()
            .iter()
            .map(|(k, v)| (k.to_string(), to_f32_host(v).unwrap()))
            .collect();
    let step2_opt_tensors = lr::decode_optimizer_tensors_from_resume(&unint_step2_resume);
    assert!(!step2_lora_tensors.is_empty());
    assert!(step2_opt_tensors.keys().any(|k| k.starts_with("m.")));
    assert!(step2_opt_tensors.keys().any(|k| k.starts_with("v.")));

    let flat_cancel = TrainingCancelFlag::new();
    let flat_cancel_clone = flat_cancel.clone();
    let mut flat_fed = false;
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
        QwenDifferentiableOptions::default(),
        true,
        0,
        |p, r, o| {
            if !flat_fed {
                flat_fed = true;
                let b = lr::sample_fresh_grpo_group(
                    &train[0],
                    p,
                    &support,
                    lr::GRPO_GROUP_SIZE,
                    o,
                    r,
                    |pr| {
                        reloaded_mlx_qwen4_prompt_next_logits(
                            &snap,
                            &job,
                            Some(&unint_step2_peft),
                            pr,
                        )
                    },
                );
                Ok(Some(lr::make_flat_reward_bundle(&b)))
            } else {
                flat_cancel_clone.cancel();
                Ok(None)
            }
        },
        |live_params, opt_bytes| {
            let mut lora_map = BTreeMap::new();
            for (k, v) in live_params {
                lora_map.insert(k.to_string(), to_f32_host(v).unwrap());
            }
            post_flat_lora_tensors = Some(lora_map);
            post_flat_opt_tensors = Some(lr::decode_f32_safetensors_bytes(opt_bytes));
            Ok(())
        },
    )
    .unwrap();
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

    let stale_b = step0_bundle.unwrap();
    assert!(run_grpo_job_on_model_with_provider(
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
        QwenDifferentiableOptions::default(),
        true,
        0,
        |_p, _r, _o| Ok(Some(stale_b.clone())),
    )
    .is_err());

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
        QwenDifferentiableOptions::default(),
        true,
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
            let b = lr::sample_fresh_grpo_group(
                ex,
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |pr| reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, adapter_dir.as_deref(), pr),
            );
            if cancel_steps_seen >= lr::GRPO_CANCEL_AFTER_STEP {
                cancel_flag_cb.cancel();
                return Ok(Some(b));
            }
            let r0 = b.episodes[0].reward.score;
            if b.episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                cancel_steps_seen += 1;
            }
            Ok(Some(b))
        },
    )
    .expect("cancelled MLX Qwen4 GRPO job must return Cancelled report");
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

    let res_peft_out_dir = tmp.path().join("grpo-resumed-peft");
    let res_resume_out_dir = tmp.path().join("grpo-resumed-resume");
    let mut sample_ids_resumed = Vec::new();
    let mut resumed_steps_seen = 2u32;
    let resumed_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: res_peft_out_dir.clone(),
            resume_output_dir: res_resume_out_dir.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        QwenDifferentiableOptions::default(),
        true,
        0,
        |p, r, o| {
            let cur_peft = if resumed_steps_seen == 2 {
                step2_peft.clone()
            } else {
                checkpoint_artifact_dirs(
                    &res_peft_out_dir,
                    &res_resume_out_dir,
                    resumed_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap()
                .0
            };
            let ex = &train[r.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(ex, p, &support, lr::GRPO_GROUP_SIZE, o, r, |pr| {
                reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, Some(&cur_peft), pr)
            });
            let toks: Vec<u32> = b
                .episodes
                .iter()
                .map(|e| e.turns[0].sampled_token_ids[0])
                .collect();
            sample_ids_resumed.push(format!("{}:{toks:?}", b.episodes[0].group_id));
            let r0 = b.episodes[0].reward.score;
            if b.episodes
                .iter()
                .any(|e| (e.reward.score - r0).abs() > 1e-9)
            {
                resumed_steps_seen += 1;
            }
            Ok(Some(b))
        },
    )
    .unwrap();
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
    lr::verify_resume_parity_numerical(&unint_snap, &res_snap, 1e-4, 1e-4)
        .expect("resumed MLX Qwen4 GRPO trajectory must match uninterrupted");

    // AC3 Defect controls: reset moments, reset RNG, stale adapter (reloading step-3 export identically).
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_src = tmp.path().join("grpo-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zm_src, &zeroed_opt);
    let zm_peft_out_dir = tmp.path().join("grpo-zm-peft");
    let zm_resume_out_dir = tmp.path().join("grpo-zm-resume");
    let mut zm_steps_seen = 2u32;
    let mut zm_sample = String::new();
    let zm_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: zm_peft_out_dir.clone(),
            resume_output_dir: zm_resume_out_dir.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: zm_src,
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        QwenDifferentiableOptions::default(),
        true,
        0,
        |p, r, o| {
            let cur_peft = if zm_steps_seen == 2 {
                step2_peft.clone()
            } else {
                checkpoint_artifact_dirs(
                    &zm_peft_out_dir,
                    &zm_resume_out_dir,
                    zm_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap()
                .0
            };
            let ex = &train[r.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(ex, p, &support, lr::GRPO_GROUP_SIZE, o, r, |pr| {
                reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, Some(&cur_peft), pr)
            });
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
    .unwrap();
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
    assert!(lr::verify_resume_parity_numerical(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err());

    let rr_src = tmp.path().join("grpo-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &rr_src);
    let rr_peft_out_dir = tmp.path().join("grpo-rr-peft");
    let rr_resume_out_dir = tmp.path().join("grpo-rr-resume");
    let mut rr_steps_seen = 2u32;
    let mut rr_sample = String::new();
    let rr_report = run_grpo_job_on_model_with_provider(
        &model,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: rr_peft_out_dir.clone(),
            resume_output_dir: rr_resume_out_dir.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: rr_src,
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        QwenDifferentiableOptions::default(),
        true,
        0,
        |p, r, o| {
            let cur_peft = if rr_steps_seen == 2 {
                step2_peft.clone()
            } else {
                checkpoint_artifact_dirs(
                    &rr_peft_out_dir,
                    &rr_resume_out_dir,
                    rr_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap()
                .0
            };
            let ex = &train[r.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(ex, p, &support, lr::GRPO_GROUP_SIZE, o, r, |pr| {
                reloaded_mlx_qwen4_prompt_next_logits(&snap, &job, Some(&cur_peft), pr)
            });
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
    .unwrap();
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
    assert!(lr::verify_resume_parity_numerical(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err());

    assert!(run_grpo_job_on_model_with_provider(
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
        QwenDifferentiableOptions::default(),
        true,
        0,
        |_p, _r, _o| Ok(None),
    )
    .is_err());

    {
        use lr::qualification_evidence as qe;
        let actual_dev = match mlx_rs::Stream::task_local_or_default()
            .get_device()
            .and_then(|d| d.get_type())
        {
            Ok(mlx_rs::DeviceType::Gpu) => "mlx-metal",
            Ok(mlx_rs::DeviceType::Cpu) => "mlx-cpu",
            Err(_) => "mlx-unknown",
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
                        &format!("mlx-qwen4-grpo-step-{step}"),
                    ),
                    rollout_bundle_sha256: core_llm::training::sha256_bytes_hex(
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
            backend: "mlx",
            objective: "grpo",
            package: "mlx-llm",
            target: "mlx_llm",
            fqn: "learning_and_resume_tests::mlx_qwen4_grpo_learning_export_resume_and_controls_proof",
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

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED learning_and_resume_tests::mlx_qwen4_grpo_learning_export_resume_and_controls_proof"
    );
}
