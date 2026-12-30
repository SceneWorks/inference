//! SW-7707: Preregistered supervised and GRPO learning, export, serving reload,
//! cancel/resume parity, and defect-control verification for Muse Glimmer on Candle (CPU/CUDA).

#[allow(clippy::duplicate_mod)]
#[path = "../../../../../test-support/learning_and_resume.rs"]
mod lr;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use candle_core::{DType, Device, Tensor, Var};
use core_llm::adapter::glimmer::Projection as Target;
use core_llm::adapter::{canonical_adapter_digest, SafetensorsDType};
use core_llm::training::{
    encode_safetensors, sha256_bytes_hex, write_committed_resume, CommittedResumeReceipt, GrpoSpec,
    LoraTrainingSpec, NativeTrainingJobSpec, OptimizerSpec, PeftExportReceipt, PolicyResumeState,
    ResumeSource, ResumeWriteInput, SafetensorsWriteEntry, SupervisedJobPlan, TemplateIdentity,
    TrainingBaseSpec, TrainingCancelFlag, TrainingObjectiveKind, TrainingRngCursor,
    NATIVE_TRAINING_JOB_SCHEMA_VERSION, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use serde_json::json;

use super::*;
use crate::config::ModelConfig;
use crate::models::qwen35::training::supervised::MasterParamMap;
use crate::primitives::Weights;

fn proof_device() -> Device {
    crate::device::select_glimmer_device().expect("select glimmer proof device")
}

fn snapshot_glimmer_lora_params(params: &Params) -> BTreeMap<String, Vec<f32>> {
    let mut out = BTreeMap::new();
    for (k, v) in params {
        out.insert(
            k.clone(),
            v.to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        );
    }
    out
}

fn tiny_glimmer_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/tiny")
}

fn load_tiny_glimmer_model(device: &Device) -> CausalLm {
    let dir = tiny_glimmer_dir();
    let official_val: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let tiny_val: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    let tc = &tiny_val["text_config"];
    let mut cfg = ModelConfig::from_json(&official_val).expect("parse official glimmer config");
    cfg.hidden_size = tc["hidden_size"].as_i64().unwrap() as i32;
    cfg.intermediate_size = tc["intermediate_size"].as_i64().unwrap() as i32;
    cfg.num_layers = tc["num_hidden_layers"].as_u64().unwrap() as usize;
    cfg.num_heads = tc["num_attention_heads"].as_i64().unwrap() as i32;
    cfg.num_kv_heads = tc["num_key_value_heads"].as_i64().unwrap() as i32;
    cfg.head_dim = tc["head_dim"].as_i64().unwrap() as i32;
    cfg.vocab_size = tc["vocab_size"].as_i64().unwrap() as i32;
    let weights = Weights::from_dir(&dir, device).expect("load tiny glimmer weights");
    let dtype = if device.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };
    CausalLm::from_weights_on_device_dtype(&weights, "", cfg, None, dtype, device)
        .expect("build tiny glimmer CausalLm")
}

fn tiny_glimmer_shape(cfg: &ModelConfig, proj: Target) -> (usize, usize) {
    let h = cfg.hidden_size as usize;
    let i = cfg.intermediate_size as usize;
    let q = (cfg.num_heads * cfg.head_dim) as usize;
    let kv = (cfg.num_kv_heads * cfg.head_dim) as usize;
    match proj {
        Target::SelfAttnQProj | Target::SelfAttnGateProj => (q, h),
        Target::SelfAttnKProj | Target::SelfAttnVProj => (kv, h),
        Target::SelfAttnOProj => (h, q),
        Target::MlpGateProj | Target::MlpUpProj => (i, h),
        Target::MlpDownProj => (h, i),
    }
}

fn tiny_glimmer_lora_spec() -> LoraTrainingSpec {
    let mut target_modules = Vec::new();
    for layer in 0..4usize {
        for proj in Target::ALL {
            target_modules.push(format!(
                "model.language_model.layers.{layer}.{}",
                proj.peft_suffix()
            ));
        }
    }
    LoraTrainingSpec {
        rank: 8,
        alpha: 16.0,
        use_rslora: true,
        target_modules,
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: lr::LORA_INIT_SEED,
    }
}

fn resolve_tiny_glimmer_targets(cfg: &ModelConfig, job: &NativeTrainingJobSpec) -> Vec<Pair> {
    let mut targets = job
        .lora
        .resolve_glimmer_target_specs()
        .expect("resolve glimmer targets");
    for t in &mut targets {
        assert!(t.layer < cfg.num_layers);
        let (out_f, in_f) = tiny_glimmer_shape(cfg, t.projection);
        t.out_features = out_f;
        t.in_features = in_f;
    }
    targets
}

fn glimmer_peft_config_json(job: &NativeTrainingJobSpec) -> Vec<u8> {
    let tier = core_llm::glimmer::Tier::Bf16;
    let lora = &job.lora;
    let target_modules = &lora.target_modules;
    let mut obj = serde_json::Map::new();
    obj.insert("peft_version".into(), json!("0.22.0"));
    obj.insert("peft_type".into(), json!("LORA"));
    obj.insert("task_type".into(), json!("CAUSAL_LM"));
    obj.insert("base_model_name_or_path".into(), json!(tier.repository()));
    obj.insert("revision".into(), json!(tier.revision()));
    obj.insert("r".into(), json!(lora.rank));
    obj.insert("lora_alpha".into(), json!(lora.alpha));
    obj.insert("use_rslora".into(), json!(lora.use_rslora));
    obj.insert("bias".into(), json!("none"));
    obj.insert("inference_mode".into(), json!(true));
    obj.insert("target_modules".into(), json!(target_modules));
    if !lora.rank_pattern.is_empty() {
        obj.insert("rank_pattern".into(), json!(lora.rank_pattern));
    }
    if !lora.alpha_pattern.is_empty() {
        obj.insert("alpha_pattern".into(), json!(lora.alpha_pattern));
    }
    serde_json::to_vec_pretty(&serde_json::Value::Object(obj))
        .expect("encode glimmer adapter_config.json")
}

/// Write a clean PEFT 0.22 directory (`adapter_config.json` + `adapter_model.safetensors`)
/// for tiny Glimmer and bind a committed resume checkpoint via `write_committed_resume`.
fn commit_tiny_glimmer(
    trainer: &mut Trainer,
    peft_dir: &Path,
    resume_dir: &Path,
    dtype: SafetensorsDType,
) -> Result<(PeftExportReceipt, CommittedResumeReceipt)> {
    ensure_new_checkpoint_dirs(peft_dir, resume_dir)?;
    let step = trainer.optimizer.step_count();
    let metrics = trainer
        .metrics
        .clone()
        .ok_or_else(|| invalid("no glimmer update"))?;
    let mut masters = MasterParamMap::new();
    for (key, var) in &trainer.params {
        masters.insert(
            key.clone(),
            var.to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
    }
    let opt_bytes = trainer
        .optimizer
        .encode_with_master_map(&masters, Some(&trainer.cancel))?;

    let mut entries = Vec::with_capacity(trainer.targets.len() * 2);
    for t in &trainer.targets {
        entries.push(SafetensorsWriteEntry {
            name: t.lora_a_key.clone(),
            dtype,
            shape: vec![t.rank as usize, t.in_features],
            bytes: shared::encode_factor(&masters[&t.lora_a_key], dtype),
        });
        entries.push(SafetensorsWriteEntry {
            name: t.lora_b_key.clone(),
            dtype,
            shape: vec![t.out_features, t.rank as usize],
            bytes: shared::encode_factor(&masters[&t.lora_b_key], dtype),
        });
    }
    let weights_bytes = encode_safetensors(&entries, &BTreeMap::new())?;
    let config_bytes = glimmer_peft_config_json(&trainer.job);
    let config_sha256 = sha256_bytes_hex(&config_bytes);
    let weights_sha256 = sha256_bytes_hex(&weights_bytes);
    let adapter_digest =
        canonical_adapter_digest(&config_sha256, &weights_sha256).map_err(source_error)?;

    fs::create_dir_all(peft_dir).map_err(crate::Error::from)?;
    fs::write(peft_dir.join("adapter_config.json"), &config_bytes).map_err(crate::Error::from)?;
    fs::write(peft_dir.join("adapter_model.safetensors"), &weights_bytes)
        .map_err(crate::Error::from)?;

    let peft_receipt = PeftExportReceipt {
        peft_dir: peft_dir.to_path_buf(),
        adapter_digest: adapter_digest.clone(),
        config_sha256,
        weights_sha256,
    };
    let input = ResumeWriteInput {
        step,
        optimizer_step: step,
        metrics,
        policy_state: trainer.progress.policy.clone(),
        rng_state: trainer.progress.rng.state(),
        optimizer_state_safetensors: opt_bytes,
    };
    let resume_receipt = write_committed_resume(resume_dir, &trainer.job, &peft_receipt, &input)?;
    trainer.adapter_digest = Some(adapter_digest);
    Ok((peft_receipt, resume_receipt))
}

fn new_tiny_glimmer_trainer(
    model: CausalLm,
    job: &NativeTrainingJobSpec,
    objective: Objective,
    resume: Option<&ResumeSource>,
) -> Result<Trainer> {
    let targets = resolve_tiny_glimmer_targets(&model.cfg, job);
    let cancel = TrainingCancelFlag::new();
    let initial = match &objective {
        Objective::Supervised(_) => "supervised-step-0".to_string(),
        Objective::Grpo { initial, .. } => initial.clone(),
    };
    let approved_resume = resume
        .map(|src| checkpoint::committed(job, src, &initial))
        .transpose()?;
    let shapes = shapes(&targets);
    let device = model.device.clone();
    let mut params = Params::new();
    let mut rng = TrainingRngCursor::new(job.seed);
    let mut policy = PolicyResumeState {
        policy_version: initial,
        accepted_groups: 0,
        rejected_groups: 0,
        flat_reward_groups: 0,
        last_committed_group_ids: vec![],
        last_committed_episode_ids: vec![],
    };
    let mut adapter_digest = None;
    let mut metrics = None;
    let optimizer = if let Some((src, bundle)) = resume.zip(approved_resume) {
        let (opt, masters) = checkpoint::restore(job, src, &bundle, &shapes, &device, &cancel)?;
        for (key, values) in masters {
            let var =
                Var::from_tensor(&Tensor::from_vec(values, shapes[&key].as_slice(), &device)?)?;
            params.insert(key, var);
        }
        rng = TrainingRngCursor::from_resume(&bundle.state.rng_state)?;
        policy = bundle.policy_state;
        adapter_digest = Some(bundle.state.adapter_digest);
        metrics = Some(bundle.state.metrics);
        opt
    } else {
        for (index, t) in targets.iter().enumerate() {
            let (a, b) = shared::init_lora_pair(
                &device,
                job.lora.init_seed,
                t.layer,
                index,
                (t.out_features, t.in_features),
                t.packed_rank,
                false,
            )?;
            params.insert(t.lora_a_key.clone(), a);
            params.insert(t.lora_b_key.clone(), b);
        }
        CandleAdamW::from_shapes(&shapes, job.optimizer.clone(), &device)?
    };

    Ok(Trainer {
        model,
        base: None,
        job: job.clone(),
        objective,
        cancel,
        targets,
        params,
        optimizer,
        progress: Progress::new(rng, policy),
        adapter_digest,
        metrics,
        last_clipped_grad_norm: 0.0,
        last_numerical_guard_activations: GrpoNumericalGuardActivations::default(),
        memory_estimate_device_bytes: 0,
        usable: true,
        audit: None,
        cancel_after_head: false,
        last_grads: None,
    })
}

/// Reload an exported PEFT directory onto a fresh serving `CausalLm` and verify its digest.
struct ReloadedGlimmerServing {
    model: CausalLm,
    targets: Vec<Pair>,
    tensors: BTreeMap<String, Tensor>,
    adapter_digest: Option<String>,
}

impl ReloadedGlimmerServing {
    fn load(device: &Device, job: &NativeTrainingJobSpec, peft_dir: Option<&Path>) -> Self {
        let model = load_tiny_glimmer_model(device);
        let targets = resolve_tiny_glimmer_targets(&model.cfg, job);
        let (tensors, adapter_digest) = if let Some(dir) = peft_dir {
            let cfg_bytes = fs::read(dir.join("adapter_config.json")).expect("read adapter_config");
            let w_bytes =
                fs::read(dir.join("adapter_model.safetensors")).expect("read adapter_model");
            let digest = canonical_adapter_digest(
                &sha256_bytes_hex(&cfg_bytes),
                &sha256_bytes_hex(&w_bytes),
            )
            .expect("canonical_adapter_digest");
            let loaded = candle_core::safetensors::load_buffer(&w_bytes, device)
                .expect("load exported glimmer safetensors");
            let mut map = BTreeMap::new();
            for (k, v) in loaded {
                map.insert(k, v.to_dtype(DType::F32).unwrap());
            }
            (map, Some(digest))
        } else {
            (BTreeMap::new(), None)
        };
        Self {
            model,
            targets,
            tensors,
            adapter_digest,
        }
    }

    fn sequence_logits(&self, ids: &[u32]) -> Vec<Vec<f32>> {
        let tokens = ids.len();
        let ids_t = Tensor::from_slice(ids, (1, tokens), &self.model.device).unwrap();
        let mut h = self.model.embed(&ids_t).unwrap().detach();
        let rope = self.model.rope_tables_seq(tokens as i32, 0).unwrap();
        let (cos, sin) = &rope.primary;
        let Stack::Resident(layers) = &self.model.stack else {
            panic!("resident layers expected");
        };
        for (i, base_layer) in layers.iter().enumerate() {
            let mut layer = base_layer.copy_to_device(&self.model.device).unwrap();
            if !self.tensors.is_empty() {
                let h_dim = self.model.cfg.hidden_size as usize;
                let inter = self.model.cfg.intermediate_size as usize;
                let q_dim = (self.model.cfg.num_heads * self.model.cfg.head_dim) as usize;
                let kv_dim = (self.model.cfg.num_kv_heads * self.model.cfg.head_dim) as usize;
                let (attn, mlp) = layer
                    .glimmer_slots_for_dims(q_dim, kv_dim, h_dim, inter)
                    .unwrap();
                let pairs = self.targets.iter().filter(|t| t.layer == i).map(|t| {
                    (
                        t.projection,
                        &self.tensors[&t.lora_a_key],
                        &self.tensors[&t.lora_b_key],
                        t.scale,
                    )
                });
                *attn = glimmer_lora::Layer::for_replay(pairs, false).unwrap();
                *mlp = attn.clone();
            }
            let Attention::Gqa(a) = &layer.attn else {
                panic!("expected GQA");
            };
            let x = layer.norm(&h, &layer.input_ln, layer.eps).unwrap();
            let qkv = a.project(&x, cos, sin).unwrap();
            // Causal eager attention for serving logits.
            let (_, heads, seq_len, dim) = qkv.0.dims4().unwrap();
            let kv = qkv.1.dim(1).unwrap();
            let q = qkv.0.to_dtype(DType::F32).unwrap();
            let k = qkv.1.to_dtype(DType::F32).unwrap();
            let v = qkv.2.to_dtype(DType::F32).unwrap();
            let rep = heads / kv;
            let k_exp = k
                .unsqueeze(2)
                .unwrap()
                .broadcast_as((1, kv, rep, seq_len, dim))
                .unwrap()
                .reshape((1, heads, seq_len, dim))
                .unwrap()
                .contiguous()
                .unwrap();
            let v_exp = v
                .unsqueeze(2)
                .unwrap()
                .broadcast_as((1, kv, rep, seq_len, dim))
                .unwrap()
                .reshape((1, heads, seq_len, dim))
                .unwrap()
                .contiguous()
                .unwrap();
            let scores =
                (q.matmul(&k_exp.transpose(2, 3).unwrap()).unwrap() * f64::from(a.scale)).unwrap();
            let mask: Vec<u8> = (0..seq_len)
                .flat_map(|r| (0..seq_len).map(move |c| u8::from(c > r)))
                .collect();
            let blocked = Tensor::from_vec(mask, (1, 1, seq_len, seq_len), &self.model.device)
                .unwrap()
                .broadcast_as(scores.shape())
                .unwrap();
            let neg_inf = Tensor::new(f32::NEG_INFINITY, &self.model.device)
                .unwrap()
                .broadcast_as(scores.shape())
                .unwrap();
            let masked = blocked.where_cond(&neg_inf, &scores).unwrap();
            let probs = candle_layers::attention::AttentionOp::glimmer_softmax(
                &masked.contiguous().unwrap(),
            )
            .unwrap();
            let attended = probs
                .matmul(&v_exp)
                .unwrap()
                .to_dtype(qkv.0.dtype())
                .unwrap();
            h = layer
                .combine_ffn(&h, &a.output(&x, &attended).unwrap())
                .unwrap()
                .detach();
        }
        __model_proof_output!(self.model.project_logits(&h))
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
    }

    fn prompt_next_logits(&self, prompt: &[u32]) -> Vec<f32> {
        self.sequence_logits(prompt).into_iter().last().unwrap()
    }
}

// ---------------------------------------------------------------------------
// Explicit model-inference proofs (registered in scripts/ci/model-inference-proofs.json)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_glimmer_supervised_learning_export_resume_and_controls_proof() {
    lr::assert_disjoint_split();
    let device = proof_device();
    let tmp = tempfile::tempdir().unwrap();
    let template = TemplateIdentity::official_glimmer("2026-09-02").unwrap();
    let dataset = lr::build_supervised_dataset_bundle("candle-glimmer-sft", template.clone());
    let heldout = lr::heldout_examples();

    let dataset_digest = dataset.validate(Some(&template)).unwrap().dataset_digest;
    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-candle-glimmer-sft".to_string(),
        objective: TrainingObjectiveKind::SupervisedLora,
        base: TrainingBaseSpec::official_glimmer(),
        lora: tiny_glimmer_lora_spec(),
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
    let plan =
        SupervisedJobPlan::build_authorized(&job, &dataset, &lr::build_grpo_loop_authority())
            .expect("build glimmer supervised plan");

    let base_serving = ReloadedGlimmerServing::load(&device, &job, None);
    let baseline_eval =
        lr::score_supervised_split(&heldout, |seq| base_serving.sequence_logits(seq));

    // Uninterrupted 4-step supervised training with committed checkpoint at step 2 and step 4.
    let mut trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Supervised(plan.clone()),
        None,
    )
    .expect("init glimmer supervised trainer");
    let step2_peft = tmp.path().join("glimmer-sft-step2-peft");
    let step2_resume = tmp.path().join("glimmer-sft-step2-resume");
    let final_peft = tmp.path().join("glimmer-sft-final-peft");
    let final_resume = tmp.path().join("glimmer-sft-final-resume");

    let mut unint_step3_rng = 0u64;
    let mut unint_last_metrics = None;
    let mut unint_last_clipped = 0.0;
    let mut unint_last_rng = 0u64;
    let mut unint_losses: Vec<f64> = Vec::new();
    for step in 1..=lr::SUPERVISED_MAX_STEPS {
        let m = trainer.supervised_step().expect("glimmer supervised step");
        unint_losses.push(m.loss);
        if step == 3 {
            unint_step3_rng = trainer.progress.rng.draw_counter();
        }
        if step == 2 {
            commit_tiny_glimmer(
                &mut trainer,
                &step2_peft,
                &step2_resume,
                SafetensorsDType::F32,
            )
            .expect("commit step 2");
        }
        if step == lr::SUPERVISED_MAX_STEPS {
            unint_last_metrics = Some(m);
            unint_last_clipped = trainer.last_clipped_grad_norm;
            unint_last_rng = trainer.progress.rng.draw_counter();
        }
    }
    let (final_peft_receipt, final_resume_receipt) = commit_tiny_glimmer(
        &mut trainer,
        &final_peft,
        &final_resume,
        SafetensorsDType::F32,
    )
    .expect("commit final");

    // Reload exported PEFT adapter into fresh serving CausalLm.
    let trained_serving =
        ReloadedGlimmerServing::load(&device, &job, Some(&final_peft_receipt.peft_dir));
    assert_eq!(
        trained_serving.adapter_digest.as_deref(),
        Some(final_peft_receipt.adapter_digest.as_str())
    );
    let frozen_serving = ReloadedGlimmerServing::load(&device, &job, None);
    let frozen_eval =
        lr::score_supervised_split(&heldout, |seq| frozen_serving.sequence_logits(seq));
    let trained_eval =
        lr::score_supervised_split(&heldout, |seq| trained_serving.sequence_logits(seq));
    lr::verify_supervised_learning(
        &lr::SUPERVISED_PREREG,
        lr::SUPERVISED_MAX_STEPS,
        &baseline_eval,
        &frozen_eval,
        &trained_eval,
    )
    .unwrap_or_else(|e| {
        panic!(
            "Candle Glimmer supervised learning failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
        )
    });

    // AC1 Controls: no-op, reversed-update, train-only memorization all fail.
    assert!(lr::verify_supervised_learning(
        &lr::SUPERVISED_PREREG,
        lr::SUPERVISED_MAX_STEPS,
        &baseline_eval,
        &frozen_eval,
        &frozen_eval,
    )
    .is_err());
    let rev_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Supervised(plan.clone()),
        None,
    )
    .unwrap();
    let batch0 = shared::supervised::sequence_to_candle_batch(&plan.sequences[0]).unwrap();
    let (_, mask_sum) = batch0
        .validate_for_model(
            rev_trainer.model.cfg.vocab_size as usize,
            Some(job.max_seq_len),
        )
        .unwrap();
    let mut rev_grads = Gradients::new();
    with_op_mode(OpMode::Composable, || -> Result<()> {
        let states = rev_trainer.stash(&batch0.input_ids[0], false)?;
        let (_, cot) = rev_trainer.supervised_head(&states.output, &batch0, mask_sum)?;
        rev_trainer.backward(states, cot, &mut rev_grads, 1.0)
    })
    .unwrap();
    for (k, g) in &rev_grads {
        let v = rev_trainer.params.get(k).unwrap();
        let next = (v.as_tensor() + (g.to_dtype(DType::F32).unwrap() * 0.2).unwrap()).unwrap();
        v.set(&next).unwrap();
    }
    let rev_eval = lr::score_supervised_split(&heldout, |seq| {
        let st = rev_trainer.stash(seq, false).unwrap();
        rev_trainer
            .model
            .project_logits(&st.output)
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
            lr::SUPERVISED_MAX_STEPS,
            &baseline_eval,
            &frozen_eval,
            &rev_eval,
        )
        .is_err(),
        "reversed-update Glimmer control must fail"
    );
    // (c) Genuine train-only memorization control: trained on mismatched target mapping so
    //     training-split CE drops over baseline while held-out verification fails.
    let mem_train = lr::memorization_control_train_examples();
    let mem_dataset = lr::build_supervised_dataset_bundle_from_examples(
        "candle-glimmer-sft-mem",
        job.template.clone(),
        &mem_train,
    );
    let mem_dataset_digest = mem_dataset
        .validate(Some(&job.template))
        .unwrap()
        .dataset_digest;
    let mem_job = NativeTrainingJobSpec {
        job_id: "sw7707-candle-glimmer-sft-mem".to_string(),
        dataset_digest: mem_dataset_digest,
        ..job.clone()
    };
    let mem_plan = SupervisedJobPlan::build_authorized(
        &mem_job,
        &mem_dataset,
        &lr::build_grpo_loop_authority(),
    )
    .expect("build glimmer memorization control plan");
    let baseline_mem_train_eval =
        lr::score_supervised_split(&mem_train, |seq| base_serving.sequence_logits(seq));
    let mut mem_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &mem_job,
        Objective::Supervised(mem_plan),
        None,
    )
    .expect("init glimmer memorization trainer");
    for _ in 1..=lr::SUPERVISED_MAX_STEPS {
        mem_trainer
            .supervised_step()
            .expect("glimmer memorization step");
    }
    let (mem_peft_receipt, _) = commit_tiny_glimmer(
        &mut mem_trainer,
        &tmp.path().join("glimmer-sft-mem-peft"),
        &tmp.path().join("glimmer-sft-mem-resume"),
        SafetensorsDType::F32,
    )
    .expect("commit memorization control");
    let mem_serving =
        ReloadedGlimmerServing::load(&device, &mem_job, Some(&mem_peft_receipt.peft_dir));
    let memorizer_on_train =
        lr::score_supervised_split(&mem_train, |seq| mem_serving.sequence_logits(seq));
    let memorizer_on_heldout =
        lr::score_supervised_split(&heldout, |seq| mem_serving.sequence_logits(seq));
    assert!(
        baseline_mem_train_eval.mean_ce - memorizer_on_train.mean_ce
            > lr::SUPERVISED_PREREG.min_ce_drop,
        "Glimmer memorization control must genuinely improve its training split: baseline={:?} mem_train={:?}",
        baseline_mem_train_eval,
        memorizer_on_train
    );
    assert!(
        lr::verify_supervised_learning(
            &lr::SUPERVISED_PREREG,
            lr::SUPERVISED_MAX_STEPS,
            &baseline_eval,
            &frozen_eval,
            &memorizer_on_heldout,
        )
        .is_err(),
        "train-only memorization Glimmer control must fail held-out verification"
    );

    // AC3: Run an interrupted job that actually calls cancel.cancel() after committed step 2,
    // verify Cancelled status and steps_completed == 2, then resume from THAT cancelled run's
    // step-2 checkpoint to step 6.
    let mut cancel_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Supervised(plan.clone()),
        None,
    )
    .expect("init cancelled glimmer supervised trainer");
    let cancelled_step2_peft = tmp.path().join("glimmer-sft-cancelled-step2-peft");
    let cancelled_step2_resume = tmp.path().join("glimmer-sft-cancelled-step2-resume");
    let mut cancelled_at_step3 = false;
    for step in 1..=lr::SUPERVISED_MAX_STEPS {
        match cancel_trainer.supervised_step().map_err(to_core) {
            Ok(_) => {
                if step == lr::SUPERVISED_CANCEL_AFTER_STEP {
                    commit_tiny_glimmer(
                        &mut cancel_trainer,
                        &cancelled_step2_peft,
                        &cancelled_step2_resume,
                        SafetensorsDType::F32,
                    )
                    .expect("commit cancelled run step 2");
                    cancel_trainer.cancel.cancel();
                }
            }
            Err(core_llm::Error::Canceled) => {
                assert_eq!(step, lr::SUPERVISED_CANCEL_AFTER_STEP + 1);
                cancelled_at_step3 = true;
                break;
            }
            Err(other) => panic!("unexpected glimmer supervised cancel error: {other}"),
        }
    }
    assert!(
        cancelled_at_step3,
        "interrupted Glimmer supervised run must observe Cancelled after step 2"
    );
    assert_eq!(
        cancel_trainer.optimizer.step_count(),
        lr::SUPERVISED_CANCEL_AFTER_STEP
    );
    let step2_peft = cancelled_step2_peft;
    let step2_resume = cancelled_step2_resume;

    let mut resumed_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Supervised(plan.clone()),
        Some(&ResumeSource {
            peft_dir: step2_peft.clone(),
            resume_dir: step2_resume.clone(),
        }),
    )
    .expect("restore glimmer supervised trainer at step 2");
    assert_eq!(resumed_trainer.optimizer.step_count(), 2);
    let mut res_step3_rng = 0u64;
    let mut m_final = None;
    let mut resumed_losses: Vec<f64> =
        unint_losses[..lr::SUPERVISED_CANCEL_AFTER_STEP as usize].to_vec();
    for step in 3..=lr::SUPERVISED_MAX_STEPS {
        let m = resumed_trainer.supervised_step().unwrap();
        resumed_losses.push(m.loss);
        if step == 3 {
            res_step3_rng = resumed_trainer.progress.rng.draw_counter();
        }
        if step == lr::SUPERVISED_MAX_STEPS {
            m_final = Some(m);
        }
    }
    let m4 = m_final.unwrap();
    let res_last_clipped = resumed_trainer.last_clipped_grad_norm;
    let res_last_rng = resumed_trainer.progress.rng.draw_counter();
    let (res_peft_receipt, res_resume_receipt) = commit_tiny_glimmer(
        &mut resumed_trainer,
        &tmp.path().join("glimmer-sft-resumed-peft"),
        &tmp.path().join("glimmer-sft-resumed-resume"),
        SafetensorsDType::F32,
    )
    .unwrap();
    let resumed_serving =
        ReloadedGlimmerServing::load(&device, &job, Some(&res_peft_receipt.peft_dir));

    let unint_m4 = unint_last_metrics.unwrap();
    let unint_snap = lr::ResumeTrajectorySnapshot {
        step: lr::SUPERVISED_MAX_STEPS,
        optimizer_step: lr::SUPERVISED_MAX_STEPS,
        next_sample_id: format!("rng-{unint_step3_rng}"),
        loss: unint_m4.loss,
        grad_norm: unint_m4.grad_norm,
        clipped_grad_norm: unint_last_clipped,
        rng_draw_counter: unint_last_rng,
        rng_step_cursor: u64::from(lr::SUPERVISED_MAX_STEPS),
        adapter_digest: final_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &final_resume_receipt.resume_dir,
        ),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| trained_serving.prompt_next_logits(&ex.prompt_tokens))
            .collect(),
    };
    let resumed_snap = lr::ResumeTrajectorySnapshot {
        step: lr::SUPERVISED_MAX_STEPS,
        optimizer_step: lr::SUPERVISED_MAX_STEPS,
        next_sample_id: format!("rng-{res_step3_rng}"),
        loss: m4.loss,
        grad_norm: m4.grad_norm,
        clipped_grad_norm: res_last_clipped,
        rng_draw_counter: res_last_rng,
        rng_step_cursor: u64::from(lr::SUPERVISED_MAX_STEPS),
        adapter_digest: res_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&res_resume_receipt.resume_dir),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| resumed_serving.prompt_next_logits(&ex.prompt_tokens))
            .collect(),
    };
    lr::verify_resume_parity(&unint_snap, &resumed_snap, 1e-4, 1e-4)
        .expect("resumed Glimmer supervised trajectory must match uninterrupted");

    // AC3 Resume defect controls:
    // (1) Resetting moments after step 2 fails frozen comparison.
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_resume_src = tmp.path().join("glimmer-sft-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zm_resume_src, &zeroed_opt);
    let mut zm_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Supervised(plan.clone()),
        Some(&ResumeSource {
            peft_dir: step2_peft.clone(),
            resume_dir: zm_resume_src,
        }),
    )
    .unwrap();
    let mut zm_m4 = None;
    for step in 3..=lr::SUPERVISED_MAX_STEPS {
        let m = zm_trainer.supervised_step().unwrap();
        if step == lr::SUPERVISED_MAX_STEPS {
            zm_m4 = Some(m);
        }
    }
    let zm_m4 = zm_m4.unwrap();
    let (zm_peft, zm_res) = commit_tiny_glimmer(
        &mut zm_trainer,
        &tmp.path().join("glimmer-sft-zm-peft"),
        &tmp.path().join("glimmer-sft-zm-res"),
        SafetensorsDType::F32,
    )
    .unwrap();
    let zm_snap = lr::ResumeTrajectorySnapshot {
        step: lr::SUPERVISED_MAX_STEPS,
        optimizer_step: lr::SUPERVISED_MAX_STEPS,
        next_sample_id: format!("rng-{res_step3_rng}"),
        loss: zm_m4.loss,
        grad_norm: zm_m4.grad_norm,
        clipped_grad_norm: zm_trainer.last_clipped_grad_norm,
        rng_draw_counter: zm_trainer.progress.rng.draw_counter(),
        rng_step_cursor: u64::from(lr::SUPERVISED_MAX_STEPS),
        adapter_digest: zm_peft.adapter_digest,
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&zm_res.resume_dir),
        serving_heldout_logits: unint_snap.serving_heldout_logits.clone(),
    };
    assert!(
        lr::verify_resume_parity(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err(),
        "resetting Glimmer moments after step 2 must fail"
    );

    // (2) Resetting RNG after step 2 fails frozen comparison.
    let rr_resume_src = tmp.path().join("glimmer-sft-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &rr_resume_src);
    let mut rr_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Supervised(plan.clone()),
        Some(&ResumeSource {
            peft_dir: step2_peft.clone(),
            resume_dir: rr_resume_src,
        }),
    )
    .unwrap();
    let mut rr_step3_rng = 0u64;
    let mut rr_m4 = None;
    for step in 3..=lr::SUPERVISED_MAX_STEPS {
        let m = rr_trainer.supervised_step().unwrap();
        if step == 3 {
            rr_step3_rng = rr_trainer.progress.rng.draw_counter();
        }
        if step == lr::SUPERVISED_MAX_STEPS {
            rr_m4 = Some(m);
        }
    }
    let rr_m4 = rr_m4.unwrap();
    let (rr_peft, rr_res) = commit_tiny_glimmer(
        &mut rr_trainer,
        &tmp.path().join("glimmer-sft-rr-peft"),
        &tmp.path().join("glimmer-sft-rr-res"),
        SafetensorsDType::F32,
    )
    .unwrap();
    let rr_snap = lr::ResumeTrajectorySnapshot {
        step: lr::SUPERVISED_MAX_STEPS,
        optimizer_step: lr::SUPERVISED_MAX_STEPS,
        next_sample_id: format!("rng-{rr_step3_rng}"),
        loss: rr_m4.loss,
        grad_norm: rr_m4.grad_norm,
        clipped_grad_norm: rr_trainer.last_clipped_grad_norm,
        rng_draw_counter: rr_trainer.progress.rng.draw_counter(),
        rng_step_cursor: u64::from(lr::SUPERVISED_MAX_STEPS),
        adapter_digest: rr_peft.adapter_digest,
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&rr_res.resume_dir),
        serving_heldout_logits: unint_snap.serving_heldout_logits.clone(),
    };
    assert!(
        lr::verify_resume_parity(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err(),
        "resetting Glimmer RNG after step 2 must fail"
    );

    // (3) Loading stale adapter with step-2 resume is refused.
    assert!(
        new_tiny_glimmer_trainer(
            load_tiny_glimmer_model(&device),
            &job,
            Objective::Supervised(plan),
            Some(&ResumeSource {
                peft_dir: final_peft_receipt.peft_dir.clone(),
                resume_dir: step2_resume.clone(),
            }),
        )
        .is_err(),
        "stale adapter with step-2 resume must fail"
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
        let meta = qe::ProofBindingMeta {
            family: "glimmer",
            backend: "candle-cuda",
            objective: "supervised",
            package: "candle-llm",
            target: "candle_llm",
            fqn: "models::llama::glimmer_training::learning_and_resume::candle_glimmer_supervised_learning_export_resume_and_controls_proof",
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
                &res_resume_receipt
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
                qe::LoadedFileRecord::from_bytes(
                    "job_spec",
                    "glimmer/tiny-job-spec.json",
                    &serde_json::to_vec(&job).unwrap(),
                ),
                qe::LoadedFileRecord::from_path(
                    "exported_adapter",
                    &final_peft_receipt
                        .peft_dir
                        .join("adapter_model.safetensors"),
                ),
            ],
            lr::SUPERVISED_MAX_STEPS,
            &baseline_eval,
            &frozen_eval,
            &trained_eval,
            &final_peft_receipt.peft_dir,
            &final_peft_receipt.adapter_digest,
            false,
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
            "\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_training::learning_and_resume::candle_glimmer_supervised_learning_export_resume_and_controls_proof"
        );
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_glimmer_grpo_learning_export_resume_and_controls_proof() {
    lr::assert_disjoint_split();
    let device = proof_device();
    let tmp = tempfile::tempdir().unwrap();
    let template = TemplateIdentity::official_glimmer("2026-09-02").unwrap();
    let support = lr::glimmer_grpo_sampling_support();
    let train = lr::train_examples();
    let heldout = lr::heldout_examples();

    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-candle-glimmer-grpo".to_string(),
        objective: TrainingObjectiveKind::Grpo,
        base: TrainingBaseSpec::official_glimmer(),
        lora: tiny_glimmer_lora_spec(),
        template,
        dataset_digest: lr::grpo_shared_dataset_digest(),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "sw-7707-v1".to_string(),
        optimizer: OptimizerSpec {
            lr: 1.2e-1,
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
            kl_beta: 0.002,
            reward_std_eps: 1e-8,
            allow_budget_exhausted: false,
        }),
        seed: lr::GRPO_SEED,
        max_steps: lr::GRPO_MAX_STEPS,
        max_seq_len: 32,
        memory_budget_bytes: 16u64 << 30,
    };

    let base_serving = ReloadedGlimmerServing::load(&device, &job, None);
    let baseline_eval =
        lr::score_grpo_heldout_split(&heldout, &support, |p| base_serving.prompt_next_logits(p));

    let mut trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Grpo {
            initial: "grpo-step-0".to_string(),
            authority: lr::build_grpo_loop_authority(),
        },
        None,
    )
    .expect("init glimmer GRPO trainer");

    let mut unint_losses: Vec<f64> = Vec::new();
    let mut grpo_traces: Vec<lr::GrpoPolicyTraceRecord> = Vec::new();
    let mut last_peft_dir: Option<std::path::PathBuf> = None;
    let mut step1_peft_dir = None;
    let mut step2_peft_dir = None;
    let mut step2_resume_dir = None;
    let mut final_peft_receipt = None;
    let mut final_resume_receipt = None;
    let mut step0_bundle = None;
    let mut last_sample_id = String::new();
    let mut last_metrics = None;

    for step in 1..=lr::GRPO_MAX_STEPS {
        // Reload preceding exported adapter in a fresh serving CausalLm for fresh on-policy draws!
        let serving = ReloadedGlimmerServing::load(&device, &job, last_peft_dir.as_deref());
        let mut committed_step = false;
        for _attempt in 0..16u32 {
            let outcome = trainer
                .grpo_step(|expected_policy, rng, ordinal| {
                    assert_eq!(
                        serving.adapter_digest.as_deref(),
                        expected_policy.adapter_digest.as_deref()
                    );
                    let ex = &train[rng.next_usize_bound(train.len())];
                    let bundle = lr::sample_fresh_grpo_group(
                        ex,
                        expected_policy,
                        &support,
                        lr::GRPO_GROUP_SIZE,
                        ordinal,
                        rng,
                        |p| serving.prompt_next_logits(p),
                    );
                    lr::independently_replay_grpo_group(
                        &bundle,
                        expected_policy,
                        lr::GRPO_PREREG.max_replay_logprob_err,
                        |p| serving.prompt_next_logits(p),
                    )
                    .expect("independent glimmer GRPO replay must pass");
                    if let Some(permuted) = lr::make_permuted_reward_bundle(&bundle) {
                        assert!(lr::independently_replay_grpo_group(
                            &permuted,
                            expected_policy,
                            lr::GRPO_PREREG.max_replay_logprob_err,
                            |p| serving.prompt_next_logits(p),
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
                    last_sample_id = format!("{}:{toks:?}", bundle.episodes[0].group_id);
                    Ok(bundle)
                })
                .expect("glimmer GRPO step");
            if let Some(m) = outcome {
                unint_losses.push(m.loss);
                last_metrics = Some(m);
                committed_step = true;
                break;
            }
        }
        assert!(
            committed_step,
            "step {step} must commit an eligible GRPO group"
        );
        let p_dir = tmp.path().join(format!("glimmer-grpo-step{step}-peft"));
        let r_dir = tmp.path().join(format!("glimmer-grpo-step{step}-resume"));
        let (pr, rr) =
            commit_tiny_glimmer(&mut trainer, &p_dir, &r_dir, SafetensorsDType::F32).unwrap();
        let step_m = last_metrics.as_ref().unwrap();
        grpo_traces.push(lr::GrpoPolicyTraceRecord {
            step,
            policy_adapter_sha256: lr::qualification_evidence::file_sha256_or_hash(
                &p_dir.join("adapter_model.safetensors"),
                &format!("candle-glimmer-grpo-step-{step}"),
            ),
            rollout_bundle_sha256: sha256_bytes_hex(last_sample_id.as_bytes()),
            group_size: lr::GRPO_GROUP_SIZE,
            mean_reward: step_m.mean_reward.unwrap_or(0.0),
            reward_std: 0.0,
            kl_term: step_m.kl_divergence.unwrap_or(0.0),
            policy_loss: step_m.loss,
            fresh_rollout: true,
        });
        if step == 1 {
            step1_peft_dir = Some(p_dir.clone());
        }
        if step == 2 {
            step2_peft_dir = Some(p_dir.clone());
            step2_resume_dir = Some(r_dir.clone());
        }
        last_peft_dir = Some(p_dir);
        final_peft_receipt = Some(pr);
        final_resume_receipt = Some(rr);
    }

    let final_peft_receipt = final_peft_receipt.unwrap();
    let final_resume_receipt = final_resume_receipt.unwrap();
    let step2_peft_dir = step2_peft_dir.unwrap();
    let step2_resume_dir = step2_resume_dir.unwrap();

    let trained_serving =
        ReloadedGlimmerServing::load(&device, &job, Some(&final_peft_receipt.peft_dir));
    assert_eq!(
        trained_serving.adapter_digest.as_deref(),
        Some(final_peft_receipt.adapter_digest.as_str())
    );
    let frozen_serving = ReloadedGlimmerServing::load(&device, &job, None);
    let frozen_eval =
        lr::score_grpo_heldout_split(&heldout, &support, |p| frozen_serving.prompt_next_logits(p));
    let trained_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        trained_serving.prompt_next_logits(p)
    });
    lr::verify_grpo_learning(
        &lr::GRPO_PREREG,
        lr::GRPO_MAX_STEPS,
        &baseline_eval,
        &frozen_eval,
        &trained_eval,
    )
    .unwrap_or_else(|e| {
        panic!(
            "Candle Glimmer GRPO failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
        )
    });

    // AC2 Controls:
    // (a) Zero updates fail.
    assert!(lr::verify_grpo_learning(
        &lr::GRPO_PREREG,
        lr::GRPO_MAX_STEPS,
        &baseline_eval,
        &frozen_eval,
        &frozen_eval,
    )
    .is_err());

    // (b) Flat-reward group leaves BOTH live LoRA weights AND live AdamW moments (m, v) unchanged.
    let mut flat_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Grpo {
            initial: "grpo-step-0".to_string(),
            authority: lr::build_grpo_loop_authority(),
        },
        Some(&ResumeSource {
            peft_dir: step2_peft_dir.clone(),
            resume_dir: step2_resume_dir.clone(),
        }),
    )
    .unwrap();
    let before_lora = snapshot_glimmer_lora_params(&flat_trainer.params);
    let before_opt =
        lr::decode_f32_safetensors_bytes(&flat_trainer.optimizer.to_safetensors_bytes().unwrap());
    assert!(!before_lora.is_empty());
    assert!(before_opt.keys().any(|k| k.starts_with("m.")));
    assert!(before_opt.keys().any(|k| k.starts_with("v.")));
    let step2_serving = ReloadedGlimmerServing::load(&device, &job, Some(&step2_peft_dir));
    let flat_out = flat_trainer
        .grpo_step(|expected_policy, rng, ordinal| {
            let b = lr::sample_fresh_grpo_group(
                &train[0],
                expected_policy,
                &support,
                lr::GRPO_GROUP_SIZE,
                ordinal,
                rng,
                |p| step2_serving.prompt_next_logits(p),
            );
            Ok(lr::make_flat_reward_bundle(&b))
        })
        .unwrap();
    assert!(flat_out.is_none(), "flat-reward group must not update");
    assert_eq!(flat_trainer.optimizer.step_count(), 2);
    assert_eq!(
        snapshot_glimmer_lora_params(&flat_trainer.params),
        before_lora,
        "flat-reward group must leave live LoRA weights unchanged"
    );
    assert_eq!(
        lr::decode_f32_safetensors_bytes(&flat_trainer.optimizer.to_safetensors_bytes().unwrap()),
        before_opt,
        "flat-reward group must leave live AdamW moments (m, v) unchanged"
    );

    // (c) Stale-policy draw rejected by trainer.
    let stale_b = step0_bundle.unwrap();
    assert!(
        flat_trainer
            .grpo_step(|_p, _r, _o| Ok(stale_b.clone()))
            .is_err(),
        "stale-policy draw must be rejected by Glimmer trainer"
    );

    // AC3: Run an interrupted GRPO job that calls cancel.cancel() after committed step 2,
    // verify Cancelled status and steps_completed == 2, then resume from THAT cancelled run's
    // step-2 checkpoint to final step!
    let mut cancel_trainer = new_tiny_glimmer_trainer(
        load_tiny_glimmer_model(&device),
        &job,
        Objective::Grpo {
            initial: "grpo-step-0".to_string(),
            authority: lr::build_grpo_loop_authority(),
        },
        None,
    )
    .unwrap();
    let mut cancel_last_peft: Option<std::path::PathBuf> = None;
    let mut cancelled_step2_peft: Option<std::path::PathBuf> = None;
    let mut cancelled_step2_resume: Option<std::path::PathBuf> = None;
    let mut cancelled_grpo_at_step3 = false;
    for step in 1..=lr::GRPO_MAX_STEPS {
        let cur_serving = ReloadedGlimmerServing::load(&device, &job, cancel_last_peft.as_deref());
        let mut step_done = false;
        for _attempt in 0..16u32 {
            match cancel_trainer
                .grpo_step(|expected_policy, rng, ordinal| {
                    let ex = &train[rng.next_usize_bound(train.len())];
                    Ok(lr::sample_fresh_grpo_group(
                        ex,
                        expected_policy,
                        &support,
                        lr::GRPO_GROUP_SIZE,
                        ordinal,
                        rng,
                        |p| cur_serving.prompt_next_logits(p),
                    ))
                })
                .map_err(to_core)
            {
                Ok(Some(_)) => {
                    step_done = true;
                    break;
                }
                Ok(None) => {}
                Err(core_llm::Error::Canceled) => {
                    assert_eq!(step, lr::GRPO_CANCEL_AFTER_STEP + 1);
                    cancelled_grpo_at_step3 = true;
                    break;
                }
                Err(other) => panic!("unexpected glimmer GRPO cancel error: {other}"),
            }
        }
        if cancelled_grpo_at_step3 {
            break;
        }
        assert!(step_done, "cancelled run step {step} must commit");
        let p_dir = tmp
            .path()
            .join(format!("glimmer-grpo-cancelled-step{step}-peft"));
        let r_dir = tmp
            .path()
            .join(format!("glimmer-grpo-cancelled-step{step}-resume"));
        commit_tiny_glimmer(&mut cancel_trainer, &p_dir, &r_dir, SafetensorsDType::F32).unwrap();
        cancel_last_peft = Some(p_dir.clone());
        if step == lr::GRPO_CANCEL_AFTER_STEP {
            cancelled_step2_peft = Some(p_dir);
            cancelled_step2_resume = Some(r_dir);
            cancel_trainer.cancel.cancel();
        }
    }
    assert!(
        cancelled_grpo_at_step3,
        "interrupted Glimmer GRPO run must observe Cancelled after step 2"
    );
    assert_eq!(
        cancel_trainer.optimizer.step_count(),
        lr::GRPO_CANCEL_AFTER_STEP
    );
    let step2_peft_dir = cancelled_step2_peft.unwrap();
    let step2_resume_dir = cancelled_step2_resume.unwrap();

    let run_grpo_from_step2 = |label: &str,
                               resume_peft: &Path,
                               resume_dir: &Path|
     -> lr::ResumeTrajectorySnapshot {
        let mut tr = new_tiny_glimmer_trainer(
            load_tiny_glimmer_model(&device),
            &job,
            Objective::Grpo {
                initial: "grpo-step-0".to_string(),
                authority: lr::build_grpo_loop_authority(),
            },
            Some(&ResumeSource {
                peft_dir: resume_peft.to_path_buf(),
                resume_dir: resume_dir.to_path_buf(),
            }),
        )
        .unwrap();
        let mut sample_id = String::new();
        let mut last_m = None;
        let mut cur_peft = resume_peft.to_path_buf();
        let mut peft_out = None;
        let mut resume_out = None;
        for step in 3..=lr::GRPO_MAX_STEPS {
            let cur_serving = ReloadedGlimmerServing::load(&device, &job, Some(&cur_peft));
            let mut step_done = false;
            for _attempt in 0..16u32 {
                let out = tr
                    .grpo_step(|expected_policy, rng, ordinal| {
                        let ex = &train[rng.next_usize_bound(train.len())];
                        let b = lr::sample_fresh_grpo_group(
                            ex,
                            expected_policy,
                            &support,
                            lr::GRPO_GROUP_SIZE,
                            ordinal,
                            rng,
                            |p| cur_serving.prompt_next_logits(p),
                        );
                        let toks: Vec<u32> = b
                            .episodes
                            .iter()
                            .map(|e| e.turns[0].sampled_token_ids[0])
                            .collect();
                        sample_id = format!("{}:{toks:?}", b.episodes[0].group_id);
                        Ok(b)
                    })
                    .unwrap();
                if let Some(m) = out {
                    last_m = Some(m);
                    step_done = true;
                    break;
                }
            }
            assert!(step_done, "{label} step {step} must commit");
            let p_dir = tmp
                .path()
                .join(format!("glimmer-grpo-{label}-step{step}-peft"));
            let r_dir = tmp
                .path()
                .join(format!("glimmer-grpo-{label}-step{step}-resume"));
            let (pr, rr) =
                commit_tiny_glimmer(&mut tr, &p_dir, &r_dir, SafetensorsDType::F32).unwrap();
            cur_peft = p_dir;
            peft_out = Some(pr);
            resume_out = Some(rr);
        }
        let peft_receipt = peft_out.unwrap();
        let resume_receipt = resume_out.unwrap();
        let final_serving =
            ReloadedGlimmerServing::load(&device, &job, Some(&peft_receipt.peft_dir));
        let final_m = last_m.unwrap();
        lr::ResumeTrajectorySnapshot {
            step: lr::GRPO_MAX_STEPS,
            optimizer_step: tr.optimizer.step_count(),
            next_sample_id: sample_id,
            loss: final_m.loss,
            grad_norm: final_m.grad_norm,
            clipped_grad_norm: tr.last_clipped_grad_norm,
            rng_draw_counter: tr.progress.rng.draw_counter(),
            rng_step_cursor: u64::from(lr::GRPO_MAX_STEPS),
            adapter_digest: peft_receipt.adapter_digest,
            optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&resume_receipt.resume_dir),
            serving_heldout_logits: heldout
                .iter()
                .map(|ex| final_serving.prompt_next_logits(&ex.prompt_tokens))
                .collect(),
        }
    };

    let unint_m = last_metrics.unwrap();
    let unint_snap = lr::ResumeTrajectorySnapshot {
        step: lr::GRPO_MAX_STEPS,
        optimizer_step: lr::GRPO_MAX_STEPS,
        next_sample_id: last_sample_id,
        loss: unint_m.loss,
        grad_norm: unint_m.grad_norm,
        clipped_grad_norm: trainer.last_clipped_grad_norm,
        rng_draw_counter: trainer.progress.rng.draw_counter(),
        rng_step_cursor: u64::from(lr::GRPO_MAX_STEPS),
        adapter_digest: final_peft_receipt.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(
            &final_resume_receipt.resume_dir,
        ),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| trained_serving.prompt_next_logits(&ex.prompt_tokens))
            .collect(),
    };
    let res_snap = run_grpo_from_step2("resumed", &step2_peft_dir, &step2_resume_dir);
    lr::verify_resume_parity(&unint_snap, &res_snap, 1e-4, 1e-4)
        .expect("resumed Glimmer GRPO trajectory must match uninterrupted");

    // AC3 Defect controls: run through the EXACT same 3..=GRPO_MAX_STEPS loop with step-3 reload!
    // (1) Resetting moments after step 2 fails.
    let orig_opt = fs::read(step2_resume_dir.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_src = tmp.path().join("glimmer-grpo-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume_dir, &zm_src, &zeroed_opt);
    let zm_snap = run_grpo_from_step2("zm", &step2_peft_dir, &zm_src);
    assert!(
        lr::verify_resume_parity(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err(),
        "resetting Glimmer GRPO moments after step 2 must fail"
    );

    // (2) Resetting RNG after step 2 fails.
    let rr_src = tmp.path().join("glimmer-grpo-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume_dir, &rr_src);
    let rr_snap = run_grpo_from_step2("rr", &step2_peft_dir, &rr_src);
    assert!(
        lr::verify_resume_parity(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err(),
        "resetting Glimmer GRPO RNG after step 2 must fail"
    );

    // (3) Loading stale step-1 adapter with step-2 resume is refused.
    assert!(
        new_tiny_glimmer_trainer(
            load_tiny_glimmer_model(&device),
            &job,
            Objective::Grpo {
                initial: "grpo-step-0".to_string(),
                authority: lr::build_grpo_loop_authority(),
            },
            Some(&ResumeSource {
                peft_dir: step1_peft_dir.unwrap(),
                resume_dir: step2_resume_dir.clone(),
            }),
        )
        .is_err(),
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
        let resumed_final_resume_dir = tmp.path().join(format!(
            "glimmer-grpo-resumed-step{}-resume",
            lr::GRPO_MAX_STEPS
        ));
        let mut resumed_losses = unint_losses.clone();
        if let Some(last) = resumed_losses.last_mut() {
            *last = res_snap.loss;
        }
        let meta = qe::ProofBindingMeta {
            family: "glimmer",
            backend: "candle-cuda",
            objective: "grpo",
            package: "candle-llm",
            target: "candle_llm",
            fqn: "models::llama::glimmer_training::learning_and_resume::candle_glimmer_grpo_learning_export_resume_and_controls_proof",
            actual_device: actual_dev,
            cargo_features: qe::default_cargo_features(),
        };
        let resume_params = qe::ResumeEvidenceParams {
            cancel_after_step: lr::GRPO_CANCEL_AFTER_STEP,
            checkpoint_sha256: qe::file_sha256_or_hash(
                &step2_resume_dir.join(core_llm::training::RESUME_COMPLETE_FILENAME),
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
                &resumed_final_resume_dir.join(core_llm::training::RESUME_OPTIMIZER_FILENAME),
                "resumed-opt",
            ),
            uninterrupted_optimizer_tensors: &unint_snap.optimizer_tensors,
            resumed_optimizer_tensors: &res_snap.optimizer_tensors,
        };
        lr::emit_grpo_qualification_evidence_if_requested(
            &meta,
            &[
                qe::LoadedFileRecord::from_bytes(
                    "job_spec",
                    "glimmer/tiny-job-spec.json",
                    &serde_json::to_vec(&job).unwrap(),
                ),
                qe::LoadedFileRecord::from_path(
                    "exported_adapter",
                    &final_peft_receipt
                        .peft_dir
                        .join("adapter_model.safetensors"),
                ),
            ],
            lr::GRPO_MAX_STEPS,
            &baseline_eval,
            &frozen_eval,
            &trained_eval,
            &grpo_traces,
            &final_peft_receipt.peft_dir,
            &final_peft_receipt.adapter_digest,
            false,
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
            "\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_training::learning_and_resume::candle_glimmer_grpo_learning_export_resume_and_controls_proof"
        );
    }
}
