//! SW-7707: Preregistered supervised and GRPO learning, export, serving reload,
//! cancel/resume parity, and defect-control verification for Muse Glimmer on MLX (CPU/Metal).

#[allow(clippy::duplicate_mod)]
#[path = "../../../../../../test-support/learning_and_resume.rs"]
mod lr;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use core_llm::adapter::glimmer::Projection as Target;
use core_llm::adapter::{canonical_adapter_digest, SafetensorsDType};
use core_llm::training::{
    checkpoint_artifact_dirs, encode_safetensors, sha256_bytes_hex, GrpoJobOptions, GrpoJobStatus,
    GrpoSpec, LoraTrainingSpec, NativeTrainingJobSpec, OptimizerSpec, PeftExportConfig,
    PeftExportReceipt, PeftTensorPayload, PolicyIdentity, ResumeSource, SafetensorsWriteEntry,
    SupervisedJobOptions, SupervisedJobPlan, SupervisedJobStatus, TemplateIdentity,
    TrainingBaseSpec, TrainingCancelFlag, TrainingObjectiveKind,
    NATIVE_TRAINING_JOB_SCHEMA_VERSION, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_layers::{with_op_mode, OpMode};
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{concatenate_axis, zeros_dtype};
use mlx_rs::{ops, Array, Dtype};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::super::*;
use crate::config::ModelConfig;
use crate::models::llama::{CausalLm, LayerPlan, MaskNarrowing, RopeTables, SharedKv};
use crate::primitives::glimmer_lora::TrainingFactors;
use crate::primitives::nn::to_f32_host;
use crate::primitives::Weights;
use crate::residency::{ShardPlan, WeightsSource};

fn tiny_glimmer_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/tiny")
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

fn glimmer_peft_config_json(lora: &LoraTrainingSpec) -> Vec<u8> {
    let tier = core_llm::glimmer::Tier::Bf16;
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
    serde_json::to_vec_pretty(&Value::Object(obj)).expect("encode glimmer adapter_config.json")
}

struct TinyGlimmerSession {
    targets: QwenLoraTargetPlan<Target, ()>,
    decoder: CausalLm,
    cfg: ModelConfig,
    layers: LayerPlan,
    shards: ShardPlan,
    max_seq_len: usize,
    cancel: TrainingCancelFlag,
}

impl TinyGlimmerSession {
    fn open(job: &NativeTrainingJobSpec, cancel: &TrainingCancelFlag) -> Self {
        let dir = tiny_glimmer_dir();
        let official_val: Value = serde_json::from_str(include_str!(
            "../../../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let tiny_val: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        let tc = &tiny_val["text_config"];
        let mut cfg = ModelConfig::from_json(&official_val).unwrap();
        cfg.hidden_size = tc["hidden_size"].as_i64().unwrap() as i32;
        cfg.intermediate_size = tc["intermediate_size"].as_i64().unwrap() as i32;
        cfg.num_layers = tc["num_hidden_layers"].as_u64().unwrap() as usize;
        cfg.num_heads = tc["num_attention_heads"].as_i64().unwrap() as i32;
        cfg.num_kv_heads = tc["num_key_value_heads"].as_i64().unwrap() as i32;
        cfg.head_dim = tc["head_dim"].as_i64().unwrap() as i32;
        cfg.vocab_size = tc["vocab_size"].as_i64().unwrap() as i32;
        let source = WeightsSource::validated_dir(
            std::path::absolute(&dir).unwrap(),
            vec![dir.join("model.safetensors")],
        );
        let shards = source.resolve_shard_plan().unwrap();
        let mut weights = source
            .open_non_layer_excluding(crate::provider::glimmer::is_vision)
            .unwrap();
        let decoder =
            CausalLm::build_sequential_lazy(&weights, source, "", cfg.clone(), None, 1).unwrap();
        crate::primitives::weights::eval_groups(&decoder.param_groups()).unwrap();
        weights.remove_accessed();

        let mut resolved = job.lora.resolve_glimmer_target_specs().unwrap();
        for t in &mut resolved {
            assert!(t.layer < cfg.num_layers as usize);
            let (out_f, in_f) = tiny_glimmer_shape(&cfg, t.projection);
            t.out_features = out_f;
            t.in_features = in_f;
        }
        let targets = QwenLoraTargetPlan::from_targets(
            job.base.family,
            &job.lora,
            (),
            cfg.num_layers as usize,
            resolved,
        )
        .unwrap();
        let layers = LayerPlan::new(
            &cfg,
            "model.language_model".into(),
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            false,
        );
        Self {
            targets,
            decoder,
            cfg,
            layers,
            shards,
            max_seq_len: job.max_seq_len,
            cancel: cancel.clone(),
        }
    }

    fn stage(&self, i: usize) -> Result<Weights, QwenTrainingError> {
        self.check_cancel()?;
        let w = self.shards.open_for_layer(i)?;
        for key in w.keys() {
            w.require(key)?;
        }
        Ok(w)
    }

    fn run_layer(
        &self,
        i: usize,
        w: &Weights,
        h: &Array,
        rope: &RopeTables,
        overlay: &TrainingFactors,
    ) -> crate::error::Result<Array> {
        let layer =
            self.layers
                .load_with_bindings(w, &self.cfg, None, i, Some(overlay.bindings()))?;
        layer.forward(
            h,
            rope,
            AttnMask::Causal,
            MaskNarrowing::Causal,
            None,
            i,
            &mut SharedKv::default(),
        )
    }

    fn supervised_tail(
        &self,
        hidden: &Array,
        batch: &ValidatedBatch,
        mask: &[f32],
    ) -> Result<(f32, Array), QwenTrainingError> {
        let span = core_llm::training::glimmer_objective::active_span(mask)
            .map_err(|_| QwenTrainingError::EmptyLossMask)?;
        let active = span.start as i32..span.end as i32;
        let slice = |x: &Array| x.try_index((.., active.clone()));
        let targets = ValidatedBatch {
            seq_len: active.end - active.start,
            input_ids_arr: slice(&batch.input_ids_arr)?,
            target_ids_arr: slice(&batch.target_ids_arr)?,
            loss_mask_arr: slice(&batch.loss_mask_arr)?,
            mask_weight_sum: batch.mask_weight_sum,
        };
        let (loss, grad) =
            self.tail_loss_and_vjp(&hidden.try_index((.., active.clone(), ..))?, &targets)?;
        let mut parts = Vec::new();
        let zeros = |n| zeros_dtype(&[1, n, hidden.shape()[2]], hidden.dtype());
        if active.start > 0 {
            parts.push(zeros(active.start)?);
        }
        parts.push(grad);
        if active.end < batch.seq_len {
            parts.push(zeros(batch.seq_len - active.end)?);
        }
        Ok((
            loss,
            concatenate_axis(&parts.iter().collect::<Vec<_>>(), 1)?,
        ))
    }

    fn sequence_logits(&self, ids: &[u32], params: Option<&QwenLoraParams>) -> Vec<Vec<f32>> {
        let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        let tape = with_op_mode(OpMode::Composable, || self.stash(&ids_i32, params)).unwrap();
        let h = tape.saved.last().unwrap();
        let logits = self.logits(h).unwrap();
        let flat = to_f32_host(&logits).unwrap();
        let vocab = self.cfg.vocab_size as usize;
        flat.chunks_exact(vocab).map(|c| c.to_vec()).collect()
    }

    fn prompt_next_logits(&self, prompt: &[u32], params: Option<&QwenLoraParams>) -> Vec<f32> {
        self.sequence_logits(prompt, params)
            .into_iter()
            .last()
            .unwrap()
    }
}

impl NativeSession for TinyGlimmerSession {
    type Target = Target;
    type Geometry = ();

    fn targets(&self) -> &QwenLoraTargetPlan<Target, ()> {
        &self.targets
    }

    fn vocab_size(&self) -> i32 {
        self.cfg.vocab_size
    }

    fn tail_chunk_tokens(&self) -> usize {
        DEFAULT_TAIL_CHUNK_TOKENS
    }

    fn check_cancel(&self) -> Result<(), QwenTrainingError> {
        Ok(self.cancel.check("tiny glimmer training")?)
    }

    fn digest(&self) -> Result<String, QwenTrainingError> {
        let mut hash = Sha256::new();
        for group in self.decoder.param_groups() {
            hash_sampled_arrays(&group, supervised::SAMPLED_DIGEST_ELEMS_PER_END, &mut hash)?;
        }
        Ok(format!("sha256:{:x}", hash.finalize()))
    }

    fn logits(&self, h: &Array) -> crate::error::Result<Array> {
        self.decoder.project_training_logits(h)
    }

    fn stash(
        &self,
        ids: &[i32],
        params: Option<&QwenLoraParams>,
    ) -> Result<Tape, QwenTrainingError> {
        self.check_cancel()?;
        if let Some(params) = params {
            self.targets.validate_params(params)?;
        }
        let n = ids.len() as i32;
        let (cos, sin) = self.decoder.rope_tables_seq(n, 0)?;
        let rope = RopeTables::uniform(cos.clone(), sin.clone());
        let raw = self.decoder.embed_raw(&Array::from_slice(ids, &[1, n]))?;
        let mut h = crate::primitives::nn::rms_norm_unscaled(&raw, self.cfg.rms_norm_eps)?;
        let policy = MlxExecPolicy::new();
        policy
            .materialize_all([&cos, &sin, &h])
            .map_err(crate::error::Error::from)?;
        let num_layers = self.cfg.num_layers;
        let mut saved = Vec::with_capacity(num_layers + 1);
        for i in 0..num_layers {
            let w = self.stage(i)?;
            let mut overlay = TrainingFactors::default();
            if let Some(params) = params {
                saved.push(h.clone());
                for &idx in self.targets.layer_entry_indices(i) {
                    let t = &self.targets.entries[idx];
                    overlay.insert_with_shape(
                        i,
                        t.projection,
                        (t.out_features, t.in_features),
                        &params[&t.lora_a_key],
                        &params[&t.lora_b_key],
                        t.scale,
                    )?;
                }
            }
            h = self.run_layer(i, &w, &h, &rope, &overlay)?;
            policy.materialize(&h).map_err(crate::error::Error::from)?;
        }
        saved.push(h);
        Ok(Tape {
            saved,
            cos,
            sin,
            lookup_rows: Vec::new(),
        })
    }

    fn backward(
        &self,
        tape: Tape,
        params: &QwenLoraParams,
        cotangent: Array,
    ) -> Result<QwenLoraParams, QwenTrainingError> {
        let rope = RopeTables::uniform(tape.cos, tape.sin);
        let grads = backward_recomputed(
            &self.targets,
            tape.saved,
            params,
            cotangent,
            |i| self.stage(i),
            |i, w, indices, xs| {
                let mut overlay = TrainingFactors::default();
                for (slot, &idx) in indices.iter().enumerate() {
                    let t = &self.targets.entries[idx];
                    overlay
                        .insert_with_shape(
                            i,
                            t.projection,
                            (t.out_features, t.in_features),
                            &xs[1 + 2 * slot],
                            &xs[2 + 2 * slot],
                            t.scale,
                        )
                        .map_err(mlx_err)?;
                }
                self.run_layer(i, w, &xs[0], &rope, &overlay)
                    .map_err(mlx_err)
            },
        )?;
        Ok(grads)
    }

    fn microbatch(
        &self,
        batch: &QwenTrainingBatch,
        params: &QwenLoraParams,
    ) -> Result<QwenStepOutput, QwenTrainingError> {
        let valid = batch.validate(self.cfg.vocab_size as usize, self.max_seq_len)?;
        with_op_mode(OpMode::Composable, || {
            let mut tape = self.stash(&batch.input_ids[0], Some(params))?;
            let h = tape.saved.pop().expect("saved contains h_L");
            let (loss, cotangent) = self.supervised_tail(&h, &valid, &batch.loss_mask[0])?;
            let grads = self.backward(tape, params, cotangent)?;
            Ok(QwenStepOutput {
                loss,
                grads,
                mask_weight_sum: valid.mask_weight_sum,
            })
        })
    }

    fn resume_params(&self, dir: &Path, digest: &str) -> Result<QwenLoraParams, QwenTrainingError> {
        let cfg_bytes = fs::read(dir.join("adapter_config.json"))
            .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Io(e)))?;
        let w_bytes = fs::read(dir.join("adapter_model.safetensors"))
            .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Io(e)))?;
        let found =
            canonical_adapter_digest(&sha256_bytes_hex(&cfg_bytes), &sha256_bytes_hex(&w_bytes))
                .map_err(|e| {
                    QwenTrainingError::Backend(crate::error::Error::Config(e.to_string()))
                })?;
        if found != digest {
            return Err(
                core_llm::training::TrainingContractError::CorruptCheckpoint {
                    path: dir.display().to_string(),
                    reason: "tiny glimmer serving adapter digest mismatch".into(),
                }
                .into(),
            );
        }
        load_tiny_glimmer_peft_params(&self.targets, dir)
    }

    fn write_adapter(
        &self,
        dir: &Path,
        config: &PeftExportConfig,
        payloads: &[PeftTensorPayload<Target>],
    ) -> Result<PeftExportReceipt, QwenTrainingError> {
        let mut entries = Vec::with_capacity(payloads.len() * 2);
        for p in payloads {
            let prefix = format!(
                "base_model.model.model.language_model.layers.{}.{}",
                p.layer,
                p.projection.peft_suffix()
            );
            let a_key = format!("{prefix}.lora_A.weight");
            let b_key = format!("{prefix}.lora_B.weight");
            entries.push(SafetensorsWriteEntry {
                name: a_key,
                dtype: p.dtype,
                shape: vec![p.rank as usize, p.in_features],
                bytes: p.lora_a_bytes.clone(),
            });
            entries.push(SafetensorsWriteEntry {
                name: b_key,
                dtype: p.dtype,
                shape: vec![p.out_features, p.rank as usize],
                bytes: p.lora_b_bytes.clone(),
            });
        }
        let weights_bytes = encode_safetensors(&entries, &BTreeMap::new())?;
        let config_bytes = glimmer_peft_config_json(&config.lora);
        let config_sha256 = sha256_bytes_hex(&config_bytes);
        let weights_sha256 = sha256_bytes_hex(&weights_bytes);
        let adapter_digest = canonical_adapter_digest(&config_sha256, &weights_sha256)
            .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Config(e.to_string())))?;

        fs::create_dir_all(dir)
            .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Io(e)))?;
        fs::write(dir.join("adapter_config.json"), &config_bytes)
            .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Io(e)))?;
        fs::write(dir.join("adapter_model.safetensors"), &weights_bytes)
            .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Io(e)))?;
        Ok(PeftExportReceipt {
            peft_dir: dir.to_path_buf(),
            adapter_digest,
            config_sha256,
            weights_sha256,
        })
    }
}

fn load_tiny_glimmer_peft_params(
    targets: &QwenLoraTargetPlan<Target, ()>,
    peft_dir: &Path,
) -> Result<QwenLoraParams, QwenTrainingError> {
    let w_bytes = fs::read(peft_dir.join("adapter_model.safetensors"))
        .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Io(e)))?;
    let header = core_llm::adapter::inspect_safetensors_header_bytes(&w_bytes)
        .map_err(|e| QwenTrainingError::Backend(crate::error::Error::Config(e.to_string())))?;
    let data = &w_bytes[8 + header.header_len as usize..];
    let mut params = QwenLoraParams::new();
    for entry in targets.entries() {
        for (key, shape) in [
            (&entry.lora_a_key, entry.lora_a_shape()),
            (&entry.lora_b_key, entry.lora_b_shape()),
        ] {
            let meta = &header.tensors[key.as_ref()];
            let [s, e] = meta.data_offsets;
            let raw = &data[s as usize..e as usize];
            let vals: Vec<f32> = match meta.dtype {
                SafetensorsDType::F32 => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                SafetensorsDType::BF16 => raw
                    .chunks_exact(2)
                    .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
                other => panic!("unexpected exported dtype {other:?}"),
            };
            params.insert(key.clone(), Array::from_slice(&vals, &shape));
        }
    }
    targets.validate_params(&params)?;
    Ok(params)
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_glimmer_supervised_learning_export_resume_and_controls_proof() {
    crate::glimmer_app_build::require();
    lr::assert_disjoint_split();
    let tmp = tempfile::tempdir().unwrap();
    let template = TemplateIdentity::official_glimmer("2026-09-02").unwrap();
    let dataset = lr::build_supervised_dataset_bundle("mlx-glimmer-sft", template.clone());
    let heldout = lr::heldout_examples();
    let train = lr::train_examples();

    let dataset_digest = dataset.validate(Some(&template)).unwrap().dataset_digest;
    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-mlx-glimmer-sft".to_string(),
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
    let cancel = TrainingCancelFlag::new();
    let session = TinyGlimmerSession::open(&job, &cancel);

    let baseline_eval =
        lr::score_supervised_split(&heldout, |seq| session.sequence_logits(seq, None));

    let unint_peft = tmp.path().join("glimmer-sft-unint-peft");
    let unint_resume = tmp.path().join("glimmer-sft-unint-resume");
    let unint_report = supervised::run_session(
        &session,
        &job,
        plan.clone(),
        &SupervisedJobOptions {
            peft_output_dir: unint_peft.clone(),
            resume_output_dir: unint_resume.clone(),
            resume_from: None,
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        0,
        None,
    )
    .expect("uninterrupted MLX Glimmer supervised job must succeed");
    assert_eq!(unint_report.status, SupervisedJobStatus::Completed);
    assert_eq!(unint_report.steps_completed, lr::SUPERVISED_MAX_STEPS);

    // Reload exported adapter into a fresh serving session and score held-out split!
    let final_peft = unint_report.peft_receipt.as_ref().unwrap();
    let final_resume = unint_report.resume_receipt.as_ref().unwrap();
    let serving = TinyGlimmerSession::open(&job, &TrainingCancelFlag::new());
    let reloaded_params = serving
        .resume_params(&final_peft.peft_dir, &final_peft.adapter_digest)
        .expect("reload exported glimmer PEFT params");

    let frozen_eval =
        lr::score_supervised_split(&heldout, |seq| serving.sequence_logits(seq, None));
    let trained_eval = lr::score_supervised_split(&heldout, |seq| {
        serving.sequence_logits(seq, Some(&reloaded_params))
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
            "MLX Glimmer supervised learning failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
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
    let mut rev_params = session.targets.init_params(Dtype::Float32).unwrap();
    let seq0 = train[0].full_target_sequence();
    let batch0 = QwenTrainingBatch {
        input_ids: vec![seq0[..seq0.len() - 1].iter().map(|&x| x as i32).collect()],
        target_ids: vec![seq0[1..].iter().map(|&x| x as i32).collect()],
        loss_mask: vec![vec![0.0, 0.0, 0.0, 1.0, 1.0]],
    };
    let rev_out = session.microbatch(&batch0, &rev_params).unwrap();
    let step_scale = Array::from_f32(0.2);
    for (k, g) in &rev_out.grads {
        let p = rev_params.get(k).unwrap();
        let next = ops::add(p, ops::multiply(g, &step_scale).unwrap()).unwrap();
        MlxExecPolicy::new().materialize(&next).unwrap();
        rev_params.insert(k.clone(), next);
    }
    let rev_eval = lr::score_supervised_split(&heldout, |seq| {
        serving.sequence_logits(seq, Some(&rev_params))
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
        "reversed-update MLX Glimmer control must fail"
    );
    // (c) Train-only memorization control (genuine adapter trained on mismatched target mapping:
    //     improves training split over baseline while failing preregistered held-out verification).
    let mem_train = lr::memorization_control_train_examples();
    let mem_dataset = lr::build_supervised_dataset_bundle_from_examples(
        "mlx-glimmer-sft-mem",
        job.template.clone(),
        &mem_train,
    );
    let mem_dataset_digest = mem_dataset
        .validate(Some(&job.template))
        .unwrap()
        .dataset_digest;
    let mem_job = NativeTrainingJobSpec {
        job_id: "sw7707-mlx-glimmer-sft-mem".to_string(),
        dataset_digest: mem_dataset_digest,
        ..job.clone()
    };
    let mem_plan = SupervisedJobPlan::build_authorized(
        &mem_job,
        &mem_dataset,
        &lr::build_grpo_loop_authority(),
    )
    .expect("build MLX glimmer memorization plan");
    let baseline_mem_train_eval =
        lr::score_supervised_split(&mem_train, |seq| serving.sequence_logits(seq, None));
    let mem_report = supervised::run_session(
        &session,
        &mem_job,
        mem_plan,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("glimmer-sft-mem-peft"),
            resume_output_dir: tmp.path().join("glimmer-sft-mem-resume"),
            resume_from: None,
            checkpoint_every_steps: lr::SUPERVISED_MAX_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        0,
        None,
    )
    .expect("MLX Glimmer memorization control job must run");
    let mem_peft = mem_report.peft_receipt.as_ref().unwrap();
    let mem_params = serving
        .resume_params(&mem_peft.peft_dir, &mem_peft.adapter_digest)
        .unwrap();
    let memorizer_on_train = lr::score_supervised_split(&mem_train, |seq| {
        serving.sequence_logits(seq, Some(&mem_params))
    });
    let memorizer_on_heldout = lr::score_supervised_split(&heldout, |seq| {
        serving.sequence_logits(seq, Some(&mem_params))
    });
    assert!(
        baseline_mem_train_eval.mean_ce - memorizer_on_train.mean_ce
            > lr::SUPERVISED_PREREG.min_ce_drop,
        "MLX Glimmer memorization control must genuinely improve its training split: baseline={:?} mem_train={:?}",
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
        "MLX Glimmer train-only memorization control must fail held-out verification"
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
    let cancelled_report = supervised::run_session(
        &session,
        &job,
        plan.clone(),
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("glimmer-sft-cancelled-peft"),
            resume_output_dir: tmp.path().join("glimmer-sft-cancelled-resume"),
            resume_from: None,
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: cancel_flag,
        },
        0,
        Some(&mut cancel_hook),
    )
    .expect("cancelled MLX Glimmer supervised job must return Cancelled report");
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
    let resumed_report = supervised::run_session(
        &session,
        &job,
        plan.clone(),
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("glimmer-sft-resumed-peft"),
            resume_output_dir: tmp.path().join("glimmer-sft-resumed-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        0,
        None,
    )
    .expect("resumed MLX Glimmer supervised job must succeed");
    let res_peft = resumed_report.peft_receipt.as_ref().unwrap();
    let res_resume = resumed_report.resume_receipt.as_ref().unwrap();
    let resumed_params = serving
        .resume_params(&res_peft.peft_dir, &res_peft.adapter_digest)
        .unwrap();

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
        adapter_digest: final_peft.adapter_digest.clone(),
        optimizer_tensors: lr::decode_optimizer_tensors_from_resume(&final_resume.resume_dir),
        serving_heldout_logits: heldout
            .iter()
            .map(|ex| serving.prompt_next_logits(&ex.prompt_tokens, Some(&reloaded_params)))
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
            .map(|ex| serving.prompt_next_logits(&ex.prompt_tokens, Some(&resumed_params)))
            .collect(),
    };
    lr::verify_resume_parity_numerical(&unint_snap, &res_snap, 1e-4, 1e-4)
        .expect("resumed MLX Glimmer supervised trajectory must match uninterrupted");

    // AC3 Defect controls: reset moments, reset RNG, stale adapter.
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_src = tmp.path().join("glimmer-sft-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zm_src, &zeroed_opt);
    let zm_report = supervised::run_session(
        &session,
        &job,
        plan.clone(),
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("glimmer-sft-zm-peft"),
            resume_output_dir: tmp.path().join("glimmer-sft-zm-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: zm_src,
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        0,
        None,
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

    let rr_src = tmp.path().join("glimmer-sft-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &rr_src);
    let rr_report = supervised::run_session(
        &session,
        &job,
        plan.clone(),
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("glimmer-sft-rr-peft"),
            resume_output_dir: tmp.path().join("glimmer-sft-rr-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step2_peft.clone(),
                resume_dir: rr_src,
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        0,
        None,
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

    assert!(supervised::run_session(
        &session,
        &job,
        plan,
        &SupervisedJobOptions {
            peft_output_dir: tmp.path().join("glimmer-sft-stale-peft"),
            resume_output_dir: tmp.path().join("glimmer-sft-stale-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: final_peft.peft_dir.clone(),
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: lr::SUPERVISED_CHECKPOINT_EVERY_STEPS,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        },
        0,
        None,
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
        let unint_losses: Vec<f64> = unint_report.step_records.iter().map(|r| r.loss).collect();
        let mut resumed_losses: Vec<f64> = cancelled_report
            .step_records
            .iter()
            .map(|r| r.loss)
            .collect();
        resumed_losses.extend(resumed_report.step_records.iter().map(|r| r.loss));
        let meta = qe::ProofBindingMeta {
            family: "glimmer",
            backend: "mlx",
            objective: "supervised",
            package: "mlx-llm",
            target: "mlx_llm",
            fqn: "models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_supervised_learning_export_resume_and_controls_proof",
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
                    &final_peft.peft_dir.join("adapter_model.safetensors"),
                ),
            ],
            unint_report.steps_completed,
            &baseline_eval,
            &frozen_eval,
            &trained_eval,
            &final_peft.peft_dir,
            &final_peft.adapter_digest,
            false,
            &resume_params,
        );
    }

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_supervised_learning_export_resume_and_controls_proof"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn mlx_glimmer_grpo_learning_export_resume_and_controls_proof() {
    crate::glimmer_app_build::require();
    lr::assert_disjoint_split();
    let tmp = tempfile::tempdir().unwrap();
    let template = TemplateIdentity::official_glimmer("2026-09-02").unwrap();
    let support = lr::glimmer_grpo_sampling_support();
    let train = lr::train_examples();
    let heldout = lr::heldout_examples();

    let job = NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "sw7707-mlx-glimmer-grpo".to_string(),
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

    let session = TinyGlimmerSession::open(&job, &TrainingCancelFlag::new());
    let serving = TinyGlimmerSession::open(&job, &TrainingCancelFlag::new());
    let baseline_eval =
        lr::score_grpo_heldout_split(&heldout, &support, |p| serving.prompt_next_logits(p, None));

    let unint_peft = tmp.path().join("glimmer-grpo-unint-peft");
    let unint_resume = tmp.path().join("glimmer-grpo-unint-resume");
    let mut seen_policies: Vec<PolicyIdentity> = Vec::new();
    let mut step0_bundle = None;
    let mut sample_ids_unint = Vec::new();

    let unint_report = grpo::run_session(
        &session,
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
        0,
        false,
        None,
        |expected_policy, rng, ordinal| {
            let reloaded = if let Some(digest) = &expected_policy.adapter_digest {
                let prev_step = seen_policies.len() as u32;
                let (dir, _) = checkpoint_artifact_dirs(
                    &unint_peft,
                    &unint_resume,
                    prev_step,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                Some(serving.resume_params(&dir, digest)?)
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
                |p| serving.prompt_next_logits(p, reloaded.as_ref()),
            );
            lr::independently_replay_grpo_group(
                &bundle,
                expected_policy,
                lr::GRPO_PREREG.max_replay_logprob_err,
                |p| serving.prompt_next_logits(p, reloaded.as_ref()),
            )
            .expect("independent MLX Glimmer GRPO replay must pass");
            if let Some(permuted) = lr::make_permuted_reward_bundle(&bundle) {
                assert!(lr::independently_replay_grpo_group(
                    &permuted,
                    expected_policy,
                    lr::GRPO_PREREG.max_replay_logprob_err,
                    |p| serving.prompt_next_logits(p, reloaded.as_ref()),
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
    .expect("uninterrupted MLX Glimmer GRPO job must succeed");
    assert_eq!(unint_report.status, GrpoJobStatus::Completed);
    assert_eq!(unint_report.optimizer_steps_completed, lr::GRPO_MAX_STEPS);

    let final_peft = unint_report.peft_receipt.as_ref().unwrap();
    let final_resume = unint_report.resume_receipt.as_ref().unwrap();
    let trained_params = serving
        .resume_params(&final_peft.peft_dir, &final_peft.adapter_digest)
        .unwrap();
    let frozen_eval =
        lr::score_grpo_heldout_split(&heldout, &support, |p| serving.prompt_next_logits(p, None));
    let trained_eval = lr::score_grpo_heldout_split(&heldout, &support, |p| {
        serving.prompt_next_logits(p, Some(&trained_params))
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
            "MLX Glimmer GRPO failed preregistered margins: {e}\n  baseline={baseline_eval:?}\n  trained={trained_eval:?}"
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
    let unint_step2_params =
        load_tiny_glimmer_peft_params(&serving.targets, &unint_step2_peft).unwrap();
    let step2_lora_tensors: BTreeMap<String, Vec<f32>> = unint_step2_params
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
    let flat_report = grpo::run_session_with_state_observer(
        &session,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: tmp.path().join("glimmer-grpo-flat-peft"),
            resume_output_dir: tmp.path().join("glimmer-grpo-flat-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: unint_step2_peft.clone(),
                resume_dir: unint_step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: flat_cancel,
            initial_policy_version: "grpo-step-0".to_string(),
        },
        0,
        false,
        None,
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
                    |pr| serving.prompt_next_logits(pr, Some(&unint_step2_params)),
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
    assert!(grpo::run_session(
        &session,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: tmp.path().join("glimmer-grpo-stale-pol-peft"),
            resume_output_dir: tmp.path().join("glimmer-grpo-stale-pol-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: unint_step2_peft.clone(),
                resume_dir: unint_step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        0,
        false,
        None,
        |_p, _r, _o| Ok(Some(stale_b.clone())),
    )
    .is_err());

    // AC3: Run an interrupted GRPO job that cancels after committed step 2, verify Cancelled
    // status and steps_completed == 2, then resume from THAT cancelled run's step-2 checkpoint!
    let cancel_peft_out = tmp.path().join("glimmer-grpo-cancelled-peft");
    let cancel_resume_out = tmp.path().join("glimmer-grpo-cancelled-resume");
    let cancel_flag = TrainingCancelFlag::new();
    let cancel_flag_cb = cancel_flag.clone();
    let mut cancel_steps_seen = 0u32;
    let cancelled_report = grpo::run_session(
        &session,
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
        0,
        false,
        None,
        |expected_policy, rng, ordinal| {
            let reloaded = if let Some(digest) = &expected_policy.adapter_digest {
                let (dir, _) = checkpoint_artifact_dirs(
                    &cancel_peft_out,
                    &cancel_resume_out,
                    cancel_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                Some(serving.resume_params(&dir, digest)?)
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
                |pr| serving.prompt_next_logits(pr, reloaded.as_ref()),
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
    .expect("cancelled MLX Glimmer GRPO job must return Cancelled report");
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
    let step2_params = load_tiny_glimmer_peft_params(&serving.targets, &step2_peft).unwrap();

    let res_peft_out_dir = tmp.path().join("glimmer-grpo-resumed-peft");
    let res_resume_out_dir = tmp.path().join("glimmer-grpo-resumed-resume");
    let mut sample_ids_resumed = Vec::new();
    let mut resumed_steps_seen = 2u32;
    let resumed_report = grpo::run_session(
        &session,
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
        0,
        false,
        None,
        |p, r, o| {
            let cur_params = if resumed_steps_seen == 2 {
                step2_params.clone()
            } else {
                let (dir, _) = checkpoint_artifact_dirs(
                    &res_peft_out_dir,
                    &res_resume_out_dir,
                    resumed_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                serving.resume_params(&dir, p.adapter_digest.as_deref().unwrap())?
            };
            let ex = &train[r.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(ex, p, &support, lr::GRPO_GROUP_SIZE, o, r, |pr| {
                serving.prompt_next_logits(pr, Some(&cur_params))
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
    let res_params = serving
        .resume_params(&res_peft.peft_dir, &res_peft.adapter_digest)
        .unwrap();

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
            .map(|ex| serving.prompt_next_logits(&ex.prompt_tokens, Some(&trained_params)))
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
            .map(|ex| serving.prompt_next_logits(&ex.prompt_tokens, Some(&res_params)))
            .collect(),
    };
    lr::verify_resume_parity_numerical(&unint_snap, &res_snap, 1e-4, 1e-4)
        .expect("resumed MLX Glimmer GRPO trajectory must match uninterrupted");

    // AC3 Defect controls: reset moments, reset RNG, stale adapter (reloading step-3 export identically).
    let orig_opt = fs::read(step2_resume.join("optimizer_state.safetensors")).unwrap();
    let zeroed_opt = lr::tamper_reset_optimizer_moments_safetensors(&orig_opt);
    let zm_src = tmp.path().join("glimmer-grpo-zm-src");
    lr::reseal_resume_dir_with_tampered_optimizer(&step2_resume, &zm_src, &zeroed_opt);
    let zm_peft_out_dir = tmp.path().join("glimmer-grpo-zm-peft");
    let zm_resume_out_dir = tmp.path().join("glimmer-grpo-zm-resume");
    let mut zm_steps_seen = 2u32;
    let mut zm_sample = String::new();
    let zm_report = grpo::run_session(
        &session,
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
        0,
        false,
        None,
        |p, r, o| {
            let cur_params = if zm_steps_seen == 2 {
                step2_params.clone()
            } else {
                let (dir, _) = checkpoint_artifact_dirs(
                    &zm_peft_out_dir,
                    &zm_resume_out_dir,
                    zm_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                serving.resume_params(&dir, p.adapter_digest.as_deref().unwrap())?
            };
            let ex = &train[r.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(ex, p, &support, lr::GRPO_GROUP_SIZE, o, r, |pr| {
                serving.prompt_next_logits(pr, Some(&cur_params))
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
    let zm_params = serving
        .resume_params(&zm_peft_receipt.peft_dir, &zm_peft_receipt.adapter_digest)
        .unwrap();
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
            .map(|ex| serving.prompt_next_logits(&ex.prompt_tokens, Some(&zm_params)))
            .collect(),
    };
    assert!(lr::verify_resume_parity_numerical(&unint_snap, &zm_snap, 1e-4, 1e-4).is_err());

    let rr_src = tmp.path().join("glimmer-grpo-rr-src");
    lr::reseal_resume_dir_with_reset_rng(&step2_resume, &rr_src);
    let rr_peft_out_dir = tmp.path().join("glimmer-grpo-rr-peft");
    let rr_resume_out_dir = tmp.path().join("glimmer-grpo-rr-resume");
    let mut rr_steps_seen = 2u32;
    let mut rr_sample = String::new();
    let rr_report = grpo::run_session(
        &session,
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
        0,
        false,
        None,
        |p, r, o| {
            let cur_params = if rr_steps_seen == 2 {
                step2_params.clone()
            } else {
                let (dir, _) = checkpoint_artifact_dirs(
                    &rr_peft_out_dir,
                    &rr_resume_out_dir,
                    rr_steps_seen,
                    lr::GRPO_MAX_STEPS,
                )
                .unwrap();
                serving.resume_params(&dir, p.adapter_digest.as_deref().unwrap())?
            };
            let ex = &train[r.next_usize_bound(train.len())];
            let b = lr::sample_fresh_grpo_group(ex, p, &support, lr::GRPO_GROUP_SIZE, o, r, |pr| {
                serving.prompt_next_logits(pr, Some(&cur_params))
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
    let rr_params = serving
        .resume_params(&rr_peft_receipt.peft_dir, &rr_peft_receipt.adapter_digest)
        .unwrap();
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
            .map(|ex| serving.prompt_next_logits(&ex.prompt_tokens, Some(&rr_params)))
            .collect(),
    };
    assert!(lr::verify_resume_parity_numerical(&unint_snap, &rr_snap, 1e-4, 1e-4).is_err());

    assert!(grpo::run_session(
        &session,
        &job,
        &GrpoJobOptions {
            permission_authority: lr::build_grpo_loop_authority(),
            peft_output_dir: tmp.path().join("glimmer-grpo-stale-adp-peft"),
            resume_output_dir: tmp.path().join("glimmer-grpo-stale-adp-resume"),
            resume_from: Some(ResumeSource {
                peft_dir: step1_peft,
                resume_dir: step2_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "grpo-step-0".to_string(),
        },
        0,
        false,
        None,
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
                        &format!("mlx-glimmer-grpo-step-{step}"),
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
            family: "glimmer",
            backend: "mlx",
            objective: "grpo",
            package: "mlx-llm",
            target: "mlx_llm",
            fqn: "models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_grpo_learning_export_resume_and_controls_proof",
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
                qe::LoadedFileRecord::from_bytes(
                    "job_spec",
                    "glimmer/tiny-job-spec.json",
                    &serde_json::to_vec(&job).unwrap(),
                ),
                qe::LoadedFileRecord::from_path(
                    "exported_adapter",
                    &final_peft.peft_dir.join("adapter_model.safetensors"),
                ),
            ],
            unint_report.optimizer_steps_completed,
            &baseline_eval,
            &frozen_eval,
            &trained_eval,
            &traces,
            &final_peft.peft_dir,
            &final_peft.adapter_digest,
            false,
            &resume_params,
        );
    }

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_grpo_learning_export_resume_and_controls_proof"
    );
}
