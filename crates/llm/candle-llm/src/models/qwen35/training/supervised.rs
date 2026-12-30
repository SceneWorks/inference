//! Native Candle CPU/CUDA supervised LoRA training runner, decoupled F32 AdamW optimizer,
//! cooperative cancellation, committed checkpoint resume, and PEFT export (`SW-7297`, `SW-F383` E4).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var};
use candle_layers::exec_policy::CandleExecPolicy;
use candle_layers::gen_core::exec_policy::ExecPolicy;
use core_llm::adapter::{
    inspect_safetensors_header_bytes, validate_qwen_peft_dir_for_geometry, SafetensorsDType,
    SafetensorsHeader, ValidatedLlmAdapter,
};
use core_llm::training::{
    checkpoint_artifact_dirs, decode_adamw_state_safetensors, encode_adamw_state_safetensors,
    encode_adamw_state_with_master_params_safetensors, read_and_validate_resume,
    read_committed_optimizer_bytes, read_committed_peft_weights_bytes, sha256_bytes_hex,
    validate_supervised_resume_invariants, verify_committed_optimizer_bytes,
    verify_committed_peft_identity, verify_master_matches_peft_values, verify_resume_peft_binding,
    write_cancelled_resume_unique, write_committed_resume, write_peft_adapter, AdamWMomentEntry,
    CommittedResumeReceipt, NativeTrainingJobSpec, OptimizerSpec, PeftExportConfig,
    PeftExportReceipt, PolicyResumeState, ResumeWriteInput, RngResumeState,
    SupervisedDatasetBundle, SupervisedJobOptions, SupervisedJobPlan, SupervisedJobReport,
    SupervisedJobStatus, SupervisedStepRecord, TrainingCancelFlag, TrainingContractError,
    TrainingMetricsSnapshot, TrainingRngCursor, ValidatedResumeBundle, ValidatedSupervisedSequence,
    RESUME_OPTIMIZER_FILENAME,
};

use super::super::Qwen35Model;
use super::{
    adapter_geometry_from_config, forward_and_backward_checkpointed, frozen_base_sha256_all,
    frozen_base_sha256_sampled, load_qwen_for_training, validate_model_for_training,
    BaseDtypePolicy, CudaMemorySnapshot, QwenTrainableLora, QwenTrainingError, TrainingBatch,
    TrainingMemoryBudget, TrainingResult,
};
use crate::primitives::Weights;

/// Threshold above which frozen-base verification switches from full-byte SHA-256 to head+tail
/// sampled SHA-256 across every frozen tensor so 35B/27B bf16 checkpoints finish in < 1s.
const FULL_DIGEST_MAX_LAYERS: usize = 8;
const SAMPLED_DIGEST_ELEMS_PER_END: usize = 128;

/// Lossless F32 master LoRA parameter payloads keyed by PEFT safetensors name.
pub type MasterParamMap = BTreeMap<String, Vec<f32>>;

/// Scalar telemetry emitted by one [`CandleAdamW::apply_step`] optimizer update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandleAdamWStepOutcome {
    pub optimizer_step: u32,
    pub grad_norm: f64,
    pub clipped_grad_norm: f64,
}

/// Decoupled F32 AdamW optimizer maintaining detached F32 first and second moments (`m`, `v`) on
/// the training device for every LoRA parameter tensor.
pub struct CandleAdamW {
    spec: OptimizerSpec,
    step: u32,
    device: Device,
    m: BTreeMap<String, Tensor>,
    v: BTreeMap<String, Tensor>,
}

impl CandleAdamW {
    /// Initialize zero F32 AdamW moments on `device` for every LoRA parameter in `lora`.
    pub fn new(
        lora: &QwenTrainableLora,
        spec: OptimizerSpec,
        device: &Device,
    ) -> TrainingResult<Self> {
        let mut shapes = BTreeMap::new();
        for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
            shapes.insert(key_a, target.lora_a.dims().to_vec());
            shapes.insert(key_b, target.lora_b.dims().to_vec());
        }
        Self::from_shapes(&shapes, spec, device)
    }

    /// Initialize zero F32 AdamW moments on `device` for an explicit key-to-shape map.
    pub fn from_shapes(
        shapes: &BTreeMap<String, Vec<usize>>,
        spec: OptimizerSpec,
        device: &Device,
    ) -> TrainingResult<Self> {
        Self::from_shapes_cancellable(shapes, spec, device, None)
    }

    pub(crate) fn from_shapes_cancellable(
        shapes: &BTreeMap<String, Vec<usize>>,
        spec: OptimizerSpec,
        device: &Device,
        cancel: Option<&TrainingCancelFlag>,
    ) -> TrainingResult<Self> {
        spec.validate()?;
        if shapes.is_empty() {
            return Err(QwenTrainingError::InvalidBatch {
                reason: "AdamW parameter shape table must not be empty".to_string(),
            });
        }
        let mut m = BTreeMap::new();
        let mut v = BTreeMap::new();
        for (key, shape) in shapes {
            if let Some(flag) = cancel {
                flag.check("AdamW initialize")?;
            }
            m.insert(
                key.clone(),
                Tensor::zeros(shape.as_slice(), DType::F32, device)?.detach(),
            );
            v.insert(
                key.clone(),
                Tensor::zeros(shape.as_slice(), DType::F32, device)?.detach(),
            );
        }
        sync_candle_device(device)?;
        Ok(Self {
            spec,
            step: 0,
            device: device.clone(),
            m,
            v,
        })
    }

    /// Number of committed AdamW steps applied so far.
    pub fn step_count(&self) -> u32 {
        self.step
    }

    /// Optimizer hyperparameters.
    pub fn spec(&self) -> &OptimizerSpec {
        &self.spec
    }

    /// Apply one decoupled F32 AdamW update with global L2 gradient-norm clipping to all trainable
    /// [`Var`]s inside `lora`, synchronizing via [`CandleExecPolicy`].
    pub fn apply_step(
        &mut self,
        lora: &QwenTrainableLora,
        grads: &BTreeMap<String, Tensor>,
    ) -> TrainingResult<CandleAdamWStepOutcome> {
        let mut params = BTreeMap::new();
        for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
            params.insert(key_a, target.lora_a.clone());
            params.insert(key_b, target.lora_b.clone());
        }
        self.apply_step_to_vars(&params, grads)
    }

    /// Apply one decoupled F32 AdamW update to an explicit map of canonical parameter keys to
    /// master F32 [`Var`]s.
    pub fn apply_step_to_vars(
        &mut self,
        params: &BTreeMap<String, Var>,
        grads: &BTreeMap<String, Tensor>,
    ) -> TrainingResult<CandleAdamWStepOutcome> {
        self.apply_step_cancellable(params, grads, None)
    }

    pub(crate) fn apply_step_cancellable(
        &mut self,
        params: &BTreeMap<String, Var>,
        grads: &BTreeMap<String, Tensor>,
        cancel: Option<&TrainingCancelFlag>,
    ) -> TrainingResult<CandleAdamWStepOutcome> {
        if params.len() != self.m.len() || grads.len() != self.m.len() {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "AdamW parameter/gradient key count mismatch: params={}, grads={}, optimizer={}",
                    params.len(),
                    grads.len(),
                    self.m.len()
                ),
            });
        }

        let mut total_sq = 0.0f64;
        for (key, var) in params {
            if let Some(flag) = cancel {
                flag.check("AdamW staging")?;
            }
            let g = grads
                .get(key)
                .ok_or_else(|| QwenTrainingError::InvalidBatch {
                    reason: format!("missing gradient for `{key}`"),
                })?;
            if g.dims() != var.dims() {
                return Err(QwenTrainingError::InvalidLoraTensor {
                    key: key.clone(),
                    reason: format!(
                        "gradient shape {:?} disagrees with parameter shape {:?}",
                        g.dims(),
                        var.dims()
                    ),
                });
            }
            let g_f32 = g.to_dtype(DType::F32)?;
            let sq = (&g_f32 * &g_f32)?.sum_all()?.to_scalar::<f32>()?;
            let sq_f64 = f64::from(sq);
            if !sq_f64.is_finite() {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "non-finite gradient norm in `{key}` refused before AdamW step"
                    ),
                });
            }
            total_sq += sq_f64;
        }
        let grad_norm = total_sq.sqrt();
        if !grad_norm.is_finite() {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("non-finite global gradient norm ({grad_norm})"),
            });
        }
        let clip_scale = if grad_norm > self.spec.max_grad_norm && grad_norm > 0.0 {
            self.spec.max_grad_norm / grad_norm
        } else {
            1.0
        };
        let clipped_grad_norm = grad_norm * clip_scale;

        let next_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| QwenTrainingError::Checkpoint("AdamW step counter overflow".into()))?;
        let step_i32 = i32::try_from(next_step).map_err(|_| {
            QwenTrainingError::Checkpoint("AdamW step counter exceeds i32::MAX".into())
        })?;

        let beta1 = self.spec.beta1;
        let beta2 = self.spec.beta2;
        let one_minus_b1 = 1.0 - beta1;
        let one_minus_b2 = 1.0 - beta2;
        let bc1 = 1.0 - beta1.powi(step_i32);
        let bc2 = 1.0 - beta2.powi(step_i32);
        let lr = self.spec.lr;
        let decay_factor = 1.0 - lr * self.spec.weight_decay;
        let eps = self.spec.eps;

        let mut staged_updates = Vec::with_capacity(params.len());
        let mut next_m = BTreeMap::new();
        let mut next_v = BTreeMap::new();

        for (key, var) in params {
            if let Some(flag) = cancel {
                flag.check("AdamW staging")?;
            }
            let m_prev = self
                .m
                .get(key)
                .ok_or_else(|| QwenTrainingError::InvalidBatch {
                    reason: format!("missing AdamW first moment for `{key}`"),
                })?;
            let v_prev = self
                .v
                .get(key)
                .ok_or_else(|| QwenTrainingError::InvalidBatch {
                    reason: format!("missing AdamW second moment for `{key}`"),
                })?;
            let g_raw = grads[key].to_dtype(DType::F32)?.detach();
            let g = if clip_scale < 1.0 {
                (g_raw * clip_scale)?
            } else {
                g_raw
            };
            let m_new = (((m_prev * beta1)? + (&g * one_minus_b1)?)?)
                .detach()
                .contiguous()?;
            let v_new = (((v_prev * beta2)? + ((&g * &g)? * one_minus_b2)?)?)
                .detach()
                .contiguous()?;
            let m_hat = (&m_new / bc1)?;
            let v_hat = (&v_new / bc2)?;
            let denom = (v_hat.sqrt()? + eps)?;
            let step_update = ((m_hat / denom)? * lr)?;
            let p_prev = var.as_tensor().to_dtype(DType::F32)?.detach();
            let p_new = (((p_prev * decay_factor)? - step_update)?)
                .detach()
                .contiguous()?;

            let p_sum = p_new.sum_all()?.to_scalar::<f32>()?;
            let m_sum = m_new.sum_all()?.to_scalar::<f32>()?;
            let v_sum = v_new.sum_all()?.to_scalar::<f32>()?;
            let v_min = v_new.min_all()?.to_scalar::<f32>()?;
            if !p_sum.is_finite()
                || !m_sum.is_finite()
                || !v_sum.is_finite()
                || !v_min.is_finite()
                || v_min < 0.0
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "post-update AdamW state invariant violated for `{key}` \
                         (p_sum={p_sum}, m_sum={m_sum}, v_sum={v_sum}, v_min={v_min}); \
                         parameter commit aborted"
                    ),
                });
            }

            staged_updates.push((var, p_new));
            next_m.insert(key.clone(), m_new);
            next_v.insert(key.clone(), v_new);
        }

        // Never observe cancellation between updates of individual parameters.
        if let Some(flag) = cancel {
            flag.check("AdamW commit")?;
        }
        for (var, p_new) in staged_updates {
            var.set(&p_new)?;
        }
        sync_candle_device(&self.device)?;

        self.m = next_m;
        self.v = next_v;
        self.step = next_step;

        Ok(CandleAdamWStepOutcome {
            optimizer_step: self.step,
            grad_norm,
            clipped_grad_norm,
        })
    }

    /// Serialize F32 AdamW moments into deterministic `optimizer_state.safetensors` bytes.
    pub fn to_safetensors_bytes(&self) -> TrainingResult<Vec<u8>> {
        let entries = self.collect_moment_entries(None)?;
        Ok(encode_adamw_state_safetensors(self.step, &entries)?)
    }

    /// Serialize F32 AdamW moments together with lossless F32 master LoRA parameters
    /// (`master.<key>`) into deterministic `optimizer_state.safetensors` bytes so resuming from
    /// a `BF16` PEFT serving export preserves exact F32 master precision.
    pub fn to_safetensors_bytes_with_master_params(
        &self,
        lora: &QwenTrainableLora,
    ) -> TrainingResult<Vec<u8>> {
        let mut master_params = BTreeMap::new();
        for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
            for (key, var) in [(key_a, &target.lora_a), (key_b, &target.lora_b)] {
                let vals = var
                    .as_tensor()
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                master_params.insert(key, vals);
            }
        }
        self.encode_with_master_map(&master_params, None)
    }

    pub(crate) fn encode_with_master_map(
        &self,
        master_params: &MasterParamMap,
        cancel: Option<&TrainingCancelFlag>,
    ) -> TrainingResult<Vec<u8>> {
        let entries = self.collect_moment_entries(cancel)?;
        Ok(encode_adamw_state_with_master_params_safetensors(
            self.step,
            &entries,
            Some(master_params),
        )?)
    }

    fn collect_moment_entries(
        &self,
        cancel: Option<&TrainingCancelFlag>,
    ) -> TrainingResult<Vec<AdamWMomentEntry>> {
        let mut entries = Vec::with_capacity(self.m.len());
        for (key, m_tensor) in &self.m {
            if let Some(flag) = cancel {
                flag.check("AdamW export")?;
            }
            let v_tensor = self
                .v
                .get(key)
                .ok_or_else(|| QwenTrainingError::InvalidBatch {
                    reason: format!("missing AdamW second moment for `{key}`"),
                })?;
            let shape = m_tensor.dims().to_vec();
            let m_vals = m_tensor
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let v_vals = v_tensor
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            entries.push(AdamWMomentEntry {
                param_key: key.clone(),
                shape,
                m: m_vals,
                v: v_vals,
            });
        }
        Ok(entries)
    }

    /// Fail-closed restore of AdamW moments from `optimizer_state.safetensors` bytes.
    pub fn from_safetensors_bytes(
        lora: &QwenTrainableLora,
        spec: OptimizerSpec,
        device: &Device,
        bytes: &[u8],
        expected_step: u32,
    ) -> TrainingResult<Self> {
        let (opt, _) = Self::from_safetensors_bytes_with_master_params(
            lora,
            spec,
            device,
            bytes,
            expected_step,
        )?;
        Ok(opt)
    }

    /// Fail-closed restore of AdamW moments and optional lossless F32 master LoRA parameters
    /// (`master.<key>`) from `optimizer_state.safetensors` bytes.
    pub fn from_safetensors_bytes_with_master_params(
        lora: &QwenTrainableLora,
        spec: OptimizerSpec,
        device: &Device,
        bytes: &[u8],
        expected_step: u32,
    ) -> TrainingResult<(Self, Option<MasterParamMap>)> {
        let mut expected_shapes = BTreeMap::new();
        for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
            expected_shapes.insert(key_a, target.lora_a.dims().to_vec());
            expected_shapes.insert(key_b, target.lora_b.dims().to_vec());
        }
        Self::from_safetensors_bytes_with_shapes_and_master(
            &expected_shapes,
            spec,
            device,
            bytes,
            expected_step,
            None,
        )
    }

    /// Fail-closed restore of AdamW moments for an explicit key-to-shape table.
    pub fn from_safetensors_bytes_with_shapes(
        expected_shapes: &BTreeMap<String, Vec<usize>>,
        spec: OptimizerSpec,
        device: &Device,
        bytes: &[u8],
        expected_step: u32,
    ) -> TrainingResult<Self> {
        let (opt, _) = Self::from_safetensors_bytes_with_shapes_and_master(
            expected_shapes,
            spec,
            device,
            bytes,
            expected_step,
            None,
        )?;
        Ok(opt)
    }

    pub(crate) fn from_safetensors_bytes_with_shapes_and_master(
        expected_shapes: &BTreeMap<String, Vec<usize>>,
        spec: OptimizerSpec,
        device: &Device,
        bytes: &[u8],
        expected_step: u32,
        cancel: Option<&TrainingCancelFlag>,
    ) -> TrainingResult<(Self, Option<MasterParamMap>)> {
        spec.validate()?;
        let decoded = decode_adamw_state_safetensors(bytes, expected_shapes, Some(expected_step))?;
        let mut m = BTreeMap::new();
        let mut v = BTreeMap::new();
        for (key, moment) in decoded.moments {
            if let Some(flag) = cancel {
                flag.check("AdamW restore")?;
            }
            let m_t = Tensor::from_vec(moment.m, moment.shape.as_slice(), device)?.detach();
            let v_t = Tensor::from_vec(moment.v, moment.shape.as_slice(), device)?.detach();
            m.insert(key.clone(), m_t);
            v.insert(key, v_t);
        }
        sync_candle_device(device)?;
        Ok((
            Self {
                spec,
                step: decoded.optimizer_step,
                device: device.clone(),
                m,
                v,
            },
            decoded.master_params,
        ))
    }
}

/// Fail-closed restore of trainable F32 master LoRA parameters and AdamW moments from a committed
/// `(peft_dir, optimizer_state.safetensors)` checkpoint pair.
///
/// Always authenticates `opt_bytes` against `bundle.manifest` before decoding any state, validates
/// `peft_dir` against `model` geometry, `job.lora`, and `bundle.state`, and loads tensors directly
/// from the SHA-256-verified PEFT bytes. When `master.<key>` F32 tensors are persisted in
/// `optimizer_state.safetensors`, verifies that rounding each master tensor to the serving PEFT
/// tensor's dtype matches `adapter_model.safetensors` and restores the exact lossless F32 master
/// values into `lora`. When `master.<key>` is absent (legacy moment-only checkpoint), fails
/// closed unless every serving PEFT tensor is already lossless `F32`.
pub(super) fn restore_lora_and_optimizer_from_resume(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    peft_dir: &Path,
    opt_path: &Path,
    opt_bytes: &[u8],
    bundle: &ValidatedResumeBundle,
    policy: BaseDtypePolicy,
) -> TrainingResult<(QwenTrainableLora, CandleAdamW)> {
    verify_committed_optimizer_bytes(bundle, opt_path, opt_bytes)?;
    let (lora, peft_header) =
        load_lora_from_committed_peft_dir(model, job, peft_dir, bundle, policy)?;
    let (optimizer, master_params) = CandleAdamW::from_safetensors_bytes_with_master_params(
        &lora,
        job.optimizer.clone(),
        &model.device,
        opt_bytes,
        bundle.state.optimizer_step,
    )?;
    let weights_path = peft_dir.join("adapter_model.safetensors");

    match master_params {
        Some(master_map) => {
            for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
                for (key, var) in [(key_a, &target.lora_a), (key_b, &target.lora_b)] {
                    let peft_meta = peft_header.tensors.get(&key).ok_or_else(|| {
                        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                            path: weights_path.display().to_string(),
                            reason: format!("missing PEFT tensor `{key}` in header"),
                        })
                    })?;
                    let master_vals = master_map.get(&key).ok_or_else(|| {
                        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                            path: opt_path.display().to_string(),
                            reason: format!("missing decoded F32 master parameter `{key}`"),
                        })
                    })?;
                    let peft_vals = var
                        .as_tensor()
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    verify_master_matches_peft_values(
                        &key,
                        master_vals,
                        &peft_vals,
                        peft_meta.dtype,
                    )?;
                    let master_tensor =
                        Tensor::from_vec(master_vals.clone(), var.dims(), &model.device)?;
                    var.set(&master_tensor)?;
                }
            }
            sync_candle_device(&model.device)?;
        }
        None => {
            for (key, meta) in &peft_header.tensors {
                if meta.dtype != SafetensorsDType::F32 {
                    return Err(QwenTrainingError::Contract(
                        TrainingContractError::CorruptCheckpoint {
                            path: opt_path.display().to_string(),
                            reason: format!(
                                "cannot losslessly resume from non-F32 PEFT tensor `{key}` ({}) \
                                 because optimizer_state.safetensors lacks F32 master.* parameters",
                                meta.dtype.as_str()
                            ),
                        },
                    ));
                }
            }
        }
    }

    Ok((lora, optimizer))
}

fn validate_peft_dir_for_job(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    peft_dir: &Path,
    policy: BaseDtypePolicy,
) -> TrainingResult<ValidatedLlmAdapter> {
    validate_model_for_training(model, policy)?;
    job.validate()?;
    let geometry = adapter_geometry_from_config(&model.cfg);

    let validated =
        validate_qwen_peft_dir_for_geometry(peft_dir, &geometry, &job.base.config_sha256).map_err(
            |e| {
                QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                    path: peft_dir.display().to_string(),
                    reason: format!("PEFT adapter directory validation failed: {e}"),
                })
            },
        )?;

    // Cross-check exact rsLoRA flag, target set, rank, lora_alpha, scale, and keys against `job.lora`.
    if validated.identity.use_rslora != job.lora.use_rslora {
        return Err(QwenTrainingError::Contract(
            TrainingContractError::CorruptCheckpoint {
                path: peft_dir.display().to_string(),
                reason: format!(
                    "PEFT adapter use_rslora={} disagrees with job spec use_rslora={}",
                    validated.identity.use_rslora, job.lora.use_rslora
                ),
            },
        ));
    }
    let expected_targets = job
        .lora
        .resolve_target_specs_for_geometry(job.base.family, &geometry)?;
    if validated.projections.len() != expected_targets.len() {
        return Err(QwenTrainingError::Contract(
            TrainingContractError::CorruptCheckpoint {
                path: peft_dir.display().to_string(),
                reason: format!(
                    "PEFT adapter defines {} projections, expected {} for job",
                    validated.projections.len(),
                    expected_targets.len()
                ),
            },
        ));
    }
    let expected_by_key: BTreeMap<(usize, core_llm::adapter::QwenLoraProjection), _> =
        expected_targets
            .into_iter()
            .map(|t| ((t.layer, t.projection), t))
            .collect();
    let mut seen_targets = BTreeSet::new();
    for proj in &validated.projections {
        if !seen_targets.insert((proj.layer, proj.projection)) {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint {
                    path: peft_dir.display().to_string(),
                    reason: format!(
                        "duplicate PEFT target layer {} `{}`",
                        proj.layer,
                        proj.projection.peft_suffix()
                    ),
                },
            ));
        }
        let Some(exp) = expected_by_key.get(&(proj.layer, proj.projection)) else {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint {
                    path: peft_dir.display().to_string(),
                    reason: format!(
                        "unexpected PEFT target layer {} `{}` not in job spec",
                        proj.layer,
                        proj.projection.peft_suffix()
                    ),
                },
            ));
        };
        if proj.rank != exp.rank
            || (proj.lora_alpha - exp.alpha).abs() > 1e-9
            || (proj.scale - exp.scale).abs() > 1e-9
            || proj.lora_a_key != exp.lora_a_key
            || proj.lora_b_key != exp.lora_b_key
        {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint {
                    path: peft_dir.display().to_string(),
                    reason: format!(
                        "PEFT target layer {} `{}` disagrees with job spec \
                         (rank={} vs {}, lora_alpha={} vs {}, scale={} vs {}, keys=({}, {}) vs ({}, {}))",
                        proj.layer,
                        proj.projection.peft_suffix(),
                        proj.rank,
                        exp.rank,
                        proj.lora_alpha,
                        exp.alpha,
                        proj.scale,
                        exp.scale,
                        proj.lora_a_key,
                        proj.lora_b_key,
                        exp.lora_a_key,
                        exp.lora_b_key,
                    ),
                },
            ));
        }
    }

    Ok(validated)
}

fn build_finite_lora_from_weights(
    model: &Qwen35Model,
    validated: &ValidatedLlmAdapter,
    adapter_weights: &Weights,
    policy: BaseDtypePolicy,
) -> TrainingResult<QwenTrainableLora> {
    let weights_path = &validated.weights_path;
    let lora = QwenTrainableLora::from_peft_weights(model, validated, adapter_weights, policy)?;
    for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
        for (key, var) in [(&key_a, &target.lora_a), (&key_b, &target.lora_b)] {
            let vals = var
                .as_tensor()
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(QwenTrainingError::Contract(
                    TrainingContractError::CorruptCheckpoint {
                        path: weights_path.display().to_string(),
                        reason: format!("LoRA tensor `{key}` contains non-finite value"),
                    },
                ));
            }
        }
    }
    Ok(lora)
}

fn load_lora_from_committed_peft_dir(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    peft_dir: &Path,
    bundle: &ValidatedResumeBundle,
    policy: BaseDtypePolicy,
) -> TrainingResult<(QwenTrainableLora, SafetensorsHeader)> {
    let validated = validate_peft_dir_for_job(model, job, peft_dir, policy)?;
    verify_committed_peft_identity(bundle, &validated.identity)?;
    let (weights_bytes, _receipt) = read_committed_peft_weights_bytes(bundle, peft_dir)?;
    let peft_header = inspect_safetensors_header_bytes(&weights_bytes).map_err(|e| {
        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
            path: validated.weights_path.display().to_string(),
            reason: format!("failed to inspect PEFT adapter safetensors header: {e}"),
        })
    })?;
    let adapter_weights = Weights::from_safetensors_bytes(&weights_bytes, &model.device)?;
    let lora = build_finite_lora_from_weights(model, &validated, &adapter_weights, policy)?;
    Ok((lora, peft_header))
}

/// Validate a pure PEFT 0.22 directory (`adapter_config.json` + `adapter_model.safetensors`)
/// against `model` geometry and `job.lora`, then load every LoRA tensor into master F32 [`Var`]s.
pub fn load_lora_from_peft_dir(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    peft_dir: &Path,
    policy: BaseDtypePolicy,
) -> TrainingResult<QwenTrainableLora> {
    let validated = validate_peft_dir_for_job(model, job, peft_dir, policy)?;
    let adapter_weights = Weights::from_validated_qwen_adapter(&validated, &model.device)?;
    build_finite_lora_from_weights(model, &validated, &adapter_weights, policy)
}

/// Admit memory pre-load, load a bf16 (or opt-in F32 proof) Qwen4 or Qwen3.8 snapshot (skipping
/// disk-backed n-gram tables, vision tower, and MTP head), and execute a native masked supervised
/// LoRA job on Candle CPU or CUDA.
///
/// Cooperative cancellation before the first PEFT + resume checkpoint is committed leaves no
/// partial or cancelled resume bundle on disk and returns
/// `SupervisedJobStatus::Cancelled { last_committed_step: 0, cancelled_resume_dir: None }`.
#[allow(clippy::too_many_arguments)]
pub fn run_supervised_lora_job_from_snapshot(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    device: &Device,
    policy: BaseDtypePolicy,
    budget: TrainingMemoryBudget,
) -> TrainingResult<SupervisedJobReport> {
    options.validate()?;
    let _plan_check = SupervisedJobPlan::build(job, dataset)?;

    let (model, estimate) = load_qwen_for_training(
        snapshot_dir,
        job,
        1,
        job.max_seq_len,
        device,
        policy,
        budget,
    )?;

    run_supervised_lora_job_on_model_inner(
        &model,
        job,
        dataset,
        options,
        policy,
        estimate.total_device_bytes,
    )
}

/// Snapshot of the exact last-committed PEFT + resume checkpoint state so cooperative
/// cancellation after uncommitted steps always records a self-consistent cancelled marker
/// (`step == optimizer_step == rng_state.step_cursor`, matching `peft_receipt`, committed
/// `optimizer_state.safetensors`, and committed `metrics`).
#[derive(Clone, Debug)]
struct LastCommittedSnapshot {
    step: u32,
    optimizer_step: u32,
    peft_receipt: PeftExportReceipt,
    resume_receipt: CommittedResumeReceipt,
    rng_state: RngResumeState,
    metrics: TrainingMetricsSnapshot,
    optimizer_state_sha256: String,
}

/// Run a native masked supervised LoRA job directly against an already-loaded [`Qwen35Model`]
/// using manual per-layer segmented VJP gradient checkpointing without mutating frozen base
/// weights.
///
/// Cooperative cancellation before the first PEFT + resume checkpoint is committed leaves no
/// partial or cancelled resume bundle on disk and returns
/// `SupervisedJobStatus::Cancelled { last_committed_step: 0, cancelled_resume_dir: None }`.
pub fn run_supervised_lora_job_on_model(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    policy: BaseDtypePolicy,
) -> TrainingResult<SupervisedJobReport> {
    run_supervised_lora_job_on_model_inner(model, job, dataset, options, policy, 0)
}

fn run_supervised_lora_job_on_model_inner(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    policy: BaseDtypePolicy,
    memory_estimate_device_bytes: u64,
) -> TrainingResult<SupervisedJobReport> {
    run_supervised_lora_job_on_model_with_hook(
        model,
        job,
        dataset,
        options,
        policy,
        memory_estimate_device_bytes,
        None,
    )
}

struct RestoredSupervisedResume {
    lora: QwenTrainableLora,
    optimizer: CandleAdamW,
    rng: TrainingRngCursor,
    start_step: u32,
    total_tokens: u64,
    last_committed: LastCommittedSnapshot,
}

fn restore_supervised_resume_state_with_hook(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    src: &core_llm::training::ResumeSource,
    policy: BaseDtypePolicy,
    on_after_validation: Option<&mut dyn FnMut(&ValidatedResumeBundle)>,
) -> TrainingResult<RestoredSupervisedResume> {
    let bundle = read_and_validate_resume(&src.resume_dir, job)?;
    let peft_receipt = verify_resume_peft_binding(&src.peft_dir, &bundle)?;
    validate_supervised_resume_invariants(&bundle, job)?;
    if let Some(hook) = on_after_validation {
        hook(&bundle);
    }
    let opt_path = src.resume_dir.join(RESUME_OPTIMIZER_FILENAME);
    let opt_bytes = read_committed_optimizer_bytes(&bundle)?;
    let optimizer_state_sha256 = sha256_bytes_hex(&opt_bytes);
    let (lora, optimizer) = restore_lora_and_optimizer_from_resume(
        model,
        job,
        &src.peft_dir,
        &opt_path,
        &opt_bytes,
        &bundle,
        policy,
    )?;
    let rng = TrainingRngCursor::from_resume(&bundle.state.rng_state)?;
    let receipt = CommittedResumeReceipt {
        resume_dir: bundle.resume_dir.clone(),
        checkpoint_digest: bundle.manifest.checkpoint_digest.clone(),
        job_identity_digest: bundle.state.job_identity_digest.clone(),
        adapter_digest: bundle.state.adapter_digest.clone(),
        step: bundle.state.step,
        optimizer_step: bundle.state.optimizer_step,
    };
    let committed = LastCommittedSnapshot {
        step: bundle.state.step,
        optimizer_step: bundle.state.optimizer_step,
        peft_receipt,
        resume_receipt: receipt,
        rng_state: bundle.state.rng_state.clone(),
        metrics: bundle.state.metrics.clone(),
        optimizer_state_sha256,
    };
    Ok(RestoredSupervisedResume {
        lora,
        optimizer,
        rng,
        start_step: bundle.state.step,
        total_tokens: bundle.state.metrics.tokens_processed,
        last_committed: committed,
    })
}

pub(crate) fn run_supervised_lora_job_on_model_with_hook(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    policy: BaseDtypePolicy,
    memory_estimate_device_bytes: u64,
    on_microbatch_complete: Option<&mut dyn FnMut(u32, usize)>,
) -> TrainingResult<SupervisedJobReport> {
    run_supervised_lora_job_on_model_impl(
        model,
        job,
        dataset,
        options,
        policy,
        memory_estimate_device_bytes,
        on_microbatch_complete,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(super) fn run_supervised_lora_job_for_audit(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    policy: BaseDtypePolicy,
    initial_adapter: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    on_step_grads: &mut dyn FnMut(u32, &BTreeMap<String, Vec<f32>>),
) -> TrainingResult<SupervisedJobReport> {
    run_supervised_lora_job_on_model_impl(
        model,
        job,
        dataset,
        options,
        policy,
        0,
        None,
        Some(initial_adapter),
        Some(on_step_grads),
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_supervised_lora_job_on_model_impl(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    policy: BaseDtypePolicy,
    memory_estimate_device_bytes: u64,
    mut on_microbatch_complete: Option<&mut dyn FnMut(u32, usize)>,
    #[cfg(test)] initial_adapter: Option<&BTreeMap<String, (Vec<usize>, Vec<f32>)>>,
    #[cfg(test)] mut on_step_grads: Option<&mut dyn FnMut(u32, &BTreeMap<String, Vec<f32>>)>,
) -> TrainingResult<SupervisedJobReport> {
    options.validate()?;
    let job_plan = SupervisedJobPlan::build(job, dataset)?;
    validate_model_for_training(model, policy)?;

    let geometry = adapter_geometry_from_config(&model.cfg);
    let frozen_base_digest_before = compute_frozen_base_digest(model)?;

    let (lora, mut optimizer, mut rng, start_step, mut total_tokens, mut last_committed) =
        if let Some(src) = &options.resume_from {
            let restored =
                restore_supervised_resume_state_with_hook(model, job, src, policy, None)?;
            (
                restored.lora,
                restored.optimizer,
                restored.rng,
                restored.start_step,
                restored.total_tokens,
                Some(restored.last_committed),
            )
        } else {
            let lora = QwenTrainableLora::init_from_job(model, job, policy)?;
            #[cfg(test)]
            if let Some(init_map) = initial_adapter {
                for (target, (ka, kb)) in lora.targets().iter().zip(lora.peft_keys()) {
                    for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                        let (shape, vals) =
                            init_map
                                .get(&key)
                                .ok_or_else(|| QwenTrainingError::InvalidBatch {
                                    reason: format!("missing audit initial_adapter key `{key}`"),
                                })?;
                        let t = Tensor::from_slice(vals, shape.as_slice(), &model.device)?;
                        var.set(&t)?;
                    }
                }
            }
            let optimizer = CandleAdamW::new(&lora, job.optimizer.clone(), &model.device)?;
            let rng = TrainingRngCursor::new(job.seed);
            (lora, optimizer, rng, 0u32, 0u64, None)
        };

    let peft_export_config = PeftExportConfig {
        base_family: job.base.family,
        base_model_name_or_path: job.base.repo_id.clone(),
        base_revision: Some(job.base.revision.clone()),
        lora: job.lora.clone(),
    };

    let grad_accum_steps = job.optimizer.grad_accum_steps as usize;
    let inv_accum = 1.0f64 / (grad_accum_steps as f64);
    let mut step_records = Vec::with_capacity((job.max_steps - start_step) as usize);
    let mut status = SupervisedJobStatus::Completed;
    let mut peak_memory_bytes: Option<u64> = None;

    for step_idx in start_step..job.max_steps {
        if options.cancel.is_cancelled() {
            let cancelled_dir = record_cancelled_marker(options, job, last_committed.as_ref())?;
            status = SupervisedJobStatus::Cancelled {
                last_committed_step: last_committed.as_ref().map_or(0, |s| s.step),
                cancelled_resume_dir: cancelled_dir,
            };
            break;
        }

        let selected_indices = rng.select_indices(job_plan.sequences.len(), grad_accum_steps);

        let mut accum_grads: Option<BTreeMap<String, Tensor>> = None;
        let mut loss_sum = 0.0f64;
        let mut step_tokens = 0u64;
        let mut cancelled_mid_step = false;

        for (micro_idx, &seq_idx) in selected_indices.iter().enumerate() {
            if options.cancel.is_cancelled() {
                cancelled_mid_step = true;
                break;
            }
            let seq = &job_plan.sequences[seq_idx];
            let batch = sequence_to_candle_batch(seq)?;
            let micro = forward_and_backward_checkpointed(model, &lora, &batch)?;
            if !micro.loss.is_finite() {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "non-finite supervised loss ({}) on step {} example `{}`",
                        micro.loss,
                        step_idx + 1,
                        seq.example_id
                    ),
                });
            }
            loss_sum += f64::from(micro.loss);
            step_tokens = step_tokens.saturating_add(seq.supervised_tokens as u64);

            let micro_grads = extract_grad_map(&lora, &micro.grads)?;
            match &mut accum_grads {
                None => {
                    let mut first = BTreeMap::new();
                    for (k, g) in micro_grads {
                        let scaled = if grad_accum_steps > 1 {
                            (g * inv_accum)?.detach()
                        } else {
                            g.detach()
                        };
                        first.insert(k, scaled);
                    }
                    accum_grads = Some(first);
                }
                Some(acc) => {
                    for (k, g) in micro_grads {
                        let scaled = (g * inv_accum)?.detach();
                        let prev = acc.get(&k).ok_or_else(|| QwenTrainingError::InvalidBatch {
                            reason: format!("missing accumulated gradient key `{k}`"),
                        })?;
                        acc.insert(k, (prev + scaled)?.detach());
                    }
                }
            }
            if let Some(snap) = CudaMemorySnapshot::query(&model.device)? {
                let sample = snap.pool_high_water_bytes.unwrap_or(snap.driver_used_bytes);
                peak_memory_bytes = Some(peak_memory_bytes.map_or(sample, |p| p.max(sample)));
            }
            if let Some(hook) = on_microbatch_complete.as_deref_mut() {
                hook(step_idx + 1, micro_idx);
            }
        }

        if cancelled_mid_step || options.cancel.is_cancelled() {
            let cancelled_dir = record_cancelled_marker(options, job, last_committed.as_ref())?;
            status = SupervisedJobStatus::Cancelled {
                last_committed_step: last_committed.as_ref().map_or(0, |s| s.step),
                cancelled_resume_dir: cancelled_dir,
            };
            break;
        }

        let grads = accum_grads.ok_or_else(|| QwenTrainingError::InvalidBatch {
            reason: "grad_accum_steps produced zero accumulated gradients".to_string(),
        })?;
        #[cfg(test)]
        if let Some(hook) = on_step_grads.as_deref_mut() {
            let mut host_grads = BTreeMap::new();
            for (k, g) in &grads {
                let v = g
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                host_grads.insert(k.clone(), v);
            }
            hook(step_idx + 1, &host_grads);
        }
        let opt_out = optimizer.apply_step(&lora, &grads)?;

        let completed_step = step_idx + 1;
        rng.set_step_cursor(u64::from(completed_step));
        let avg_loss = loss_sum / (grad_accum_steps as f64);
        total_tokens = total_tokens.saturating_add(step_tokens);

        let metrics = TrainingMetricsSnapshot {
            loss: avg_loss,
            mean_reward: None,
            kl_divergence: None,
            grad_norm: opt_out.grad_norm,
            tokens_processed: total_tokens,
        };

        step_records.push(SupervisedStepRecord {
            step: completed_step,
            loss: avg_loss,
            grad_norm: opt_out.grad_norm,
            clipped_grad_norm: opt_out.clipped_grad_norm,
            tokens: step_tokens,
            rng_draw_counter: rng.draw_counter(),
        });

        let should_commit = (options.checkpoint_every_steps > 0
            && completed_step % options.checkpoint_every_steps == 0)
            || completed_step == job.max_steps;
        if should_commit {
            let (peft_dir, resume_dir) = checkpoint_artifact_dirs(
                &options.peft_output_dir,
                &options.resume_output_dir,
                completed_step,
                job.max_steps,
            )?;
            let payloads = lora.export_peft_payloads_with_dtype(options.export_dtype)?;
            let peft_receipt =
                write_peft_adapter(&peft_dir, &peft_export_config, &geometry, &payloads)?;
            drop(payloads);
            let opt_bytes = optimizer.to_safetensors_bytes_with_master_params(&lora)?;
            let optimizer_state_sha256 = sha256_bytes_hex(&opt_bytes);
            let committed_rng_state = rng.state();
            let committed_optimizer_step = optimizer.step_count();
            let resume_input = ResumeWriteInput {
                step: completed_step,
                optimizer_step: committed_optimizer_step,
                policy_state: PolicyResumeState {
                    policy_version: format!("supervised-step-{completed_step}"),
                    accepted_groups: 0,
                    rejected_groups: 0,
                    flat_reward_groups: 0,
                    last_committed_group_ids: Vec::new(),
                    last_committed_episode_ids: Vec::new(),
                },
                rng_state: committed_rng_state.clone(),
                metrics: metrics.clone(),
                optimizer_state_safetensors: opt_bytes,
            };
            let resume_receipt =
                write_committed_resume(&resume_dir, job, &peft_receipt, &resume_input)?;
            last_committed = Some(LastCommittedSnapshot {
                step: completed_step,
                optimizer_step: committed_optimizer_step,
                peft_receipt,
                resume_receipt,
                rng_state: committed_rng_state,
                metrics,
                optimizer_state_sha256,
            });
        }
    }

    let frozen_base_digest_after = compute_frozen_base_digest(model)?;
    if frozen_base_digest_after != frozen_base_digest_before {
        return Err(QwenTrainingError::Checkpoint(format!(
            "frozen base weights mutated during supervised LoRA job: before={frozen_base_digest_before}, after={frozen_base_digest_after}"
        )));
    }

    if let Some(snap) = CudaMemorySnapshot::query(&model.device)? {
        let sample = snap.pool_high_water_bytes.unwrap_or(snap.driver_used_bytes);
        peak_memory_bytes = Some(peak_memory_bytes.map_or(sample, |p| p.max(sample)));
    }

    let steps_completed = match &status {
        SupervisedJobStatus::Completed => job.max_steps,
        SupervisedJobStatus::Cancelled { .. } => {
            start_step.saturating_add(step_records.len() as u32)
        }
    };

    let (peft_receipt, resume_receipt) = match last_committed {
        Some(snap) => (Some(snap.peft_receipt), Some(snap.resume_receipt)),
        None => (None, None),
    };

    Ok(SupervisedJobReport {
        status,
        job_identity_digest: job_plan.job_identity_digest,
        steps_completed,
        optimizer_steps_completed: optimizer.step_count(),
        tokens_processed: total_tokens,
        step_records,
        frozen_base_digest_before,
        frozen_base_digest_after,
        peft_receipt,
        resume_receipt,
        memory_estimate_device_bytes,
        peak_memory_bytes,
    })
}

fn sync_candle_device(device: &Device) -> TrainingResult<()> {
    ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()))
        .map_err(|e| QwenTrainingError::Checkpoint(format!("device sync failed: {e}")))
}

fn compute_frozen_base_digest(model: &Qwen35Model) -> TrainingResult<String> {
    let hex = if model.cfg.num_layers <= FULL_DIGEST_MAX_LAYERS {
        frozen_base_sha256_all(model)?
    } else {
        frozen_base_sha256_sampled(model, SAMPLED_DIGEST_ELEMS_PER_END)?
    };
    Ok(format!("sha256:{hex}"))
}

pub(crate) fn sequence_to_candle_batch(
    seq: &ValidatedSupervisedSequence,
) -> TrainingResult<TrainingBatch> {
    let mask_f32: Vec<f32> = seq
        .loss_mask
        .iter()
        .map(|&flag| if flag != 0 { 1.0f32 } else { 0.0f32 })
        .collect();
    TrainingBatch::from_causal_sequences(&[seq.token_ids.as_slice()], &[mask_f32.as_slice()])
}

fn extract_grad_map(
    lora: &QwenTrainableLora,
    grads: &GradStore,
) -> TrainingResult<BTreeMap<String, Tensor>> {
    let mut out = BTreeMap::new();
    for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys()) {
        for (key, var) in [(key_a, &target.lora_a), (key_b, &target.lora_b)] {
            let g = match grads.get(var.as_tensor()) {
                Some(t) => t.to_dtype(DType::F32)?.detach(),
                None => Tensor::zeros(var.dims(), DType::F32, var.device())?.detach(),
            };
            out.insert(key, g);
        }
    }
    Ok(out)
}

/// Record an atomic `CheckpointStatus::Cancelled` marker referencing the exact last-committed
/// checkpoint snapshot (`step == optimizer_step == rng_state.step_cursor` matching
/// `peft_receipt` and its committed `optimizer_state.safetensors`).
///
/// Pre-first-commit cancellation (`last_committed.is_none()`, when no PEFT checkpoint has ever
/// been committed) writes no partial or cancelled resume bundle on disk and returns `Ok(None)`,
/// corresponding to `SupervisedJobStatus::Cancelled { last_committed_step: 0, cancelled_resume_dir: None }`.
fn record_cancelled_marker(
    options: &SupervisedJobOptions,
    job: &NativeTrainingJobSpec,
    last_committed: Option<&LastCommittedSnapshot>,
) -> TrainingResult<Option<std::path::PathBuf>> {
    let Some(snap) = last_committed else {
        return Ok(None);
    };
    let committed_opt_path = snap
        .resume_receipt
        .resume_dir
        .join(RESUME_OPTIMIZER_FILENAME);
    let opt_bytes = fs::read(&committed_opt_path).map_err(|e| {
        QwenTrainingError::Contract(TrainingContractError::Io {
            path: committed_opt_path.display().to_string(),
            reason: e.to_string(),
        })
    })?;
    let actual_sha = sha256_bytes_hex(&opt_bytes);
    if actual_sha != snap.optimizer_state_sha256 {
        return Err(QwenTrainingError::Contract(
            TrainingContractError::CorruptCheckpoint {
                path: committed_opt_path.display().to_string(),
                reason: format!(
                    "committed optimizer_state.safetensors SHA-256 mismatch while recording \
                     cancelled marker: expected `{}`, found `{actual_sha}`",
                    snap.optimizer_state_sha256
                ),
            },
        ));
    }
    let input = ResumeWriteInput {
        step: snap.step,
        optimizer_step: snap.optimizer_step,
        policy_state: PolicyResumeState {
            policy_version: format!("supervised-cancelled-step-{}", snap.step),
            accepted_groups: 0,
            rejected_groups: 0,
            flat_reward_groups: 0,
            last_committed_group_ids: Vec::new(),
            last_committed_episode_ids: Vec::new(),
        },
        rng_state: snap.rng_state.clone(),
        metrics: snap.metrics.clone(),
        optimizer_state_safetensors: opt_bytes,
    };
    let receipt = write_cancelled_resume_unique(
        &options.resume_output_dir,
        snap.step,
        job,
        &snap.peft_receipt,
        &input,
    )?;
    Ok(Some(receipt.resume_dir))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::adapter::{
        inspect_safetensors_header, LlmAdapterSpec, QwenLayerKind, QwenLoraProjection,
        SafetensorsDType,
    };
    use core_llm::training::{
        sha256_file_hex, write_cancelled_resume, CheckpointStatus, DataPermissionBinding,
        DatasetSplitKind, LoraTrainingSpec, PeftTensorPayload, ResumeSource, ResumeState,
        SupervisedExample, TaskIdentity, TemplateIdentity, TrainingBaseFamily, TrainingBaseSpec,
        TrainingCancelFlag, TrainingDestinationKind, TrainingObjectiveKind,
        NATIVE_TRAINING_JOB_SCHEMA_VERSION, QWEN38_OFFICIAL_BASE_CONFIG_SHA256,
        QWEN4_OFFICIAL_BASE_CONFIG_SHA256, RESUME_STATE_FILENAME,
        ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };
    use core_llm::{LoadSpec, Message, Sampling, TextLlm, TextLlmRequest};
    use serde_json::Value;

    use crate::models::block_draft::tests::proof_device;
    use crate::provider::LlamaProvider;

    fn hex_sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_template() -> TemplateIdentity {
        TemplateIdentity {
            tokenizer_sha256: hex_sha('1'),
            chat_template_sha256: hex_sha('2'),
            renderer_id: "qwen_chat".to_string(),
            renderer_revision: "v1".to_string(),
        }
    }

    fn sample_task(id: &str) -> TaskIdentity {
        TaskIdentity {
            task_id: id.to_string(),
            case_identity: format!("case-{id}"),
            lineage_id: "lineage-sw7297".to_string(),
            suite_id: "suite-sw7297".to_string(),
            suite_revision: "rev-1".to_string(),
            grader_digest: hex_sha('3'),
            fixture_digest: hex_sha('4'),
            repo_state_digest: hex_sha('5'),
            harness_revision: "harness-1".to_string(),
            role_digest: hex_sha('6'),
            tool_schema_digest: hex_sha('7'),
        }
    }

    fn sample_permissions() -> DataPermissionBinding {
        DataPermissionBinding {
            training_authorized: true,
            derived_data_authorized: true,
            destination: TrainingDestinationKind::LocalNativeTraining,
            external_use_approved: false,
            permission_digest: hex_sha('8'),
            denied_or_quarantined: false,
        }
    }

    fn sample_optimizer() -> OptimizerSpec {
        OptimizerSpec {
            lr: 5e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            grad_accum_steps: 1,
        }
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
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "t0"
            }
        })
        .to_string()
    }

    fn write_serving_tokenizer_files(dir: &Path, vocab_size: usize, eos_id: u32) {
        let eos_tok = format!("t{eos_id}");
        fs::write(
            dir.join("tokenizer.json"),
            synthetic_tokenizer_json(vocab_size),
        )
        .unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "bos_token": "",
                "eos_token": eos_tok,
                "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": [eos_id] }).to_string(),
        )
        .unwrap();
    }

    fn assert_peft_dir_clean(peft_dir: &Path) {
        let mut names: Vec<String> = fs::read_dir(peft_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "adapter_config.json".to_string(),
                "adapter_model.safetensors".to_string()
            ],
            "PEFT output dir must contain ONLY adapter_config.json and adapter_model.safetensors"
        );
    }

    fn all_qwen4_lora_spec(rank: u32, alpha: f64) -> LoraTrainingSpec {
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
            use_rslora: false,
            target_modules,
            target_parameters,
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 7297,
        }
    }

    fn all_qwen38_lora_spec(rank: u32, alpha: f64) -> LoraTrainingSpec {
        LoraTrainingSpec {
            rank,
            alpha,
            use_rslora: false,
            target_modules: QwenLoraProjection::ALL
                .into_iter()
                .map(|p| p.short_name().to_string())
                .collect(),
            target_parameters: Vec::new(),
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 7297,
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Normal CI unit tests (ZERO learned forward/backward/training/generation compute!)
    // ---------------------------------------------------------------------------------------------

    #[test]
    fn candle_adamw_matches_analytical_f64_parity_and_gradient_clipping() {
        let key_a = "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight"
            .to_string();
        let key_b = "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight"
            .to_string();
        let mut shapes = BTreeMap::new();
        shapes.insert(key_a.clone(), vec![2, 4]);
        shapes.insert(key_b.clone(), vec![4, 2]);

        let spec = OptimizerSpec {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1e-8,
            weight_decay: 0.05,
            max_grad_norm: 0.5,
            grad_accum_steps: 1,
        };
        let device = Device::Cpu;
        let p_a_init: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.2).collect();
        let p_b_init: Vec<f32> = (0..8).map(|i| (i as f32 - 2.0) * -0.15).collect();
        let mut params = BTreeMap::new();
        params.insert(
            key_a.clone(),
            Var::from_vec(p_a_init.clone(), (2, 4), &device).unwrap(),
        );
        params.insert(
            key_b.clone(),
            Var::from_vec(p_b_init.clone(), (4, 2), &device).unwrap(),
        );

        let mut opt = CandleAdamW::from_shapes(&shapes, spec.clone(), &device).unwrap();
        let mut ref_p = [
            p_a_init.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            p_b_init.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        ];
        let mut ref_m = [vec![0.0f64; 8], vec![0.0f64; 8]];
        let mut ref_v = [vec![0.0f64; 8], vec![0.0f64; 8]];

        for step in 1..=4i32 {
            let scale = if step % 2 == 1 { 2.0f32 } else { 0.05f32 };
            let g_a: Vec<f32> = (0..8)
                .map(|i| ((i as f32 + step as f32) * 0.13 - 0.3) * scale)
                .collect();
            let g_b: Vec<f32> = (0..8)
                .map(|i| ((i as f32 - step as f32) * -0.11 + 0.2) * scale)
                .collect();
            let mut grads = BTreeMap::new();
            grads.insert(
                key_a.clone(),
                Tensor::from_vec(g_a.clone(), (2, 4), &device).unwrap(),
            );
            grads.insert(
                key_b.clone(),
                Tensor::from_vec(g_b.clone(), (4, 2), &device).unwrap(),
            );

            let out = opt.apply_step_to_vars(&params, &grads).unwrap();
            assert_eq!(out.optimizer_step, step as u32);

            let ref_g = [
                g_a.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                g_b.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            ];
            let ref_norm = ref_g
                .iter()
                .flat_map(|v| v.iter())
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            assert!((out.grad_norm - ref_norm).abs() < 1e-5);
            let clip = if ref_norm > spec.max_grad_norm {
                spec.max_grad_norm / ref_norm
            } else {
                1.0
            };
            assert!((out.clipped_grad_norm - ref_norm * clip).abs() < 1e-5);
            let bc1 = 1.0 - spec.beta1.powi(step);
            let bc2 = 1.0 - spec.beta2.powi(step);
            for t in 0..2 {
                for i in 0..8 {
                    let g = ref_g[t][i] * clip;
                    ref_m[t][i] = spec.beta1 * ref_m[t][i] + (1.0 - spec.beta1) * g;
                    ref_v[t][i] = spec.beta2 * ref_v[t][i] + (1.0 - spec.beta2) * g * g;
                    let mh = ref_m[t][i] / bc1;
                    let vh = ref_v[t][i] / bc2;
                    ref_p[t][i] = ref_p[t][i] * (1.0 - spec.lr * spec.weight_decay)
                        - spec.lr * mh / (vh.sqrt() + spec.eps);
                }
            }

            let got_a = params[&key_a]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let got_b = params[&key_b]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (i, &v) in got_a.iter().enumerate() {
                assert!((f64::from(v) - ref_p[0][i]).abs() < 1e-5);
            }
            for (i, &v) in got_b.iter().enumerate() {
                assert!((f64::from(v) - ref_p[1][i]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn candle_adamw_safetensors_roundtrip_and_resume_refusals() {
        let tmp = tempfile::tempdir().unwrap();
        let key_a = "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight"
            .to_string();
        let key_b = "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight"
            .to_string();
        let mut shapes = BTreeMap::new();
        shapes.insert(key_a.clone(), vec![2, 4]);
        shapes.insert(key_b.clone(), vec![4, 2]);
        let device = Device::Cpu;
        let spec = sample_optimizer();

        let mut params = BTreeMap::new();
        params.insert(
            key_a.clone(),
            Var::from_vec(vec![0.1f32; 8], (2, 4), &device).unwrap(),
        );
        params.insert(
            key_b.clone(),
            Var::from_vec(vec![0.0f32; 8], (4, 2), &device).unwrap(),
        );
        let mut grads = BTreeMap::new();
        grads.insert(
            key_a.clone(),
            Tensor::from_vec(vec![0.2f32; 8], (2, 4), &device).unwrap(),
        );
        grads.insert(
            key_b.clone(),
            Tensor::from_vec(vec![-0.3f32; 8], (4, 2), &device).unwrap(),
        );

        let mut opt = CandleAdamW::from_shapes(&shapes, spec.clone(), &device).unwrap();
        opt.apply_step_to_vars(&params, &grads).unwrap();
        let bytes = opt.to_safetensors_bytes().unwrap();

        let mut restored = CandleAdamW::from_safetensors_bytes_with_shapes(
            &shapes,
            spec.clone(),
            &device,
            &bytes,
            1,
        )
        .unwrap();
        assert_eq!(restored.step_count(), 1);
        assert!(CandleAdamW::from_safetensors_bytes_with_shapes(
            &shapes,
            spec.clone(),
            &device,
            &bytes,
            2,
        )
        .is_err());

        // Step 2 produces bit-identical parameters between live and restored optimizer.
        let mut params_restored = BTreeMap::new();
        for (k, v) in &params {
            params_restored.insert(k.clone(), Var::from_tensor(v.as_tensor()).unwrap());
        }
        opt.apply_step_to_vars(&params, &grads).unwrap();
        restored
            .apply_step_to_vars(&params_restored, &grads)
            .unwrap();
        for k in [&key_a, &key_b] {
            let a = params[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = params_restored[k]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(a, b);
        }

        // Post-update non-finite parameter state aborts atomically without mutating vars or step.
        let step_before = opt.step_count();
        let mut bad_params = BTreeMap::new();
        bad_params.insert(
            key_a.clone(),
            Var::from_vec(vec![f32::NAN; 8], (2, 4), &device).unwrap(),
        );
        bad_params.insert(
            key_b.clone(),
            Var::from_vec(vec![0.1f32; 8], (4, 2), &device).unwrap(),
        );
        assert!(matches!(
            opt.apply_step_to_vars(&bad_params, &grads),
            Err(QwenTrainingError::InvalidBatch { .. })
        ));
        assert_eq!(opt.step_count(), step_before);

        // Cancelled & Partial resume bundles refused cleanly.
        let geom = core_llm::adapter::QwenAdapterGeometry {
            model_type: "qwen3_5_text".to_string(),
            base_name_or_path: Some("proof/qwen38".to_string()),
            num_hidden_layers: 1,
            hidden_size: 4,
            intermediate_size: 8,
            num_experts: 0,
            moe_intermediate_size: 0,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 2,
            attn_output_gate: true,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            linear_key_head_dim: 2,
            linear_value_head_dim: 2,
            linear_conv_kernel_dim: 2,
            vocab_size: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            layer_types: vec![QwenLayerKind::FullAttention],
        };
        let lora = LoraTrainingSpec {
            rank: 2,
            alpha: 4.0,
            use_rslora: false,
            target_modules: vec!["o_proj".to_string()],
            target_parameters: vec![],
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 1,
        };
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "candle-resume-refusal".to_string(),
            objective: TrainingObjectiveKind::SupervisedLora,
            base: TrainingBaseSpec {
                family: TrainingBaseFamily::Qwen38Dense,
                repo_id: "proof/qwen38".to_string(),
                revision: "rev-1".to_string(),
                config_sha256: hex_sha('c'),
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora: lora.clone(),
            template: sample_template(),
            dataset_digest: hex_sha('d'),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "rev-1".to_string(),
            optimizer: spec,
            grpo: None,
            seed: 42,
            max_steps: 3,
            max_seq_len: 8,
            memory_budget_bytes: 16u64 << 30,
        };
        let peft_dir = tmp.path().join("peft");
        let peft_receipt = write_peft_adapter(
            &peft_dir,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen38Dense,
                base_model_name_or_path: "proof/qwen38".to_string(),
                base_revision: Some("rev-1".to_string()),
                lora,
            },
            &geom,
            &[PeftTensorPayload {
                layer: 0,
                projection: QwenLoraProjection::SelfAttnOProj,
                dtype: SafetensorsDType::F32,
                rank: 2,
                in_features: 4,
                out_features: 4,
                lora_a_bytes: vec![0u8; 8 * 4],
                lora_b_bytes: vec![0u8; 8 * 4],
            }],
        )
        .unwrap();
        let opt_sha = sha256_bytes_hex(&bytes);
        let mut rng_step1 = TrainingRngCursor::new(job.seed);
        rng_step1.set_step_cursor(1);
        let input = ResumeWriteInput {
            step: 1,
            optimizer_step: 1,
            policy_state: PolicyResumeState {
                policy_version: "step-1".to_string(),
                accepted_groups: 0,
                rejected_groups: 0,
                flat_reward_groups: 0,
                last_committed_group_ids: vec![],
                last_committed_episode_ids: vec![],
            },
            rng_state: rng_step1.state(),
            metrics: TrainingMetricsSnapshot {
                loss: 1.0,
                mean_reward: None,
                kl_divergence: None,
                grad_norm: 0.5,
                tokens_processed: 4,
            },
            optimizer_state_safetensors: bytes,
        };
        let cancelled_dir = tmp.path().join("resume-cancelled");
        write_cancelled_resume(&cancelled_dir, &job, &peft_receipt, &input).unwrap();
        assert!(matches!(
            read_and_validate_resume(&cancelled_dir, &job),
            Err(TrainingContractError::NonResumableCheckpointStatus { .. })
        ));

        // `record_cancelled_marker`: None writes nothing; Some writes consistent snapshot
        // and avoids directory collisions on repeated cancellation.
        let committed_dir = tmp.path().join("resume-committed");
        let committed_receipt =
            write_committed_resume(&committed_dir, &job, &peft_receipt, &input).unwrap();
        let cancel_opts = SupervisedJobOptions {
            peft_output_dir: tmp.path().join("out-peft"),
            resume_output_dir: tmp.path().join("out-resume"),
            resume_from: None,
            checkpoint_every_steps: 2,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        };
        assert!(record_cancelled_marker(&cancel_opts, &job, None)
            .unwrap()
            .is_none());
        assert!(!cancel_opts.resume_output_dir.exists());

        let snap = LastCommittedSnapshot {
            step: 1,
            optimizer_step: 1,
            peft_receipt,
            resume_receipt: committed_receipt,
            rng_state: rng_step1.state(),
            metrics: input.metrics,
            optimizer_state_sha256: opt_sha,
        };
        let c1 = record_cancelled_marker(&cancel_opts, &job, Some(&snap))
            .unwrap()
            .expect("first cancelled marker dir");
        let c2 = record_cancelled_marker(&cancel_opts, &job, Some(&snap))
            .unwrap()
            .expect("second cancelled marker dir");
        assert_ne!(c1, c2);
        let st1: ResumeState =
            serde_json::from_slice(&fs::read(c1.join(RESUME_STATE_FILENAME)).unwrap()).unwrap();
        assert_eq!(st1.status, CheckpointStatus::Cancelled);
        assert_eq!(st1.step, 1);
        assert_eq!(st1.optimizer_step, 1);
        assert_eq!(st1.rng_state.step_cursor, 1);
        assert_eq!(st1.rng_state.seed, job.seed);
    }

    #[test]
    fn candle_load_lora_from_peft_dir_rejects_mismatched_rslora_and_alpha() {
        let tmp = tempfile::tempdir().unwrap();
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4/tiny");
        let cfg_raw = fs::read_to_string(tiny.join("config.json")).unwrap();
        let cfg_val: Value = serde_json::from_str(&cfg_raw).unwrap();
        let cfg = crate::models::Qwen35Config::from_json(&cfg_val).unwrap();
        let weights = Weights::from_dir(&tiny, &Device::Cpu).unwrap();
        let model = crate::models::Qwen35Model::from_weights_dtype(
            &weights,
            "model.language_model",
            cfg,
            None,
            DType::F32,
        )
        .unwrap();
        let cfg_sha = sha256_file_hex(&tiny.join("config.json")).unwrap();
        let geometry = adapter_geometry_from_config(&model.cfg);

        let lora_spec = all_qwen4_lora_spec(2, 4.0);
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "candle-peft-loader-refusal".to_string(),
            objective: TrainingObjectiveKind::SupervisedLora,
            base: TrainingBaseSpec {
                family: TrainingBaseFamily::Qwen4Moe,
                repo_id: tiny.to_string_lossy().into_owned(),
                revision: "rev-1".to_string(),
                config_sha256: cfg_sha,
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora: lora_spec.clone(),
            template: sample_template(),
            dataset_digest: hex_sha('d'),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "rev-1".to_string(),
            optimizer: sample_optimizer(),
            grpo: None,
            seed: 42,
            max_steps: 3,
            max_seq_len: 8,
            memory_budget_bytes: 16u64 << 30,
        };

        let init_lora =
            QwenTrainableLora::init_from_job(&model, &job, BaseDtypePolicy::AllowF32ProofBase)
                .unwrap();
        let payloads = init_lora
            .export_peft_payloads_with_dtype(SafetensorsDType::F32)
            .unwrap();
        let peft_dir = tmp.path().join("peft-standard");
        write_peft_adapter(
            &peft_dir,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen4Moe,
                base_model_name_or_path: job.base.repo_id.clone(),
                base_revision: Some("rev-1".to_string()),
                lora: lora_spec,
            },
            &geometry,
            &payloads,
        )
        .unwrap();

        // Matching job succeeds.
        load_lora_from_peft_dir(&model, &job, &peft_dir, BaseDtypePolicy::AllowF32ProofBase)
            .unwrap();

        // Flipped `use_rslora` fails closed with `CorruptCheckpoint`.
        let mut rslora_job = job.clone();
        rslora_job.lora.use_rslora = true;
        assert!(matches!(
            load_lora_from_peft_dir(
                &model,
                &rslora_job,
                &peft_dir,
                BaseDtypePolicy::AllowF32ProofBase,
            ),
            Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint { reason, .. }
            )) if reason.contains("use_rslora")
        ));

        // Mismatched `lora_alpha` fails closed with `CorruptCheckpoint`.
        let mut diff_alpha_job = job.clone();
        diff_alpha_job.lora.alpha = 8.0;
        assert!(matches!(
            load_lora_from_peft_dir(
                &model,
                &diff_alpha_job,
                &peft_dir,
                BaseDtypePolicy::AllowF32ProofBase,
            ),
            Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint { reason, .. }
            )) if reason.contains("lora_alpha")
        ));

        // Matching `use_rslora = true` succeeds (exact f64 scale comparison).
        let rslora_peft_dir = tmp.path().join("peft-rslora");
        write_peft_adapter(
            &rslora_peft_dir,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen4Moe,
                base_model_name_or_path: rslora_job.base.repo_id.clone(),
                base_revision: Some("rev-1".to_string()),
                lora: rslora_job.lora.clone(),
            },
            &geometry,
            &payloads,
        )
        .unwrap();
        load_lora_from_peft_dir(
            &model,
            &rslora_job,
            &rslora_peft_dir,
            BaseDtypePolicy::AllowF32ProofBase,
        )
        .unwrap();
    }

    #[test]
    fn candle_supervised_restore_and_serving_adapter_bind_committed_bytes_qwen4_and_qwen38() {
        let tmp = tempfile::tempdir().unwrap();

        // Build tiny Qwen4 MoE and tiny Qwen3.8 Dense models on CPU (zero learned forward/backward).
        let qwen4_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4/tiny");
        let qwen38_dir = tmp.path().join("qwen38-tiny");
        write_qwen38_tiny_bf16_for_serving(&qwen38_dir);

        let cases = [
            (
                "qwen4",
                qwen4_dir.as_path(),
                "model.language_model",
                TrainingBaseFamily::Qwen4Moe,
                all_qwen4_lora_spec(2, 4.0),
                DType::F32,
                BaseDtypePolicy::AllowF32ProofBase,
            ),
            (
                "qwen38",
                qwen38_dir.as_path(),
                "model",
                TrainingBaseFamily::Qwen38Dense,
                all_qwen38_lora_spec(2, 4.0),
                DType::BF16,
                BaseDtypePolicy::Bf16Only,
            ),
        ];

        for (label, dir, prefix, family, lora_spec, load_dtype, policy) in cases {
            let cfg_val: Value =
                serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap())
                    .unwrap();
            let cfg = crate::models::Qwen35Config::from_json(&cfg_val).unwrap();
            let weights = Weights::from_dir(dir, &Device::Cpu).unwrap();
            let model = crate::models::Qwen35Model::from_weights_dtype(
                &weights, prefix, cfg, None, load_dtype,
            )
            .unwrap();
            let cfg_sha = sha256_file_hex(&dir.join("config.json")).unwrap();
            let geometry = adapter_geometry_from_config(&model.cfg);

            let job = NativeTrainingJobSpec {
                schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
                job_id: format!("candle-supervised-bind-{label}"),
                objective: TrainingObjectiveKind::SupervisedLora,
                base: TrainingBaseSpec {
                    family,
                    repo_id: dir.to_string_lossy().into_owned(),
                    revision: "rev-1".to_string(),
                    config_sha256: cfg_sha.clone(),
                    build_dtype: "bf16".to_string(),
                    proof_base: true,
                },
                lora: lora_spec.clone(),
                template: sample_template(),
                dataset_digest: hex_sha('d'),
                interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                producer_revision: "rev-1".to_string(),
                optimizer: sample_optimizer(),
                grpo: None,
                seed: 77,
                max_steps: 4,
                max_seq_len: 16,
                memory_budget_bytes: 16u64 << 30,
            };

            let lora = QwenTrainableLora::init_from_job(&model, &job, policy).unwrap();
            let mut opt = CandleAdamW::new(&lora, job.optimizer.clone(), &Device::Cpu).unwrap();
            let mut synthetic_grads = BTreeMap::new();
            let mut shapes = BTreeMap::new();
            for (idx, (target, (key_a, key_b))) in
                lora.targets().iter().zip(lora.peft_keys()).enumerate()
            {
                let a_dims = target.lora_a.dims().to_vec();
                let b_dims = target.lora_b.dims().to_vec();
                let a_len: usize = a_dims.iter().product();
                let b_len: usize = b_dims.iter().product();
                let a_val = 0.03125f32 + (idx as f32) * 1e-4;
                let b_val = -0.015625f32 - (idx as f32) * 1e-4;
                synthetic_grads.insert(
                    key_a.clone(),
                    Tensor::from_vec(vec![a_val; a_len], a_dims.as_slice(), &Device::Cpu).unwrap(),
                );
                synthetic_grads.insert(
                    key_b.clone(),
                    Tensor::from_vec(vec![b_val; b_len], b_dims.as_slice(), &Device::Cpu).unwrap(),
                );
                shapes.insert(key_a, a_dims);
                shapes.insert(key_b, b_dims);
            }
            opt.apply_step(&lora, &synthetic_grads).unwrap();

            let expected_opt_bytes = opt.to_safetensors_bytes_with_master_params(&lora).unwrap();
            let decoded_orig =
                decode_adamw_state_safetensors(&expected_opt_bytes, &shapes, Some(1)).unwrap();
            let expected_masters = decoded_orig.master_params.clone().unwrap();

            let mut rng_step1 = TrainingRngCursor::new(job.seed);
            rng_step1.set_step_cursor(1);
            let _ = rng_step1.select_indices(4, 2);
            let expected_rng = rng_step1.state();

            // AC2: Valid F32 and BF16 exports restore matching lossless F32 masters, moments, and RNG.
            for export_dtype in [SafetensorsDType::F32, SafetensorsDType::BF16] {
                let tag = format!("{label}-{}", export_dtype.as_str().to_ascii_lowercase());
                let peft_dir = tmp.path().join(format!("peft-{tag}"));
                let resume_dir = tmp.path().join(format!("resume-{tag}"));
                let payloads = lora.export_peft_payloads_with_dtype(export_dtype).unwrap();
                let peft_receipt = write_peft_adapter(
                    &peft_dir,
                    &PeftExportConfig {
                        base_family: family,
                        base_model_name_or_path: job.base.repo_id.clone(),
                        base_revision: Some("rev-1".to_string()),
                        lora: lora_spec.clone(),
                    },
                    &geometry,
                    &payloads,
                )
                .unwrap();
                write_committed_resume(
                    &resume_dir,
                    &job,
                    &peft_receipt,
                    &ResumeWriteInput {
                        step: 1,
                        optimizer_step: 1,
                        policy_state: PolicyResumeState {
                            policy_version: "supervised-step-1".to_string(),
                            accepted_groups: 0,
                            rejected_groups: 0,
                            flat_reward_groups: 0,
                            last_committed_group_ids: vec![],
                            last_committed_episode_ids: vec![],
                        },
                        rng_state: expected_rng.clone(),
                        metrics: TrainingMetricsSnapshot {
                            loss: 0.75,
                            mean_reward: None,
                            kl_divergence: None,
                            grad_norm: 0.4,
                            tokens_processed: 8,
                        },
                        optimizer_state_safetensors: expected_opt_bytes.clone(),
                    },
                )
                .unwrap();

                let src = ResumeSource {
                    peft_dir: peft_dir.clone(),
                    resume_dir: resume_dir.clone(),
                };
                let restored =
                    restore_supervised_resume_state_with_hook(&model, &job, &src, policy, None)
                        .unwrap();
                assert_eq!(restored.start_step, 1);
                assert_eq!(restored.optimizer.step_count(), 1);
                assert_eq!(restored.rng.state(), expected_rng);
                assert_eq!(
                    restored.last_committed.peft_receipt.adapter_digest,
                    peft_receipt.adapter_digest
                );
                assert_eq!(
                    restored
                        .optimizer
                        .to_safetensors_bytes_with_master_params(&restored.lora)
                        .unwrap(),
                    expected_opt_bytes,
                    "{tag}: restored F32 masters and moments must match committed state bit-for-bit"
                );

                // AC2: Legacy moment-only checkpoint succeeds for F32 and fails closed for BF16.
                let legacy_entries: Vec<AdamWMomentEntry> =
                    decoded_orig.moments.values().cloned().collect();
                let moment_only_bytes = encode_adamw_state_safetensors(1, &legacy_entries).unwrap();
                let legacy_resume_dir = tmp.path().join(format!("resume-legacy-{tag}"));
                write_committed_resume(
                    &legacy_resume_dir,
                    &job,
                    &peft_receipt,
                    &ResumeWriteInput {
                        step: 1,
                        optimizer_step: 1,
                        policy_state: PolicyResumeState {
                            policy_version: "supervised-step-1".to_string(),
                            accepted_groups: 0,
                            rejected_groups: 0,
                            flat_reward_groups: 0,
                            last_committed_group_ids: vec![],
                            last_committed_episode_ids: vec![],
                        },
                        rng_state: expected_rng.clone(),
                        metrics: TrainingMetricsSnapshot {
                            loss: 0.75,
                            mean_reward: None,
                            kl_divergence: None,
                            grad_norm: 0.4,
                            tokens_processed: 8,
                        },
                        optimizer_state_safetensors: moment_only_bytes,
                    },
                )
                .unwrap();
                let legacy_src = ResumeSource {
                    peft_dir: peft_dir.clone(),
                    resume_dir: legacy_resume_dir,
                };
                let legacy_res = restore_supervised_resume_state_with_hook(
                    &model,
                    &job,
                    &legacy_src,
                    policy,
                    None,
                );
                if export_dtype == SafetensorsDType::F32 {
                    assert!(
                        legacy_res.is_ok(),
                        "{tag}: legacy F32 moment-only restore must succeed"
                    );
                } else {
                    assert!(
                        matches!(
                            legacy_res,
                            Err(QwenTrainingError::Contract(
                                TrainingContractError::CorruptCheckpoint { .. }
                            ))
                        ),
                        "{tag}: legacy BF16 moment-only restore must fail closed"
                    );
                }
            }

            // AC1: Deterministic post-validation swaps on the BF16 checkpoint.
            let bf16_peft = tmp.path().join(format!("peft-{label}-bf16"));
            let bf16_resume = tmp.path().join(format!("resume-{label}-bf16"));
            let src = ResumeSource {
                peft_dir: bf16_peft.clone(),
                resume_dir: bf16_resume.clone(),
            };

            // 1) Swap optimizer_state.safetensors after validation: only ONE finite moment changes
            //    at identical length, step, shapes, and lossless F32 masters.
            let mut swapped_entries: Vec<AdamWMomentEntry> =
                decoded_orig.moments.values().cloned().collect();
            swapped_entries[0].m[0] += 0.25;
            let swapped_opt_bytes = encode_adamw_state_with_master_params_safetensors(
                1,
                &swapped_entries,
                Some(&expected_masters),
            )
            .unwrap();
            assert_eq!(swapped_opt_bytes.len(), expected_opt_bytes.len());
            let decoded_swapped =
                decode_adamw_state_safetensors(&swapped_opt_bytes, &shapes, Some(1)).unwrap();
            assert_eq!(
                decoded_swapped.master_params.as_ref(),
                Some(&expected_masters)
            );

            let opt_path = bf16_resume.join(RESUME_OPTIMIZER_FILENAME);
            let mut opt_swap_hook = |_bundle: &ValidatedResumeBundle| {
                fs::write(&opt_path, &swapped_opt_bytes).unwrap();
            };
            let opt_swap_err = restore_supervised_resume_state_with_hook(
                &model,
                &job,
                &src,
                policy,
                Some(&mut opt_swap_hook),
            );
            assert!(
                matches!(
                    opt_swap_err,
                    Err(QwenTrainingError::Contract(
                        TrainingContractError::CorruptCheckpoint { .. }
                    ))
                ),
                "{label}: post-validation single-moment optimizer swap must fail closed"
            );
            fs::write(&opt_path, &expected_opt_bytes).unwrap();

            // 2) Swap adapter_model.safetensors after validation.
            let weights_path = bf16_peft.join("adapter_model.safetensors");
            let orig_weights = fs::read(&weights_path).unwrap();
            let mut swapped_weights = orig_weights.clone();
            let last = swapped_weights.len() - 1;
            swapped_weights[last] ^= 0x01;
            let mut weights_swap_hook = |_bundle: &ValidatedResumeBundle| {
                fs::write(&weights_path, &swapped_weights).unwrap();
            };
            let weights_swap_err = restore_supervised_resume_state_with_hook(
                &model,
                &job,
                &src,
                policy,
                Some(&mut weights_swap_hook),
            );
            assert!(
                matches!(
                    weights_swap_err,
                    Err(QwenTrainingError::Contract(
                        TrainingContractError::ConflictingAdapterDigest { .. }
                    ))
                ),
                "{label}: post-validation adapter weights swap must fail closed"
            );
            fs::write(&weights_path, &orig_weights).unwrap();

            // 3) Swap adapter_config.json after validation.
            let config_path = bf16_peft.join("adapter_config.json");
            let orig_config = fs::read(&config_path).unwrap();
            let mut swapped_config = orig_config.clone();
            swapped_config.push(b'\n');
            let mut config_swap_hook = |_bundle: &ValidatedResumeBundle| {
                fs::write(&config_path, &swapped_config).unwrap();
            };
            let config_swap_err = restore_supervised_resume_state_with_hook(
                &model,
                &job,
                &src,
                policy,
                Some(&mut config_swap_hook),
            );
            assert!(
                matches!(
                    config_swap_err,
                    Err(QwenTrainingError::Contract(
                        TrainingContractError::ConflictingAdapterDigest { .. }
                    ))
                ),
                "{label}: post-validation adapter config swap must fail closed"
            );
            fs::write(&config_path, &orig_config).unwrap();

            // 4) Serving adapter consumption verifies exact bytes and identity.
            let validated =
                validate_qwen_peft_dir_for_geometry(&bf16_peft, &geometry, &cfg_sha).unwrap();
            let serving_weights =
                Weights::from_validated_qwen_adapter(&validated, &Device::Cpu).unwrap();
            assert!(!serving_weights.is_empty());

            fs::write(&weights_path, &swapped_weights).unwrap();
            assert!(
                Weights::from_validated_qwen_adapter(&validated, &Device::Cpu).is_err(),
                "{label}: serving adapter load must refuse swapped adapter_model.safetensors"
            );
            fs::write(&weights_path, &orig_weights).unwrap();

            fs::write(&config_path, &swapped_config).unwrap();
            assert!(
                Weights::from_validated_qwen_adapter(&validated, &Device::Cpu).is_err(),
                "{label}: serving adapter load must refuse swapped adapter_config.json"
            );
            fs::write(&config_path, &orig_config).unwrap();

            let mut bad_identity = validated.clone();
            bad_identity.identity.adapter_digest = format!("sha256:{}", hex_sha('0'));
            assert!(
                Weights::from_validated_qwen_adapter(&bad_identity, &Device::Cpu).is_err(),
                "{label}: serving adapter load must refuse mismatched identity"
            );
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Explicit model-inference proofs (registered in scripts/ci/model-inference-proofs.json)
    // ---------------------------------------------------------------------------------------------

    fn copy_qwen4_tiny_for_serving(dst: &Path) {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4/tiny");
        fs::create_dir_all(dst).unwrap();
        for entry in fs::read_dir(&src).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_file() {
                fs::copy(&path, dst.join(entry.file_name())).unwrap();
            }
        }
        write_serving_tokenizer_files(dst, 256, 250);
        #[cfg(feature = "model-inference-proof")]
        core_llm::adapter::write_qwen4_proof_base(dst, dst).unwrap();
    }

    fn write_qwen38_tiny_bf16_for_serving(dst: &Path) {
        let reference: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../release/qwen38-lora-micro-reference.json"
        )))
        .unwrap();
        fs::create_dir_all(dst).unwrap();
        let mut cfg = reference["config"].clone();
        cfg["dtype"] = serde_json::json!("bfloat16");
        fs::write(
            dst.join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();

        fn parse_f32_tensor(val: &Value) -> (Vec<usize>, Vec<f32>) {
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
            (dims, flat)
        }

        let mut entries = Vec::new();
        for (name, val) in reference["base_weights"].as_object().unwrap() {
            let (shape, vals) = parse_f32_tensor(val);
            let keep_f32 = shape.len() == 1
                && (name.ends_with("A_log") || name.ends_with("dt_bias") || name.contains("norm"));
            let (dtype, bytes) = if keep_f32 {
                let mut b = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                (SafetensorsDType::F32, b)
            } else {
                let mut b = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    b.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                }
                (SafetensorsDType::BF16, b)
            };
            entries.push(core_llm::training::SafetensorsWriteEntry {
                name: name.clone(),
                dtype,
                shape,
                bytes,
            });
        }
        let st_bytes = core_llm::training::encode_safetensors(&entries, &BTreeMap::new()).unwrap();
        fs::write(dst.join("model.safetensors"), st_bytes).unwrap();
        let vocab = cfg["vocab_size"].as_u64().unwrap() as usize;
        write_serving_tokenizer_files(dst, vocab, 0);
    }

    fn verify_serving_load_and_generate(
        snapshot_dir: &Path,
        peft_dir: &Path,
        family: TrainingBaseFamily,
        device: &Device,
        label: &str,
    ) {
        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        #[cfg(not(feature = "model-inference-proof"))]
        if family == TrainingBaseFamily::Qwen4Moe {
            // Production builds strictly pin Qwen4 serving adapter loads to the official
            // Qwen/Qwen4-35B-A3B checkpoint unless `model-inference-proof` is enabled. Verify
            // geometry/header validation + direct Qwen35Model adapter attachment here.
            let (geom, _) = core_llm::adapter::QwenAdapterGeometry::from_config_path(
                &snapshot_dir.join("config.json"),
            )
            .unwrap();
            let validated = validate_qwen_peft_dir_for_geometry(peft_dir, &geom, &cfg_sha).unwrap();
            let cfg_val: Value =
                serde_json::from_slice(&fs::read(snapshot_dir.join("config.json")).unwrap())
                    .unwrap();
            let cfg = crate::models::Qwen35Config::from_json(&cfg_val).unwrap();
            let base_w = Weights::from_dir(snapshot_dir, device).unwrap();
            let adp_w = Weights::from_file(&validated.weights_path, device).unwrap();
            let mut model = crate::models::Qwen35Model::from_weights_dtype(
                &base_w,
                "model.language_model",
                cfg,
                None,
                if device.is_cuda() {
                    DType::BF16
                } else {
                    DType::F32
                },
            )
            .unwrap();
            model.apply_qwen_lora_adapter(&validated, &adp_w).unwrap();
            println!(
                "[{label}] Candle Qwen35Model::apply_qwen_lora_adapter OK (run with --features model-inference-proof for full tiny-Qwen4 LlamaProvider::load): adapter_digest={}",
                validated.identity.adapter_digest
            );
            return;
        }
        let _ = (family, device);
        let load_spec = LoadSpec::dense(snapshot_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(peft_dir.to_string_lossy())
                .with_expected_base_model(snapshot_dir.to_string_lossy())
                .with_expected_base_config_sha256(cfg_sha),
        );
        let provider = LlamaProvider::load(&load_spec).unwrap_or_else(|e| {
            panic!("{label}: LlamaProvider::load with exported PEFT failed: {e}")
        });
        assert!(
            provider.adapter_identity().is_some(),
            "{label}: loaded serving provider must carry adapter_identity"
        );
        assert!(
            provider.load_report().unwrap().adapter.is_some(),
            "{label}: load_report must report exported adapter"
        );
        let req = TextLlmRequest {
            messages: vec![Message::user("t1 t2 t3 t4")],
            max_new_tokens: 4,
            seed: Some(7297),
            sampling: Sampling {
                temperature: 0.0,
                ..Sampling::default()
            },
            ..TextLlmRequest::default()
        };
        let mut streamed = 0usize;
        let out = provider
            .generate(&req, &mut |_| {
                streamed += 1;
            })
            .unwrap_or_else(|e| panic!("{label}: serving generate with exported PEFT failed: {e}"));
        assert!(
            out.usage.generated_tokens >= 1 && streamed >= 1,
            "{label}: expected >= 1 generated token from adapted serving provider"
        );
        println!(
            "[{label}] Candle serving LlamaProvider::load + generate OK: adapter_digest={} generated_tokens={}",
            provider.adapter_identity().unwrap().adapter_digest,
            out.usage.generated_tokens
        );
    }

    fn run_tiny_family_proof(
        label: &str,
        snapshot_dir: &Path,
        family: TrainingBaseFamily,
        lora: LoraTrainingSpec,
        vocab_size: u32,
        device: &Device,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        let policy = if device.is_cuda() {
            BaseDtypePolicy::Bf16Only
        } else {
            BaseDtypePolicy::AllowF32ProofBase
        };
        let budget = TrainingMemoryBudget {
            available_device_bytes: if device.is_cuda() {
                Some(16u64 << 30)
            } else {
                None
            },
            available_host_bytes: 16u64 << 30,
            job_budget_bytes: 16u64 << 30,
        };
        let dataset = SupervisedDatasetBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "sw-7297-tiny-proof".to_string(),
            dataset_manifest_digest: hex_sha('a'),
            fixture_digest: hex_sha('b'),
            split: DatasetSplitKind::Training,
            permissions: sample_permissions(),
            examples: vec![
                SupervisedExample {
                    example_id: format!("{label}-ex-0"),
                    task: sample_task("t0"),
                    token_ids: (1..=12)
                        .map(|i| (i * 3 + 1) % (vocab_size - 2) + 1)
                        .collect(),
                    loss_mask: vec![0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                    template: sample_template(),
                },
                SupervisedExample {
                    example_id: format!("{label}-ex-1"),
                    task: sample_task("t1"),
                    token_ids: (1..=10)
                        .map(|i| (i * 5 + 2) % (vocab_size - 2) + 1)
                        .collect(),
                    loss_mask: vec![0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
                    template: sample_template(),
                },
                SupervisedExample {
                    example_id: format!("{label}-ex-2"),
                    task: sample_task("t2"),
                    token_ids: (1..=11)
                        .map(|i| (i * 7 + 3) % (vocab_size - 2) + 1)
                        .collect(),
                    loss_mask: vec![0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
                    template: sample_template(),
                },
            ],
        };
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: format!("sw-7297-candle-{label}"),
            objective: TrainingObjectiveKind::SupervisedLora,
            base: TrainingBaseSpec {
                family,
                repo_id: snapshot_dir.to_string_lossy().into_owned(),
                revision: "sw-7297-proof".to_string(),
                config_sha256: cfg_sha,
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora,
            template: sample_template(),
            dataset_digest: dataset.dataset_digest().unwrap(),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7297-tiny-proof".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-2,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
                grad_accum_steps: 2,
            },
            grpo: None,
            seed: 729701,
            max_steps: 3,
            max_seq_len: 16,
            memory_budget_bytes: 16u64 << 30,
        };

        // 1. Uninterrupted 3-step run.
        let full_peft = tmp.path().join("full-peft");
        let full_resume = tmp.path().join("full-resume");
        let full_report = run_supervised_lora_job_from_snapshot(
            snapshot_dir,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: full_peft.clone(),
                resume_output_dir: full_resume.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            device,
            policy,
            budget,
        )
        .unwrap();

        assert_eq!(full_report.status, SupervisedJobStatus::Completed);
        assert_eq!(full_report.steps_completed, 3);
        assert_eq!(full_report.optimizer_steps_completed, 3);
        assert_eq!(full_report.step_records.len(), 3);
        assert_eq!(
            full_report.frozen_base_digest_before, full_report.frozen_base_digest_after,
            "{label}: frozen base changed!"
        );
        assert!(
            full_report.step_records[2].loss < full_report.step_records[0].loss,
            "{label}: expected supervised loss to decrease from step 1 ({}) to step 3 ({})",
            full_report.step_records[0].loss,
            full_report.step_records[2].loss
        );
        assert_peft_dir_clean(&full_peft);

        let full_tensors = candle_core::safetensors::load(
            full_peft.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        let mut nonzero_b = 0usize;
        for (k, v) in &full_tensors {
            if k.ends_with(".lora_B.weight") {
                let vals = v
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_abs = vals.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                if max_abs > 1e-6 {
                    nonzero_b += 1;
                }
            }
        }
        assert!(
            nonzero_b > 0,
            "{label}: expected trained lora_B weights to become non-zero"
        );

        // 2. Cancelled after step 1 -> verify Cancelled checkpoint is refused on resume.
        let step1_peft_dir = tmp.path().join("full-peft.step-000001");
        let step1_resume_dir = tmp.path().join("full-resume.step-000001");
        assert!(step1_peft_dir.is_dir() && step1_resume_dir.is_dir());

        let cancel_flag = TrainingCancelFlag::new();
        cancel_flag.cancel();
        let cancel_report = run_supervised_lora_job_from_snapshot(
            snapshot_dir,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: tmp.path().join("cancel-peft"),
                resume_output_dir: tmp.path().join("cancel-resume"),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft_dir.clone(),
                    resume_dir: step1_resume_dir.clone(),
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: cancel_flag,
            },
            device,
            policy,
            budget,
        )
        .unwrap();
        let cancelled_dir = match &cancel_report.status {
            SupervisedJobStatus::Cancelled {
                last_committed_step: 1,
                cancelled_resume_dir: Some(dir),
            } => dir.clone(),
            other => panic!("{label}: expected Cancelled at step 1, got {other:?}"),
        };
        let refused = run_supervised_lora_job_from_snapshot(
            snapshot_dir,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: tmp.path().join("refused-peft"),
                resume_output_dir: tmp.path().join("refused-resume"),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft_dir.clone(),
                    resume_dir: cancelled_dir,
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            device,
            policy,
            budget,
        );
        assert!(matches!(
            refused,
            Err(QwenTrainingError::Contract(
                TrainingContractError::NonResumableCheckpointStatus { .. }
            ))
        ));

        // 3. Resume from committed step 1 to step 3 -> exact parity!
        let resumed_peft = tmp.path().join("resumed-peft");
        let resumed_resume = tmp.path().join("resumed-resume");
        let resumed_report = run_supervised_lora_job_from_snapshot(
            snapshot_dir,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: resumed_peft.clone(),
                resume_output_dir: resumed_resume.clone(),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft_dir,
                    resume_dir: step1_resume_dir,
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            device,
            policy,
            budget,
        )
        .unwrap();

        assert_eq!(resumed_report.status, SupervisedJobStatus::Completed);
        assert_eq!(resumed_report.steps_completed, 3);
        assert_eq!(resumed_report.optimizer_steps_completed, 3);
        assert_eq!(
            resumed_report.tokens_processed,
            full_report.tokens_processed
        );
        assert_eq!(resumed_report.step_records.len(), 2);
        assert_eq!(
            resumed_report.frozen_base_digest_before,
            resumed_report.frozen_base_digest_after
        );
        assert_peft_dir_clean(&resumed_peft);

        for (idx, step_num) in [(0usize, 2u32), (1usize, 3u32)] {
            let exp = &full_report.step_records[idx + 1];
            let got = &resumed_report.step_records[idx];
            assert_eq!(got.step, step_num);
            assert_eq!(got.rng_draw_counter, exp.rng_draw_counter);
            assert_eq!(got.tokens, exp.tokens);
            assert!(
                (got.loss - exp.loss).abs() < 1e-5,
                "{label} step {step_num}: loss diff {} vs {}",
                got.loss,
                exp.loss
            );
            assert!(
                (got.grad_norm - exp.grad_norm).abs() < 1e-5,
                "{label} step {step_num}: grad_norm diff {} vs {}",
                got.grad_norm,
                exp.grad_norm
            );
        }

        let resumed_tensors = candle_core::safetensors::load(
            resumed_peft.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        assert_eq!(resumed_tensors.len(), full_tensors.len());
        let mut max_weight_diff = 0.0f32;
        for (k, exp_t) in &full_tensors {
            let got_t = &resumed_tensors[k];
            let a = exp_t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = got_t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (&x, &y) in a.iter().zip(&b) {
                max_weight_diff = max_weight_diff.max((x - y).abs());
            }
        }
        assert!(
            max_weight_diff < 1e-5,
            "{label}: resumed final LoRA weights diverged by {max_weight_diff}"
        );
        println!(
            "[{label}] Candle supervised LoRA OK: step1_loss={:.6} step3_loss={:.6} resume_max_weight_diff={max_weight_diff:e} nonzero_B={nonzero_b}",
            full_report.step_records[0].loss,
            full_report.step_records[2].loss
        );

        // 4. Load exported PEFT adapter into serving `candle_llm::LlamaProvider::load` & run `generate()`.
        verify_serving_load_and_generate(snapshot_dir, &resumed_peft, family, device, label);

        // 5. Verify `checkpoint_every_steps = 2` + mid-`grad_accum_steps = 2` cancellation
        //    consistency, pre-first-commit cancellation, and double cancellation collision safety.
        let mut cadence_job = job.clone();
        cadence_job.max_steps = 4;
        let (tiny_model, _) = load_qwen_for_training(
            snapshot_dir,
            &cadence_job,
            1,
            cadence_job.max_seq_len,
            device,
            policy,
            budget,
        )
        .unwrap();

        // 5a. Pre-first-commit mid-grad-accum cancellation: no partial/cancelled bundle on disk.
        let pre_cancel = TrainingCancelFlag::new();
        let pre_cancel_cb = pre_cancel.clone();
        let pre_peft = tmp.path().join("pre-commit-peft");
        let pre_resume = tmp.path().join("pre-commit-resume");
        let pre_report = run_supervised_lora_job_on_model_with_hook(
            &tiny_model,
            &cadence_job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: pre_peft.clone(),
                resume_output_dir: pre_resume.clone(),
                resume_from: None,
                checkpoint_every_steps: 2,
                export_dtype: SafetensorsDType::F32,
                cancel: pre_cancel,
            },
            policy,
            0,
            Some(&mut |step, micro_idx| {
                if step == 1 && micro_idx == 0 {
                    pre_cancel_cb.cancel();
                }
            }),
        )
        .unwrap();
        assert_eq!(
            pre_report.status,
            SupervisedJobStatus::Cancelled {
                last_committed_step: 0,
                cancelled_resume_dir: None,
            }
        );
        assert_eq!(pre_report.steps_completed, 0);
        assert_eq!(pre_report.optimizer_steps_completed, 0);
        assert!(!pre_peft.exists() && !pre_resume.exists());

        // 5b. `checkpoint_every_steps = 2`, commit step 2, run step 3 uncommitted, cancel
        //     mid-`grad_accum_steps = 2` during step 4 -> step 4 NOT applied, cancelled marker
        //     snapshots exact committed step 2 (NEVER mixes step 2 PEFT with step 3 optimizer/RNG).
        let mid_cancel = TrainingCancelFlag::new();
        let mid_cancel_cb = mid_cancel.clone();
        let cadence_peft = tmp.path().join("cadence-peft");
        let cadence_resume = tmp.path().join("cadence-resume");
        let cadence_report = run_supervised_lora_job_on_model_with_hook(
            &tiny_model,
            &cadence_job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: cadence_peft.clone(),
                resume_output_dir: cadence_resume.clone(),
                resume_from: None,
                checkpoint_every_steps: 2,
                export_dtype: SafetensorsDType::F32,
                cancel: mid_cancel,
            },
            policy,
            0,
            Some(&mut |step, micro_idx| {
                if step == 4 && micro_idx == 0 {
                    mid_cancel_cb.cancel();
                }
            }),
        )
        .unwrap();
        assert_eq!(cadence_report.steps_completed, 3);
        assert_eq!(cadence_report.optimizer_steps_completed, 3);
        let cadence_cancelled_dir = match &cadence_report.status {
            SupervisedJobStatus::Cancelled {
                last_committed_step: 2,
                cancelled_resume_dir: Some(dir),
            } => dir.clone(),
            other => panic!("{label}: expected Cancelled at step 2, got {other:?}"),
        };
        let step2_resume_dir = tmp.path().join("cadence-resume.step-000002");
        let step2_state: ResumeState = serde_json::from_slice(
            &fs::read(step2_resume_dir.join(RESUME_STATE_FILENAME)).unwrap(),
        )
        .unwrap();
        let cancelled_state: ResumeState = serde_json::from_slice(
            &fs::read(cadence_cancelled_dir.join(RESUME_STATE_FILENAME)).unwrap(),
        )
        .unwrap();
        assert_eq!(cancelled_state.status, CheckpointStatus::Cancelled);
        assert_eq!(cancelled_state.step, 2);
        assert_eq!(cancelled_state.optimizer_step, 2);
        assert_eq!(cancelled_state.rng_state, step2_state.rng_state);
        assert_eq!(cancelled_state.rng_state.step_cursor, 2);
        assert_eq!(cancelled_state.adapter_digest, step2_state.adapter_digest);
        assert_eq!(
            cancelled_state.metrics.tokens_processed,
            step2_state.metrics.tokens_processed
        );
        assert_eq!(
            sha256_file_hex(&cadence_cancelled_dir.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            sha256_file_hex(&step2_resume_dir.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            "{label}: cancelled marker optimizer_state must match committed step 2 byte-for-byte"
        );

        // 5c. Second cancellation at same step 2 against same `cadence_resume` avoids collision.
        let step2_peft_dir = tmp.path().join("cadence-peft.step-000002");
        let second_cancel = TrainingCancelFlag::new();
        second_cancel.cancel();
        let second_cancel_report = run_supervised_lora_job_on_model_inner(
            &tiny_model,
            &cadence_job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: cadence_peft,
                resume_output_dir: cadence_resume,
                resume_from: Some(ResumeSource {
                    peft_dir: step2_peft_dir,
                    resume_dir: step2_resume_dir,
                }),
                checkpoint_every_steps: 2,
                export_dtype: SafetensorsDType::F32,
                cancel: second_cancel,
            },
            policy,
            0,
        )
        .unwrap();
        let second_cancelled_dir = match &second_cancel_report.status {
            SupervisedJobStatus::Cancelled {
                last_committed_step: 2,
                cancelled_resume_dir: Some(dir),
            } => dir.clone(),
            other => panic!("{label}: expected second Cancelled at step 2, got {other:?}"),
        };
        assert_ne!(cadence_cancelled_dir, second_cancelled_dir);
        assert!(matches!(
            read_and_validate_resume(&second_cancelled_dir, &cadence_job),
            Err(TrainingContractError::NonResumableCheckpointStatus { .. })
        ));

        // 6. BF16-export interrupted-vs-uninterrupted exact parity (proves lossless F32 master
        //    parameters are preserved across BF16 serving checkpoints).
        let mut bf16_job = job.clone();
        bf16_job.max_steps = 2;
        let bf16_full_peft = tmp.path().join("bf16-full-peft");
        let bf16_full_resume = tmp.path().join("bf16-full-resume");
        let bf16_full = run_supervised_lora_job_on_model_inner(
            &tiny_model,
            &bf16_job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: bf16_full_peft.clone(),
                resume_output_dir: bf16_full_resume.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
            },
            policy,
            0,
        )
        .unwrap();
        assert_eq!(bf16_full.status, SupervisedJobStatus::Completed);
        let bf16_step1_peft = tmp.path().join("bf16-full-peft.step-000001");
        let bf16_step1_resume = tmp.path().join("bf16-full-resume.step-000001");
        assert_peft_dir_clean(&bf16_step1_peft);
        assert_peft_dir_clean(&bf16_full_peft);

        let step1_peft_header =
            inspect_safetensors_header(&bf16_step1_peft.join("adapter_model.safetensors")).unwrap();
        assert!(
            step1_peft_header
                .tensors
                .values()
                .all(|m| m.dtype == SafetensorsDType::BF16),
            "{label}: expected all step-1 PEFT tensors to be BF16"
        );
        let step1_expected_shapes: BTreeMap<String, Vec<usize>> = step1_peft_header
            .tensors
            .iter()
            .map(|(k, m)| (k.clone(), m.shape.clone()))
            .collect();
        let step1_opt_bytes = fs::read(bf16_step1_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let step1_decoded =
            decode_adamw_state_safetensors(&step1_opt_bytes, &step1_expected_shapes, Some(1))
                .unwrap();
        let step1_master = step1_decoded
            .master_params
            .as_ref()
            .expect("step-1 optimizer_state must persist lossless F32 master.* params");
        let step1_peft_tensors = candle_core::safetensors::load(
            bf16_step1_peft.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        let mut max_bf16_rounding = 0.0f32;
        for (k, m_vals) in step1_master {
            let p_vals = step1_peft_tensors[k]
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (&m, &p) in m_vals.iter().zip(&p_vals) {
                max_bf16_rounding = max_bf16_rounding.max((m - p).abs());
            }
        }
        assert!(
            max_bf16_rounding > 0.0,
            "{label}: BF16 export must round F32 master weights so parity test is non-vacuous"
        );

        let bf16_resumed_peft = tmp.path().join("bf16-resumed-peft");
        let bf16_resumed_resume = tmp.path().join("bf16-resumed-resume");
        let bf16_resumed = run_supervised_lora_job_on_model_inner(
            &tiny_model,
            &bf16_job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: bf16_resumed_peft.clone(),
                resume_output_dir: bf16_resumed_resume.clone(),
                resume_from: Some(ResumeSource {
                    peft_dir: bf16_step1_peft.clone(),
                    resume_dir: bf16_step1_resume.clone(),
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
            },
            policy,
            0,
        )
        .unwrap();
        assert_eq!(bf16_resumed.status, SupervisedJobStatus::Completed);
        assert_eq!(bf16_resumed.step_records.len(), 1);
        assert!(
            (bf16_resumed.step_records[0].loss - bf16_full.step_records[1].loss).abs() < 1e-6,
            "{label}: BF16 resumed step-2 loss {} vs uninterrupted {}",
            bf16_resumed.step_records[0].loss,
            bf16_full.step_records[1].loss
        );
        assert!(
            (bf16_resumed.step_records[0].grad_norm - bf16_full.step_records[1].grad_norm).abs()
                < 1e-6,
            "{label}: BF16 resumed step-2 grad_norm {} vs uninterrupted {}",
            bf16_resumed.step_records[0].grad_norm,
            bf16_full.step_records[1].grad_norm
        );

        let full_step2_decoded = decode_adamw_state_safetensors(
            &fs::read(bf16_full_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &step1_expected_shapes,
            Some(2),
        )
        .unwrap();
        let resumed_step2_decoded = decode_adamw_state_safetensors(
            &fs::read(bf16_resumed_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &step1_expected_shapes,
            Some(2),
        )
        .unwrap();
        let full_step2_master = full_step2_decoded.master_params.as_ref().unwrap();
        let resumed_step2_master = resumed_step2_decoded.master_params.as_ref().unwrap();
        let mut max_bf16_master_diff = 0.0f32;
        for (k, exp_vals) in full_step2_master {
            for (&a, &b) in exp_vals.iter().zip(&resumed_step2_master[k]) {
                max_bf16_master_diff = max_bf16_master_diff.max((a - b).abs());
            }
        }
        assert!(
            max_bf16_master_diff < 1e-6,
            "{label}: BF16 resumed step-2 F32 master weights diverged by {max_bf16_master_diff}"
        );

        let full_step2_peft_t = candle_core::safetensors::load(
            bf16_full_peft.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        let resumed_step2_peft_t = candle_core::safetensors::load(
            bf16_resumed_peft.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        let mut max_bf16_peft_diff = 0.0f32;
        for (k, exp_t) in &full_step2_peft_t {
            let a = exp_t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = resumed_step2_peft_t[k]
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (&x, &y) in a.iter().zip(&b) {
                max_bf16_peft_diff = max_bf16_peft_diff.max((x - y).abs());
            }
        }
        assert!(
            max_bf16_peft_diff < 1e-6,
            "{label}: BF16 resumed step-2 exported PEFT weights diverged by {max_bf16_peft_diff}"
        );

        // Stripping `master.*` from a BF16 resume checkpoint must fail closed.
        let legacy_entries: Vec<AdamWMomentEntry> =
            step1_decoded.moments.values().cloned().collect();
        let moment_only_opt = encode_adamw_state_safetensors(1, &legacy_entries).unwrap();
        let legacy_resume_dir = tmp.path().join("bf16-legacy-no-master-resume");
        let step1_bundle = read_and_validate_resume(&bf16_step1_resume, &bf16_job).unwrap();
        let step1_peft_receipt =
            verify_resume_peft_binding(&bf16_step1_peft, &step1_bundle).unwrap();
        write_committed_resume(
            &legacy_resume_dir,
            &bf16_job,
            &step1_peft_receipt,
            &ResumeWriteInput {
                step: step1_bundle.state.step,
                optimizer_step: step1_bundle.state.optimizer_step,
                policy_state: step1_bundle.policy_state.clone(),
                rng_state: step1_bundle.state.rng_state.clone(),
                metrics: step1_bundle.state.metrics.clone(),
                optimizer_state_safetensors: moment_only_opt,
            },
        )
        .unwrap();
        let missing_master_err = run_supervised_lora_job_on_model_inner(
            &tiny_model,
            &bf16_job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: tmp.path().join("bf16-legacy-out-peft"),
                resume_output_dir: tmp.path().join("bf16-legacy-out-resume"),
                resume_from: Some(ResumeSource {
                    peft_dir: bf16_step1_peft,
                    resume_dir: legacy_resume_dir,
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
            },
            policy,
            0,
        );
        assert!(
            matches!(
                missing_master_err,
                Err(QwenTrainingError::Contract(
                    TrainingContractError::CorruptCheckpoint { .. }
                ))
            ),
            "{label}: BF16 resume without F32 master.* must fail closed, got {missing_master_err:?}"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn candle_supervised_lora_qwen4_and_qwen38_cancel_resume_and_serving_load_proof() {
        let (_guard, device) = proof_device();
        let tmp = tempfile::tempdir().unwrap();

        let qwen4_dir = tmp.path().join("qwen4-tiny");
        copy_qwen4_tiny_for_serving(&qwen4_dir);
        run_tiny_family_proof(
            "qwen4-tiny",
            &qwen4_dir,
            TrainingBaseFamily::Qwen4Moe,
            all_qwen4_lora_spec(2, 4.0),
            256,
            &device,
        );

        let qwen38_dir = tmp.path().join("qwen38-tiny");
        write_qwen38_tiny_bf16_for_serving(&qwen38_dir);
        run_tiny_family_proof(
            "qwen38-tiny",
            &qwen38_dir,
            TrainingBaseFamily::Qwen38Dense,
            all_qwen38_lora_spec(2, 4.0),
            24,
            &device,
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::supervised::tests::candle_supervised_lora_qwen4_and_qwen38_cancel_resume_and_serving_load_proof"
        );
    }

    fn run_real_weight_candle_cuda_supervised_proof(
        env_var: &str,
        expected_pin: &str,
        label: &str,
        base: TrainingBaseSpec,
        lora: LoraTrainingSpec,
    ) {
        let snapshot_env = std::env::var(env_var).ok();
        let Some(snapshot_str) = snapshot_env.filter(|s| !s.trim().is_empty()) else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work(&format!(
                "{env_var} is unset; stage {expected_pin}"
            ));
            panic!("{env_var} must point to {expected_pin}");
        };
        let snapshot_dir = Path::new(&snapshot_str);
        let (_guard, device) = proof_device();
        assert!(
            device.is_cuda(),
            "{label}: real-weight Candle proof requires CUDA"
        );

        let tmp = tempfile::tempdir().unwrap();
        let seq_len = 64usize;
        let dataset = SupervisedDatasetBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "sw-7297-real-weight-proof".to_string(),
            dataset_manifest_digest: hex_sha('a'),
            fixture_digest: hex_sha('b'),
            split: DatasetSplitKind::Training,
            permissions: sample_permissions(),
            examples: vec![
                SupervisedExample {
                    example_id: format!("{label}-ex-0"),
                    task: sample_task("t0"),
                    token_ids: (0..=seq_len)
                        .map(|i| 100 + ((i * 53 + 7) % 10_000) as u32)
                        .collect(),
                    loss_mask: (0..=seq_len).map(|i| u8::from(i >= 16)).collect(),
                    template: sample_template(),
                },
                SupervisedExample {
                    example_id: format!("{label}-ex-1"),
                    task: sample_task("t1"),
                    token_ids: (0..=seq_len)
                        .map(|i| 200 + ((i * 71 + 13) % 10_000) as u32)
                        .collect(),
                    loss_mask: (0..=seq_len).map(|i| u8::from(i >= 16)).collect(),
                    template: sample_template(),
                },
            ],
        };
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: format!("sw-7297-candle-cuda-{label}"),
            objective: TrainingObjectiveKind::SupervisedLora,
            base,
            lora,
            template: sample_template(),
            dataset_digest: dataset.dataset_digest().unwrap(),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7297-real-weight-proof".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
                grad_accum_steps: 1,
            },
            grpo: None,
            seed: 7297,
            max_steps: 2,
            max_seq_len: 128,
            memory_budget_bytes: 96u64 << 30,
        };

        let budget = TrainingMemoryBudget::probe(&device, job.memory_budget_bytes).unwrap();
        let (model, estimate) = load_qwen_for_training(
            snapshot_dir,
            &job,
            1,
            job.max_seq_len,
            &device,
            BaseDtypePolicy::Bf16Only,
            budget,
        )
        .expect("pre-load admission and bf16 CUDA load must succeed");

        let peft_run1 = tmp.path().join("peft-run1");
        let resume_run1 = tmp.path().join("resume-run1");
        let report_full = run_supervised_lora_job_on_model_inner(
            &model,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: peft_run1.clone(),
                resume_output_dir: resume_run1.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
            },
            BaseDtypePolicy::Bf16Only,
            estimate.total_device_bytes,
        )
        .expect("2-step CUDA supervised LoRA job must succeed");
        assert_eq!(report_full.status, SupervisedJobStatus::Completed);
        assert_eq!(
            report_full.frozen_base_digest_before,
            report_full.frozen_base_digest_after
        );

        let step1_peft = tmp.path().join("peft-run1.step-000001");
        let step1_resume = tmp.path().join("resume-run1.step-000001");
        let cancel_flag = TrainingCancelFlag::new();
        cancel_flag.cancel();
        let cancel_report = run_supervised_lora_job_on_model_inner(
            &model,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: tmp.path().join("peft-cancel"),
                resume_output_dir: tmp.path().join("resume-cancel"),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft.clone(),
                    resume_dir: step1_resume.clone(),
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: cancel_flag,
            },
            BaseDtypePolicy::Bf16Only,
            estimate.total_device_bytes,
        )
        .unwrap();
        let cancelled_dir = match &cancel_report.status {
            SupervisedJobStatus::Cancelled {
                last_committed_step: 1,
                cancelled_resume_dir: Some(dir),
            } => dir.clone(),
            other => panic!("{label}: expected Cancelled at step 1, got {other:?}"),
        };
        assert!(matches!(
            read_and_validate_resume(&cancelled_dir, &job),
            Err(TrainingContractError::NonResumableCheckpointStatus { .. })
        ));

        let final_peft = tmp.path().join("peft-resumed");
        let final_resume = tmp.path().join("resume-resumed");
        let resumed_report = run_supervised_lora_job_on_model_inner(
            &model,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: final_peft.clone(),
                resume_output_dir: final_resume.clone(),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft,
                    resume_dir: step1_resume,
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
            },
            BaseDtypePolicy::Bf16Only,
            estimate.total_device_bytes,
        )
        .expect("resumed CUDA step 2 must succeed");
        assert_eq!(resumed_report.status, SupervisedJobStatus::Completed);
        assert_eq!(
            resumed_report.frozen_base_digest_before,
            resumed_report.frozen_base_digest_after
        );
        assert_peft_dir_clean(&final_peft);

        let vram = CudaMemorySnapshot::query(&device).unwrap().unwrap();
        println!(
            "[{label}] Candle CUDA bf16 supervised LoRA OK: estimate_bytes={} driver_used_bytes={} pool_peak={:?} step1_loss={:.6} step2_loss={:.6} resumed_step2_loss={:.6}",
            estimate.total_device_bytes,
            vram.driver_used_bytes,
            vram.pool_high_water_bytes,
            report_full.step_records[0].loss,
            report_full.step_records[1].loss,
            resumed_report.step_records[0].loss,
        );

        // Drop training model and sync CUDA before loading serving provider so 96 GB VRAM never
        // holds two copies of the 67.7 GiB / 54 GiB bf16 base weights simultaneously.
        drop(model);
        sync_candle_device(&device).unwrap();
        super::super::trim_cuda_mem_pool(&device);

        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        let load_spec = LoadSpec::dense(snapshot_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(final_peft.to_string_lossy())
                .with_expected_base_config_sha256(cfg_sha),
        );
        let provider = LlamaProvider::load(&load_spec)
            .unwrap_or_else(|e| panic!("{label}: serving LlamaProvider::load failed: {e}"));
        assert!(provider.adapter_identity().is_some());
        println!(
            "[{label}] Candle CUDA serving LlamaProvider::load with exported PEFT OK: adapter_digest={}",
            provider.adapter_identity().unwrap().adapter_digest
        );
        drop(provider);
        sync_candle_device(&device).unwrap();
        super::super::trim_cuda_mem_pool(&device);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn candle_cuda_qwen4_35b_a3b_bf16_supervised_lora_job_proof() {
        assert_eq!(QWEN4_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
        run_real_weight_candle_cuda_supervised_proof(
            "QWEN4_35B_A3B_SNAPSHOT",
            "Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920",
            "qwen4-35b-a3b",
            TrainingBaseSpec::official_qwen4(),
            all_qwen4_lora_spec(8, 16.0),
        );
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::supervised::tests::candle_cuda_qwen4_35b_a3b_bf16_supervised_lora_job_proof"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn candle_cuda_qwen38_27b_bf16_supervised_lora_job_proof() {
        assert_eq!(QWEN38_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
        run_real_weight_candle_cuda_supervised_proof(
            "QWEN38_27B_SNAPSHOT",
            "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            "qwen38-27b",
            TrainingBaseSpec::official_qwen38(),
            all_qwen38_lora_spec(8, 16.0),
        );
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::supervised::tests::candle_cuda_qwen38_27b_bf16_supervised_lora_job_proof"
        );
    }
}
