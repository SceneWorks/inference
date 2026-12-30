//! Native MLX supervised LoRA training runner, decoupled F32 AdamW optimizer, cooperative
//! cancellation, committed checkpoint resume, and PEFT export (`SW-7297`, `SW-F383` E4).

#[cfg(test)]
use core_llm::training::write_peft_adapter;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::rc::Rc;

use core_llm::adapter::{
    inspect_safetensors_header_bytes, read_verified_adapter_weights_bytes,
    validate_qwen_peft_dir_for_geometry, SafetensorsDType,
};
use core_llm::training::{
    checkpoint_artifact_dirs, decode_adamw_state_safetensors, encode_adamw_state_safetensors,
    encode_adamw_state_with_master_params_safetensors, read_and_validate_resume,
    read_committed_optimizer_bytes, read_committed_peft_weights_bytes, sha256_bytes_hex,
    validate_supervised_resume_invariants, verify_committed_optimizer_bytes,
    verify_master_matches_peft_values, verify_resume_peft_binding, write_cancelled_resume_unique,
    write_committed_resume, AdamWMomentEntry, CommittedResumeReceipt, NativeTrainingJobSpec,
    OptimizerSpec, PeftExportConfig, PeftExportReceipt, PolicyResumeState, ResumeWriteInput,
    RngResumeState, SupervisedDatasetBundle, SupervisedJobOptions, SupervisedJobPlan,
    SupervisedJobReport, SupervisedJobStatus, SupervisedStepRecord, TrainingContractError,
    TrainingMetricsSnapshot, TrainingRngCursor, ValidatedSupervisedSequence,
    RESUME_OPTIMIZER_FILENAME,
};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::{add, divide, min, multiply, sqrt, subtract, sum};
use mlx_rs::{Array, Dtype};
use serde_json::Value;

use crate::error::Error;
use crate::primitives::nn::contiguous;
use crate::primitives::weights::Weights;

use super::super::{with_compute_dtype, Qwen35Config, Qwen35Model};
use super::{
    admit_qwen_training_before_load, global_grad_norm, is_non_decoder_tensor,
    QwenDifferentiableOptions, QwenLoraParams, QwenLoraTargetPlan, QwenTrainingBatch,
    QwenTrainingError, QwenTrainingSession,
};

/// Threshold above which frozen-base verification switches from full-byte SHA-256 to head+tail
/// sampled SHA-256 across every frozen tensor so 35B/27B bf16 checkpoints finish in < 1s.
const FULL_DIGEST_MAX_LAYERS: usize = 8;
pub(super) const SAMPLED_DIGEST_ELEMS_PER_END: usize = 128;

/// Lossless F32 master LoRA parameter payloads keyed by PEFT safetensors name.
pub type MasterParamMap = BTreeMap<String, Vec<f32>>;

/// Scalar telemetry emitted by one [`MlxAdamW::apply_step`] optimizer update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlxAdamWStepOutcome {
    pub optimizer_step: u32,
    pub grad_norm: f64,
    pub clipped_grad_norm: f64,
}

/// Decoupled F32 AdamW optimizer maintaining materialized MLX first and second moments (`m`, `v`)
/// for every LoRA parameter in a [`QwenLoraTargetPlan`].
pub struct MlxAdamW {
    spec: OptimizerSpec,
    step: u32,
    m: HashMap<Rc<str>, Array>,
    v: HashMap<Rc<str>, Array>,
}

impl MlxAdamW {
    /// Initialize zero F32 AdamW moments for every parameter key in `plan`.
    pub fn new<P: Copy, G>(
        plan: &QwenLoraTargetPlan<P, G>,
        spec: OptimizerSpec,
    ) -> Result<Self, QwenTrainingError> {
        spec.validate()?;
        let mut m = HashMap::with_capacity(plan.entries().len() * 2);
        let mut v = HashMap::with_capacity(plan.entries().len() * 2);
        for entry in plan.entries() {
            let a_shape = entry.lora_a_shape();
            let b_shape = entry.lora_b_shape();
            m.insert(Rc::clone(&entry.lora_a_key), Array::zeros::<f32>(&a_shape)?);
            v.insert(Rc::clone(&entry.lora_a_key), Array::zeros::<f32>(&a_shape)?);
            m.insert(Rc::clone(&entry.lora_b_key), Array::zeros::<f32>(&b_shape)?);
            v.insert(Rc::clone(&entry.lora_b_key), Array::zeros::<f32>(&b_shape)?);
        }
        MlxExecPolicy::new()
            .materialize_all(m.values().chain(v.values()))
            .map_err(Error::from)?;
        Ok(Self {
            spec,
            step: 0,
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

    /// Apply one decoupled F32 AdamW update with global L2 gradient-norm clipping to `params`,
    /// materializing updated `params`, `m`, and `v` together via [`MlxExecPolicy`] so MLX lazy
    /// graphs never accumulate across steps.
    pub fn apply_step<P: Copy, G>(
        &mut self,
        plan: &QwenLoraTargetPlan<P, G>,
        params: &mut QwenLoraParams,
        grads: &QwenLoraParams,
    ) -> Result<MlxAdamWStepOutcome, QwenTrainingError> {
        plan.validate_params(params)?;
        plan.validate_params(grads)?;

        let grad_norm = global_grad_norm(grads)?;
        if !grad_norm.is_finite() {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "non-finite global gradient norm ({grad_norm}) refused before AdamW step"
                ),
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
            .ok_or_else(|| QwenTrainingError::Unsupported {
                reason: "AdamW optimizer step counter overflow".to_string(),
            })?;
        let step_i32 = i32::try_from(next_step).map_err(|_| QwenTrainingError::Unsupported {
            reason: "AdamW optimizer step counter exceeds i32::MAX".to_string(),
        })?;

        let beta1 = self.spec.beta1 as f32;
        let beta2 = self.spec.beta2 as f32;
        let one_minus_b1 = (1.0 - self.spec.beta1) as f32;
        let one_minus_b2 = (1.0 - self.spec.beta2) as f32;
        let bc1 = (1.0 - self.spec.beta1.powi(step_i32)) as f32;
        let bc2 = (1.0 - self.spec.beta2.powi(step_i32)) as f32;
        let lr = self.spec.lr as f32;
        let decay_factor = (1.0 - self.spec.lr * self.spec.weight_decay) as f32;
        let eps = self.spec.eps as f32;
        let clip_f32 = clip_scale as f32;

        let beta1_arr = Array::from_f32(beta1);
        let beta2_arr = Array::from_f32(beta2);
        let one_minus_b1_arr = Array::from_f32(one_minus_b1);
        let one_minus_b2_arr = Array::from_f32(one_minus_b2);
        let bc1_arr = Array::from_f32(bc1);
        let bc2_arr = Array::from_f32(bc2);
        let lr_arr = Array::from_f32(lr);
        let decay_arr = Array::from_f32(decay_factor);
        let eps_arr = Array::from_f32(eps);
        let clip_arr = Array::from_f32(clip_f32);

        let mut next_params = HashMap::with_capacity(params.len());
        let mut next_m = HashMap::with_capacity(self.m.len());
        let mut next_v = HashMap::with_capacity(self.v.len());
        let mut checks: Vec<(Rc<str>, Array, Array, Array, Array)> =
            Vec::with_capacity(params.len());

        for entry in plan.entries() {
            for key in [&entry.lora_a_key, &entry.lora_b_key] {
                let p_prev = params[key].as_dtype(Dtype::Float32)?;
                let g_raw = grads[key].as_dtype(Dtype::Float32)?;
                let g = if clip_scale < 1.0 {
                    multiply(&g_raw, &clip_arr)?
                } else {
                    g_raw
                };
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

                let m_new = add(
                    &multiply(&beta1_arr, m_prev)?,
                    &multiply(&one_minus_b1_arr, &g)?,
                )?;
                let g_sq = multiply(&g, &g)?;
                let v_new = add(
                    &multiply(&beta2_arr, v_prev)?,
                    &multiply(&one_minus_b2_arr, &g_sq)?,
                )?;
                let m_hat = divide(&m_new, &bc1_arr)?;
                let v_hat = divide(&v_new, &bc2_arr)?;
                let denom = add(&sqrt(&v_hat)?, &eps_arr)?;
                let step_update = multiply(&lr_arr, &divide(&m_hat, &denom)?)?;
                let decayed = multiply(&p_prev, &decay_arr)?;
                let p_new = subtract(&decayed, &step_update)?;

                let p_sum = sum(&p_new, None)?;
                let m_sum = sum(&m_new, None)?;
                let v_sum = sum(&v_new, None)?;
                let v_min = min(&v_new, None)?;
                checks.push((Rc::clone(key), p_sum, m_sum, v_sum, v_min));

                next_params.insert(Rc::clone(key), p_new);
                next_m.insert(Rc::clone(key), m_new);
                next_v.insert(Rc::clone(key), v_new);
            }
        }

        MlxExecPolicy::new()
            .materialize_all(
                next_params
                    .values()
                    .chain(next_m.values())
                    .chain(next_v.values())
                    .chain(
                        checks
                            .iter()
                            .flat_map(|(_, ps, ms, vs, vm)| [ps, ms, vs, vm]),
                    ),
            )
            .map_err(Error::from)?;

        for (key, p_sum, m_sum, v_sum, v_min) in &checks {
            let ps = p_sum.item::<f32>();
            let ms = m_sum.item::<f32>();
            let vs = v_sum.item::<f32>();
            let vm = v_min.item::<f32>();
            if !ps.is_finite() || !ms.is_finite() || !vs.is_finite() || !vm.is_finite() || vm < 0.0
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "post-update AdamW state invariant violated for `{key}` \
                         (p_sum={ps}, m_sum={ms}, v_sum={vs}, v_min={vm}); parameter commit aborted"
                    ),
                });
            }
        }

        *params = next_params;
        self.m = next_m;
        self.v = next_v;
        self.step = next_step;

        Ok(MlxAdamWStepOutcome {
            optimizer_step: self.step,
            grad_norm,
            clipped_grad_norm,
        })
    }

    /// Serialize F32 AdamW moments into deterministic `optimizer_state.safetensors` bytes.
    pub fn to_safetensors_bytes<P: Copy, G>(
        &self,
        plan: &QwenLoraTargetPlan<P, G>,
    ) -> Result<Vec<u8>, QwenTrainingError> {
        let entries = self.collect_moment_entries(plan)?;
        Ok(encode_adamw_state_safetensors(self.step, &entries)?)
    }

    /// Serialize F32 AdamW moments together with lossless F32 master LoRA parameters
    /// (`master.<key>`) into deterministic `optimizer_state.safetensors` bytes so resuming from
    /// a `BF16` PEFT serving export preserves exact F32 master precision.
    pub fn to_safetensors_bytes_with_master_params<P: Copy, G>(
        &self,
        plan: &QwenLoraTargetPlan<P, G>,
        params: &QwenLoraParams,
    ) -> Result<Vec<u8>, QwenTrainingError> {
        plan.validate_params(params)?;
        let entries = self.collect_moment_entries(plan)?;
        let mut master_params = BTreeMap::new();
        for entry in plan.entries() {
            for key in [&entry.lora_a_key, &entry.lora_b_key] {
                let p_arr = params
                    .get(key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing LoRA master parameter `{key}`"),
                    })?;
                let p_c = contiguous(&p_arr.as_dtype(Dtype::Float32)?)?;
                MlxExecPolicy::new()
                    .materialize(&p_c)
                    .map_err(Error::from)?;
                master_params.insert(key.to_string(), p_c.as_slice::<f32>().to_vec());
            }
        }
        Ok(encode_adamw_state_with_master_params_safetensors(
            self.step,
            &entries,
            Some(&master_params),
        )?)
    }

    fn collect_moment_entries<P: Copy, G>(
        &self,
        plan: &QwenLoraTargetPlan<P, G>,
    ) -> Result<Vec<AdamWMomentEntry>, QwenTrainingError> {
        let mut entries = Vec::with_capacity(plan.entries().len() * 2);
        for entry in plan.entries() {
            for (key, shape) in [
                (
                    &entry.lora_a_key,
                    vec![entry.packed_rank, entry.in_features],
                ),
                (
                    &entry.lora_b_key,
                    vec![entry.out_features, entry.packed_rank],
                ),
            ] {
                let m_arr = self
                    .m
                    .get(key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing AdamW first moment for `{key}`"),
                    })?;
                let v_arr = self
                    .v
                    .get(key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing AdamW second moment for `{key}`"),
                    })?;
                let m_c = contiguous(&m_arr.as_dtype(Dtype::Float32)?)?;
                let v_c = contiguous(&v_arr.as_dtype(Dtype::Float32)?)?;
                MlxExecPolicy::new()
                    .materialize_all([&m_c, &v_c])
                    .map_err(Error::from)?;
                entries.push(AdamWMomentEntry {
                    param_key: key.to_string(),
                    shape,
                    m: m_c.as_slice::<f32>().to_vec(),
                    v: v_c.as_slice::<f32>().to_vec(),
                });
            }
        }
        Ok(entries)
    }

    /// Fail-closed restore of AdamW moments from `optimizer_state.safetensors` bytes.
    pub fn from_safetensors_bytes<P: Copy, G>(
        plan: &QwenLoraTargetPlan<P, G>,
        spec: OptimizerSpec,
        bytes: &[u8],
        expected_step: u32,
    ) -> Result<Self, QwenTrainingError> {
        let (opt, _) =
            Self::from_safetensors_bytes_with_master_params(plan, spec, bytes, expected_step)?;
        Ok(opt)
    }

    /// Fail-closed restore of AdamW moments and optional lossless F32 master LoRA parameters
    /// (`master.<key>`) from `optimizer_state.safetensors` bytes.
    pub fn from_safetensors_bytes_with_master_params<P: Copy, G>(
        plan: &QwenLoraTargetPlan<P, G>,
        spec: OptimizerSpec,
        bytes: &[u8],
        expected_step: u32,
    ) -> Result<(Self, Option<MasterParamMap>), QwenTrainingError> {
        spec.validate()?;
        let mut expected_shapes = BTreeMap::new();
        for entry in plan.entries() {
            expected_shapes.insert(
                entry.lora_a_key.to_string(),
                vec![entry.packed_rank, entry.in_features],
            );
            expected_shapes.insert(
                entry.lora_b_key.to_string(),
                vec![entry.out_features, entry.packed_rank],
            );
        }
        let decoded = decode_adamw_state_safetensors(bytes, &expected_shapes, Some(expected_step))?;
        let mut m = HashMap::with_capacity(plan.entries().len() * 2);
        let mut v = HashMap::with_capacity(plan.entries().len() * 2);
        for entry in plan.entries() {
            for (key, shape) in [
                (&entry.lora_a_key, entry.lora_a_shape()),
                (&entry.lora_b_key, entry.lora_b_shape()),
            ] {
                let moment = decoded.moments.get(key.as_ref()).ok_or_else(|| {
                    QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                        path: RESUME_OPTIMIZER_FILENAME.to_string(),
                        reason: format!("missing decoded AdamW moment for `{key}`"),
                    })
                })?;
                m.insert(Rc::clone(key), Array::from_slice(&moment.m, &shape));
                v.insert(Rc::clone(key), Array::from_slice(&moment.v, &shape));
            }
        }
        MlxExecPolicy::new()
            .materialize_all(m.values().chain(v.values()))
            .map_err(Error::from)?;
        Ok((
            Self {
                spec,
                step: decoded.optimizer_step,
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
/// Always validates `peft_dir` against `plan`. When `master.<key>` F32 tensors are persisted in
/// `optimizer_state.safetensors`, verifies that rounding each master tensor to the serving PEFT
/// tensor's dtype matches `adapter_model.safetensors` and restores the exact lossless F32 master
/// values into `params`. When `master.<key>` is absent (legacy moment-only checkpoint), fails
/// closed unless every serving PEFT tensor is already lossless `F32`.
pub(super) fn restore_lora_params_and_optimizer_from_resume(
    session: &impl super::NativeSession,
    spec: OptimizerSpec,
    peft_dir: &Path,
    opt_path: &Path,
    opt_bytes: &[u8],
    bundle: &core_llm::training::ValidatedResumeBundle,
) -> Result<(QwenLoraParams, MlxAdamW), QwenTrainingError> {
    let plan = session.targets();
    verify_committed_optimizer_bytes(bundle, opt_path, opt_bytes)?;
    let expected_step = bundle.state.optimizer_step;
    let mut params = session.resume_params(peft_dir, &bundle.state.adapter_digest)?;
    let (optimizer, master_params) =
        MlxAdamW::from_safetensors_bytes_with_master_params(plan, spec, opt_bytes, expected_step)?;
    let weights_path = peft_dir.join("adapter_model.safetensors");
    let (weights_bytes, _receipt) = read_committed_peft_weights_bytes(bundle, peft_dir)?;
    let peft_header = inspect_safetensors_header_bytes(&weights_bytes).map_err(|e| {
        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
            path: weights_path.display().to_string(),
            reason: format!("failed to inspect PEFT adapter safetensors header: {e}"),
        })
    })?;

    match master_params {
        Some(master_map) => {
            for entry in plan.entries() {
                for (key, shape) in [
                    (&entry.lora_a_key, entry.lora_a_shape()),
                    (&entry.lora_b_key, entry.lora_b_shape()),
                ] {
                    let peft_meta = peft_header.tensors.get(key.as_ref()).ok_or_else(|| {
                        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                            path: weights_path.display().to_string(),
                            reason: format!("missing PEFT tensor `{key}` in header"),
                        })
                    })?;
                    let master_vals = master_map.get(key.as_ref()).ok_or_else(|| {
                        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                            path: opt_path.display().to_string(),
                            reason: format!("missing decoded F32 master parameter `{key}`"),
                        })
                    })?;
                    let peft_vals = params[key].as_slice::<f32>();
                    verify_master_matches_peft_values(
                        key.as_ref(),
                        master_vals,
                        peft_vals,
                        peft_meta.dtype,
                    )?;
                    params.insert(Rc::clone(key), Array::from_slice(master_vals, &shape));
                }
            }
            MlxExecPolicy::new()
                .materialize_all(params.values())
                .map_err(Error::from)?;
            plan.validate_params(&params)?;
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

    Ok((params, optimizer))
}

/// Load and strictly validate master F32 LoRA parameters from a pure PEFT 0.22 adapter directory
/// (`adapter_config.json` + `adapter_model.safetensors`).
pub fn load_lora_params_from_peft_dir(
    plan: &QwenLoraTargetPlan,
    peft_dir: &Path,
) -> Result<QwenLoraParams, QwenTrainingError> {
    load_lora_params_from_peft_dir_with_digest(plan, peft_dir, None)
}

pub(super) fn load_lora_params_from_peft_dir_with_digest(
    plan: &QwenLoraTargetPlan,
    peft_dir: &Path,
    expected_digest: Option<&str>,
) -> Result<QwenLoraParams, QwenTrainingError> {
    let dummy_base_sha = "0".repeat(64);
    let validated = validate_qwen_peft_dir_for_geometry(peft_dir, &plan.geometry, &dummy_base_sha)
        .map_err(|e| {
            QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                path: peft_dir.display().to_string(),
                reason: format!("PEFT adapter directory validation failed: {e}"),
            })
        })?;
    if let Some(expected) = expected_digest {
        if validated.identity.adapter_digest != expected {
            return Err(TrainingContractError::ConflictingAdapterDigest {
                expected: expected.to_string(),
                found: validated.identity.adapter_digest.clone(),
            }
            .into());
        }
    }
    let _verified = read_verified_adapter_weights_bytes(&validated).map_err(|e| {
        QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
            path: peft_dir.display().to_string(),
            reason: format!("PEFT adapter changed after validation: {e}"),
        })
    })?;
    load_validated_params(
        plan,
        &validated,
        core_llm::adapter::QwenLoraProjection::peft_suffix,
    )
}

pub(super) fn load_validated_params<P: Copy + Ord, G>(
    plan: &QwenLoraTargetPlan<P, G>,
    validated: &core_llm::adapter::ValidatedLlmAdapter<G, P>,
    suffix: fn(P) -> &'static str,
) -> Result<QwenLoraParams, QwenTrainingError> {
    let weights_path = &validated.weights_path;
    let peft_dir = weights_path.parent().unwrap_or(weights_path);
    if validated.identity.use_rslora != plan.use_rslora {
        return Err(QwenTrainingError::Contract(
            TrainingContractError::CorruptCheckpoint {
                path: peft_dir.display().to_string(),
                reason: format!(
                    "PEFT adapter use_rslora={} disagrees with training plan use_rslora={}",
                    validated.identity.use_rslora, plan.use_rslora
                ),
            },
        ));
    }
    if validated.projections.len() != plan.entries().len() {
        return Err(QwenTrainingError::Contract(
            TrainingContractError::CorruptCheckpoint {
                path: peft_dir.display().to_string(),
                reason: format!(
                    "PEFT adapter defines {} projections, expected {}",
                    validated.projections.len(),
                    plan.entries().len()
                ),
            },
        ));
    }
    let expected_by_key: BTreeMap<(usize, P), _> = plan
        .entries()
        .iter()
        .map(|entry| ((entry.layer, entry.projection), entry))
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
                        suffix(proj.projection)
                    ),
                },
            ));
        }
        let Some(expected) = expected_by_key.get(&(proj.layer, proj.projection)) else {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint {
                    path: peft_dir.display().to_string(),
                    reason: format!(
                        "unexpected PEFT target layer {} `{}` not in training plan",
                        proj.layer,
                        suffix(proj.projection)
                    ),
                },
            ));
        };
        if proj.rank != expected.rank
            || (proj.lora_alpha - expected.alpha).abs() > 1e-9
            || (proj.scale - expected.scale_f64).abs() > 1e-9
            || proj.lora_a_key != expected.lora_a_key.as_ref()
            || proj.lora_b_key != expected.lora_b_key.as_ref()
        {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint {
                    path: peft_dir.display().to_string(),
                    reason: format!(
                        "PEFT target layer {} `{}` disagrees with training plan \
                         (rank={} vs {}, lora_alpha={} vs {}, scale={} vs {}, keys=({}, {}) vs ({}, {}))",
                        proj.layer,
                        suffix(proj.projection),
                        proj.rank,
                        expected.rank,
                        proj.lora_alpha,
                        expected.alpha,
                        proj.scale,
                        expected.scale_f64,
                        proj.lora_a_key,
                        proj.lora_b_key,
                        expected.lora_a_key,
                        expected.lora_b_key,
                    ),
                },
            ));
        }
    }

    let raw_tensors = Array::load_safetensors(weights_path).map_err(|e| {
        QwenTrainingError::Contract(TrainingContractError::Io {
            path: weights_path.display().to_string(),
            reason: e.to_string(),
        })
    })?;
    let expected_keys = plan.entries().len() * 2;
    if raw_tensors.len() != expected_keys {
        return Err(QwenTrainingError::Contract(
            TrainingContractError::CorruptCheckpoint {
                path: weights_path.display().to_string(),
                reason: format!(
                    "adapter_model.safetensors has {} tensors, expected {expected_keys}",
                    raw_tensors.len()
                ),
            },
        ));
    }

    let mut params = HashMap::with_capacity(expected_keys);
    for entry in plan.entries() {
        for (key, expected_shape) in [
            (&entry.lora_a_key, entry.lora_a_shape()),
            (&entry.lora_b_key, entry.lora_b_shape()),
        ] {
            let raw = raw_tensors.get(key.as_ref()).ok_or_else(|| {
                QwenTrainingError::Contract(TrainingContractError::CorruptCheckpoint {
                    path: weights_path.display().to_string(),
                    reason: format!("missing LoRA tensor `{key}` in adapter_model.safetensors"),
                })
            })?;
            if raw.shape() != expected_shape {
                return Err(QwenTrainingError::Contract(
                    TrainingContractError::CorruptCheckpoint {
                        path: weights_path.display().to_string(),
                        reason: format!(
                            "LoRA tensor `{key}` shape {:?} disagrees with expected {expected_shape:?}",
                            raw.shape()
                        ),
                    },
                ));
            }
            let f32_arr = contiguous(&raw.as_dtype(Dtype::Float32)?)?;
            params.insert(Rc::clone(key), f32_arr);
        }
    }

    MlxExecPolicy::new()
        .materialize_all(params.values())
        .map_err(Error::from)?;
    for (key, arr) in &params {
        if arr.as_slice::<f32>().iter().any(|v| !v.is_finite()) {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::CorruptCheckpoint {
                    path: weights_path.display().to_string(),
                    reason: format!("LoRA tensor `{key}` contains non-finite value"),
                },
            ));
        }
    }
    plan.validate_params(&params)?;
    Ok(params)
}

/// Admit memory pre-load, load a bf16 Qwen4 or Qwen3.8 snapshot (skipping disk-backed n-gram
/// tables, vision tower, and MTP head), and execute a native masked supervised LoRA job on MLX.
///
/// Cooperative cancellation before the first PEFT + resume checkpoint is committed leaves no
/// partial or cancelled resume bundle on disk and returns
/// `SupervisedJobStatus::Cancelled { last_committed_step: 0, cancelled_resume_dir: None }`.
pub fn run_supervised_lora_job_from_snapshot(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    diff_options: QwenDifferentiableOptions,
    available_memory_bytes: u64,
) -> Result<SupervisedJobReport, QwenTrainingError> {
    options.validate()?;
    let _plan_check = SupervisedJobPlan::build(job, dataset)?;

    // Enforce pre-load bf16 and resource bounds BEFORE opening weight payloads.
    let breakdown = admit_qwen_training_before_load(
        snapshot_dir,
        job,
        1,
        job.max_seq_len,
        available_memory_bytes,
    )?;

    let cfg_path = snapshot_dir.join("config.json");
    let cfg_bytes = fs::read(&cfg_path).map_err(|e| {
        QwenTrainingError::Backend(Error::Config(format!(
            "failed to read `{}`: {e}",
            cfg_path.display()
        )))
    })?;
    let cfg_val: Value = serde_json::from_slice(&cfg_bytes).map_err(|e| {
        QwenTrainingError::Backend(Error::Config(format!(
            "failed to parse `{}`: {e}",
            cfg_path.display()
        )))
    })?;

    let model = with_compute_dtype(
        Dtype::Bfloat16,
        || -> Result<Qwen35Model, QwenTrainingError> {
            let mut weights =
                Weights::from_lookup_dir_without(snapshot_dir, is_non_decoder_tensor)?;
            let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
                "model.language_model"
            } else {
                "model"
            };
            let cfg = Qwen35Config::from_json(&cfg_val)?;
            let model = Qwen35Model::build_lazy(&weights, prefix, cfg, None)?;
            let groups = model.param_groups();
            weights.materialize_groups(&groups)?;
            Ok(model)
        },
    )?;

    mlx_rs::memory::clear_cache();
    mlx_rs::memory::reset_peak_memory();

    run_supervised_lora_job_on_model_inner(
        &model,
        job,
        dataset,
        options,
        diff_options,
        true,
        breakdown.total_required_bytes,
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
/// without mutating frozen base weights.
///
/// Cooperative cancellation before the first PEFT + resume checkpoint is committed leaves no
/// partial or cancelled resume bundle on disk and returns
/// `SupervisedJobStatus::Cancelled { last_committed_step: 0, cancelled_resume_dir: None }`.
pub fn run_supervised_lora_job_on_model(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
) -> Result<SupervisedJobReport, QwenTrainingError> {
    if !enforce_bf16_base && !job.base.proof_base {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "enforce_bf16_base=false is only permitted when job.base.proof_base=true"
                .to_string(),
        });
    }
    run_supervised_lora_job_on_model_inner(
        model,
        job,
        dataset,
        options,
        diff_options,
        enforce_bf16_base,
        0,
    )
}

fn run_supervised_lora_job_on_model_inner(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
    memory_estimate_device_bytes: u64,
) -> Result<SupervisedJobReport, QwenTrainingError> {
    run_supervised_lora_job_on_model_with_hook(
        model,
        job,
        dataset,
        options,
        diff_options,
        enforce_bf16_base,
        memory_estimate_device_bytes,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_supervised_lora_job_on_model_with_hook(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    options: &SupervisedJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
    memory_estimate_device_bytes: u64,
    on_microbatch_complete: Option<&mut dyn FnMut(u32, usize)>,
) -> Result<SupervisedJobReport, QwenTrainingError> {
    options.validate()?;
    let job_plan = SupervisedJobPlan::build(job, dataset)?;

    let session = QwenTrainingSession::new_inner(model, job, diff_options, enforce_bf16_base)?;
    run_session(
        &session,
        job,
        job_plan,
        options,
        memory_estimate_device_bytes,
        on_microbatch_complete,
    )
}

fn finish_status(
    options: &SupervisedJobOptions,
    job: &NativeTrainingJobSpec,
    stopped: bool,
    last_committed: Option<&LastCommittedSnapshot>,
) -> Result<SupervisedJobStatus, QwenTrainingError> {
    // Glimmer also observes a stop raised while publishing the terminal step.
    // Existing Qwen jobs retain their pre-update cancellation boundaries.
    if stopped
        || (job.base.family == super::TrainingBaseFamily::Glimmer && options.cancel.is_cancelled())
    {
        Ok(SupervisedJobStatus::Cancelled {
            last_committed_step: last_committed.map_or(0, |snap| snap.step),
            cancelled_resume_dir: record_cancelled_marker(options, job, last_committed)?,
        })
    } else {
        Ok(SupervisedJobStatus::Completed)
    }
}

pub(super) fn run_session(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    job_plan: SupervisedJobPlan,
    options: &SupervisedJobOptions,
    memory_estimate_device_bytes: u64,
    on_microbatch_complete: Option<&mut dyn FnMut(u32, usize)>,
) -> Result<SupervisedJobReport, QwenTrainingError> {
    run_session_impl(
        session,
        job,
        job_plan,
        options,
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
pub(super) fn run_session_for_audit(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    job_plan: SupervisedJobPlan,
    options: &SupervisedJobOptions,
    initial_adapter: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    on_step_grads: &mut dyn FnMut(u32, &BTreeMap<String, Vec<f32>>),
) -> Result<SupervisedJobReport, QwenTrainingError> {
    run_session_impl(
        session,
        job,
        job_plan,
        options,
        0,
        None,
        Some(initial_adapter),
        Some(on_step_grads),
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_session_impl(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    job_plan: SupervisedJobPlan,
    options: &SupervisedJobOptions,
    memory_estimate_device_bytes: u64,
    mut on_microbatch_complete: Option<&mut dyn FnMut(u32, usize)>,
    #[cfg(test)] initial_adapter: Option<&BTreeMap<String, (Vec<usize>, Vec<f32>)>>,
    #[cfg(test)] mut on_step_grads: Option<&mut dyn FnMut(u32, &BTreeMap<String, Vec<f32>>)>,
) -> Result<SupervisedJobReport, QwenTrainingError> {
    let frozen_base_digest_before = session.digest()?;

    // Fresh initialization OR strictly validated committed resume.
    let (mut params, mut optimizer, mut rng, start_step, mut total_tokens, mut last_committed) =
        if let Some(src) = &options.resume_from {
            let bundle = read_and_validate_resume(&src.resume_dir, job)?;
            let peft_receipt = verify_resume_peft_binding(&src.peft_dir, &bundle)?;
            validate_supervised_resume_invariants(&bundle, job)?;
            let opt_path = src.resume_dir.join(RESUME_OPTIMIZER_FILENAME);
            let opt_bytes = read_committed_optimizer_bytes(&bundle)?;
            let optimizer_state_sha256 = sha256_bytes_hex(&opt_bytes);
            let (params, optimizer) = restore_lora_params_and_optimizer_from_resume(
                session,
                job.optimizer.clone(),
                &src.peft_dir,
                &opt_path,
                &opt_bytes,
                &bundle,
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
            (
                params,
                optimizer,
                rng,
                bundle.state.step,
                bundle.state.metrics.tokens_processed,
                Some(committed),
            )
        } else {
            #[cfg_attr(not(test), allow(unused_mut))]
            let mut params = session.targets().init_params(Dtype::Float32)?;
            #[cfg(test)]
            if let Some(init_map) = initial_adapter {
                for (k, arr) in params.iter_mut() {
                    let (shape, vals) = init_map.get(k.as_ref()).ok_or_else(|| {
                        QwenTrainingError::InvalidBatch {
                            reason: format!("missing audit initial_adapter key `{k}`"),
                        }
                    })?;
                    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    *arr = Array::from_slice(vals, &shape_i32);
                }
                MlxExecPolicy::new()
                    .materialize_all(params.values())
                    .map_err(Error::from)?;
            }
            let optimizer = MlxAdamW::new(session.targets(), job.optimizer.clone())?;
            let rng = TrainingRngCursor::new(job.seed);
            (params, optimizer, rng, 0u32, 0u64, None)
        };

    let peft_export_config = PeftExportConfig {
        base_family: job.base.family,
        base_model_name_or_path: job.base.repo_id.clone(),
        base_revision: Some(job.base.revision.clone()),
        lora: job.lora.clone(),
    };

    let grad_accum_steps = job.optimizer.grad_accum_steps as usize;
    let inv_accum_arr = Array::from_f32(1.0f32 / (grad_accum_steps as f32));
    let mut step_records = Vec::with_capacity((job.max_steps - start_step) as usize);
    let mut stopped = false;

    for step_idx in start_step..job.max_steps {
        if options.cancel.is_cancelled() {
            stopped = true;
            break;
        }

        let selected_indices = rng.select_indices(job_plan.sequences.len(), grad_accum_steps);

        let mut accum_grads: Option<QwenLoraParams> = None;
        let mut loss_sum = 0.0f64;
        let mut step_tokens = 0u64;

        for (micro_idx, &seq_idx) in selected_indices.iter().enumerate() {
            if options.cancel.is_cancelled() {
                stopped = true;
                break;
            }
            let seq = &job_plan.sequences[seq_idx];
            let batch = sequence_to_mlx_batch(seq)?;
            let Some(micro) =
                super::completed_work(session.microbatch(&batch, &params), &options.cancel)?
            else {
                stopped = true;
                break;
            };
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

            match &mut accum_grads {
                None => {
                    let mut first = HashMap::with_capacity(micro.grads.len());
                    for (k, g) in micro.grads {
                        let g_f32 = g.as_dtype(Dtype::Float32)?;
                        let scaled = if grad_accum_steps > 1 {
                            multiply(&g_f32, &inv_accum_arr)?
                        } else {
                            g_f32
                        };
                        first.insert(k, scaled);
                    }
                    MlxExecPolicy::new()
                        .materialize_all(first.values())
                        .map_err(Error::from)?;
                    accum_grads = Some(first);
                }
                Some(acc) => {
                    for (k, g) in micro.grads {
                        let g_f32 = g.as_dtype(Dtype::Float32)?;
                        let scaled = multiply(&g_f32, &inv_accum_arr)?;
                        let prev = acc.get(&k).ok_or_else(|| QwenTrainingError::InvalidBatch {
                            reason: format!("missing accumulated gradient key `{k}`"),
                        })?;
                        acc.insert(k, add(prev, &scaled)?);
                    }
                    MlxExecPolicy::new()
                        .materialize_all(acc.values())
                        .map_err(Error::from)?;
                }
            }
            if let Some(hook) = on_microbatch_complete.as_deref_mut() {
                hook(step_idx + 1, micro_idx);
            }
        }

        if stopped || options.cancel.is_cancelled() {
            stopped = true;
            break;
        }

        let grads = accum_grads.ok_or_else(|| QwenTrainingError::InvalidBatch {
            reason: "grad_accum_steps produced zero accumulated gradients".to_string(),
        })?;
        let completed_step = step_idx + 1;
        let should_commit = (options.checkpoint_every_steps > 0
            && completed_step % options.checkpoint_every_steps == 0)
            || completed_step == job.max_steps;
        if job.base.family == super::TrainingBaseFamily::Glimmer && should_commit {
            let (peft, resume) = checkpoint_artifact_dirs(
                &options.peft_output_dir,
                &options.resume_output_dir,
                completed_step,
                job.max_steps,
            )?;
            core_llm::training::ensure_new_checkpoint_dirs(&peft, &resume)?;
            if options.cancel.is_cancelled() {
                stopped = true;
                break;
            }
        }
        #[cfg(test)]
        if let Some(hook) = on_step_grads.as_deref_mut() {
            let mut host_grads = BTreeMap::new();
            for (k, g) in &grads {
                let gf = contiguous(&g.as_dtype(Dtype::Float32)?)?;
                MlxExecPolicy::new().materialize(&gf).map_err(Error::from)?;
                host_grads.insert(k.to_string(), gf.as_slice::<f32>().to_vec());
            }
            hook(completed_step, &host_grads);
        }
        // A stop arriving during the update must see the completed PEFT and
        // resume pair. Do not poll between optimizer mutation and publication.
        let opt_out = optimizer.apply_step(session.targets(), &mut params, &grads)?;
        drop(grads);
        mlx_rs::memory::clear_cache();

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

        if should_commit {
            let (peft_dir, resume_dir) = checkpoint_artifact_dirs(
                &options.peft_output_dir,
                &options.resume_output_dir,
                completed_step,
                job.max_steps,
            )?;
            let glimmer = job.base.family == super::TrainingBaseFamily::Glimmer;
            if glimmer {
                core_llm::training::ensure_new_checkpoint_dirs(&peft_dir, &resume_dir)?;
            }
            let mut payloads = session
                .targets()
                .export_peft_payloads(&params, options.export_dtype)?;
            let already_written = if glimmer {
                None
            } else {
                let receipt = session.write_adapter(&peft_dir, &peft_export_config, &payloads)?;
                payloads.clear();
                mlx_rs::memory::clear_cache();
                Some(receipt)
            };
            let opt_bytes =
                optimizer.to_safetensors_bytes_with_master_params(session.targets(), &params)?;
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
            let (peft_receipt, resume_receipt) = if let Some(peft) = already_written {
                let resume = write_committed_resume(&resume_dir, job, &peft, &resume_input)?;
                (peft, resume)
            } else {
                super::glimmer::publish_pair(
                    &peft_dir,
                    &resume_dir,
                    || session.write_adapter(&peft_dir, &peft_export_config, &payloads),
                    |peft| {
                        Ok(write_committed_resume(
                            &resume_dir,
                            job,
                            peft,
                            &resume_input,
                        )?)
                    },
                )?
            };
            drop(payloads);
            drop(resume_input);
            mlx_rs::memory::clear_cache();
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

    let status = finish_status(options, job, stopped, last_committed.as_ref())?;
    let frozen_base_digest_after = session.digest()?;
    if frozen_base_digest_after != frozen_base_digest_before {
        return Err(QwenTrainingError::Unsupported {
            reason: format!(
                "frozen base weights mutated during supervised LoRA job: before={frozen_base_digest_before}, after={frozen_base_digest_after}"
            ),
        });
    }

    let peak_memory_bytes = Some(mlx_rs::memory::get_peak_memory() as u64);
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

pub(super) fn compute_frozen_base_digest(
    session: &QwenTrainingSession<'_>,
    model: &Qwen35Model,
) -> Result<String, QwenTrainingError> {
    if model.cfg.num_layers <= FULL_DIGEST_MAX_LAYERS {
        session.frozen_base_digest()
    } else {
        session.frozen_base_digest_sampled(SAMPLED_DIGEST_ELEMS_PER_END)
    }
}

pub(super) fn sequence_to_mlx_batch(
    seq: &ValidatedSupervisedSequence,
) -> Result<QwenTrainingBatch, QwenTrainingError> {
    let mut tokens = Vec::with_capacity(seq.token_ids.len());
    for &id in &seq.token_ids {
        let id_i32 = i32::try_from(id).map_err(|_| QwenTrainingError::InvalidBatch {
            reason: format!(
                "token_id {id} overflows i32 in example `{}`",
                seq.example_id
            ),
        })?;
        tokens.push(id_i32);
    }
    let target_mask: Vec<bool> = seq.loss_mask[1..].iter().map(|&flag| flag != 0).collect();
    QwenTrainingBatch::from_causal_sequence(&tokens, &target_mask)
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
) -> Result<Option<std::path::PathBuf>, QwenTrainingError> {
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
        inspect_safetensors_header, LlmAdapterSpec, QwenAdapterGeometry, QwenLayerKind,
        SafetensorsDType,
    };
    use core_llm::training::{
        sha256_file_hex, write_cancelled_resume, CheckpointStatus, DataPermissionBinding,
        DatasetSplitKind, LoraTrainingSpec, ResumeSource, ResumeState, SupervisedExample,
        TaskIdentity, TemplateIdentity, TrainingBaseFamily, TrainingBaseSpec, TrainingCancelFlag,
        TrainingDestinationKind, TrainingObjectiveKind, NATIVE_TRAINING_JOB_SCHEMA_VERSION,
        QWEN38_OFFICIAL_BASE_CONFIG_SHA256, QWEN4_OFFICIAL_BASE_CONFIG_SHA256,
        RESUME_STATE_FILENAME, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };
    use core_llm::{LoadSpec, Message, Sampling, TextLlm, TextLlmRequest};

    use crate::provider::LlamaProvider;

    fn hex_sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn tiny_geometry() -> QwenAdapterGeometry {
        QwenAdapterGeometry {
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
        }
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
        LoraTrainingSpec {
            rank,
            alpha,
            use_rslora: false,
            target_modules: vec![
                "self_attn.q_proj".to_string(),
                "self_attn.k_proj".to_string(),
                "self_attn.v_proj".to_string(),
                "self_attn.o_proj".to_string(),
                "linear_attn.in_proj_qkv".to_string(),
                "linear_attn.in_proj_z".to_string(),
                "linear_attn.in_proj_a".to_string(),
                "linear_attn.in_proj_b".to_string(),
                "linear_attn.out_proj".to_string(),
                "mlp.shared_expert.gate_proj".to_string(),
                "mlp.shared_expert.up_proj".to_string(),
                "mlp.shared_expert.down_proj".to_string(),
            ],
            target_parameters: vec![
                "mlp.experts.gate_up_proj".to_string(),
                "mlp.experts.down_proj".to_string(),
            ],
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
            target_modules: vec![
                "q_proj".to_string(),
                "k_proj".to_string(),
                "v_proj".to_string(),
                "o_proj".to_string(),
                "in_proj_qkv".to_string(),
                "in_proj_z".to_string(),
                "in_proj_a".to_string(),
                "in_proj_b".to_string(),
                "out_proj".to_string(),
                "gate_proj".to_string(),
                "up_proj".to_string(),
                "down_proj".to_string(),
            ],
            target_parameters: vec![],
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 7297,
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Normal CI unit tests (ZERO learned forward/backward/training/generation compute!)
    // ---------------------------------------------------------------------------------------------

    #[test]
    fn glimmer_supervised_stop_during_final_commit_reports_exact_snapshot() {
        use super::super::tests::{glimmer_boundary_commit, verify_glimmer_boundary_marker};
        let dir = tempfile::tempdir().unwrap();
        let mut job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/supervised_job.json"
        ))
        .unwrap();
        job.max_steps = 1;
        let options = SupervisedJobOptions {
            peft_output_dir: dir.path().join("peft"),
            resume_output_dir: dir.path().join("resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        };
        assert_eq!(
            finish_status(&options, &job, false, None).unwrap(),
            SupervisedJobStatus::Completed
        );
        let (peft_receipt, resume_receipt, input) =
            glimmer_boundary_commit(&job, dir.path(), &options.cancel);
        let snapshot = LastCommittedSnapshot {
            step: input.step,
            optimizer_step: input.optimizer_step,
            peft_receipt,
            resume_receipt,

            rng_state: input.rng_state,
            metrics: input.metrics,
            optimizer_state_sha256: sha256_bytes_hex(&input.optimizer_state_safetensors),
        };
        let SupervisedJobStatus::Cancelled {
            last_committed_step: 1,
            cancelled_resume_dir: Some(marker),
        } = finish_status(&options, &job, false, Some(&snapshot)).unwrap()
        else {
            panic!("stop must report the just-published snapshot")
        };
        verify_glimmer_boundary_marker(&marker, &job, &snapshot.resume_receipt);
        assert_eq!(
            finish_status(&options, &job, true, None).unwrap(),
            SupervisedJobStatus::Cancelled {
                last_committed_step: 0,
                cancelled_resume_dir: None,
            }
        );
    }

    #[test]
    fn mlx_adamw_matches_analytical_f64_parity_and_gradient_clipping() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            let geom = tiny_geometry();
            let lora = LoraTrainingSpec {
                rank: 2,
                alpha: 4.0,
                use_rslora: false,
                target_modules: vec!["o_proj".to_string()],
                target_parameters: vec![],
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 123,
            };
            let plan =
                QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &lora, &geom).unwrap();
            let spec = OptimizerSpec {
                lr: 1e-2,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1e-8,
                weight_decay: 0.05,
                max_grad_norm: 0.5,
                grad_accum_steps: 1,
            };
            let entry = &plan.entries()[0];

            let mut params = HashMap::new();
            let p_a_init: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.2).collect();
            let p_b_init: Vec<f32> = (0..8).map(|i| (i as f32 - 2.0) * -0.15).collect();
            params.insert(
                Rc::clone(&entry.lora_a_key),
                Array::from_slice(&p_a_init, &entry.lora_a_shape()),
            );
            params.insert(
                Rc::clone(&entry.lora_b_key),
                Array::from_slice(&p_b_init, &entry.lora_b_shape()),
            );

            let mut opt = MlxAdamW::new(&plan, spec.clone()).unwrap();
            let mut ref_p = [
                p_a_init.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                p_b_init.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            ];
            let mut ref_m = [vec![0.0f64; 8], vec![0.0f64; 8]];
            let mut ref_v = [vec![0.0f64; 8], vec![0.0f64; 8]];

            for step in 1..=4i32 {
                // Step 1 & 3 intentionally exceed max_grad_norm=0.5 to test clipping; step 2 & 4 stay below.
                let scale = if step % 2 == 1 { 2.0f32 } else { 0.05f32 };
                let g_a: Vec<f32> = (0..8)
                    .map(|i| ((i as f32 + step as f32) * 0.13 - 0.3) * scale)
                    .collect();
                let g_b: Vec<f32> = (0..8)
                    .map(|i| ((i as f32 - step as f32) * -0.11 + 0.2) * scale)
                    .collect();
                let mut grads = HashMap::new();
                grads.insert(
                    Rc::clone(&entry.lora_a_key),
                    Array::from_slice(&g_a, &entry.lora_a_shape()),
                );
                grads.insert(
                    Rc::clone(&entry.lora_b_key),
                    Array::from_slice(&g_b, &entry.lora_b_shape()),
                );

                let out = opt.apply_step(&plan, &mut params, &grads).unwrap();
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

                let got_a = contiguous(&params[&entry.lora_a_key]).unwrap();
                let got_b = contiguous(&params[&entry.lora_b_key]).unwrap();
                MlxExecPolicy::new()
                    .materialize_all([&got_a, &got_b])
                    .unwrap();
                for (i, &v) in got_a.as_slice::<f32>().iter().enumerate() {
                    assert!(
                        (f64::from(v) - ref_p[0][i]).abs() < 1e-5,
                        "step {step} A[{i}]: got={v} ref={}",
                        ref_p[0][i]
                    );
                }
                for (i, &v) in got_b.as_slice::<f32>().iter().enumerate() {
                    assert!(
                        (f64::from(v) - ref_p[1][i]).abs() < 1e-5,
                        "step {step} B[{i}]: got={v} ref={}",
                        ref_p[1][i]
                    );
                }
            }
        });
    }

    #[test]
    fn mlx_adamw_safetensors_roundtrip_and_refusals() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            let geom = tiny_geometry();
            let lora = LoraTrainingSpec {
                rank: 2,
                alpha: 4.0,
                use_rslora: false,
                target_modules: vec!["o_proj".to_string()],
                target_parameters: vec![],
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 7,
            };
            let plan =
                QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &lora, &geom).unwrap();
            let spec = sample_optimizer();
            let mut params = plan.init_params(Dtype::Float32).unwrap();
            let mut grads = plan.init_params(Dtype::Float32).unwrap();
            let mut opt = MlxAdamW::new(&plan, spec.clone()).unwrap();
            opt.apply_step(&plan, &mut params, &grads).unwrap();

            let bytes = opt.to_safetensors_bytes(&plan).unwrap();
            let mut restored =
                MlxAdamW::from_safetensors_bytes(&plan, spec.clone(), &bytes, 1).unwrap();
            assert_eq!(restored.step_count(), 1);

            // Wrong expected step is refused.
            assert!(MlxAdamW::from_safetensors_bytes(&plan, spec.clone(), &bytes, 2).is_err());

            // Step 2 from original vs restored produces identical parameters.
            let mut params_restored: QwenLoraParams = params
                .iter()
                .map(|(k, v)| (Rc::clone(k), v.clone()))
                .collect();
            let entry = &plan.entries()[0];
            grads.insert(
                Rc::clone(&entry.lora_b_key),
                Array::from_slice(&[0.25f32; 8], &entry.lora_b_shape()),
            );
            opt.apply_step(&plan, &mut params, &grads).unwrap();
            restored
                .apply_step(&plan, &mut params_restored, &grads)
                .unwrap();
            for key in [&entry.lora_a_key, &entry.lora_b_key] {
                let a = contiguous(&params[key]).unwrap();
                let b = contiguous(&params_restored[key]).unwrap();
                MlxExecPolicy::new().materialize_all([&a, &b]).unwrap();
                assert_eq!(a.as_slice::<f32>(), b.as_slice::<f32>());
            }

            // Post-update non-finite parameter state aborts atomically without advancing step.
            let step_before = opt.step_count();
            let mut bad_params = params.clone();
            bad_params.insert(
                Rc::clone(&entry.lora_a_key),
                Array::from_slice(&[f32::NAN; 8], &entry.lora_a_shape()),
            );
            assert!(matches!(
                opt.apply_step(&plan, &mut bad_params, &grads),
                Err(QwenTrainingError::InvalidBatch { .. })
            ));
            assert_eq!(opt.step_count(), step_before);
        });
    }

    #[test]
    fn mlx_supervised_resume_refuses_cancelled_partial_and_mismatched_job() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            let tmp = tempfile::tempdir().unwrap();
            let geom = tiny_geometry();
            let lora = LoraTrainingSpec {
                rank: 2,
                alpha: 4.0,
                use_rslora: false,
                target_modules: vec!["o_proj".to_string()],
                target_parameters: vec![],
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 9,
            };
            let plan =
                QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &lora, &geom).unwrap();
            let dataset = SupervisedDatasetBundle {
                schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                producer_repo: "SceneWorks/DevWorks".to_string(),
                producer_revision: "rev-1".to_string(),
                dataset_manifest_digest: hex_sha('a'),
                fixture_digest: hex_sha('b'),
                split: DatasetSplitKind::Training,
                permissions: sample_permissions(),
                examples: vec![SupervisedExample {
                    example_id: "ex-0".to_string(),
                    task: sample_task("t0"),
                    token_ids: vec![1, 2, 3, 4],
                    loss_mask: vec![0, 1, 1, 1],
                    template: sample_template(),
                }],
            };
            let job = NativeTrainingJobSpec {
                schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
                job_id: "mlx-resume-refusal-test".to_string(),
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
                dataset_digest: dataset.dataset_digest().unwrap(),
                interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                producer_revision: "rev-1".to_string(),
                optimizer: sample_optimizer(),
                grpo: None,
                seed: 42,
                max_steps: 3,
                max_seq_len: 8,
                memory_budget_bytes: 16u64 << 30,
            };

            let peft_dir = tmp.path().join("peft-step1");
            let params = plan.init_params(Dtype::Float32).unwrap();
            let payloads = plan
                .export_peft_payloads(&params, SafetensorsDType::F32)
                .unwrap();
            let peft_receipt = write_peft_adapter(
                &peft_dir,
                &PeftExportConfig {
                    base_family: TrainingBaseFamily::Qwen38Dense,
                    base_model_name_or_path: "proof/qwen38".to_string(),
                    base_revision: Some("rev-1".to_string()),
                    lora: lora.clone(),
                },
                &geom,
                &payloads,
            )
            .unwrap();
            let opt = MlxAdamW::new(&plan, job.optimizer.clone()).unwrap();
            let opt_bytes = opt.to_safetensors_bytes(&plan).unwrap();
            let opt_sha = sha256_bytes_hex(&opt_bytes);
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
                    tokens_processed: 3,
                },
                optimizer_state_safetensors: opt_bytes,
            };

            // 1. Cancelled checkpoint refused.
            let cancelled_dir = tmp.path().join("resume-cancelled");
            write_cancelled_resume(&cancelled_dir, &job, &peft_receipt, &input).unwrap();
            assert!(matches!(
                read_and_validate_resume(&cancelled_dir, &job),
                Err(TrainingContractError::NonResumableCheckpointStatus { .. })
            ));

            // 2. Partial (missing complete.json) refused.
            let partial_dir = tmp.path().join("resume-partial");
            write_committed_resume(&partial_dir, &job, &peft_receipt, &input).unwrap();
            fs::remove_file(partial_dir.join("complete.json")).unwrap();
            assert!(matches!(
                read_and_validate_resume(&partial_dir, &job),
                Err(TrainingContractError::IncompleteCheckpoint { .. })
            ));

            // 3. Mismatched job identity refused.
            let committed_dir = tmp.path().join("resume-committed");
            let committed_receipt =
                write_committed_resume(&committed_dir, &job, &peft_receipt, &input).unwrap();
            let mut other_job = job.clone();
            other_job.seed += 1;
            assert!(matches!(
                read_and_validate_resume(&committed_dir, &other_job),
                Err(TrainingContractError::ConflictingJobIdentity { .. })
            ));

            // 4. Clean PEFT loading round-trip succeeds.
            let loaded = load_lora_params_from_peft_dir(&plan, &peft_dir).unwrap();
            assert_eq!(loaded.len(), params.len());

            // 5. Flipped `use_rslora` and mismatched `lora_alpha` are rejected by PEFT loader.
            let mut rslora_spec = lora.clone();
            rslora_spec.use_rslora = true;
            let rslora_plan =
                QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &rslora_spec, &geom)
                    .unwrap();
            assert!(matches!(
                load_lora_params_from_peft_dir(&rslora_plan, &peft_dir),
                Err(QwenTrainingError::Contract(
                    TrainingContractError::CorruptCheckpoint { reason, .. }
                )) if reason.contains("use_rslora")
            ));

            let mut diff_alpha_spec = lora.clone();
            diff_alpha_spec.alpha = 8.0;
            let diff_alpha_plan = QwenLoraTargetPlan::resolve(
                TrainingBaseFamily::Qwen38Dense,
                &diff_alpha_spec,
                &geom,
            )
            .unwrap();
            assert!(matches!(
                load_lora_params_from_peft_dir(&diff_alpha_plan, &peft_dir),
                Err(QwenTrainingError::Contract(
                    TrainingContractError::CorruptCheckpoint { reason, .. }
                )) if reason.contains("lora_alpha")
            ));

            // Matching rsLoRA PEFT directory succeeds even with irrational sqrt(rank) scale.
            let rslora_peft_dir = tmp.path().join("peft-rslora");
            write_peft_adapter(
                &rslora_peft_dir,
                &PeftExportConfig {
                    base_family: TrainingBaseFamily::Qwen38Dense,
                    base_model_name_or_path: "proof/qwen38".to_string(),
                    base_revision: Some("rev-1".to_string()),
                    lora: rslora_spec,
                },
                &geom,
                &payloads,
            )
            .unwrap();
            let loaded_rslora =
                load_lora_params_from_peft_dir(&rslora_plan, &rslora_peft_dir).unwrap();
            assert_eq!(loaded_rslora.len(), params.len());

            // 6. `record_cancelled_marker`: None writes nothing; Some writes consistent snapshot
            //    and avoids directory collisions on repeated cancellation.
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
                peft_receipt: peft_receipt.clone(),
                resume_receipt: committed_receipt,
                rng_state: rng_step1.state(),
                metrics: input.metrics.clone(),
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
        });
    }

    #[test]
    fn mlx_shared_integrity_refuses_post_validation_optimizer_and_adapter_swaps() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            let tmp = tempfile::tempdir().unwrap();
            let geom = tiny_geometry();
            let lora = LoraTrainingSpec {
                rank: 2,
                alpha: 4.0,
                use_rslora: false,
                target_modules: vec!["o_proj".to_string()],
                target_parameters: vec![],
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 11,
            };
            let plan =
                QwenLoraTargetPlan::resolve(TrainingBaseFamily::Qwen38Dense, &lora, &geom).unwrap();
            let job = NativeTrainingJobSpec {
                schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
                job_id: "mlx-post-validation-swap".to_string(),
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
                dataset_digest: hex_sha('a'),
                interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                producer_revision: "rev-1".to_string(),
                optimizer: sample_optimizer(),
                grpo: None,
                seed: 42,
                max_steps: 3,
                max_seq_len: 8,
                memory_budget_bytes: 16u64 << 30,
            };

            let peft_dir = tmp.path().join("peft-step1");
            let mut params = plan.init_params(Dtype::Float32).unwrap();
            let mut grads = HashMap::new();
            for entry in plan.entries() {
                grads.insert(
                    Rc::clone(&entry.lora_a_key),
                    Array::from_slice(
                        &vec![0.25f32; entry.packed_rank * entry.in_features],
                        &entry.lora_a_shape(),
                    ),
                );
                grads.insert(
                    Rc::clone(&entry.lora_b_key),
                    Array::from_slice(
                        &vec![-0.125f32; entry.out_features * entry.packed_rank],
                        &entry.lora_b_shape(),
                    ),
                );
            }
            let mut opt = MlxAdamW::new(&plan, job.optimizer.clone()).unwrap();
            opt.apply_step(&plan, &mut params, &grads).unwrap();

            let payloads = plan
                .export_peft_payloads(&params, SafetensorsDType::BF16)
                .unwrap();
            let peft_receipt = write_peft_adapter(
                &peft_dir,
                &PeftExportConfig {
                    base_family: TrainingBaseFamily::Qwen38Dense,
                    base_model_name_or_path: "proof/qwen38".to_string(),
                    base_revision: Some("rev-1".to_string()),
                    lora: lora.clone(),
                },
                &geom,
                &payloads,
            )
            .unwrap();
            let opt_bytes = opt
                .to_safetensors_bytes_with_master_params(&plan, &params)
                .unwrap();
            let mut rng_step1 = TrainingRngCursor::new(job.seed);
            rng_step1.set_step_cursor(1);
            let resume_dir = tmp.path().join("resume-step1");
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
                    rng_state: rng_step1.state(),
                    metrics: TrainingMetricsSnapshot {
                        loss: 0.75,
                        mean_reward: None,
                        kl_divergence: None,
                        grad_norm: 0.5,
                        tokens_processed: 4,
                    },
                    optimizer_state_safetensors: opt_bytes.clone(),
                },
            )
            .unwrap();

            let bundle = read_and_validate_resume(&resume_dir, &job).unwrap();
            let mut shapes = BTreeMap::new();
            for entry in plan.entries() {
                shapes.insert(
                    entry.lora_a_key.to_string(),
                    vec![entry.packed_rank, entry.in_features],
                );
                shapes.insert(
                    entry.lora_b_key.to_string(),
                    vec![entry.out_features, entry.packed_rank],
                );
            }
            let decoded = decode_adamw_state_safetensors(&opt_bytes, &shapes, Some(1)).unwrap();
            let mut swapped_entries: Vec<AdamWMomentEntry> =
                decoded.moments.values().cloned().collect();
            swapped_entries[0].m[0] += 0.25;
            let swapped_opt_bytes = encode_adamw_state_with_master_params_safetensors(
                1,
                &swapped_entries,
                decoded.master_params.as_ref(),
            )
            .unwrap();
            assert_eq!(swapped_opt_bytes.len(), opt_bytes.len());
            assert!(matches!(
                verify_committed_optimizer_bytes(
                    &bundle,
                    &resume_dir.join(RESUME_OPTIMIZER_FILENAME),
                    &swapped_opt_bytes
                ),
                Err(TrainingContractError::CorruptCheckpoint { .. })
            ));

            // Digest-bound PEFT load succeeds on matching digest and fails on mismatched digest.
            assert!(load_lora_params_from_peft_dir_with_digest(
                &plan,
                &peft_dir,
                Some(&bundle.state.adapter_digest),
            )
            .is_ok());
            assert!(matches!(
                load_lora_params_from_peft_dir_with_digest(
                    &plan,
                    &peft_dir,
                    Some(&format!("sha256:{}", hex_sha('0'))),
                ),
                Err(QwenTrainingError::Contract(
                    TrainingContractError::ConflictingAdapterDigest { .. }
                ))
            ));

            // Post-validation PEFT swap is refused by shared committed-PEFT byte check.
            let config_path = peft_dir.join("adapter_config.json");
            let orig_cfg = fs::read(&config_path).unwrap();
            let mut swapped_cfg = orig_cfg.clone();
            swapped_cfg.push(b'\n');
            fs::write(&config_path, &swapped_cfg).unwrap();
            assert!(matches!(
                read_committed_peft_weights_bytes(&bundle, &peft_dir),
                Err(TrainingContractError::ConflictingAdapterDigest { .. })
            ));
            fs::write(&config_path, &orig_cfg).unwrap();
        });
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
        label: &str,
    ) {
        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        #[cfg(not(feature = "model-inference-proof"))]
        if family == TrainingBaseFamily::Qwen4Moe {
            // Production builds strictly pin Qwen4 serving adapter loads to the official
            // Qwen/Qwen4-35B-A3B checkpoint unless `model-inference-proof` is enabled. Verify
            // geometry/header validation + direct Qwen35Model adapter attachment here.
            let (geom, _) =
                QwenAdapterGeometry::from_config_path(&snapshot_dir.join("config.json")).unwrap();
            let validated = validate_qwen_peft_dir_for_geometry(peft_dir, &geom, &cfg_sha).unwrap();
            let cfg_val: Value =
                serde_json::from_slice(&fs::read(snapshot_dir.join("config.json")).unwrap())
                    .unwrap();
            let mut model = with_compute_dtype(Dtype::Bfloat16, || {
                let mut w =
                    Weights::from_lookup_dir_without(snapshot_dir, is_non_decoder_tensor).unwrap();
                let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
                let m = Qwen35Model::build_lazy(&w, "model.language_model", cfg, None).unwrap();
                w.materialize_groups(&m.param_groups()).unwrap();
                m
            });
            model.apply_validated_qwen_lora(&validated).unwrap();
            println!(
                "[{label}] MLX Qwen35Model::apply_validated_qwen_lora OK (run with --features model-inference-proof for full tiny-Qwen4 LlamaProvider::load): adapter_digest={}",
                validated.identity.adapter_digest
            );
            return;
        }
        let _ = family;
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
            "[{label}] serving LlamaProvider::load + generate OK: adapter_digest={} generated_tokens={}",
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
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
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
            job_id: format!("sw-7297-mlx-{label}"),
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
        let diff_opts = QwenDifferentiableOptions {
            gradient_checkpointing: true,
            tail_chunk_tokens: 8,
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
            diff_opts,
            16u64 << 30,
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

        // Verify intended LoRA tensors changed from zero-B init.
        let full_tensors =
            Array::load_safetensors(full_peft.join("adapter_model.safetensors")).unwrap();
        let mut nonzero_b = 0usize;
        for (k, v) in &full_tensors {
            if k.ends_with(".lora_B.weight") {
                let c = contiguous(&v.as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize(&c).unwrap();
                let max_abs = c
                    .as_slice::<f32>()
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0f32, f32::max);
                if max_abs > 1e-6 {
                    nonzero_b += 1;
                }
            }
        }
        assert!(
            nonzero_b > 0,
            "{label}: expected trained lora_B weights to become non-zero"
        );

        // 2. Cancelled after step 1 -> verify Cancelled marker is refused -> resume from step 1.
        let step1_peft_dir = tmp.path().join("full-peft.step-000001");
        let step1_resume_dir = tmp.path().join("full-resume.step-000001");
        assert!(step1_peft_dir.is_dir() && step1_resume_dir.is_dir());

        // Trigger cancellation before step 2 by starting from committed step 1 with pre-set cancel.
        let cancel_flag = TrainingCancelFlag::new();
        cancel_flag.cancel();
        let cancel_peft = tmp.path().join("cancel-peft");
        let cancel_resume = tmp.path().join("cancel-resume");
        let cancel_report = run_supervised_lora_job_from_snapshot(
            snapshot_dir,
            &job,
            &dataset,
            &SupervisedJobOptions {
                peft_output_dir: cancel_peft.clone(),
                resume_output_dir: cancel_resume.clone(),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft_dir.clone(),
                    resume_dir: step1_resume_dir.clone(),
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: cancel_flag,
            },
            diff_opts,
            16u64 << 30,
        )
        .unwrap();
        let cancelled_dir = match &cancel_report.status {
            SupervisedJobStatus::Cancelled {
                last_committed_step,
                cancelled_resume_dir,
            } => {
                assert_eq!(*last_committed_step, 1);
                cancelled_resume_dir
                    .clone()
                    .expect("cancelled resume dir recorded")
            }
            other => panic!("{label}: expected Cancelled status, got {other:?}"),
        };
        assert_eq!(cancel_report.step_records.len(), 0);
        // Cancelled checkpoint MUST be refused as a resume source!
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
            diff_opts,
            16u64 << 30,
        );
        assert!(
            matches!(
                refused,
                Err(QwenTrainingError::Contract(
                    TrainingContractError::NonResumableCheckpointStatus { .. }
                ))
            ),
            "{label}: cancelled checkpoint must be refused on resume, got {refused:?}"
        );

        // 3. Resume cleanly from step 1 committed checkpoint to step 3 -> exact parity!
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
            diff_opts,
            16u64 << 30,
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

        let resumed_tensors =
            Array::load_safetensors(resumed_peft.join("adapter_model.safetensors")).unwrap();
        assert_eq!(resumed_tensors.len(), full_tensors.len());
        let mut max_weight_diff = 0.0f32;
        for (k, exp_arr) in &full_tensors {
            let got_arr = &resumed_tensors[k];
            let a = contiguous(&exp_arr.as_dtype(Dtype::Float32).unwrap()).unwrap();
            let b = contiguous(&got_arr.as_dtype(Dtype::Float32).unwrap()).unwrap();
            MlxExecPolicy::new().materialize_all([&a, &b]).unwrap();
            for (&x, &y) in a.as_slice::<f32>().iter().zip(b.as_slice::<f32>()) {
                max_weight_diff = max_weight_diff.max((x - y).abs());
            }
        }
        assert!(
            max_weight_diff < 1e-5,
            "{label}: resumed final LoRA weights diverged by {max_weight_diff}"
        );
        println!(
            "[{label}] MLX supervised LoRA OK: step1_loss={:.6} step3_loss={:.6} resume_max_weight_diff={max_weight_diff:e} nonzero_B={nonzero_b}",
            full_report.step_records[0].loss,
            full_report.step_records[2].loss
        );

        // 4. Load exported PEFT adapter into serving `mlx_llm::LlamaProvider::load` & run `generate()`.
        verify_serving_load_and_generate(snapshot_dir, &resumed_peft, family, label);

        // 5. Verify `checkpoint_every_steps = 2` + mid-`grad_accum_steps = 2` cancellation
        //    consistency, pre-first-commit cancellation, and double cancellation collision safety.
        let cfg_val: Value =
            serde_json::from_slice(&fs::read(snapshot_dir.join("config.json")).unwrap()).unwrap();
        let tiny_model = with_compute_dtype(Dtype::Bfloat16, || {
            let mut weights =
                Weights::from_lookup_dir_without(snapshot_dir, is_non_decoder_tensor).unwrap();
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
        });

        let mut cadence_job = job.clone();
        cadence_job.max_steps = 4;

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
            diff_opts,
            true,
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
            diff_opts,
            true,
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
            diff_opts,
            true,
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
            diff_opts,
            true,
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
        let step1_peft_tensors =
            Array::load_safetensors(bf16_step1_peft.join("adapter_model.safetensors")).unwrap();
        let mut max_bf16_rounding = 0.0f32;
        for (k, m_vals) in step1_master {
            let p_arr =
                contiguous(&step1_peft_tensors[k].as_dtype(Dtype::Float32).unwrap()).unwrap();
            MlxExecPolicy::new().materialize(&p_arr).unwrap();
            for (&m, &p) in m_vals.iter().zip(p_arr.as_slice::<f32>()) {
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
            diff_opts,
            true,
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

        let full_step2_peft_t =
            Array::load_safetensors(bf16_full_peft.join("adapter_model.safetensors")).unwrap();
        let resumed_step2_peft_t =
            Array::load_safetensors(bf16_resumed_peft.join("adapter_model.safetensors")).unwrap();
        let mut max_bf16_peft_diff = 0.0f32;
        for (k, exp_arr) in &full_step2_peft_t {
            let a = contiguous(&exp_arr.as_dtype(Dtype::Float32).unwrap()).unwrap();
            let b = contiguous(&resumed_step2_peft_t[k].as_dtype(Dtype::Float32).unwrap()).unwrap();
            MlxExecPolicy::new().materialize_all([&a, &b]).unwrap();
            for (&x, &y) in a.as_slice::<f32>().iter().zip(b.as_slice::<f32>()) {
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
            diff_opts,
            true,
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
    fn mlx_supervised_lora_qwen4_and_qwen38_cancel_resume_and_serving_load_proof() {
        let tmp = tempfile::tempdir().unwrap();
        let qwen4_dir = tmp.path().join("qwen4-tiny");
        copy_qwen4_tiny_for_serving(&qwen4_dir);
        run_tiny_family_proof(
            "qwen4-tiny",
            &qwen4_dir,
            TrainingBaseFamily::Qwen4Moe,
            all_qwen4_lora_spec(2, 4.0),
            256,
        );

        let qwen38_dir = tmp.path().join("qwen38-tiny");
        write_qwen38_tiny_bf16_for_serving(&qwen38_dir);
        run_tiny_family_proof(
            "qwen38-tiny",
            &qwen38_dir,
            TrainingBaseFamily::Qwen38Dense,
            all_qwen38_lora_spec(2, 4.0),
            24,
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::supervised::tests::mlx_supervised_lora_qwen4_and_qwen38_cancel_resume_and_serving_load_proof"
        );
    }

    fn run_real_weight_mlx_supervised_proof(
        env_var: &str,
        expected_pin: &str,
        label: &str,
        base: TrainingBaseSpec,
        lora: LoraTrainingSpec,
    ) {
        let snapshot_env = std::env::var(env_var).ok();
        let Some(snapshot_str) = snapshot_env.filter(|s| !s.trim().is_empty()) else {
            crate::model_inference_device::record_model_inference_prerequisite_missing(&format!(
                "{env_var} is unset; stage {expected_pin}"
            ));
            panic!("{env_var} must point to {expected_pin}");
        };
        let snapshot_dir = Path::new(&snapshot_str);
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
            job_id: format!("sw-7297-mlx-{label}"),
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
            memory_budget_bytes: 128u64 << 30,
        };
        let diff_opts = QwenDifferentiableOptions {
            gradient_checkpointing: true,
            tail_chunk_tokens: 64,
        };

        // Load once for step 1 commit + cancel before step 2 + resume to step 2.
        let footprint_baseline = crate::primitives::weights::footprint::current();
        let breakdown =
            admit_qwen_training_before_load(snapshot_dir, &job, 1, job.max_seq_len, 128u64 << 30)
                .expect("pre-load admission must accept 128 GiB host");
        let cfg_val: Value = serde_json::from_slice(
            &fs::read(snapshot_dir.join("config.json")).expect("read config.json"),
        )
        .expect("parse config.json");
        let model = with_compute_dtype(Dtype::Bfloat16, || {
            let mut weights = Weights::from_lookup_dir_without(snapshot_dir, is_non_decoder_tensor)
                .expect("open lookup weights");
            let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
                "model.language_model"
            } else {
                "model"
            };
            let cfg = Qwen35Config::from_json(&cfg_val).expect("parse Qwen35Config");
            let model = Qwen35Model::build_lazy(&weights, prefix, cfg, None).expect("build model");
            let groups = model.param_groups();
            weights
                .materialize_groups(&groups)
                .expect("materialize bf16 weights");
            model
        });
        mlx_rs::memory::clear_cache();
        mlx_rs::memory::reset_peak_memory();

        // Step 1 + step 2 run (commits step 1 to `.step-000001` and step 2 to final).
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
            diff_opts,
            true,
            breakdown.total_required_bytes,
        )
        .expect("2-step supervised LoRA job must succeed");
        assert_eq!(report_full.status, SupervisedJobStatus::Completed);
        assert_eq!(
            report_full.frozen_base_digest_before,
            report_full.frozen_base_digest_after
        );

        // Cancel before step 2 -> verify cancelled refused -> resume from step 1 to step 2.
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
            diff_opts,
            true,
            breakdown.total_required_bytes,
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
            diff_opts,
            true,
            breakdown.total_required_bytes,
        )
        .expect("resumed step 2 must succeed");
        assert_eq!(resumed_report.status, SupervisedJobStatus::Completed);
        assert_eq!(
            resumed_report.frozen_base_digest_before,
            resumed_report.frozen_base_digest_after
        );
        assert_peft_dir_clean(&final_peft);

        let peak_bytes = mlx_rs::memory::get_peak_memory() as u64;
        let active_bytes = mlx_rs::memory::get_active_memory() as u64;
        println!(
            "[{label}] MLX bf16 supervised LoRA OK: estimate_bytes={} active_bytes={} peak_bytes={} step1_loss={:.6} step2_loss={:.6} resumed_step2_loss={:.6}",
            breakdown.total_required_bytes,
            active_bytes,
            peak_bytes,
            report_full.step_records[0].loss,
            report_full.step_records[1].loss,
            resumed_report.step_records[0].loss,
        );

        // Drop training model, synchronize Metal via MlxExecPolicy, release MLX allocator cache,
        // and wait for macOS Metal async buffer reclamation before loading serving provider so
        // 128 GB unified memory never holds 2 copies of the 67.7 GiB / 54 GiB bf16 weights.
        drop(model);
        mlx_rs::memory::clear_cache();
        MlxExecPolicy::new()
            .synchronize()
            .expect("synchronize MLX stream after dropping training model");
        mlx_rs::memory::clear_cache();
        let reclaim_limit = footprint_baseline
            .saturating_add(crate::primitives::weights::MATERIALIZE_PACE_SLACK_BYTES);
        let waited = crate::primitives::weights::footprint::wait_until_at_most(
            &mut crate::primitives::weights::footprint::current,
            reclaim_limit,
        );
        println!(
            "[{label}] post-drop Metal buffer reclamation: waited={waited:?} footprint={} baseline={footprint_baseline}",
            crate::primitives::weights::footprint::current()
        );

        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        let load_spec = LoadSpec::dense(snapshot_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(final_peft.to_string_lossy())
                .with_expected_base_config_sha256(cfg_sha),
        );
        let provider = LlamaProvider::load(&load_spec)
            .unwrap_or_else(|e| panic!("{label}: serving LlamaProvider::load failed: {e}"));
        assert!(provider.adapter_identity().is_some());
        println!(
            "[{label}] serving LlamaProvider::load with exported PEFT OK: adapter_digest={}",
            provider.adapter_identity().unwrap().adapter_digest
        );
        drop(provider);
        mlx_rs::memory::clear_cache();
        MlxExecPolicy::new()
            .synchronize()
            .expect("synchronize MLX stream after dropping serving provider");
        mlx_rs::memory::clear_cache();
        let _ = crate::primitives::weights::footprint::wait_until_at_most(
            &mut crate::primitives::weights::footprint::current,
            reclaim_limit,
        );

        crate::model_inference_device::record_model_inference_device();
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mlx_qwen4_35b_a3b_bf16_supervised_lora_job_proof() {
        assert_eq!(QWEN4_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
        run_real_weight_mlx_supervised_proof(
            "QWEN4_35B_A3B_SNAPSHOT",
            "Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920",
            "qwen4-35b-a3b",
            TrainingBaseSpec::official_qwen4(),
            all_qwen4_lora_spec(4, 8.0),
        );
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::supervised::tests::mlx_qwen4_35b_a3b_bf16_supervised_lora_job_proof"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mlx_qwen38_27b_bf16_supervised_lora_job_proof() {
        assert_eq!(QWEN38_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
        run_real_weight_mlx_supervised_proof(
            "QWEN38_27B_SNAPSHOT",
            "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            "qwen38-27b",
            TrainingBaseSpec::official_qwen38(),
            all_qwen38_lora_spec(8, 16.0),
        );
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::supervised::tests::mlx_qwen38_27b_bf16_supervised_lora_job_proof"
        );
    }
}
