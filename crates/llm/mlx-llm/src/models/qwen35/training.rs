//! Differentiable frozen-base LoRA path for Qwen4-35B-A3B and Qwen3.8-27B on Apple MLX (`SW-7295`).
//!
//! Operates directly on the shared [`Qwen35Model`] / `DecoderLayer` / `GatedDeltaNet` /
//! `Qwen35Attention` / `SparseMoe` / `qwen4` graph under [`mlx_layers::OpMode::Composable`]
//! without duplicating base weights or mutating any frozen base tensor:
//! - Functional LoRA overlays keyed by canonical PEFT 0.22 tensor names
//!   (`core_llm::training::peft_tensor_keys`), supporting both dense projections (`[r, in]` /
//!   `[out, r]`) and Qwen4 routed experts (`ParamWrapper` packed `[r * E, in]` / `[out, r * E]`).
//! - Pure differentiable MLX ops for Gated DeltaNet (prep, conv, recurrence, gated RMS norm),
//!   RoPE, SwiGLU, residual stream mixing, and `mlx_layers::attention::AttentionOp` for both dense
//!   causal attention and Qwen4 sparse-gathered attention (with indexer selection frozen via
//!   `stop_gradient` and gradients flowing cleanly through selected sparse groups, chosen experts,
//!   and residual streams).
//! - Per-layer reverse-mode gradient checkpointing (`mlx_rs::transforms::fallible_vjp`) and
//!   sequence-chunked tail loss VJP so 40-layer Qwen4-35B-A3B bf16 trains with O(1) active layer
//!   memory, alongside whole-graph `mlx_rs::transforms::keyed_value_and_grad` for parity checks.
//! - Header-only pre-load memory admission (`estimate_qwen_training_memory` /
//!   `admit_qwen_training_before_load`) enforcing bf16-base-only training and refusing insufficient
//!   memory BEFORE any weights are loaded.

pub mod glimmer;
pub mod grpo;
pub mod supervised;

#[cfg(test)]
mod tests;

pub use grpo::{
    run_grpo_job_from_snapshot, run_grpo_job_on_model, run_grpo_job_on_model_with_provider,
};
pub use supervised::{
    load_lora_params_from_peft_dir, run_supervised_lora_job_from_snapshot,
    run_supervised_lora_job_on_model, MlxAdamW, MlxAdamWStepOutcome,
};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use core_llm::adapter::{QwenAdapterGeometry, QwenLayerKind, QwenLoraProjection, SafetensorsDType};
use core_llm::model_config::Architecture;
use core_llm::qwen4::{is_table_tensor, weight_shards, Qwen4Moe};
use core_llm::training::{
    build_grpo_filtered_support_plan, grpo_logprob_temperature, grpo_support_requires_filtering,
    validate_grpo_sampling_support, GrpoNumericalGuardActivations, LoraTrainingSpec,
    NativeTrainingJobSpec, PeftTensorPayload, SamplingSupport, TrainingBaseFamily,
    TrainingContractError,
};
use half::{bf16, f16};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_layers::llm_projection::Projection;
use mlx_layers::{with_op_mode, OpMode};
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::nn::log_softmax;
use mlx_rs::ops::indexing::{take_along_axis, TryIndexOp};
use mlx_rs::ops::{
    add, clip, concatenate_axis, divide, exp, log, matmul, multiply, negative, sigmoid,
    split_sections, subtract, sum, sum_axis, zeros_dtype,
};
use mlx_rs::transforms::{fallible_vjp, keyed_value_and_grad};
use mlx_rs::{Array, Dtype};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::error::{Error, Result as MlxLlmResult};
use crate::load_memory::read_safetensors_header;
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::gated_delta::{gated_delta_recurrence, CHUNKED_PREFILL_MIN_TOKENS};
use crate::primitives::moe::ExpertLora;
use crate::primitives::nn::{contiguous, sigmoid_fp32, to_f32_host};
use crate::primitives::rope::apply_rope;

use super::{
    qwen4, zeros3, DecoderLayer, DeltaInProj, Ffn, GatedDeltaNet, HorizGroup, Mixer, Mlp,
    OutputNorm, PrecisionProfile, Qwen35Attention, Qwen35Config, Qwen35Model, Qwen35Stack,
    Residual, TokenEmbedding,
};

/// Default sequence chunk size for tail `output_norm -> lm_head -> masked_cross_entropy` VJP so
/// large vocabularies (e.g. 248k tokens) stay bounded in memory during long-sequence training.
pub const DEFAULT_TAIL_CHUNK_TOKENS: usize = 128;

/// Functional LoRA parameter map keyed by canonical PEFT 0.22 tensor names.
pub type QwenLoraParams = HashMap<Rc<str>, Array>;

/// Typed fail-closed errors surfaced by the differentiable Qwen MLX path and pre-load admission.
#[derive(Debug, Error)]
pub enum QwenTrainingError {
    #[error("training contract validation failed: {0}")]
    Contract(#[from] TrainingContractError),

    #[error(
        "insufficient memory for MLX training before weight load: required {required_bytes} bytes \
         (base={base_weights_bytes}, lora={lora_params_bytes}, grads={lora_grads_bytes}, \
         optimizer={optimizer_state_bytes}, activations={activation_working_set_bytes}, \
         reserve={runtime_reserve_bytes}) exceeds effective budget {effective_budget_bytes} bytes"
    )]
    InsufficientMemory {
        required_bytes: u64,
        effective_budget_bytes: u64,
        base_weights_bytes: u64,
        lora_params_bytes: u64,
        lora_grads_bytes: u64,
        optimizer_state_bytes: u64,
        activation_working_set_bytes: u64,
        runtime_reserve_bytes: u64,
    },

    #[error("non-bf16 or quantized base model refused for native LoRA training: {reason}")]
    NonBf16BaseRefused { reason: String },

    #[error("unsupported training configuration or model architecture: {reason}")]
    Unsupported { reason: String },

    #[error("invalid training batch or shape: {reason}")]
    InvalidBatch { reason: String },

    #[error(
        "empty loss mask: at least one supervised/masked token with positive weight is required"
    )]
    EmptyLossMask,

    #[error("mlx training backend error: {0}")]
    Backend(#[from] Error),
}

/// Convert typed, locally requested cancellation into a stopped step.
/// Concurrent source/validation errors must still reach the caller.
fn completed_work<T>(
    result: Result<T, QwenTrainingError>,
    cancel: &core_llm::training::TrainingCancelFlag,
) -> Result<Option<T>, QwenTrainingError> {
    match result {
        Err(
            QwenTrainingError::Contract(TrainingContractError::Cancelled { .. })
            | QwenTrainingError::Backend(Error::Canceled),
        ) if cancel.is_cancelled() => Ok(None),
        other => other.map(Some),
    }
}

impl From<mlx_rs::error::Exception> for QwenTrainingError {
    fn from(e: mlx_rs::error::Exception) -> Self {
        Self::Backend(Error::Mlx(e))
    }
}

impl From<QwenTrainingError> for Error {
    fn from(err: QwenTrainingError) -> Self {
        match err {
            QwenTrainingError::Backend(e) => e,
            QwenTrainingError::NonBf16BaseRefused { .. }
            | QwenTrainingError::Unsupported { .. } => Error::Unsupported(err.to_string()),
            other => Error::Config(other.to_string()),
        }
    }
}

/// Pre-load memory breakdown computed from `config.json` and safetensors headers alone (zero weight
/// payload bytes loaded).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QwenTrainingMemoryBreakdown {
    /// Frozen bf16 text decoder base weights loaded into unified memory (excludes disk-backed
    /// Qwen4 lookup tables, vision tower, and MTP head).
    pub base_weights_bytes: u64,
    /// Trainable LoRA master weights (F32).
    pub lora_params_bytes: u64,
    /// LoRA gradient buffers (F32).
    pub lora_grads_bytes: u64,
    /// AdamW optimizer states: first and second moments (F32, 2x `lora_params_bytes`).
    pub optimizer_state_bytes: u64,
    /// Checkpointed layer boundary states + one active layer recompute + chunked logits/loss
    /// working set.
    pub activation_working_set_bytes: u64,
    /// Safety reserve for Metal/MLX runtime overhead, command buffers, and allocator slack.
    pub runtime_reserve_bytes: u64,
    /// Sum of all components above.
    pub total_required_bytes: u64,
    /// Effective memory budget (`min(job_spec.memory_budget_bytes, available_memory_bytes)`).
    pub effective_budget_bytes: u64,
    /// Count of resolved `(layer, projection)` LoRA targets.
    pub target_projection_count: usize,
    /// Total scalar count across all `lora_A` and `lora_B` tensors.
    pub trainable_parameter_count: u64,
}

/// One resolved `(layer, QwenLoraProjection)` LoRA target with exact PEFT 0.22 keys and shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenLoraTargetEntry<P = QwenLoraProjection> {
    pub layer: usize,
    pub projection: P,
    pub rank: u32,
    pub alpha: f64,
    pub scale: f32,
    pub scale_f64: f64,
    pub in_features: usize,
    pub out_features: usize,
    pub num_experts: usize,
    pub packed_rank: usize,
    pub lora_a_key: Rc<str>,
    pub lora_b_key: Rc<str>,
}

impl<P> QwenLoraTargetEntry<P> {
    /// Expected `lora_A` shape (`[packed_rank, in_features]`).
    pub fn lora_a_shape(&self) -> [i32; 2] {
        [self.packed_rank as i32, self.in_features as i32]
    }

    /// Expected `lora_B` shape (`[out_features, packed_rank]`).
    pub fn lora_b_shape(&self) -> [i32; 2] {
        [self.out_features as i32, self.packed_rank as i32]
    }

    /// Total scalar count across `lora_A` and `lora_B`.
    pub fn parameter_count(&self) -> Option<u64> {
        let a = u64::try_from(self.packed_rank)
            .ok()?
            .checked_mul(u64::try_from(self.in_features).ok()?)?;
        let b = u64::try_from(self.out_features)
            .ok()?
            .checked_mul(u64::try_from(self.packed_rank).ok()?)?;
        a.checked_add(b)
    }
}

/// Resolved, validated LoRA target plan binding `NativeTrainingJobSpec` / `LoraTrainingSpec` to a
/// concrete Qwen4 or Qwen3.8 geometry.
#[derive(Clone, Debug)]
pub struct QwenLoraTargetPlan<P = QwenLoraProjection, G = QwenAdapterGeometry> {
    pub family: TrainingBaseFamily,
    pub geometry: G,
    pub init_seed: u64,
    pub use_rslora: bool,
    entries: Vec<QwenLoraTargetEntry<P>>,
    per_layer: Vec<Vec<usize>>,
    key_index: HashMap<Rc<str>, (usize, bool)>,
}

impl QwenLoraTargetPlan {
    /// Resolve and validate all LoRA targets from a [`NativeTrainingJobSpec`] and base geometry.
    pub fn from_job_spec(
        job_spec: &NativeTrainingJobSpec,
        geometry: &QwenAdapterGeometry,
    ) -> Result<Self, QwenTrainingError> {
        job_spec.validate()?;
        Self::resolve(job_spec.base.family, &job_spec.lora, geometry)
    }

    /// Resolve and validate all LoRA targets from a [`LoraTrainingSpec`], family, and geometry.
    pub fn resolve(
        family: TrainingBaseFamily,
        lora: &LoraTrainingSpec,
        geometry: &QwenAdapterGeometry,
    ) -> Result<Self, QwenTrainingError> {
        lora.validate(family)?;
        match family {
            TrainingBaseFamily::Glimmer => {
                return Err(QwenTrainingError::Unsupported {
                    reason: "Glimmer cannot use the Qwen trainer".into(),
                })
            }
            TrainingBaseFamily::Qwen4Moe => {
                if geometry.num_experts == 0 || geometry.model_type != "qwen4_moe_text" {
                    return Err(QwenTrainingError::Unsupported {
                        reason: format!(
                            "Qwen4 training requires qwen4_moe_text with num_experts > 0, got `{}` (num_experts={})",
                            geometry.model_type, geometry.num_experts
                        ),
                    });
                }
            }
            TrainingBaseFamily::Qwen38Dense => {
                if geometry.num_experts != 0
                    || !matches!(geometry.model_type.as_str(), "qwen3_5_text" | "qwen3_5")
                {
                    return Err(QwenTrainingError::Unsupported {
                        reason: format!(
                            "Qwen3.8 training requires dense qwen3_5_text/qwen3_5 (num_experts=0), got `{}` (num_experts={})",
                            geometry.model_type, geometry.num_experts
                        ),
                    });
                }
            }
        }

        let resolved = lora.resolve_target_specs_for_geometry(family, geometry)?;
        Self::from_targets(
            family,
            lora,
            geometry.clone(),
            geometry.num_hidden_layers,
            resolved,
        )
    }
}

impl<P: Copy, G> QwenLoraTargetPlan<P, G> {
    fn from_targets(
        family: TrainingBaseFamily,
        lora: &LoraTrainingSpec,
        geometry: G,
        layers: usize,
        resolved: Vec<core_llm::training::ResolvedTrainingTarget<P>>,
    ) -> Result<Self, QwenTrainingError> {
        if resolved.is_empty() {
            return Err(QwenTrainingError::Unsupported {
                reason: "resolved LoRA target set is empty for this model geometry".to_string(),
            });
        }

        let mut entries = Vec::with_capacity(resolved.len());
        let mut per_layer = vec![Vec::new(); layers];
        let mut key_index = HashMap::with_capacity(resolved.len() * 2);

        for target in resolved {
            let lora_a_key: Rc<str> = Rc::from(target.lora_a_key.as_str());
            let lora_b_key: Rc<str> = Rc::from(target.lora_b_key.as_str());
            let entry_idx = entries.len();
            per_layer[target.layer].push(entry_idx);
            key_index.insert(Rc::clone(&lora_a_key), (entry_idx, true));
            key_index.insert(Rc::clone(&lora_b_key), (entry_idx, false));
            entries.push(QwenLoraTargetEntry {
                layer: target.layer,
                projection: target.projection,
                rank: target.rank,
                alpha: target.alpha,
                scale: target.scale as f32,
                scale_f64: target.scale,
                in_features: target.in_features,
                out_features: target.out_features,
                num_experts: target.num_experts,
                packed_rank: target.packed_rank,
                lora_a_key,
                lora_b_key,
            });
        }

        Ok(Self {
            family,
            geometry,
            init_seed: lora.init_seed,
            use_rslora: lora.use_rslora,
            entries,
            per_layer,
            key_index,
        })
    }

    /// All resolved target entries in canonical `(layer, projection)` order.
    pub fn entries(&self) -> &[QwenLoraTargetEntry<P>] {
        &self.entries
    }

    /// Indices into [`Self::entries`] for `layer`.
    pub fn layer_entry_indices(&self, layer: usize) -> &[usize] {
        self.per_layer.get(layer).map_or(&[], Vec::as_slice)
    }

    /// Total scalar count across all `lora_A` and `lora_B` tensors.
    pub fn total_parameter_count(&self) -> Result<u64, QwenTrainingError> {
        let mut total = 0u64;
        for entry in &self.entries {
            let count = entry
                .parameter_count()
                .ok_or_else(|| QwenTrainingError::Unsupported {
                    reason: "LoRA parameter count overflow".to_string(),
                })?;
            total = total
                .checked_add(count)
                .ok_or_else(|| QwenTrainingError::Unsupported {
                    reason: "LoRA total parameter count overflow".to_string(),
                })?;
        }
        Ok(total)
    }

    /// Initialize deterministic PEFT LoRA parameters (`lora_A`: seeded Kaiming-uniform in `dtype`,
    /// `lora_B`: zeros in `dtype`) materialized via [`MlxExecPolicy`].
    pub fn init_params(&self, dtype: Dtype) -> Result<QwenLoraParams, QwenTrainingError> {
        if !matches!(dtype, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16) {
            return Err(QwenTrainingError::Unsupported {
                reason: format!("unsupported LoRA parameter dtype {dtype:?}"),
            });
        }
        let mut rng = SplitMix64::new(self.init_seed);
        let mut params = HashMap::with_capacity(self.entries.len() * 2);
        for entry in &self.entries {
            let a_len = entry.packed_rank * entry.in_features;
            let bound = (1.0f64 / (entry.in_features.max(1) as f64)).sqrt() as f32;
            let mut a_vals = Vec::with_capacity(a_len);
            for _ in 0..a_len {
                a_vals.push(rng.uniform_signed() * bound);
            }
            let a_arr = Array::from_slice(&a_vals, &entry.lora_a_shape());
            let a_arr = if dtype == Dtype::Float32 {
                a_arr
            } else {
                a_arr.as_dtype(dtype)?
            };
            let b_shape = entry.lora_b_shape();
            let b_arr = Array::zeros::<f32>(&b_shape)?;
            let b_arr = if dtype == Dtype::Float32 {
                b_arr
            } else {
                b_arr.as_dtype(dtype)?
            };
            params.insert(Rc::clone(&entry.lora_a_key), a_arr);
            params.insert(Rc::clone(&entry.lora_b_key), b_arr);
        }
        MlxExecPolicy::new()
            .materialize_all(params.values())
            .map_err(Error::from)?;
        Ok(params)
    }

    /// Validate that `params` contains every expected PEFT key with exact shapes and float dtypes
    /// (and no unexpected keys).
    pub fn validate_params(&self, params: &QwenLoraParams) -> Result<(), QwenTrainingError> {
        let expected_keys = self.entries.len() * 2;
        if params.len() != expected_keys {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "LoRA parameter map has {} tensors, expected {} ({} targets)",
                    params.len(),
                    expected_keys,
                    self.entries.len()
                ),
            });
        }
        for key in params.keys() {
            if !self.key_index.contains_key(key) {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("unexpected LoRA parameter key `{key}`"),
                });
            }
        }
        for entry in &self.entries {
            let a =
                params
                    .get(&entry.lora_a_key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing LoRA A parameter `{}`", entry.lora_a_key),
                    })?;
            let b =
                params
                    .get(&entry.lora_b_key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing LoRA B parameter `{}`", entry.lora_b_key),
                    })?;
            if a.shape() != entry.lora_a_shape() {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "LoRA A `{}` shape {:?} disagrees with expected {:?}",
                        entry.lora_a_key,
                        a.shape(),
                        entry.lora_a_shape()
                    ),
                });
            }
            if b.shape() != entry.lora_b_shape() {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "LoRA B `{}` shape {:?} disagrees with expected {:?}",
                        entry.lora_b_key,
                        b.shape(),
                        entry.lora_b_shape()
                    ),
                });
            }
            if a.dtype() != b.dtype()
                || !matches!(a.dtype(), Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16)
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "LoRA pair `{}` / `{}` must share a supported float dtype, got {:?} and {:?}",
                        entry.lora_a_key,
                        entry.lora_b_key,
                        a.dtype(),
                        b.dtype()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Export `params` into [`PeftTensorPayload`] records ready for
    /// [`core_llm::training::write_peft_adapter`].
    pub fn export_peft_payloads(
        &self,
        params: &QwenLoraParams,
        export_dtype: SafetensorsDType,
    ) -> Result<Vec<PeftTensorPayload<P>>, QwenTrainingError> {
        self.validate_params(params)?;
        let mut payloads = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let a = &params[&entry.lora_a_key];
            let b = &params[&entry.lora_b_key];
            payloads.push(PeftTensorPayload {
                layer: entry.layer,
                projection: entry.projection,
                dtype: export_dtype,
                rank: entry.rank,
                in_features: entry.in_features,
                out_features: entry.out_features,
                lora_a_bytes: encode_array_bytes(a, export_dtype)?,
                lora_b_bytes: encode_array_bytes(b, export_dtype)?,
            });
        }
        Ok(payloads)
    }
}

/// Execution options for [`QwenTrainingSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QwenDifferentiableOptions {
    /// When `true` (default), runs per-layer reverse-mode checkpointing (`fallible_vjp`) so peak
    /// activation memory is O(1) active layer instead of O(num_layers).
    pub gradient_checkpointing: bool,
    /// Sequence chunk width for the tail `output_norm -> lm_head -> loss` VJP (`0` = unchunked).
    pub tail_chunk_tokens: usize,
}

impl Default for QwenDifferentiableOptions {
    fn default() -> Self {
        Self {
            gradient_checkpointing: true,
            tail_chunk_tokens: DEFAULT_TAIL_CHUNK_TOKENS,
        }
    }
}

/// Supervised / masked causal LM micro-batch for the differentiable Qwen path.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenTrainingBatch {
    /// Input token IDs `[B, S]` (`0 <= id < vocab_size`).
    pub input_ids: Vec<Vec<i32>>,
    /// Target next-token IDs `[B, S]` aligned with output positions `0..S`. Positions with
    /// `loss_mask == 0.0` may hold `-100` or any sentinel and are ignored.
    pub target_ids: Vec<Vec<i32>>,
    /// Non-negative finite per-position loss weights `[B, S]`. At least one entry must be `> 0.0`.
    pub loss_mask: Vec<Vec<f32>>,
}

impl QwenTrainingBatch {
    /// Construct a single-sequence causal next-token batch from `tokens` (`len >= 2`) and
    /// per-token `target_mask` aligned with `tokens[1..]` (`target_mask.len() == tokens.len() - 1`).
    pub fn from_causal_sequence(
        tokens: &[i32],
        target_mask: &[bool],
    ) -> Result<Self, QwenTrainingError> {
        if tokens.len() < 2 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "causal training sequence requires at least 2 tokens, got {}",
                    tokens.len()
                ),
            });
        }
        if target_mask.len() != tokens.len() - 1 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "target_mask length {} must equal tokens.len() - 1 ({})",
                    target_mask.len(),
                    tokens.len() - 1
                ),
            });
        }
        Ok(Self {
            input_ids: vec![tokens[..tokens.len() - 1].to_vec()],
            target_ids: vec![tokens[1..].to_vec()],
            loss_mask: vec![target_mask
                .iter()
                .map(|&keep| if keep { 1.0f32 } else { 0.0f32 })
                .collect()],
        })
    }

    /// Validate batch dimensions, sequence length against `max_seq_len`, token ID bounds against
    /// `vocab_size`, and non-empty finite non-negative `loss_mask`.
    fn validate(
        &self,
        vocab_size: usize,
        max_seq_len: usize,
    ) -> Result<ValidatedBatch, QwenTrainingError> {
        let batch = self.input_ids.len();
        if batch == 0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: "training batch must contain at least one sequence".to_string(),
            });
        }
        if self.target_ids.len() != batch || self.loss_mask.len() != batch {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "batch row count mismatch: input_ids={batch}, target_ids={}, loss_mask={}",
                    self.target_ids.len(),
                    self.loss_mask.len()
                ),
            });
        }
        let seq_len = self.input_ids[0].len();
        if seq_len == 0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: "training sequence length must be >= 1".to_string(),
            });
        }
        if seq_len > max_seq_len {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "training sequence length {seq_len} exceeds job max_seq_len {max_seq_len}"
                ),
            });
        }
        let vocab_i32 = i32::try_from(vocab_size).unwrap_or(i32::MAX);
        let mut flat_inputs = Vec::with_capacity(batch * seq_len);
        let mut flat_targets = Vec::with_capacity(batch * seq_len);
        let mut flat_mask = Vec::with_capacity(batch * seq_len);
        let mut mask_sum = 0.0f64;

        for b in 0..batch {
            if self.input_ids[b].len() != seq_len
                || self.target_ids[b].len() != seq_len
                || self.loss_mask[b].len() != seq_len
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "ragged training batch at row {b}: input={}, target={}, mask={} (expected {seq_len})",
                        self.input_ids[b].len(),
                        self.target_ids[b].len(),
                        self.loss_mask[b].len()
                    ),
                });
            }
            for s in 0..seq_len {
                let inp = self.input_ids[b][s];
                if inp < 0 || inp >= vocab_i32 {
                    return Err(QwenTrainingError::InvalidBatch {
                        reason: format!(
                            "input_ids[{b}][{s}] = {inp} is outside vocab range 0..{vocab_size}"
                        ),
                    });
                }
                let w = self.loss_mask[b][s];
                if !w.is_finite() || w < 0.0 {
                    return Err(QwenTrainingError::InvalidBatch {
                        reason: format!(
                            "loss_mask[{b}][{s}] = {w} must be finite and non-negative"
                        ),
                    });
                }
                let tgt = self.target_ids[b][s];
                let safe_tgt = if w > 0.0 {
                    if tgt < 0 || tgt >= vocab_i32 {
                        return Err(QwenTrainingError::InvalidBatch {
                            reason: format!(
                                "target_ids[{b}][{s}] = {tgt} is outside vocab range 0..{vocab_size}"
                            ),
                        });
                    }
                    tgt
                } else {
                    0
                };
                flat_inputs.push(inp);
                flat_targets.push(safe_tgt);
                flat_mask.push(w);
                mask_sum += f64::from(w);
            }
        }
        if mask_sum <= 0.0 {
            return Err(QwenTrainingError::EmptyLossMask);
        }
        Ok(ValidatedBatch {
            seq_len: seq_len as i32,
            input_ids_arr: Array::from_slice(&flat_inputs, &[batch as i32, seq_len as i32]),
            target_ids_arr: Array::from_slice(&flat_targets, &[batch as i32, seq_len as i32]),
            loss_mask_arr: Array::from_slice(&flat_mask, &[batch as i32, seq_len as i32]),
            mask_weight_sum: mask_sum as f32,
        })
    }
}

struct ValidatedBatch {
    seq_len: i32,
    input_ids_arr: Array,
    target_ids_arr: Array,
    loss_mask_arr: Array,
    mask_weight_sum: f32,
}

struct PreparedInputs {
    h0: Array,
    cos: Array,
    sin: Array,
    lookup_rows: Vec<(usize, Array)>,
}

/// Output of one differentiable forward + backward pass.
#[derive(Debug)]
pub struct QwenStepOutput {
    /// Scalar masked cross-entropy loss (Float32).
    pub loss: f32,
    /// Gradients keyed identically to [`QwenLoraParams`] (same shapes and dtypes).
    pub grads: QwenLoraParams,
    /// Total positive loss mask weight (`sum(loss_mask)`).
    pub mask_weight_sum: f32,
}

/// Compute exact pre-load training memory requirements for `snapshot_dir` + `job_spec` from
/// `config.json` and safetensors headers ONLY (reads zero weight payload bytes).
///
/// Enforces:
/// - `job_spec.validate()` and `base.validate_against_geometry`
/// - bf16-base-only training (refuses GGUF, `quantization`/`quantization_config`, quantized
///   `.scales`/`.biases`/`.comfy_quant`/`.weight_scale`/FP8/INT8 tensors, and non-BF16 matrix
///   weights such as F16 or F32)
/// - Exact target resolution via `job_spec.lora.resolve_targets_for_geometry`
pub fn estimate_qwen_training_memory(
    snapshot_dir: &Path,
    job_spec: &NativeTrainingJobSpec,
    batch_size: usize,
    seq_len: usize,
    available_memory_bytes: u64,
) -> Result<QwenTrainingMemoryBreakdown, QwenTrainingError> {
    job_spec.validate()?;
    if batch_size == 0 || seq_len == 0 {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!("batch_size ({batch_size}) and seq_len ({seq_len}) must both be >= 1"),
        });
    }
    if seq_len > job_spec.max_seq_len {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "seq_len ({seq_len}) exceeds job max_seq_len ({})",
                job_spec.max_seq_len
            ),
        });
    }
    if snapshot_dir
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "GGUF single-file checkpoints are quantized/unsupported; native LoRA training requires a dense bf16 safetensors snapshot directory".to_string(),
        });
    }
    if !snapshot_dir.is_dir() {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: format!(
                "snapshot path `{}` is not a directory containing config.json and safetensors shards",
                snapshot_dir.display()
            ),
        });
    }

    let config_path = snapshot_dir.join("config.json");
    let config_bytes = std::fs::read(&config_path).map_err(|e| {
        QwenTrainingError::Backend(Error::Config(format!(
            "failed to read `{}`: {e}",
            config_path.display()
        )))
    })?;
    let config_sha256 = core_llm::training::sha256_bytes_hex(&config_bytes);
    let config_json: Value = serde_json::from_slice(&config_bytes).map_err(|e| {
        QwenTrainingError::Backend(Error::Config(format!(
            "failed to parse `{}`: {e}",
            config_path.display()
        )))
    })?;

    let arch =
        Architecture::from_config(&config_json).map_err(|e| QwenTrainingError::Unsupported {
            reason: format!("unsupported model architecture in config.json: {e}"),
        })?;
    if arch != Architecture::Qwen35 {
        return Err(QwenTrainingError::Unsupported {
            reason: format!(
                "native Qwen LoRA training supports Qwen4 / Qwen3.8 only, got `{}`",
                arch.family()
            ),
        });
    }
    if core_llm::sensenova_loop::SenseNovaLoop::from_config(&config_json)
        .map_err(|e| QwenTrainingError::Unsupported {
            reason: e.to_string(),
        })?
        .is_some()
    {
        return Err(QwenTrainingError::Unsupported {
            reason: "SenseNova Loop decoders are unsupported for Qwen LoRA training".to_string(),
        });
    }

    // Refuse any quantization declaration in config.json.
    let text_cfg = config_json.get("text_config").unwrap_or(&config_json);
    for section in [&config_json, text_cfg] {
        if section.get("quantization").is_some_and(|v| !v.is_null())
            || section
                .get("quantization_config")
                .is_some_and(|v| !v.is_null())
        {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: "config.json declares quantization metadata; native training requires an unquantized bf16 base".to_string(),
            });
        }
    }
    if let Some(dtype_str) = text_cfg
        .get("dtype")
        .or_else(|| text_cfg.get("torch_dtype"))
        .or_else(|| config_json.get("dtype"))
        .or_else(|| config_json.get("torch_dtype"))
        .and_then(Value::as_str)
    {
        if dtype_str.trim() != "bfloat16" {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: format!(
                    "config.json declares dtype `{dtype_str}`; native training requires `bfloat16`"
                ),
            });
        }
    }

    let geometry = QwenAdapterGeometry::from_json_value(&config_json).map_err(|e| {
        QwenTrainingError::Unsupported {
            reason: format!("failed to parse Qwen geometry from config.json: {e}"),
        }
    })?;
    job_spec
        .base
        .validate_against_geometry(&geometry, &config_sha256)?;

    let qwen4_cfg =
        Qwen4Moe::from_config(&config_json).map_err(|e| QwenTrainingError::Unsupported {
            reason: format!("invalid Qwen4 config: {e}"),
        })?;
    let plan = QwenLoraTargetPlan::from_job_spec(job_spec, &geometry)?;

    // Header-only scan of weight shards (skipping disk-backed Qwen4 lookup tables, vision, MTP).
    let shards = list_decoder_safetensors_shards(snapshot_dir, qwen4_cfg.is_some())?;
    if shards.is_empty() {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: format!(
                "no safetensors shards found in `{}`",
                snapshot_dir.display()
            ),
        });
    }

    let mut base_weights_bytes = 0u64;
    let mut matrix_weight_count = 0usize;
    for shard in &shards {
        let header = read_safetensors_header(shard).map_err(|e| {
            QwenTrainingError::Backend(Error::Config(format!(
                "failed to read safetensors header `{}`: {e}",
                shard.display()
            )))
        })?;
        let obj = header.as_object().ok_or_else(|| {
            QwenTrainingError::Backend(Error::Config(format!(
                "safetensors header in `{}` is not a JSON object",
                shard.display()
            )))
        })?;
        for (name, info) in obj {
            if name == "__metadata__" {
                if info.get("_quantization_metadata").is_some() {
                    return Err(QwenTrainingError::NonBf16BaseRefused {
                        reason: format!(
                            "shard `{}` declares `_quantization_metadata`; quantized bases are refused",
                            shard.display()
                        ),
                    });
                }
                continue;
            }
            if is_table_tensor(name) || is_non_decoder_tensor(name) {
                continue;
            }
            if is_quantized_tensor_name(name) {
                return Err(QwenTrainingError::NonBf16BaseRefused {
                    reason: format!(
                        "quantized tensor `{name}` found in `{}`; native training requires a dense bf16 base",
                        shard.display()
                    ),
                });
            }
            let dtype_str = info.get("dtype").and_then(Value::as_str).ok_or_else(|| {
                QwenTrainingError::Backend(Error::Config(format!(
                    "tensor `{name}` missing dtype in `{}`",
                    shard.display()
                )))
            })?;
            let shape = info.get("shape").and_then(Value::as_array).ok_or_else(|| {
                QwenTrainingError::Backend(Error::Config(format!(
                    "tensor `{name}` missing shape in `{}`",
                    shard.display()
                )))
            })?;
            if is_quantized_dtype(dtype_str) {
                return Err(QwenTrainingError::NonBf16BaseRefused {
                    reason: format!(
                        "quantized dtype `{dtype_str}` on tensor `{name}`; native training requires a dense bf16 base"
                    ),
                });
            }
            // All 2-D and 3-D decoder matrices / embeddings / expert banks must be stored as BF16.
            // 1-D vectors (such as GDN `A_log` / `dt_bias` / RMSNorm weights) may be BF16 or F32.
            if shape.len() >= 2 {
                if dtype_str != "BF16" {
                    return Err(QwenTrainingError::NonBf16BaseRefused {
                        reason: format!(
                            "decoder weight `{name}` has dtype `{dtype_str}` (shape {shape:?}); native training enforces bf16-only bases"
                        ),
                    });
                }
                matrix_weight_count += 1;
            } else if !matches!(dtype_str, "BF16" | "F32") {
                return Err(QwenTrainingError::NonBf16BaseRefused {
                    reason: format!(
                        "decoder parameter `{name}` has unsupported dtype `{dtype_str}`; expected BF16 or F32"
                    ),
                });
            }
            let elem_bytes = safetensors_dtype_bytes(dtype_str).ok_or_else(|| {
                QwenTrainingError::NonBf16BaseRefused {
                    reason: format!("unsupported safetensors dtype `{dtype_str}` on `{name}`"),
                }
            })?;
            let mut elems = 1u64;
            for dim in shape {
                let d = dim.as_u64().ok_or_else(|| {
                    QwenTrainingError::Backend(Error::Config(format!(
                        "invalid dimension in shape of `{name}`"
                    )))
                })?;
                elems = elems.checked_mul(d).ok_or_else(mem_overflow)?;
            }
            let tensor_bytes = elems.checked_mul(elem_bytes).ok_or_else(mem_overflow)?;
            base_weights_bytes = base_weights_bytes
                .checked_add(tensor_bytes)
                .ok_or_else(mem_overflow)?;
        }
    }
    if matrix_weight_count == 0 {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "snapshot contains no bf16 text decoder matrix weights".to_string(),
        });
    }

    let trainable_parameter_count = plan.total_parameter_count()?;
    let lora_params_bytes = trainable_parameter_count
        .checked_mul(4)
        .ok_or_else(mem_overflow)?;
    let lora_grads_bytes = lora_params_bytes;
    let optimizer_state_bytes = lora_params_bytes.checked_mul(2).ok_or_else(mem_overflow)?;

    let activation_working_set_bytes =
        estimate_checkpointed_activation_bytes(&geometry, qwen4_cfg.as_ref(), batch_size, seq_len)?;

    // Runtime reserve: scales proportionally for tiny synthetic snapshots while giving real
    // 27B/35B models a ~3.5-4 GiB headroom for Metal command buffers and MLX allocator slack.
    let runtime_reserve_bytes = if base_weights_bytes < (64 << 20) {
        base_weights_bytes / 4
    } else {
        (base_weights_bytes / 16).clamp(64 << 20, 4u64 << 30)
    };

    let total_required_bytes = base_weights_bytes
        .checked_add(lora_params_bytes)
        .and_then(|v| v.checked_add(lora_grads_bytes))
        .and_then(|v| v.checked_add(optimizer_state_bytes))
        .and_then(|v| v.checked_add(activation_working_set_bytes))
        .and_then(|v| v.checked_add(runtime_reserve_bytes))
        .ok_or_else(mem_overflow)?;

    let effective_budget_bytes = job_spec.memory_budget_bytes.min(available_memory_bytes);

    Ok(QwenTrainingMemoryBreakdown {
        base_weights_bytes,
        lora_params_bytes,
        lora_grads_bytes,
        optimizer_state_bytes,
        activation_working_set_bytes,
        runtime_reserve_bytes,
        total_required_bytes,
        effective_budget_bytes,
        target_projection_count: plan.entries().len(),
        trainable_parameter_count,
    })
}

/// Pre-load training memory admission gate: calls [`estimate_qwen_training_memory`] and refuses
/// with [`QwenTrainingError::InsufficientMemory`] (carrying the complete byte breakdown) BEFORE
/// any weights are loaded whenever `total_required_bytes > effective_budget_bytes`.
pub fn admit_qwen_training_before_load(
    snapshot_dir: &Path,
    job_spec: &NativeTrainingJobSpec,
    batch_size: usize,
    seq_len: usize,
    available_memory_bytes: u64,
) -> Result<QwenTrainingMemoryBreakdown, QwenTrainingError> {
    let breakdown = estimate_qwen_training_memory(
        snapshot_dir,
        job_spec,
        batch_size,
        seq_len,
        available_memory_bytes,
    )?;
    admit(breakdown)
}

fn admit(
    breakdown: QwenTrainingMemoryBreakdown,
) -> Result<QwenTrainingMemoryBreakdown, QwenTrainingError> {
    if breakdown.total_required_bytes > breakdown.effective_budget_bytes {
        return Err(QwenTrainingError::InsufficientMemory {
            required_bytes: breakdown.total_required_bytes,
            effective_budget_bytes: breakdown.effective_budget_bytes,
            base_weights_bytes: breakdown.base_weights_bytes,
            lora_params_bytes: breakdown.lora_params_bytes,
            lora_grads_bytes: breakdown.lora_grads_bytes,
            optimizer_state_bytes: breakdown.optimizer_state_bytes,
            activation_working_set_bytes: breakdown.activation_working_set_bytes,
            runtime_reserve_bytes: breakdown.runtime_reserve_bytes,
        });
    }
    Ok(breakdown)
}

/// Differentiable frozen-base LoRA session borrowing an immutable [`Qwen35Model`].
pub struct QwenTrainingSession<'a> {
    model: &'a Qwen35Model,
    plan: QwenLoraTargetPlan,
    base_dtype: Dtype,
    max_seq_len: usize,
    options: QwenDifferentiableOptions,
}

impl<'a> QwenTrainingSession<'a> {
    /// Construct a production differentiable training session, enforcing bf16-base-only training
    /// and validating the loaded [`Qwen35Model`] against `job_spec`.
    pub fn new(
        model: &'a Qwen35Model,
        job_spec: &NativeTrainingJobSpec,
        options: QwenDifferentiableOptions,
    ) -> Result<Self, QwenTrainingError> {
        Self::new_inner(model, job_spec, options, true)
    }

    /// Construct a differentiable training session that also permits a dense `Float32` reference
    /// base model (used exclusively for exact f32 numerical parity proofs against reference
    /// fixtures; still enforces all target, shape, unquantized, and non-adapter invariants).
    #[cfg(any(test, feature = "model-inference-proof"))]
    pub fn new_for_reference_proof(
        model: &'a Qwen35Model,
        job_spec: &NativeTrainingJobSpec,
        options: QwenDifferentiableOptions,
    ) -> Result<Self, QwenTrainingError> {
        Self::new_inner(model, job_spec, options, false)
    }

    pub(super) fn new_inner(
        model: &'a Qwen35Model,
        job_spec: &NativeTrainingJobSpec,
        options: QwenDifferentiableOptions,
        enforce_bf16_base: bool,
    ) -> Result<Self, QwenTrainingError> {
        job_spec.validate()?;
        if model.is_quantized() || model.resident_quant.is_some() {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: "quantized Qwen35Model is refused; native LoRA training requires a dense bf16 base".to_string(),
            });
        }
        if model.is_prism() {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: "Prism ternary Qwen35Model is refused; native LoRA training requires a dense bf16 base".to_string(),
            });
        }
        if model.native_projections {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: "native-packed (FP8/ConvRot) Qwen35Model is refused; native LoRA training requires a dense bf16 base".to_string(),
            });
        }
        if model.cfg.sensenova_loop.is_some() {
            return Err(QwenTrainingError::Unsupported {
                reason: "SenseNova Loop decoders are unsupported for native Qwen LoRA training"
                    .to_string(),
            });
        }
        let Qwen35Stack::Resident(layers) = &model.stack else {
            return Err(QwenTrainingError::Unsupported {
                reason: "native Qwen LoRA training requires a resident decoder stack (Sequential residency is unsupported)".to_string(),
            });
        };
        if model.adapter_workspace_per_token != 0 || layers.iter().any(layer_has_attached_adapters)
        {
            return Err(QwenTrainingError::Unsupported {
                reason: "clear any installed inference LoRA adapters before starting a differentiable training session".to_string(),
            });
        }

        let Some(lm_head) = &model.lm_head else {
            return Err(QwenTrainingError::Unsupported {
                reason: "headless Qwen35Model (`lm_head` absent) is unsupported for native LoRA training"
                    .to_string(),
            });
        };

        let base_dtype = inspect_loaded_base_dtype(model, lm_head, layers)?;
        if enforce_bf16_base {
            if base_dtype != Dtype::Bfloat16 {
                return Err(QwenTrainingError::NonBf16BaseRefused {
                    reason: format!(
                        "loaded Qwen35Model base matrix dtype is {base_dtype:?}; native training enforces bf16-base-only"
                    ),
                });
            }
        } else if !matches!(base_dtype, Dtype::Bfloat16 | Dtype::Float32) {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: format!(
                    "reference proof requires BF16 or F32 base model, got {base_dtype:?}"
                ),
            });
        }

        let geometry = geometry_from_qwen35_config(&model.cfg);
        let plan = QwenLoraTargetPlan::from_job_spec(job_spec, &geometry)?;
        if layers.len() != geometry.num_hidden_layers {
            return Err(QwenTrainingError::Unsupported {
                reason: format!(
                    "loaded layer count {} disagrees with config num_hidden_layers {}",
                    layers.len(),
                    geometry.num_hidden_layers
                ),
            });
        }

        Ok(Self {
            model,
            plan,
            base_dtype,
            max_seq_len: job_spec.max_seq_len,
            options,
        })
    }

    /// The resolved LoRA target plan.
    pub fn plan(&self) -> &QwenLoraTargetPlan {
        &self.plan
    }

    /// The inspected dense base weight dtype of the loaded [`Qwen35Model`].
    pub fn base_dtype(&self) -> Dtype {
        self.base_dtype
    }

    /// Initialize LoRA parameters in `dtype` (typically `Dtype::Float32` master weights).
    pub fn init_params(&self, dtype: Dtype) -> Result<QwenLoraParams, QwenTrainingError> {
        self.plan.init_params(dtype)
    }

    /// Export trained LoRA parameters as [`PeftTensorPayload`]s for `write_peft_adapter`.
    pub fn export_peft_payloads(
        &self,
        params: &QwenLoraParams,
        export_dtype: SafetensorsDType,
    ) -> Result<Vec<PeftTensorPayload>, QwenTrainingError> {
        self.plan.export_peft_payloads(params, export_dtype)
    }

    /// Run a differentiable forward pass returning `[B, S, vocab]` logits (materialized via
    /// [`MlxExecPolicy`]).
    pub fn forward_logits(
        &self,
        batch: &QwenTrainingBatch,
        params: &QwenLoraParams,
    ) -> Result<Array, QwenTrainingError> {
        self.plan.validate_params(params)?;
        let validated = batch.validate(self.model.cfg.vocab_size as usize, self.max_seq_len)?;
        let logits = with_op_mode(
            OpMode::Composable,
            || -> Result<Array, QwenTrainingError> {
                let prep = self.prepare_inputs(batch, &validated)?;
                let h_last =
                    self.run_all_layers(&prep.h0, &prep.cos, &prep.sin, &prep.lookup_rows, params)?;
                let normed = self.model.output_norm(&h_last)?;
                let logits = self.model.language_head()?.forward(&normed)?;
                Ok(logits)
            },
        )?;
        MlxExecPolicy::new()
            .materialize(&logits)
            .map_err(Error::from)?;
        Ok(logits)
    }

    /// Compute scalar masked cross-entropy loss without computing gradients.
    pub fn masked_loss(
        &self,
        batch: &QwenTrainingBatch,
        params: &QwenLoraParams,
    ) -> Result<f32, QwenTrainingError> {
        self.plan.validate_params(params)?;
        let validated = batch.validate(self.model.cfg.vocab_size as usize, self.max_seq_len)?;
        let loss_arr = with_op_mode(
            OpMode::Composable,
            || -> Result<Array, QwenTrainingError> {
                let prep = self.prepare_inputs(batch, &validated)?;
                let h_last =
                    self.run_all_layers(&prep.h0, &prep.cos, &prep.sin, &prep.lookup_rows, params)?;
                self.tail_masked_ce_loss(&h_last, &validated)
            },
        )?;
        MlxExecPolicy::new()
            .materialize(&loss_arr)
            .map_err(Error::from)?;
        Ok(loss_arr.item::<f32>())
    }

    /// Compute masked cross-entropy loss and exact gradients with respect to every LoRA parameter
    /// tensor in `params`. Honors `options.gradient_checkpointing` (per-layer reverse-mode
    /// `fallible_vjp` when `true`, whole-graph `keyed_value_and_grad` when `false`).
    pub fn value_and_grad(
        &self,
        batch: &QwenTrainingBatch,
        params: &QwenLoraParams,
    ) -> Result<QwenStepOutput, QwenTrainingError> {
        self.plan.validate_params(params)?;
        let validated = batch.validate(self.model.cfg.vocab_size as usize, self.max_seq_len)?;
        with_op_mode(OpMode::Composable, || {
            if self.options.gradient_checkpointing {
                self.value_and_grad_checkpointed(batch, &validated, params)
            } else {
                self.value_and_grad_whole_graph(batch, &validated, params)
            }
        })
    }

    fn collect_frozen_base_arrays(&self) -> Result<Vec<Array>, QwenTrainingError> {
        let mut arrays = Vec::new();
        self.model.embed_tokens.push_arrays(&mut arrays);
        if let Some(streams) = &self.model.streams {
            streams.push_arrays(&mut arrays);
        }
        let Qwen35Stack::Resident(layers) = &self.model.stack else {
            return Err(QwenTrainingError::Unsupported {
                reason: "frozen_base_digest requires a resident decoder stack".to_string(),
            });
        };
        let mut groups = Vec::new();
        for layer in layers {
            layer.push_param_groups(&mut groups);
        }
        for group in groups {
            arrays.extend(group);
        }
        match &self.model.norm {
            OutputNorm::Rms(w) => arrays.push(w.clone()),
            OutputNorm::Streams(m) => m.push_arrays(&mut arrays),
        }
        if let Some(head) = &self.model.lm_head {
            head.push_arrays(&mut arrays);
        }
        Ok(arrays)
    }

    /// Compute a SHA-256 digest over the exact raw bytes of every frozen base tensor held by
    /// `self.model` (embeddings, stream mixers, lookup tables' projections/norms/conv, sparse
    /// indexers, routers, expert banks, shared experts, GDN, attention, norms, lm_head).
    pub fn frozen_base_digest(&self) -> Result<String, QwenTrainingError> {
        let arrays = self.collect_frozen_base_arrays()?;
        let mut hasher = Sha256::new();
        hasher.update((arrays.len() as u64).to_le_bytes());
        for arr in &arrays {
            let c = contiguous(arr)?;
            MlxExecPolicy::new().materialize(&c).map_err(Error::from)?;
            hasher.update((c.ndim() as u64).to_le_bytes());
            for &dim in c.shape() {
                hasher.update((dim as i64).to_le_bytes());
            }
            hasher.update([dtype_tag(c.dtype())]);
            hash_array_raw_bytes(&c, &mut hasher)?;
        }
        Ok(format!("sha256:{:x}", hasher.finalize()))
    }

    /// Compute a fast head+tail SHA-256 fingerprint over every frozen base tensor in `self.model`
    /// (up to `max_elems_per_end` elements from head and tail of each flattened tensor) so large
    /// 35B/27B bf16 checkpoints verify frozen-base immutability without stalling on 68 GiB hashing.
    pub fn frozen_base_digest_sampled(
        &self,
        max_elems_per_end: usize,
    ) -> Result<String, QwenTrainingError> {
        let arrays = self.collect_frozen_base_arrays()?;
        let mut hasher = Sha256::new();
        hash_sampled_arrays(&arrays, max_elems_per_end, &mut hasher)?;
        Ok(format!("sha256:{:x}", hasher.finalize()))
    }

    /// Prepare frozen input embeddings `h0` (expanded across Qwen4 residual streams when applicable),
    /// RoPE `(cos, sin)`, and pre-read Qwen4 disk lookup rows (read once before autograd/recompute).
    fn prepare_inputs(
        &self,
        batch: &QwenTrainingBatch,
        validated: &ValidatedBatch,
    ) -> Result<PreparedInputs, QwenTrainingError> {
        let dt = self.base_dtype;
        let h_embed = self
            .model
            .embed_tokens
            .forward(&validated.input_ids_arr)?
            .as_dtype(dt)?;
        let h0 = match &self.model.streams {
            Some(streams) => qwen4::copy_to_streams(&h_embed, streams.count())?,
            None => h_embed,
        };
        let (cos, sin) = self.model.rope.cos_sin(validated.seq_len, 0, dt)?;
        let lookup_rows = match &self.model.streams {
            Some(streams) => streams.preload_lookup_rows(&batch.input_ids, dt)?,
            None => Vec::new(),
        };
        let mut to_eval: Vec<&Array> = vec![&h0, &cos, &sin];
        for (_, rows) in &lookup_rows {
            to_eval.push(rows);
        }
        MlxExecPolicy::new()
            .materialize_all(to_eval)
            .map_err(Error::from)?;
        Ok(PreparedInputs {
            h0,
            cos,
            sin,
            lookup_rows,
        })
    }

    fn run_all_layers(
        &self,
        h0: &Array,
        cos: &Array,
        sin: &Array,
        lookup_rows: &[(usize, Array)],
        params: &QwenLoraParams,
    ) -> Result<Array, QwenTrainingError> {
        let Qwen35Stack::Resident(layers) = &self.model.stack else {
            unreachable!("validated in constructor");
        };
        let mut h = h0.clone();
        for (layer_idx, layer) in layers.iter().enumerate() {
            let overlay = self.layer_overlay_from_map(layer_idx, params)?;
            h = self.run_one_layer(layer_idx, layer, &h, cos, sin, lookup_rows, &overlay)?;
        }
        Ok(h)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_layer(
        &self,
        layer_idx: usize,
        layer: &DecoderLayer,
        h_in: &Array,
        cos: &Array,
        sin: &Array,
        lookup_rows: &[(usize, Array)],
        overlay: &LayerLoraOverlay<'_>,
    ) -> Result<Array, QwenTrainingError> {
        let x = match &self.model.streams {
            Some(streams) => {
                streams.apply_preloaded_lookups(layer_idx, h_in, lookup_rows, self.model.eps)?
            }
            None => h_in.clone(),
        };
        forward_layer_differentiable(layer, &x, cos, sin, overlay).map_err(QwenTrainingError::from)
    }

    fn layer_overlay_from_map<'p>(
        &self,
        layer_idx: usize,
        params: &'p QwenLoraParams,
    ) -> Result<LayerLoraOverlay<'p>, QwenTrainingError> {
        let mut overlay = LayerLoraOverlay::default();
        for &entry_idx in self.plan.layer_entry_indices(layer_idx) {
            let entry = &self.plan.entries[entry_idx];
            let a =
                params
                    .get(&entry.lora_a_key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing LoRA A parameter `{}`", entry.lora_a_key),
                    })?;
            let b =
                params
                    .get(&entry.lora_b_key)
                    .ok_or_else(|| QwenTrainingError::InvalidBatch {
                        reason: format!("missing LoRA B parameter `{}`", entry.lora_b_key),
                    })?;
            overlay.insert(entry, a, b)?;
        }
        Ok(overlay)
    }

    /// Whole-graph `keyed_value_and_grad` across all layers (uncheckpointed).
    fn value_and_grad_whole_graph(
        &self,
        batch: &QwenTrainingBatch,
        validated: &ValidatedBatch,
        params: &QwenLoraParams,
    ) -> Result<QwenStepOutput, QwenTrainingError> {
        let prep = self.prepare_inputs(batch, validated)?;
        let loss_fn = |p: QwenLoraParams, _: i32| -> MlxResult<Vec<Array>> {
            let h_last = self
                .run_all_layers(&prep.h0, &prep.cos, &prep.sin, &prep.lookup_rows, &p)
                .map_err(mlx_err)?;
            let loss = self
                .tail_masked_ce_loss(&h_last, validated)
                .map_err(mlx_err)?;
            Ok(vec![loss])
        };
        let mut vg = keyed_value_and_grad(loss_fn);
        let (values, grads) = vg(params.clone(), 0)?;
        let loss_arr = values
            .into_iter()
            .next()
            .ok_or_else(|| QwenTrainingError::Backend(Error::Msg("empty loss output".into())))?;
        MlxExecPolicy::new()
            .materialize_all(std::iter::once(&loss_arr).chain(grads.values()))
            .map_err(Error::from)?;
        Ok(QwenStepOutput {
            loss: loss_arr.item::<f32>(),
            grads,
            mask_weight_sum: validated.mask_weight_sum,
        })
    }

    /// Per-layer reverse-mode gradient checkpointed backward (`fallible_vjp`) + sequence-chunked
    /// tail loss VJP: peak activation memory is O(1) active layer regardless of decoder depth.
    fn value_and_grad_checkpointed(
        &self,
        batch: &QwenTrainingBatch,
        validated: &ValidatedBatch,
        params: &QwenLoraParams,
    ) -> Result<QwenStepOutput, QwenTrainingError> {
        let Qwen35Stack::Resident(layers) = &self.model.stack else {
            unreachable!("validated in constructor");
        };
        let PreparedInputs {
            h0,
            cos,
            sin,
            lookup_rows,
        } = self.prepare_inputs(batch, validated)?;

        let mut saved =
            self.forward_layers_stashed(layers, h0, &cos, &sin, &lookup_rows, params)?;
        let h_last = saved.pop().expect("saved contains h_L");
        let (loss, cotangent) = self.tail_loss_and_vjp(&h_last, validated)?;
        let out_grads = self.backward_layers_checkpointed(
            layers,
            saved,
            &cos,
            &sin,
            &lookup_rows,
            params,
            cotangent,
        )?;

        Ok(QwenStepOutput {
            loss,
            grads: out_grads,
            mask_weight_sum: validated.mask_weight_sum,
        })
    }

    fn forward_layers_stashed(
        &self,
        layers: &[DecoderLayer],
        h0: Array,
        cos: &Array,
        sin: &Array,
        lookup_rows: &[(usize, Array)],
        params: &QwenLoraParams,
    ) -> Result<Vec<Array>, QwenTrainingError> {
        let mut saved = Vec::with_capacity(layers.len() + 1);
        saved.push(h0);
        for (layer_idx, layer) in layers.iter().enumerate() {
            let overlay = self.layer_overlay_from_map(layer_idx, params)?;
            let h_next = self.run_one_layer(
                layer_idx,
                layer,
                &saved[layer_idx],
                cos,
                sin,
                lookup_rows,
                &overlay,
            )?;
            MlxExecPolicy::new()
                .materialize(&h_next)
                .map_err(Error::from)?;
            saved.push(h_next);
        }
        Ok(saved)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_layers_checkpointed(
        &self,
        layers: &[DecoderLayer],
        saved: Vec<Array>,
        cos: &Array,
        sin: &Array,
        lookup_rows: &[(usize, Array)],
        params: &QwenLoraParams,
        cotangent: Array,
    ) -> Result<QwenLoraParams, QwenTrainingError> {
        backward_recomputed(
            &self.plan,
            saved,
            params,
            cotangent,
            |i| Ok(&layers[i]),
            |layer_idx, layer, entry_indices, xs| {
                let mut overlay = LayerLoraOverlay::default();
                for (slot, &entry_idx) in entry_indices.iter().enumerate() {
                    let entry = &self.plan.entries[entry_idx];
                    let a = &xs[1 + slot * 2];
                    let b = &xs[1 + slot * 2 + 1];
                    overlay.insert(entry, a, b).map_err(mlx_err)?;
                }
                let out = self
                    .run_one_layer(layer_idx, layer, &xs[0], cos, sin, lookup_rows, &overlay)
                    .map_err(mlx_err)?;
                Ok(out)
            },
        )
    }

    fn prepare_single_sequence_inputs(
        &self,
        input_ids: &[i32],
    ) -> Result<PreparedInputs, QwenTrainingError> {
        let s = i32::try_from(input_ids.len()).map_err(|_| QwenTrainingError::InvalidBatch {
            reason: "sequence length overflows i32".to_string(),
        })?;
        if s == 0 || input_ids.len() > self.max_seq_len {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "input sequence length {} must be in 1..={}",
                    input_ids.len(),
                    self.max_seq_len
                ),
            });
        }
        let vocab = self.model.cfg.vocab_size;
        for (pos, &tok) in input_ids.iter().enumerate() {
            if tok < 0 || tok >= vocab {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("input_ids[{pos}] = {tok} out of range for vocab_size {vocab}"),
                });
            }
        }
        let dt = self.base_dtype;
        let ids_arr = Array::from_slice(input_ids, &[1, s]);
        let h_embed = self.model.embed_tokens.forward(&ids_arr)?.as_dtype(dt)?;
        let h0 = match &self.model.streams {
            Some(streams) => qwen4::copy_to_streams(&h_embed, streams.count())?,
            None => h_embed,
        };
        let (cos, sin) = self.model.rope.cos_sin(s, 0, dt)?;
        let lookup_rows = match &self.model.streams {
            Some(streams) => streams.preload_lookup_rows(&[input_ids.to_vec()], dt)?,
            None => Vec::new(),
        };
        let mut to_eval: Vec<&Array> = vec![&h0, &cos, &sin];
        for (_, rows) in &lookup_rows {
            to_eval.push(rows);
        }
        MlxExecPolicy::new()
            .materialize_all(to_eval)
            .map_err(Error::from)?;
        Ok(PreparedInputs {
            h0,
            cos,
            sin,
            lookup_rows,
        })
    }
}

/// Re-open or borrow one frozen layer outside the transform. Only the
/// boundary activation and this layer's trainable factors are VJP primals.
fn backward_recomputed<P: Copy, G, L>(
    plan: &QwenLoraTargetPlan<P, G>,
    mut saved: Vec<Array>,
    params: &QwenLoraParams,
    mut cotangent: Array,
    prepare: impl Fn(usize) -> Result<L, QwenTrainingError>,
    forward: impl Fn(usize, &L, &[usize], &[Array]) -> MlxResult<Array>,
) -> Result<QwenLoraParams, QwenTrainingError> {
    let mut out_grads: QwenLoraParams = HashMap::with_capacity(params.len());
    for layer_idx in (0..plan.per_layer.len()).rev() {
        let h_in = saved.pop().expect("saved contains h_l");
        let entry_indices = plan.layer_entry_indices(layer_idx);
        let mut primals = Vec::with_capacity(1 + entry_indices.len() * 2);
        primals.push(h_in);
        for &entry_idx in entry_indices {
            let entry = &plan.entries[entry_idx];
            primals.push(params[&entry.lora_a_key].clone());
            primals.push(params[&entry.lora_b_key].clone());
        }

        let layer = prepare(layer_idx)?;
        let (_, grads) = fallible_vjp(
            |xs: &[Array]| -> MlxResult<Vec<Array>> {
                let out = forward(layer_idx, &layer, entry_indices, xs)?;
                Ok(vec![out])
            },
            &primals,
            std::slice::from_ref(&cotangent),
        )?;

        let mut grad_iter = grads.into_iter();
        let next_cotangent = grad_iter.next().ok_or_else(|| {
            QwenTrainingError::Backend(Error::Msg(format!(
                "MLX training: layer {layer_idx} vjp returned no input cotangent"
            )))
        })?;
        let mut layer_grads = Vec::with_capacity(entry_indices.len() * 2);
        for &entry_idx in entry_indices {
            let entry = &plan.entries[entry_idx];
            let ga = grad_iter.next().ok_or_else(|| {
                QwenTrainingError::Backend(Error::Msg(format!(
                    "MLX training: missing grad for `{}`",
                    entry.lora_a_key
                )))
            })?;
            let gb = grad_iter.next().ok_or_else(|| {
                QwenTrainingError::Backend(Error::Msg(format!(
                    "MLX training: missing grad for `{}`",
                    entry.lora_b_key
                )))
            })?;
            layer_grads.push((Rc::clone(&entry.lora_a_key), ga));
            layer_grads.push((Rc::clone(&entry.lora_b_key), gb));
        }
        let mut to_eval: Vec<&Array> = layer_grads.iter().map(|(_, g)| g).collect();
        if layer_idx > 0 {
            to_eval.push(&next_cotangent);
        }
        MlxExecPolicy::new()
            .materialize_all(to_eval)
            .map_err(Error::from)?;
        cotangent = next_cotangent;
        out_grads.extend(layer_grads);
    }
    Ok(out_grads)
}

/// Saved activations are per-layer boundaries only. The language head
/// and the interior of each layer are recomputed during reverse mode.
struct Tape {
    saved: Vec<Array>,
    cos: Array,
    sin: Array,
    lookup_rows: Vec<(usize, Array)>,
}

/// One optimizer/checkpoint and sampled-support implementation for native
/// MLX language decoders. Each decoder owns its frozen graph and PEFT schema.
trait NativeSession {
    type Target: Copy;
    type Geometry;
    fn targets(&self) -> &QwenLoraTargetPlan<Self::Target, Self::Geometry>;
    fn digest(&self) -> Result<String, QwenTrainingError>;
    fn logits(&self, h: &Array) -> MlxLlmResult<Array>;
    fn vocab_size(&self) -> i32;
    fn tail_chunk_tokens(&self) -> usize;
    fn check_cancel(&self) -> Result<(), QwenTrainingError> {
        Ok(())
    }
    fn stash(
        &self,
        ids: &[i32],
        params: Option<&QwenLoraParams>,
    ) -> Result<Tape, QwenTrainingError>;
    fn backward(
        &self,
        tape: Tape,
        params: &QwenLoraParams,
        cotangent: Array,
    ) -> Result<QwenLoraParams, QwenTrainingError>;
    fn microbatch(
        &self,
        batch: &QwenTrainingBatch,
        params: &QwenLoraParams,
    ) -> Result<QwenStepOutput, QwenTrainingError>;
    fn resume_params(&self, dir: &Path, digest: &str) -> Result<QwenLoraParams, QwenTrainingError>;
    fn write_adapter(
        &self,
        dir: &Path,
        config: &core_llm::training::PeftExportConfig,
        payloads: &[PeftTensorPayload<Self::Target>],
    ) -> Result<core_llm::training::PeftExportReceipt, QwenTrainingError>;

    fn tail_masked_ce_loss(
        &self,
        h_last: &Array,
        validated: &ValidatedBatch,
    ) -> Result<Array, QwenTrainingError> {
        let logits = self.logits(h_last)?;
        masked_cross_entropy_loss(&logits, &validated.target_ids_arr, &validated.loss_mask_arr)
    }

    /// Position-wise tail `output_norm -> lm_head -> masked_cross_entropy` forward + VJP, chunked
    /// along the sequence axis so peak logits memory stays O(`tail_chunk_tokens * vocab_size`).
    fn tail_loss_and_vjp(
        &self,
        h_last: &Array,
        validated: &ValidatedBatch,
    ) -> Result<(f32, Array), QwenTrainingError> {
        self.check_cancel()?;
        let s = validated.seq_len;
        let chunk = self.tail_chunk_tokens() as i32;
        if chunk <= 0 || s <= chunk {
            let (values, grads) = fallible_vjp(
                |xs: &[Array]| -> MlxResult<Vec<Array>> {
                    let loss = self
                        .tail_masked_ce_loss(&xs[0], validated)
                        .map_err(mlx_err)?;
                    Ok(vec![loss])
                },
                std::slice::from_ref(h_last),
                &[Array::from_f32(1.0)],
            )?;
            let loss_arr = &values[0];
            let cotangent = grads.into_iter().next().ok_or_else(|| {
                QwenTrainingError::Backend(Error::Msg("tail vjp returned no cotangent".into()))
            })?;
            MlxExecPolicy::new()
                .materialize_all([loss_arr, &cotangent])
                .map_err(Error::from)?;
            return Ok((loss_arr.item::<f32>(), cotangent));
        }

        let inv_total = 1.0f32 / validated.mask_weight_sum;
        let mut total_loss = 0.0f64;
        let mut grad_chunks = Vec::new();
        let mut start = 0;
        while start < s {
            self.check_cancel()?;
            let end = (start + chunk).min(s);
            let h_chunk = h_last.try_index((.., start..end, ..))?;
            let t_chunk = validated.target_ids_arr.try_index((.., start..end))?;
            let m_chunk = validated.loss_mask_arr.try_index((.., start..end))?;
            let (values, grads) = fallible_vjp(
                |xs: &[Array]| -> MlxResult<Vec<Array>> {
                    let logits = self.logits(&xs[0]).map_err(mlx_err)?;
                    let weighted_nll =
                        masked_cross_entropy_sum(&logits, &t_chunk, &m_chunk).map_err(mlx_err)?;
                    let scaled = multiply(&weighted_nll, Array::from_f32(inv_total))?;
                    Ok(vec![scaled])
                },
                &[h_chunk],
                &[Array::from_f32(1.0)],
            )?;
            let chunk_loss = &values[0];
            let chunk_grad = grads.into_iter().next().ok_or_else(|| {
                QwenTrainingError::Backend(Error::Msg(
                    "chunked tail vjp returned no cotangent".into(),
                ))
            })?;
            MlxExecPolicy::new()
                .materialize_all([chunk_loss, &chunk_grad])
                .map_err(Error::from)?;
            total_loss += f64::from(chunk_loss.item::<f32>());
            grad_chunks.push(chunk_grad);
            start = end;
        }
        let refs: Vec<&Array> = grad_chunks.iter().collect();
        let cotangent = concatenate_axis(&refs, 1)?;
        MlxExecPolicy::new()
            .materialize(&cotangent)
            .map_err(Error::from)?;
        Ok((total_loss as f32, cotangent))
    }

    /// Evaluate each distinct frozen support against one shared teacher-forced history.
    fn grpo_history_ref_logprobs(
        &self,
        turns: &mut [MlxGrpoTurnInput<'_>],
    ) -> Result<(), QwenTrainingError> {
        let mut tape = self.stash(turns[0].input_ids, None)?;
        let h = tape.saved.pop().expect("saved contains h_L");
        let g = turns[0].sampled_ids.len();
        let tail_start = (turns[0].prompt_len - 1) as i32;
        let chunk_size = self.tail_chunk_tokens().max(1);
        for offset in (0..g).step_by(chunk_size) {
            self.check_cancel()?;
            let len = chunk_size.min(g - offset);
            let s0 = tail_start + offset as i32;
            let h_chunk = h.try_index((.., s0..s0 + len as i32, ..))?;
            let logits = self.logits(&h_chunk)?;
            for turn in turns.iter_mut() {
                self.check_cancel()?;
                let out = turn
                    .ref_logprobs
                    .get_or_insert_with(|| Vec::with_capacity(g));
                let sampling_support = turn.sampling_support;
                let temperature = grpo_logprob_temperature(sampling_support) as f32;
                let inv_temp = Array::from_f32(1.0f32 / temperature);
                let chunk_ids = &turn.sampled_ids[offset..offset + len];
                let tok_arr = Array::from_slice(chunk_ids, &[1, len as i32]);
                let filtered = if grpo_support_requires_filtering(sampling_support) {
                    let sampled_u32: Vec<u32> = chunk_ids.iter().map(|&id| id as u32).collect();
                    MlxGrpoFilteredSupport::from_logits_and_support(
                        &logits,
                        &sampled_u32,
                        sampling_support,
                    )?
                } else {
                    None
                };
                let scaled = multiply(&logits.as_dtype(Dtype::Float32)?, &inv_temp)?;
                let picked = mlx_processed_selected_logprobs(&scaled, &tok_arr, filtered.as_ref())?
                    .squeeze_axes(&[0])?;
                let picked_c = contiguous(&picked)?;
                MlxExecPolicy::new()
                    .materialize(&picked_c)
                    .map_err(Error::from)?;
                let picked_slice = picked_c.as_slice::<f32>();
                if let Some(plan) = &filtered {
                    for (i, &lp) in picked_slice.iter().enumerate() {
                        if plan.in_support[i] {
                            out.push(lp);
                        } else {
                            out.push(f32::NEG_INFINITY);
                        }
                    }
                } else {
                    out.extend_from_slice(picked_slice);
                }
            }
        }
        Ok(())
    }

    /// A singleton uses the original direct hidden-state VJP. For several actions
    /// on exactly the same inputs, differentiate one at a time at FP32 logits.
    fn grpo_action_vjp(
        &self,
        turn: &MlxGrpoTurnInput<'_>,
        offset: usize,
        len: usize,
        h_chunk: &Array,
        shared_logits: Option<&Array>,
        output: &mut MlxGrpoTurnOutput,
    ) -> Result<Array, QwenTrainingError> {
        let tok_chunk =
            Array::from_slice(&turn.sampled_ids[offset..offset + len], &[1, len as i32]);
        let old_chunk = Array::from_slice(
            &turn.behavior_logprobs[offset..offset + len],
            &[1, len as i32],
        );
        let mask_chunk = Array::from_slice(
            &turn.sampled_action_mask[offset..offset + len],
            &[1, len as i32],
        );
        let ref_chunk = turn
            .ref_logprobs
            .as_deref()
            .map(|r| Array::from_slice(&r[offset..offset + len], &[1, len as i32]));
        let filtered_support = if grpo_support_requires_filtering(turn.sampling_support) {
            let logits_det = match shared_logits {
                Some(x) => x.clone(),
                None => self.logits(h_chunk)?,
            };
            let sampled_u32: Vec<u32> = turn.sampled_ids[offset..offset + len]
                .iter()
                .map(|&id| id as u32)
                .collect();
            MlxGrpoFilteredSupport::from_logits_and_support(
                &logits_det,
                &sampled_u32,
                turn.sampling_support,
            )?
        } else {
            None
        };

        let (values, grads) = fallible_vjp_preserve_error(
            |xs: &[Array]| -> Result<Vec<Array>, QwenTrainingError> {
                let logits = if shared_logits.is_some() {
                    xs[0].clone()
                } else {
                    self.logits(&xs[0])?
                };
                let breakdown = mlx_grpo_surrogate_and_kl_loss_tensors(
                    &logits,
                    &tok_chunk,
                    &old_chunk,
                    ref_chunk.as_ref(),
                    &mask_chunk,
                    turn.sampling_support,
                    filtered_support.as_ref(),
                    turn.advantage,
                    turn.clip_eps_low,
                    turn.clip_eps_high,
                    turn.kl_beta as f32,
                    turn.group_token_denom,
                )?;
                Ok(vec![
                    breakdown.total_loss,
                    breakdown.policy_loss_sum,
                    breakdown.kl_sum,
                    breakdown.clipped_count,
                    breakdown.log_ratio_guard_count,
                    breakdown.kl_guard_count,
                ])
            },
            std::slice::from_ref(shared_logits.unwrap_or(h_chunk)),
            &[
                Array::from_f32(1.0),
                Array::from_f32(0.0),
                Array::from_f32(0.0),
                Array::from_f32(0.0),
                Array::from_f32(0.0),
                Array::from_f32(0.0),
            ],
        )?;

        let chunk_loss = &values[0];
        let chunk_pol = &values[1];
        let chunk_kl = &values[2];
        let chunk_clip = &values[3];
        let chunk_ratio_guard = &values[4];
        let chunk_kl_guard = &values[5];
        let chunk_grad = grads.into_iter().next().ok_or_else(|| {
            QwenTrainingError::Backend(Error::Msg(
                "GRPO chunked tail vjp returned no cotangent".into(),
            ))
        })?;
        MlxExecPolicy::new()
            .materialize_all([
                chunk_loss,
                chunk_pol,
                chunk_kl,
                chunk_clip,
                chunk_ratio_guard,
                chunk_kl_guard,
                &chunk_grad,
            ])
            .map_err(Error::from)?;
        output.total_loss_contrib += f64::from(chunk_loss.item::<f32>());
        output.policy_loss_sum += f64::from(chunk_pol.item::<f32>());
        output.kl_sum += f64::from(chunk_kl.item::<f32>());
        output.clipped_tokens += chunk_clip.item::<f32>().round().max(0.0) as usize;
        output.numerical_guard_activations.log_ratio = output
            .numerical_guard_activations
            .log_ratio
            .saturating_add(chunk_ratio_guard.item::<f32>().round().max(0.0) as usize);
        output.numerical_guard_activations.kl_delta = output
            .numerical_guard_activations
            .kl_delta
            .saturating_add(chunk_kl_guard.item::<f32>().round().max(0.0) as usize);
        Ok(chunk_grad)
    }

    fn grpo_history_value_and_grad(
        &self,
        turns: &mut [MlxGrpoTurnInput<'_>],
        params: &QwenLoraParams,
    ) -> Result<(Vec<MlxGrpoTurnOutput>, QwenLoraParams), QwenTrainingError> {
        self.targets().validate_params(params)?;
        validate_history(turns, self.vocab_size())?;
        for turn in turns.iter_mut() {
            turn.ref_logprobs = None;
        }
        with_op_mode(OpMode::Composable, || {
            if turns[0].kl_beta > 0. {
                self.grpo_history_ref_logprobs(turns)?;
            }
            let mut tape = self.stash(turns[0].input_ids, Some(params))?;
            let h_last = tape.saved.pop().expect("saved contains h_L");
            let tail_start = (turns[0].prompt_len - 1) as i32;
            let g = turns[0].sampled_ids.len();
            let chunk_size = self.tail_chunk_tokens().max(1);
            let mut grad_chunks = Vec::new();
            if tail_start > 0 {
                let mut prefix_shape = h_last.shape().to_vec();
                prefix_shape[1] = tail_start;
                grad_chunks.push(zeros_dtype(&prefix_shape, h_last.dtype())?);
            }
            let mut outputs = vec![MlxGrpoTurnOutput::default(); turns.len()];
            for offset in (0..g).step_by(chunk_size) {
                self.check_cancel()?;
                let len = chunk_size.min(g - offset);
                let s0 = tail_start + offset as i32;
                let h = h_last.try_index((.., s0..s0 + len as i32, ..))?;
                if turns.len() == 1 {
                    grad_chunks.push(self.grpo_action_vjp(
                        &turns[0],
                        offset,
                        len,
                        &h,
                        None,
                        &mut outputs[0],
                    )?);
                    continue;
                }

                // Bound peak vocabulary memory to one chunk regardless of group size.
                // Materialize every partial sum before constructing the next action.
                let logits = self.logits(&h)?.as_dtype(Dtype::Float32)?;
                let policy = MlxExecPolicy::new();
                let mut dy = zeros_dtype(logits.shape(), Dtype::Float32)?;
                for (turn, output) in turns.iter().zip(&mut outputs) {
                    self.check_cancel()?;
                    let grad =
                        self.grpo_action_vjp(turn, offset, len, &h, Some(&logits), output)?;
                    dy = add(&dy, &grad)?;
                    policy.materialize(&dy).map_err(Error::from)?;
                }
                // Cross the BF16 projection and decoder boundary exactly once.
                let (_, mut gradients) = fallible_vjp(
                    |xs: &[Array]| -> MlxResult<Vec<Array>> {
                        Ok(vec![self.logits(&xs[0]).map_err(mlx_err)?])
                    },
                    &[h],
                    &[dy],
                )?;
                let grad = gradients.pop().ok_or_else(|| {
                    QwenTrainingError::Backend(Error::Msg(
                        "GRPO shared head returned no cotangent".into(),
                    ))
                })?;
                policy.materialize(&grad).map_err(Error::from)?;
                grad_chunks.push(grad);
            }
            drop(h_last);

            let refs: Vec<&Array> = grad_chunks.iter().collect();
            let cotangent = if refs.len() == 1 {
                grad_chunks.pop().expect("single chunk")
            } else {
                concatenate_axis(&refs, 1)?
            };
            MlxExecPolicy::new()
                .materialize(&cotangent)
                .map_err(Error::from)?;

            // 3. Reverse per-layer checkpointed VJP.
            let grads = self.backward(tape, params, cotangent)?;

            Ok((outputs, grads))
        })
    }
}

impl NativeSession for QwenTrainingSession<'_> {
    type Target = QwenLoraProjection;
    type Geometry = QwenAdapterGeometry;
    fn targets(&self) -> &QwenLoraTargetPlan {
        self.plan()
    }
    fn digest(&self) -> Result<String, QwenTrainingError> {
        supervised::compute_frozen_base_digest(self, self.model)
    }
    fn logits(&self, h: &Array) -> MlxLlmResult<Array> {
        self.model
            .language_head()?
            .forward(&self.model.output_norm(h)?)
    }
    fn vocab_size(&self) -> i32 {
        self.model.cfg.vocab_size
    }
    fn tail_chunk_tokens(&self) -> usize {
        self.options.tail_chunk_tokens
    }
    fn stash(
        &self,
        ids: &[i32],
        params: Option<&QwenLoraParams>,
    ) -> Result<Tape, QwenTrainingError> {
        let Qwen35Stack::Resident(layers) = &self.model.stack else {
            unreachable!("validated in constructor")
        };
        let PreparedInputs {
            h0,
            cos,
            sin,
            lookup_rows,
        } = self.prepare_single_sequence_inputs(ids)?;
        let saved = if let Some(params) = params {
            self.forward_layers_stashed(layers, h0, &cos, &sin, &lookup_rows, params)?
        } else {
            let mut h = h0;
            let overlay = LayerLoraOverlay::default();
            for (i, layer) in layers.iter().enumerate() {
                h = self.run_one_layer(i, layer, &h, &cos, &sin, &lookup_rows, &overlay)?;
                MlxExecPolicy::new().materialize(&h).map_err(Error::from)?;
            }
            vec![h]
        };
        Ok(Tape {
            saved,
            cos,
            sin,
            lookup_rows,
        })
    }
    fn backward(
        &self,
        tape: Tape,
        params: &QwenLoraParams,
        cotangent: Array,
    ) -> Result<QwenLoraParams, QwenTrainingError> {
        let Qwen35Stack::Resident(layers) = &self.model.stack else {
            unreachable!("validated in constructor")
        };
        self.backward_layers_checkpointed(
            layers,
            tape.saved,
            &tape.cos,
            &tape.sin,
            &tape.lookup_rows,
            params,
            cotangent,
        )
    }
    fn microbatch(
        &self,
        batch: &QwenTrainingBatch,
        params: &QwenLoraParams,
    ) -> Result<QwenStepOutput, QwenTrainingError> {
        self.value_and_grad(batch, params)
    }
    fn resume_params(&self, dir: &Path, digest: &str) -> Result<QwenLoraParams, QwenTrainingError> {
        supervised::load_lora_params_from_peft_dir_with_digest(self.plan(), dir, Some(digest))
    }
    fn write_adapter(
        &self,
        dir: &Path,
        config: &core_llm::training::PeftExportConfig,
        payloads: &[PeftTensorPayload],
    ) -> Result<core_llm::training::PeftExportReceipt, QwenTrainingError> {
        Ok(core_llm::training::write_peft_adapter(
            dir,
            config,
            &self.plan().geometry,
            payloads,
        )?)
    }
}

/// Inputs for one differentiable GRPO rollout turn on MLX.
pub(crate) struct MlxGrpoTurnInput<'a> {
    pub input_ids: &'a [i32],
    pub prompt_len: usize,
    pub sampled_ids: &'a [i32],
    pub behavior_logprobs: &'a [f32],
    pub ref_logprobs: Option<Vec<f32>>,
    pub sampled_action_mask: &'a [f32],
    pub sampling_support: &'a SamplingSupport,
    pub advantage: f32,
    pub clip_eps_low: f32,
    pub clip_eps_high: f32,
    pub kl_beta: f64,
    pub group_token_denom: f32,
}

fn validate_history(turns: &[MlxGrpoTurnInput<'_>], vocab: i32) -> Result<(), QwenTrainingError> {
    let first = turns
        .first()
        .ok_or_else(|| QwenTrainingError::InvalidBatch {
            reason: "empty GRPO history".into(),
        })?;
    for turn in turns {
        let g = turn.sampled_ids.len();
        if turn.prompt_len == 0
            || g == 0
            || (turn.prompt_len - 1).checked_add(g) != Some(turn.input_ids.len())
            || turn.behavior_logprobs.len() != g
            || turn.sampled_action_mask.len() != g
        {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "invalid GRPO turn dimensions: prompt_len={}, sampled={}, input_len={}, old_lp={}, mask={}",
                    turn.prompt_len,
                    g,
                    turn.input_ids.len(),
                    turn.behavior_logprobs.len(),
                    turn.sampled_action_mask.len()
                ),
            });
        }
        if turn.input_ids != first.input_ids
            || turn.prompt_len != first.prompt_len
            || turn.input_ids[turn.prompt_len..] != turn.sampled_ids[..g - 1]
            || turn.kl_beta != first.kl_beta
            || turn.group_token_denom != first.group_token_denom
        {
            return Err(QwenTrainingError::InvalidBatch {
                reason: "inconsistent GRPO history or group objective".into(),
            });
        }
        validate_grpo_sampling_support(turn.sampling_support, 0)?;

        for (idx, &tok) in turn.sampled_ids.iter().enumerate() {
            if tok < 0 || tok >= vocab {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "sampled_ids[{idx}] = {tok} out of range for vocab_size {vocab}"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Precomputed MLX gather tensors for `TopKTopPFiltered` GRPO log-probabilities so
/// [`mlx_grpo_surrogate_and_kl_loss_tensors`] remains 100% pure-graph inside `fallible_vjp`.
pub struct MlxGrpoFilteredSupport {
    pub indices: Array,
    pub valid_mask: Array,
    pub target_slots: Array,
    pub in_support: Vec<bool>,
}

impl MlxGrpoFilteredSupport {
    /// Materialize detached `[B, G, V]` `logits` outside `fallible_vjp` and build the exact
    /// padded gather plan matching `core_llm::training::sample_processed_with_logprob`.
    /// Returns `Ok(None)` when `support` requires no top-k / top-p filtering.
    pub fn from_logits_and_support(
        logits: &Array,
        sampled_ids: &[u32],
        support: &SamplingSupport,
    ) -> Result<Option<Self>, QwenTrainingError> {
        validate_grpo_sampling_support(support, 0)?;
        let shape = logits.shape();
        if shape.len() != 3 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "MlxGrpoFilteredSupport expects 3D [B, G, V] logits, got shape {shape:?}"
                ),
            });
        }
        let b = shape[0] as usize;
        let g = shape[1] as usize;
        let vocab = shape[2] as usize;
        if b == 0 || g == 0 || vocab == 0 || sampled_ids.len() != b * g {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "MlxGrpoFilteredSupport shape/token mismatch: logits={shape:?}, sampled_ids={}",
                    sampled_ids.len()
                ),
            });
        }
        if !grpo_support_requires_filtering(support) {
            return Ok(None);
        }
        let host_logits = to_f32_host(logits)?;
        let rows: Vec<&[f32]> = host_logits.chunks_exact(vocab).collect();
        let Some(plan) = build_grpo_filtered_support_plan(&rows, sampled_ids, support)? else {
            return Ok(None);
        };
        let k_max = plan.max_support_len as i32;
        Ok(Some(Self {
            indices: Array::from_slice(&plan.indices_i32, &[b as i32, g as i32, k_max]),
            valid_mask: Array::from_slice(&plan.valid_mask, &[b as i32, g as i32, k_max]),
            target_slots: Array::from_slice(&plan.target_slots_i32, &[b as i32, g as i32, 1]),
            in_support: plan.in_support,
        }))
    }
}

fn mlx_processed_selected_logprobs(
    scaled_logits: &Array,
    sampled_ids: &Array,
    filtered_support: Option<&MlxGrpoFilteredSupport>,
) -> Result<Array, QwenTrainingError> {
    match filtered_support {
        None => {
            let lp = log_softmax(scaled_logits, -1)?;
            let idx = sampled_ids.expand_dims(-1)?;
            Ok(take_along_axis(&lp, &idx, -1)?.squeeze_axes(&[-1])?)
        }
        Some(plan) => {
            let l_shape = scaled_logits.shape();
            let i_shape = plan.indices.shape();
            let m_shape = plan.valid_mask.shape();
            let t_shape = plan.target_slots.shape();
            if l_shape.len() != 3
                || i_shape.len() != 3
                || i_shape[0] != l_shape[0]
                || i_shape[1] != l_shape[1]
                || i_shape[2] <= 0
                || m_shape != i_shape
                || t_shape != [l_shape[0], l_shape[1], 1]
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "MlxGrpoFilteredSupport shape mismatch: logits={l_shape:?}, indices={i_shape:?}, mask={m_shape:?}, target_slots={t_shape:?}"
                    ),
                });
            }
            let gathered = take_along_axis(scaled_logits, &plan.indices, -1)?;
            let max_val = mlx_rs::stop_gradient(gathered.max_axis(-1, true)?)?;
            let shifted = subtract(&gathered, &max_val)?;
            let exp_valid = multiply(&exp(&shifted)?, &plan.valid_mask)?;
            let lse = log(&sum_axis(&exp_valid, -1, true)?)?;
            let target_shifted = take_along_axis(&shifted, &plan.target_slots, -1)?;
            Ok(subtract(&target_shifted, &lse)?.squeeze_axes(&[-1])?)
        }
    }
}

/// Outputs for one differentiable GRPO rollout turn on MLX.
#[derive(Clone, Default)]
pub(crate) struct MlxGrpoTurnOutput {
    pub total_loss_contrib: f64,
    pub policy_loss_sum: f64,
    pub kl_sum: f64,
    pub clipped_tokens: usize,
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// Differentiable tensor breakdown of one GRPO chunk's clipped surrogate + Schulman k3 KL loss.
pub struct MlxGrpoLossTensors {
    pub total_loss: Array,
    pub policy_loss_sum: Array,
    pub kl_sum: Array,
    pub clipped_count: Array,
    pub log_ratio_guard_count: Array,
    pub kl_guard_count: Array,
    /// Exact graph intermediates for the independent, manual arithmetic comparison.
    #[cfg(all(test, feature = "model-inference-proof"))]
    probe: (Array, Array, Array),
}

/// Pure-graph implementation of the single canonical `core_llm::training::guard_grpo_log_delta`
/// contract:
/// - `|delta| <= GRPO_LOG_RATIO_CLAMP`: identity (`derivative = 1.0`, `activated = 0.0`)
/// - `|delta| > GRPO_LOG_RATIO_CLAMP`: detached `±GRPO_LOG_RATIO_CLAMP` (`derivative = 0.0`,
///   `activated = 1.0`)
fn mlx_apply_grpo_log_delta_guard(delta: &Array) -> Result<(Array, Array), QwenTrainingError> {
    let clamp_lim = core_llm::training::GRPO_LOG_RATIO_CLAMP as f32;
    let hi = Array::from_f32(clamp_lim);
    let lo = Array::from_f32(-clamp_lim);
    let delta_det = mlx_rs::stop_gradient(delta)?;
    let above = delta_det.gt(&hi)?.as_dtype(Dtype::Float32)?;
    let below = delta_det.lt(&lo)?.as_dtype(Dtype::Float32)?;
    let activated = mlx_rs::stop_gradient(add(&above, &below)?)?;
    let one = Array::from_f32(1.0);
    let unguarded = subtract(&one, &activated)?;
    let clamped_det = mlx_rs::stop_gradient(clip(&delta_det, (-clamp_lim, clamp_lim))?)?;
    let guarded = add(
        &multiply(&unguarded, delta)?,
        &multiply(&activated, &clamped_det)?,
    )?;
    Ok((guarded, activated))
}

/// Differentiable MLX GRPO clipped surrogate + optional Schulman k3 KL loss over `[B, G, V]`
/// logits matching `core_llm::training::grpo_reference_group_loss_f64` bit-for-bit in math.
///
/// Uses a detached active-clip indicator so on-policy ties (`ratio == 1.0`) have exact analytical
/// gradients without `minimum()` tie-breaking ambiguity.
#[allow(clippy::too_many_arguments)]
pub fn mlx_grpo_surrogate_and_kl_loss_tensors(
    logits: &Array,
    sampled_ids: &Array,
    behavior_logprobs: &Array,
    ref_logprobs: Option<&Array>,
    sampled_action_mask: &Array,
    sampling_support: &SamplingSupport,
    filtered_support: Option<&MlxGrpoFilteredSupport>,
    advantage: f32,
    clip_eps_low: f32,
    clip_eps_high: f32,
    kl_beta: f32,
    token_denom: f32,
) -> Result<MlxGrpoLossTensors, QwenTrainingError> {
    validate_grpo_sampling_support(sampling_support, 0)?;
    let requires_filtering = grpo_support_requires_filtering(sampling_support);
    if requires_filtering && filtered_support.is_none() {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "MlxGrpoFilteredSupport plan is required for TopKTopPFiltered GRPO loss"
                .to_string(),
        });
    }
    if !requires_filtering && filtered_support.is_some() {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "unexpected MlxGrpoFilteredSupport plan for unfiltered FullSoftmax GRPO loss"
                .to_string(),
        });
    }
    let temperature = grpo_logprob_temperature(sampling_support) as f32;
    if !token_denom.is_finite() || token_denom <= 0.0 {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!("GRPO token_denom must be finite and > 0, got {token_denom}"),
        });
    }
    if !advantage.is_finite()
        || !clip_eps_low.is_finite()
        || !clip_eps_high.is_finite()
        || !kl_beta.is_finite()
        || kl_beta < 0.0
    {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "GRPO scalar hyperparameters must be finite (adv={advantage}, eps_low={clip_eps_low}, eps_high={clip_eps_high}, kl_beta={kl_beta})"
            ),
        });
    }
    if kl_beta > 0.0 && ref_logprobs.is_none() {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "ref_logprobs required when kl_beta > 0".to_string(),
        });
    }

    // Validate non-traced mask, behavior logprobs, filtered support membership, and (when
    // kl_beta > 0) reference logprobs. Sanitize masked-out slots so `-inf` never enters autograd.
    let mask_host = to_f32_host(sampled_action_mask)?;
    let old_host = to_f32_host(behavior_logprobs)?;
    let ids_c = contiguous(&sampled_ids.as_dtype(Dtype::Int32)?)?;
    MlxExecPolicy::new()
        .materialize(&ids_c)
        .map_err(Error::from)?;
    let ids_host = ids_c.as_slice::<i32>();
    let n = mask_host.len();
    if old_host.len() != n || ids_host.len() != n {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "GRPO MLX shape mismatch: mask={n}, behavior_logprobs={}, sampled_ids={}",
                old_host.len(),
                ids_host.len()
            ),
        });
    }
    if let Some(plan) = filtered_support {
        if plan.in_support.len() != n {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "MlxGrpoFilteredSupport in_support len {} != {n}",
                    plan.in_support.len()
                ),
            });
        }
    }
    let ref_host_opt = if kl_beta > 0.0 {
        let host = to_f32_host(ref_logprobs.expect("checked above"))?;
        if host.len() != n {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("GRPO MLX ref_logprobs len {} != {n}", host.len()),
            });
        }
        Some(host)
    } else {
        None
    };

    let mut old_safe = Vec::with_capacity(n);
    let mut ref_safe = Vec::with_capacity(if kl_beta > 0.0 { n } else { 0 });
    for i in 0..n {
        let m = mask_host[i];
        if !m.is_finite() || m < 0.0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("sampled_action_mask[{i}] must be finite and >= 0, got {m}"),
            });
        }
        if m == 0.0 {
            old_safe.push(0.0f32);
            if kl_beta > 0.0 {
                ref_safe.push(0.0f32);
            }
            continue;
        }
        let tok_id = u32::try_from(ids_host[i]).ok();
        if let Some(plan) = filtered_support {
            if !plan.in_support[i] {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "current".to_string(),
                    step: i,
                    token_id: tok_id,
                    reason: "required action falls outside filtered current policy support"
                        .to_string(),
                }
                .into());
            }
        }
        let old_lp_i = old_host[i];
        if old_lp_i == f32::NEG_INFINITY {
            return Err(TrainingContractError::GrpoZeroSupportAction {
                distribution: "behavior".to_string(),
                step: i,
                token_id: tok_id,
                reason: "required action has zero probability (-inf logprob) under behavior policy"
                    .to_string(),
            }
            .into());
        }
        if !old_lp_i.is_finite() || old_lp_i > 0.0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("behavior_logprobs[{i}] must be finite and <= 0.0, got {old_lp_i}"),
            });
        }
        old_safe.push(old_lp_i);
        if let Some(ref_host) = &ref_host_opt {
            let ref_lp_i = ref_host[i];
            if ref_lp_i == f32::NEG_INFINITY {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "reference".to_string(),
                    step: i,
                    token_id: tok_id,
                    reason:
                        "required action falls outside filtered frozen reference support with kl_beta > 0"
                            .to_string(),
                }
                .into());
            }
            if !ref_lp_i.is_finite() || ref_lp_i > 0.0 {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("ref_logprobs[{i}] must be finite and <= 0.0, got {ref_lp_i}"),
                });
            }
            ref_safe.push(ref_lp_i);
        }
    }

    let inv_temp = Array::from_f32(1.0f32 / temperature);
    let logits_f32 = multiply(&logits.as_dtype(Dtype::Float32)?, &inv_temp)?;
    let cur_lp = mlx_processed_selected_logprobs(&logits_f32, sampled_ids, filtered_support)?;

    let old_lp = Array::from_slice(&old_safe, behavior_logprobs.shape());
    let (log_ratio, ratio_guard_active) =
        mlx_apply_grpo_log_delta_guard(&subtract(&cur_lp, &old_lp)?)?;
    let ratio = exp(&log_ratio)?;
    let ratio_det = mlx_rs::stop_gradient(&ratio)?;

    let lo = 1.0f32 - clip_eps_low;
    let hi = 1.0f32 + clip_eps_high;
    let clipped_ratio_det = clip(&ratio_det, (lo, hi))?;
    let adv_arr = Array::from_f32(advantage);

    let is_clipped_bool = if advantage > 0.0 {
        ratio_det.gt(Array::from_f32(hi))?
    } else if advantage < 0.0 {
        ratio_det.lt(Array::from_f32(lo))?
    } else {
        ratio_det.lt(Array::from_f32(f32::NEG_INFINITY))?
    };
    let is_clipped = mlx_rs::stop_gradient(is_clipped_bool.as_dtype(Dtype::Float32)?)?;
    let one = Array::from_f32(1.0);
    let unclipped_weight = subtract(&one, &is_clipped)?;

    let unclipped_term = multiply(&ratio, &adv_arr)?;
    let clipped_term = multiply(&clipped_ratio_det, &adv_arr)?;
    let surrogate = add(
        &multiply(&unclipped_weight, &unclipped_term)?,
        &multiply(&is_clipped, &clipped_term)?,
    )?;
    let policy_loss_tok = negative(&surrogate)?;

    let mask_f32 = sampled_action_mask.as_dtype(Dtype::Float32)?;
    let masked_policy = multiply(&policy_loss_tok, &mask_f32)?;
    let policy_loss_sum = sum(&masked_policy, None)?;
    let clipped_count = sum(&multiply(&is_clipped, &mask_f32)?, None)?;
    let log_ratio_guard_count = sum(&multiply(&ratio_guard_active, &mask_f32)?, None)?;

    let (kl_sum, kl_guard_count) = if kl_beta > 0.0 {
        let ref_lp = Array::from_slice(&ref_safe, ref_logprobs.expect("checked above").shape());
        let (kl_delta, kl_guard_active) =
            mlx_apply_grpo_log_delta_guard(&subtract(&ref_lp, &cur_lp)?)?;
        let kl_tok = subtract(&subtract(&exp(&kl_delta)?, &kl_delta)?, &one)?;
        (
            sum(&multiply(&kl_tok, &mask_f32)?, None)?,
            sum(&multiply(&kl_guard_active, &mask_f32)?, None)?,
        )
    } else {
        (Array::from_f32(0.0), Array::from_f32(0.0))
    };

    let weighted_total = if kl_beta > 0.0 {
        add(
            &policy_loss_sum,
            &multiply(Array::from_f32(kl_beta), &kl_sum)?,
        )?
    } else {
        policy_loss_sum.clone()
    };
    let total_loss = divide(&weighted_total, Array::from_f32(token_denom))?;

    Ok(MlxGrpoLossTensors {
        total_loss,
        policy_loss_sum,
        kl_sum,
        clipped_count,
        log_ratio_guard_count,
        kl_guard_count,
        #[cfg(all(test, feature = "model-inference-proof"))]
        probe: (cur_lp, ratio, clipped_ratio_det),
    })
}

/// Compute global L2 norm across all gradients in `grads` (evaluated in f64 on host after
/// materialization via [`MlxExecPolicy`]).
pub fn global_grad_norm(grads: &QwenLoraParams) -> Result<f64, QwenTrainingError> {
    let mut keys: Vec<&Rc<str>> = grads.keys().collect();
    keys.sort();
    let mut sq_sums = Vec::with_capacity(keys.len());
    for key in &keys {
        let g = grads[*key].as_dtype(Dtype::Float32)?;
        let sq = sum(&multiply(&g, &g)?, None)?;
        sq_sums.push(sq);
    }
    MlxExecPolicy::new()
        .materialize_all(sq_sums.iter())
        .map_err(Error::from)?;
    let mut total_sq = 0.0f64;
    for sq in &sq_sums {
        let v = f64::from(sq.item::<f32>());
        if !v.is_finite() {
            return Ok(f64::NAN);
        }
        total_sq += v;
    }
    Ok(total_sq.sqrt())
}

/// Numerically stable masked cross-entropy loss in `Float32`:
/// `sum(loss_mask * (-log_softmax(logits)[target_ids])) / sum(loss_mask)`.
pub fn masked_cross_entropy_loss(
    logits: &Array,
    target_ids: &Array,
    loss_mask: &Array,
) -> Result<Array, QwenTrainingError> {
    let weighted_sum = masked_cross_entropy_sum(logits, target_ids, loss_mask)?;
    let mask_f32 = loss_mask.as_dtype(Dtype::Float32)?;
    let denom = sum(&mask_f32, None)?;
    Ok(divide(&weighted_sum, &denom)?)
}

fn masked_cross_entropy_sum(
    logits: &Array,
    target_ids: &Array,
    loss_mask: &Array,
) -> Result<Array, QwenTrainingError> {
    let logits_f32 = logits.as_dtype(Dtype::Float32)?;
    let lp = log_softmax(&logits_f32, -1)?;
    let idx = target_ids.expand_dims(-1)?;
    let picked = take_along_axis(&lp, &idx, -1)?.squeeze_axes(&[-1])?;
    let nll = negative(&picked)?;
    let mask_f32 = loss_mask.as_dtype(Dtype::Float32)?;
    Ok(sum(&multiply(&nll, &mask_f32)?, None)?)
}

// -------------------------------------------------------------------------------------------------
// Functional per-layer LoRA overlay & immutable-base differentiable layer forward
// -------------------------------------------------------------------------------------------------

type LoraRef<'a> = (&'a Array, &'a Array, f32);

#[derive(Default)]
struct LayerLoraOverlay<'a> {
    // Full-attention projections
    q_proj: Option<LoraRef<'a>>,
    k_proj: Option<LoraRef<'a>>,
    v_proj: Option<LoraRef<'a>>,
    o_proj: Option<LoraRef<'a>>,
    // Gated DeltaNet linear-attention projections
    in_proj_qkv: Option<LoraRef<'a>>,
    in_proj_z: Option<LoraRef<'a>>,
    in_proj_a: Option<LoraRef<'a>>,
    in_proj_b: Option<LoraRef<'a>>,
    out_proj: Option<LoraRef<'a>>,
    // Dense MLP (Qwen3.8)
    mlp_gate: Option<LoraRef<'a>>,
    mlp_up: Option<LoraRef<'a>>,
    mlp_down: Option<LoraRef<'a>>,
    // MoE shared expert (Qwen4)
    shared_gate: Option<LoraRef<'a>>,
    shared_up: Option<LoraRef<'a>>,
    shared_down: Option<LoraRef<'a>>,
    // MoE routed experts (Qwen4)
    experts_gate_up: Option<ExpertLora>,
    experts_down: Option<ExpertLora>,
}

impl<'a> LayerLoraOverlay<'a> {
    fn insert(
        &mut self,
        entry: &QwenLoraTargetEntry,
        a: &'a Array,
        b: &'a Array,
    ) -> Result<(), QwenTrainingError> {
        use QwenLoraProjection as P;
        match entry.projection {
            P::SelfAttnQProj => self.q_proj = Some((a, b, entry.scale)),
            P::SelfAttnKProj => self.k_proj = Some((a, b, entry.scale)),
            P::SelfAttnVProj => self.v_proj = Some((a, b, entry.scale)),
            P::SelfAttnOProj => self.o_proj = Some((a, b, entry.scale)),
            P::LinearAttnInProjQkv => self.in_proj_qkv = Some((a, b, entry.scale)),
            P::LinearAttnInProjZ => self.in_proj_z = Some((a, b, entry.scale)),
            P::LinearAttnInProjA => self.in_proj_a = Some((a, b, entry.scale)),
            P::LinearAttnInProjB => self.in_proj_b = Some((a, b, entry.scale)),
            P::LinearAttnOutProj => self.out_proj = Some((a, b, entry.scale)),
            P::MlpGateProj => self.mlp_gate = Some((a, b, entry.scale)),
            P::MlpUpProj => self.mlp_up = Some((a, b, entry.scale)),
            P::MlpDownProj => self.mlp_down = Some((a, b, entry.scale)),
            P::MlpSharedExpertGateProj => self.shared_gate = Some((a, b, entry.scale)),
            P::MlpSharedExpertUpProj => self.shared_up = Some((a, b, entry.scale)),
            P::MlpSharedExpertDownProj => self.shared_down = Some((a, b, entry.scale)),
            P::MlpExpertsGateUpProj => {
                self.experts_gate_up = Some(ExpertLora::new(
                    a,
                    b,
                    entry.num_experts as i32,
                    entry.rank as i32,
                    entry.scale,
                )?);
            }
            P::MlpExpertsDownProj => {
                self.experts_down = Some(ExpertLora::new(
                    a,
                    b,
                    entry.num_experts as i32,
                    entry.rank as i32,
                    entry.scale,
                )?);
            }
        }
        Ok(())
    }
}

fn add_lora_residual(x: &Array, base: Array, lora: Option<LoraRef<'_>>) -> MlxLlmResult<Array> {
    let Some((lora_a, lora_b, scale)) = lora else {
        return Ok(base);
    };
    if scale == 0.0 {
        return Ok(base);
    }
    let x_a = if x.dtype() == lora_a.dtype() {
        x.clone()
    } else {
        x.as_dtype(lora_a.dtype())?
    };
    let low = matmul(&x_a, lora_a.t())?;
    let delta = matmul(&low, lora_b.t())?;
    let scaled = multiply(&delta, Array::from_f32(scale).as_dtype(delta.dtype())?)?;
    let residual = if scaled.dtype() == base.dtype() {
        scaled
    } else {
        scaled.as_dtype(base.dtype())?
    };
    Ok(add(&base, &residual)?)
}

fn project_with_lora(
    projection: &Projection,
    x: &Array,
    precision: PrecisionProfile,
    lora: Option<LoraRef<'_>>,
) -> MlxLlmResult<Array> {
    let base = precision.project(projection, x)?;
    add_lora_residual(x, base, lora)
}

fn forward_layer_differentiable(
    layer: &DecoderLayer,
    x: &Array,
    cos: &Array,
    sin: &Array,
    overlay: &LayerLoraOverlay<'_>,
) -> MlxLlmResult<Array> {
    match &layer.residual {
        Residual::Normed {
            input_ln,
            post_ln,
            routed,
        } => {
            if routed.is_some() {
                return Err(Error::Unsupported(
                    "routed SenseNova residual blocks are unsupported for Qwen training".into(),
                ));
            }
            let norm_in = layer.precision.norm(x, input_ln, layer.eps)?;
            let mixed = forward_mixer_differentiable(&layer.mixer, &norm_in, cos, sin, overlay)?;
            let h = add(x, &mixed)?;
            let norm_post = layer.precision.norm(&h, post_ln, layer.eps)?;
            let ffn_out =
                forward_ffn_differentiable(&layer.ffn, &norm_post, layer.precision, overlay)?;
            Ok(add(&h, &ffn_out)?)
        }
        Residual::Streams { attention, ffn } => {
            let (attn_in, attn_normed) = attention.read(x, layer.eps)?;
            let mixed = forward_mixer_differentiable(&layer.mixer, &attn_in, cos, sin, overlay)?;
            let h = attention.write(x, &attn_normed, &mixed)?;
            let (ffn_in, ffn_normed) = ffn.read(&h, layer.eps)?;
            let ffn_out =
                forward_ffn_differentiable(&layer.ffn, &ffn_in, layer.precision, overlay)?;
            ffn.write(&h, &ffn_normed, &ffn_out)
        }
    }
}

fn forward_mixer_differentiable(
    mixer: &Mixer,
    x: &Array,
    cos: &Array,
    sin: &Array,
    overlay: &LayerLoraOverlay<'_>,
) -> MlxLlmResult<Array> {
    match mixer {
        Mixer::Delta(delta) => forward_gdn_differentiable(delta, x, overlay),
        Mixer::Attn(attn) => forward_attn_differentiable(attn, x, cos, sin, overlay),
    }
}

fn forward_gdn_differentiable(
    delta: &GatedDeltaNet,
    x: &Array,
    overlay: &LayerLoraOverlay<'_>,
) -> MlxLlmResult<Array> {
    let sh = x.shape();
    let (b, s) = (sh[0], sh[1]);
    let [base_qkv, base_z, base_a, base_b] = delta.in_proj.forward_split(x, delta.precision)?;
    let mixed = add_lora_residual(x, base_qkv, overlay.in_proj_qkv)?;
    let z_flat = add_lora_residual(x, base_z, overlay.in_proj_z)?;
    let a_in = add_lora_residual(x, base_a, overlay.in_proj_a)?;
    let b_in = add_lora_residual(x, base_b, overlay.in_proj_b)?;

    let dt = mixed.dtype();
    let z = z_flat.reshape(&[b, s, delta.num_v_heads, delta.head_v_dim])?;
    let conv_state = zeros3(b, delta.conv_kernel - 1, delta.conv_dim, dt)?;
    let (conv_out, _) = delta
        .precision
        .convolve(&mixed, &delta.conv_weight, &conv_state)?;
    let (q32, k32, v32, g32, beta32) =
        delta.prepare_recurrence_inputs(&conv_out, &a_in, &b_in, b, s)?;
    let (y, _final_state) = gated_delta_recurrence(&q32, &k32, &v32, &g32, &beta32, None)?;
    let normed = delta.normalize_output(&y, &z)?;
    project_with_lora(
        &delta.out_proj,
        &normed.reshape(&[b, s, delta.value_dim])?,
        delta.precision,
        overlay.out_proj,
    )
}

fn forward_attn_differentiable(
    attn: &Qwen35Attention,
    x: &Array,
    cos: &Array,
    sin: &Array,
    overlay: &LayerLoraOverlay<'_>,
) -> MlxLlmResult<Array> {
    let sh = x.shape();
    let (b, s) = (sh[0], sh[1]);
    let [base_qg, base_k, base_v] = attn.qkv.forward_split(x, attn.precision)?;
    let qg_flat = add_lora_residual(x, base_qg, overlay.q_proj)?;
    let k_flat = add_lora_residual(x, base_k, overlay.k_proj)?;
    let v_flat = add_lora_residual(x, base_v, overlay.v_proj)?;

    let qg = qg_flat.reshape(&[b, s, attn.num_heads, 2 * attn.head_dim])?;
    let qp = split_sections(&qg, &[attn.head_dim], 3)?;
    let q = attn.precision.norm(&qp[0], &attn.q_norm, attn.eps)?;
    let gate = qp[1].reshape(&[b, s, attn.num_heads * attn.head_dim])?;

    let k = attn.precision.norm(
        &k_flat.reshape(&[b, s, attn.num_kv_heads, attn.head_dim])?,
        &attn.k_norm,
        attn.eps,
    )?;
    let v = v_flat.reshape(&[b, s, attn.num_kv_heads, attn.head_dim])?;

    let q = apply_rope(&q, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;
    let k = apply_rope(&k, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;
    let v = v.transpose_axes(&[0, 2, 1, 3])?;

    let attended = match &attn.index {
        Some(index) => index.attend_differentiable(x, &q, &k, &v, (cos, sin), attn.scale)?,
        None => sdpa(&q, &k, &v, attn.scale, AttnMask::Causal)?,
    };

    let merged =
        attended
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, attn.num_heads * attn.head_dim])?;
    let gated = if attn.precision.is_qwen4() {
        multiply(&merged, &sigmoid_fp32(&gate)?)?
    } else {
        multiply(&merged, &sigmoid(&gate)?)?
    };
    project_with_lora(&attn.o_proj, &gated, attn.precision, overlay.o_proj)
}

fn forward_ffn_differentiable(
    ffn: &Ffn,
    x: &Array,
    precision: PrecisionProfile,
    overlay: &LayerLoraOverlay<'_>,
) -> MlxLlmResult<Array> {
    match ffn {
        Ffn::Dense(mlp) => forward_mlp_differentiable(mlp, x, precision, overlay),
        Ffn::Moe(moe) => moe.forward_differentiable(
            x,
            overlay.experts_gate_up.as_ref(),
            overlay.experts_down.as_ref(),
            overlay.shared_gate,
            overlay.shared_up,
            overlay.shared_down,
        ),
    }
}

fn forward_mlp_differentiable(
    mlp: &Mlp,
    x: &Array,
    precision: PrecisionProfile,
    overlay: &LayerLoraOverlay<'_>,
) -> MlxLlmResult<Array> {
    let [base_gate, base_up] = mlp.gate_up.forward_split(x, precision)?;
    let gate = add_lora_residual(x, base_gate, overlay.mlp_gate)?;
    let up = add_lora_residual(x, base_up, overlay.mlp_up)?;
    let act = multiply(&precision.silu(&gate)?, &up)?;
    project_with_lora(&mlp.down, &act, precision, overlay.mlp_down)
}

// -------------------------------------------------------------------------------------------------
// Geometry, base-model inspection, memory accounting, and byte-encoding helpers
// -------------------------------------------------------------------------------------------------

/// Execute `mlx_rs::transforms::fallible_vjp` while preserving any typed
/// [`QwenTrainingError`] returned inside `f` instead of flattening it into
/// `QwenTrainingError::Backend(Error::Mlx(_))`.
pub(crate) fn fallible_vjp_preserve_error<F>(
    f: F,
    primals: &[Array],
    cotangents: &[Array],
) -> Result<(Vec<Array>, Vec<Array>), QwenTrainingError>
where
    F: Fn(&[Array]) -> Result<Vec<Array>, QwenTrainingError>,
{
    let stashed = std::cell::RefCell::new(None);
    let result = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            f(xs).map_err(|err| {
                let exc = mlx_err(&err);
                *stashed.borrow_mut() = Some(err);
                exc
            })
        },
        primals,
        cotangents,
    );
    match result {
        Ok(out) => Ok(out),
        Err(exc) => match stashed.into_inner() {
            Some(err) => Err(err),
            None => Err(QwenTrainingError::Backend(Error::from(exc))),
        },
    }
}

fn mlx_err(e: impl std::fmt::Display) -> Exception {
    Exception::custom(e.to_string())
}

fn mem_overflow() -> QwenTrainingError {
    QwenTrainingError::Backend(Error::Config(
        "Qwen training memory estimate arithmetic overflow".to_string(),
    ))
}

fn geometry_from_qwen35_config(cfg: &Qwen35Config) -> QwenAdapterGeometry {
    let is_qwen4 = cfg.qwen4.is_some();
    let (num_experts, moe_intermediate_size, intermediate_size) = match cfg.moe {
        Some(moe) => (
            moe.num_experts as usize,
            moe.moe_intermediate_size as usize,
            moe.shared_expert_intermediate_size as usize,
        ),
        None => (0, 0, cfg.intermediate_size as usize),
    };
    let layer_types = (0..cfg.num_layers)
        .map(|i| {
            if cfg.is_linear(i) {
                QwenLayerKind::LinearAttention
            } else {
                QwenLayerKind::FullAttention
            }
        })
        .collect();
    QwenAdapterGeometry {
        model_type: if is_qwen4 {
            "qwen4_moe_text".to_string()
        } else {
            "qwen3_5_text".to_string()
        },
        base_name_or_path: None,
        num_hidden_layers: cfg.num_layers,
        hidden_size: cfg.hidden_size as usize,
        intermediate_size,
        num_experts,
        moe_intermediate_size,
        num_attention_heads: cfg.num_heads as usize,
        num_key_value_heads: cfg.num_kv_heads as usize,
        head_dim: cfg.head_dim as usize,
        attn_output_gate: true,
        linear_num_key_heads: cfg.linear_num_key_heads as usize,
        linear_num_value_heads: cfg.linear_num_value_heads as usize,
        linear_key_head_dim: cfg.linear_key_head_dim as usize,
        linear_value_head_dim: cfg.linear_value_head_dim as usize,
        linear_conv_kernel_dim: cfg.linear_conv_kernel_dim as usize,
        vocab_size: cfg.vocab_size as usize,
        rms_norm_eps: f64::from(cfg.rms_norm_eps),
        rope_theta: f64::from(cfg.rope_theta),
        partial_rotary_factor: f64::from(cfg.partial_rotary_factor),
        layer_types,
    }
}

fn list_decoder_safetensors_shards(
    snapshot_dir: &Path,
    is_qwen4: bool,
) -> Result<Vec<PathBuf>, QwenTrainingError> {
    if is_qwen4 {
        return weight_shards(snapshot_dir).map_err(|e| {
            QwenTrainingError::Backend(Error::Config(format!(
                "failed to enumerate Qwen4 weight shards in `{}`: {e}",
                snapshot_dir.display()
            )))
        });
    }
    let mut shards = Vec::new();
    for entry in std::fs::read_dir(snapshot_dir).map_err(|e| {
        QwenTrainingError::Backend(Error::Config(format!(
            "failed to read snapshot directory `{}`: {e}",
            snapshot_dir.display()
        )))
    })? {
        let path = entry
            .map_err(|e| QwenTrainingError::Backend(Error::Config(e.to_string())))?
            .path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            shards.push(path);
        }
    }
    shards.sort();
    Ok(shards)
}

pub(super) fn is_non_decoder_tensor(name: &str) -> bool {
    name.starts_with("mtp.")
        || name.starts_with("model.visual.")
        || name.starts_with("vision_tower.")
        || name.starts_with("visual.")
        || name.contains(".visual.")
        || name.contains("multi_modal_projector.")
}

fn is_quantized_tensor_name(name: &str) -> bool {
    name.ends_with(".scales")
        || name.ends_with(".biases")
        || name.ends_with(".comfy_quant")
        || name.ends_with(".weight_scale")
        || name.ends_with(".input_scale")
}

fn is_quantized_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "U8" | "I8" | "U16" | "I16" | "U32" | "I32" | "F8_E4M3" | "F8_E5M2"
    )
}

fn safetensors_dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "BF16" | "F16" | "I16" | "U16" => Some(2),
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => Some(1),
        _ => None,
    }
}

fn estimate_checkpointed_activation_bytes(
    geometry: &QwenAdapterGeometry,
    qwen4: Option<&Qwen4Moe>,
    batch_size: usize,
    seq_len: usize,
) -> Result<u64, QwenTrainingError> {
    let b = batch_size as u64;
    let s = seq_len as u64;
    let tokens = b.checked_mul(s).ok_or_else(mem_overflow)?;
    let hidden = geometry.hidden_size as u64;
    let layers = geometry.num_hidden_layers as u64;
    let streams = qwen4.map_or(1u64, |q| q.residual_streams.count as u64);

    // 1. Saved boundary activations across all layers: (L + 1) * B * S * streams * hidden * 2 bytes (bf16).
    let boundary_bytes = layers
        .checked_add(1)
        .and_then(|n| n.checked_mul(tokens))
        .and_then(|v| v.checked_mul(streams))
        .and_then(|v| v.checked_mul(hidden))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(mem_overflow)?;

    // 2. Active single-layer recompute working set (forward + backward intermediates for 1 layer):
    //    - Mixer projections + FFN / MoE routed expert activations (top_k * 2 * moe_inter) + shared expert
    //    - Full-attention score / softmax / VJP working set (quadratic O(B * H * S^2) for dense or
    //      below Qwen4 sparse limit; capped at O(B * H * S * sparse_limit) + gathered K/V tiles
    //      above Qwen4 sparse limit)
    //    - Sequence-length-dependent GDN VJP working set (`ops_recurrence` sequential states for
    //      S < CHUNKED_PREFILL_MIN_TOKENS vs `gated_delta_chunked` chunk states + [B, Hv, n_chunks, 64, 64]
    //      chunk matrices + intra-chunk projections for S >= CHUNKED_PREFILL_MIN_TOKENS)
    let attn_dim = (geometry.num_attention_heads as u64)
        .checked_mul(geometry.head_dim as u64)
        .ok_or_else(mem_overflow)?;
    let gdn_v = (geometry.linear_num_value_heads as u64)
        .checked_mul(geometry.linear_value_head_dim as u64)
        .ok_or_else(mem_overflow)?;
    let has_full_attn = geometry.layer_types.contains(&QwenLayerKind::FullAttention);
    let has_linear_attn = geometry
        .layer_types
        .contains(&QwenLayerKind::LinearAttention);

    let attn_vjp_bytes = if has_full_attn {
        let sparse_limit = match qwen4.map(|q| q.sparse_attention) {
            Some(sa) if sa.group_size > 0 => {
                let limit = (sa.budget_groups() as u64)
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(sa.group_size as u64))
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(mem_overflow)?;
                Some(limit)
            }
            _ => None,
        };
        let effective_kv_len = sparse_limit.map_or(s, |limit| s.min(limit));
        // F32 softmax probabilities + F32 dScores = 8 bytes per (B, H, S, effective_kv_len) entry.
        let score_vjp_bytes = tokens
            .checked_mul(geometry.num_attention_heads as u64)
            .and_then(|v| v.checked_mul(effective_kv_len))
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(mem_overflow)?;
        // Above Qwen4's sparse limit, `attend_differentiable` gathers per-query K and V rows of
        // width `effective_kv_len` (bf16 K + V = 4 bytes/elem) for the sparse suffix `s - limit`.
        let sparse_gather_bytes = match sparse_limit {
            Some(limit) if s > limit => {
                let sparse_queries = s - limit;
                b.checked_mul(geometry.num_key_value_heads as u64)
                    .and_then(|v| v.checked_mul(sparse_queries))
                    .and_then(|v| v.checked_mul(effective_kv_len))
                    .and_then(|v| v.checked_mul(geometry.head_dim as u64))
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(mem_overflow)?
            }
            _ => 0,
        };
        score_vjp_bytes
            .checked_add(sparse_gather_bytes)
            .ok_or_else(mem_overflow)?
    } else {
        0
    };

    let gdn_vjp_bytes = if has_linear_attn {
        let hv = geometry.linear_num_value_heads as u64;
        let dv = geometry.linear_value_head_dim as u64;
        let dk = geometry.linear_key_head_dim as u64;
        let gdn_state_bytes = b
            .checked_mul(hv)
            .and_then(|v| v.checked_mul(dv))
            .and_then(|v| v.checked_mul(dk))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(mem_overflow)?;
        let chunk_min = CHUNKED_PREFILL_MIN_TOKENS as u64;
        if s < chunk_min {
            // `gated_delta_recurrence_ops`: saves per-token F32 state + backward state adjoint.
            s.checked_mul(gdn_state_bytes)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(mem_overflow)?
        } else {
            // `gated_delta_chunked`: saves per-chunk F32 state (+ adjoint), [B, Hv, n_chunks, 64, 64]
            // triangular/attention chunk matrices, and [B, Hv, n_chunks, 64, dk + dv] intermediates.
            let n_chunks = s.div_ceil(chunk_min);
            let chunk_state_bytes = n_chunks
                .checked_mul(gdn_state_bytes)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(mem_overflow)?;
            let chunk_mat_bytes = b
                .checked_mul(hv)
                .and_then(|v| v.checked_mul(n_chunks))
                .and_then(|v| v.checked_mul(chunk_min))
                .and_then(|v| v.checked_mul(chunk_min))
                .and_then(|v| v.checked_mul(16))
                .ok_or_else(mem_overflow)?;
            let dk_plus_dv = dk.checked_add(dv).ok_or_else(mem_overflow)?;
            let chunk_proj_bytes = b
                .checked_mul(hv)
                .and_then(|v| v.checked_mul(n_chunks))
                .and_then(|v| v.checked_mul(chunk_min))
                .and_then(|v| v.checked_mul(dk_plus_dv))
                .and_then(|v| v.checked_mul(16))
                .ok_or_else(mem_overflow)?;
            chunk_state_bytes
                .checked_add(chunk_mat_bytes)
                .and_then(|v| v.checked_add(chunk_proj_bytes))
                .ok_or_else(mem_overflow)?
        }
    } else {
        0
    };

    let ffn_width = if geometry.num_experts > 0 {
        // MoE routed experts (assume up to 8 active experts * 2 * moe_inter) + shared expert
        let routed = (geometry.moe_intermediate_size as u64)
            .checked_mul(16)
            .ok_or_else(mem_overflow)?;
        let shared = (geometry.intermediate_size as u64)
            .checked_mul(2)
            .ok_or_else(mem_overflow)?;
        routed.checked_add(shared).ok_or_else(mem_overflow)?
    } else {
        (geometry.intermediate_size as u64)
            .checked_mul(3)
            .ok_or_else(mem_overflow)?
    };
    let per_token_layer_elems = hidden
        .checked_mul(streams)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(attn_dim.checked_mul(4)?))
        .and_then(|v| v.checked_add(gdn_v.checked_mul(4)?))
        .and_then(|v| v.checked_add(ffn_width))
        .ok_or_else(mem_overflow)?;
    // Factor 2 for bf16 + factor 2 for forward/backward adjoints = 4 bytes per element.
    let single_layer_recompute_bytes = tokens
        .checked_mul(per_token_layer_elems)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(attn_vjp_bytes))
        .and_then(|v| v.checked_add(gdn_vjp_bytes))
        .ok_or_else(mem_overflow)?;

    // 3. Chunked tail logits + log_softmax + dL/dlogits working set (capped at DEFAULT_TAIL_CHUNK_TOKENS).
    let tail_rows = b
        .checked_mul(s.min(DEFAULT_TAIL_CHUNK_TOKENS as u64))
        .ok_or_else(mem_overflow)?;
    let tail_logits_bytes = tail_rows
        .checked_mul(geometry.vocab_size as u64)
        .and_then(|v| v.checked_mul(12)) // bf16 logits + f32 log_softmax + f32 dlogits
        .ok_or_else(mem_overflow)?;

    boundary_bytes
        .checked_add(single_layer_recompute_bytes)
        .and_then(|v| v.checked_add(tail_logits_bytes))
        .ok_or_else(mem_overflow)
}

fn horiz_group_has_adapters<const N: usize>(g: &HorizGroup<N>) -> bool {
    match g {
        HorizGroup::Fused { proj, .. } => proj.adapter_count() > 0,
        HorizGroup::Separate(parts) => parts.iter().any(|p| p.adapter_count() > 0),
    }
}

fn delta_in_has_adapters(p: &DeltaInProj) -> bool {
    match p {
        DeltaInProj::FusedAll(g) => horiz_group_has_adapters(g),
        DeltaInProj::Paired { qkvz, ab } => {
            horiz_group_has_adapters(qkvz) || horiz_group_has_adapters(ab)
        }
    }
}

fn layer_has_attached_adapters(layer: &DecoderLayer) -> bool {
    let mixer = match &layer.mixer {
        Mixer::Delta(d) => delta_in_has_adapters(&d.in_proj) || d.out_proj.adapter_count() > 0,
        Mixer::Attn(a) => horiz_group_has_adapters(&a.qkv) || a.o_proj.adapter_count() > 0,
    };
    let ffn = match &layer.ffn {
        Ffn::Dense(m) => horiz_group_has_adapters(&m.gate_up) || m.down.adapter_count() > 0,
        Ffn::Moe(m) => m.has_attached_adapters(),
    };
    mixer || ffn
}

fn proj_is_dense_dtype(p: &Projection, dtype: Dtype) -> bool {
    matches!(p, Projection::Dense { weight, .. } if weight.dtype() == dtype)
}

fn horiz_group_is_dense_dtype<const N: usize>(g: &HorizGroup<N>, dtype: Dtype) -> bool {
    match g {
        HorizGroup::Fused { proj, .. } => proj_is_dense_dtype(proj, dtype),
        HorizGroup::Separate(parts) => parts.iter().all(|p| proj_is_dense_dtype(p, dtype)),
    }
}

/// Inspect the actual loaded base weight tensors (independent of any thread-local `compute_dtype`)
/// across embeddings, `lm_head`, Qwen4 lookup streams, output/residual stream mixers, sparse
/// indexers, GDN, attention, and FFN/MoE weights, returning their common dense dtype or refusing
/// mixed/non-dense weights.
fn inspect_loaded_base_dtype(
    model: &Qwen35Model,
    lm_head: &Projection,
    layers: &[DecoderLayer],
) -> Result<Dtype, QwenTrainingError> {
    let TokenEmbedding::Dense(embed_weight) = &model.embed_tokens else {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "non-dense token embedding table is refused; native LoRA training requires dense base weights"
                .to_string(),
        });
    };
    let dtype = embed_weight.dtype();

    if !proj_is_dense_dtype(lm_head, dtype) {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: format!(
                "loaded `lm_head` is not a dense {dtype:?} projection; native LoRA training requires uniform dense base weights"
            ),
        });
    }
    if let Some(streams) = &model.streams {
        if !streams.is_dense_dtype(dtype) {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: format!(
                    "loaded Qwen4 lookup stream projections/conv are not dense {dtype:?}; native LoRA training requires uniform dense base weights"
                ),
            });
        }
    }
    if let OutputNorm::Streams(mixer) = &model.norm {
        if !mixer.is_dense_dtype(dtype) {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: format!(
                    "loaded Qwen4 output stream mixer is not dense {dtype:?}; native LoRA training requires uniform dense base weights"
                ),
            });
        }
    }
    for (layer_idx, layer) in layers.iter().enumerate() {
        let residual_ok = match &layer.residual {
            Residual::Normed { .. } => true,
            Residual::Streams { attention, ffn } => {
                attention.is_dense_dtype(dtype) && ffn.is_dense_dtype(dtype)
            }
        };
        let mixer_ok = match &layer.mixer {
            Mixer::Delta(d) => {
                let in_ok = match &d.in_proj {
                    DeltaInProj::FusedAll(g) => horiz_group_is_dense_dtype(g, dtype),
                    DeltaInProj::Paired { qkvz, ab } => {
                        horiz_group_is_dense_dtype(qkvz, dtype)
                            && horiz_group_is_dense_dtype(ab, dtype)
                    }
                };
                in_ok && proj_is_dense_dtype(&d.out_proj, dtype) && d.conv_weight.dtype() == dtype
            }
            Mixer::Attn(a) => {
                horiz_group_is_dense_dtype(&a.qkv, dtype)
                    && proj_is_dense_dtype(&a.o_proj, dtype)
                    && a.index.as_ref().is_none_or(|idx| idx.is_dense_dtype(dtype))
            }
        };
        let ffn_ok = match &layer.ffn {
            Ffn::Dense(m) => {
                horiz_group_is_dense_dtype(&m.gate_up, dtype) && proj_is_dense_dtype(&m.down, dtype)
            }
            Ffn::Moe(m) => m.is_dense_dtype(dtype),
        };
        if !residual_ok || !mixer_ok || !ffn_ok {
            return Err(QwenTrainingError::NonBf16BaseRefused {
                reason: format!(
                    "loaded decoder layer {layer_idx} contains non-dense or non-{dtype:?} base weights"
                ),
            });
        }
    }
    Ok(dtype)
}

fn encode_array_bytes(
    arr: &Array,
    target_dtype: SafetensorsDType,
) -> Result<Vec<u8>, QwenTrainingError> {
    let f32_arr = contiguous(&arr.as_dtype(Dtype::Float32)?)?;
    MlxExecPolicy::new()
        .materialize(&f32_arr)
        .map_err(Error::from)?;
    let slice = f32_arr.as_slice::<f32>();
    let mut bytes = Vec::with_capacity(slice.len() * (target_dtype.byte_size() as usize));
    match target_dtype {
        SafetensorsDType::F32 => {
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        SafetensorsDType::BF16 => {
            for &v in slice {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        SafetensorsDType::F16 => {
            for &v in slice {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
    }
    Ok(bytes)
}

fn dtype_tag(dtype: Dtype) -> u8 {
    match dtype {
        Dtype::Bool => 1,
        Dtype::Uint8 => 2,
        Dtype::Uint16 => 3,
        Dtype::Uint32 => 4,
        Dtype::Uint64 => 5,
        Dtype::Int8 => 6,
        Dtype::Int16 => 7,
        Dtype::Int32 => 8,
        Dtype::Int64 => 9,
        Dtype::Float16 => 10,
        Dtype::Float32 => 11,
        Dtype::Float64 => 12,
        Dtype::Bfloat16 => 13,
        Dtype::Complex64 => 14,
    }
}

fn hash_sampled_arrays(
    arrays: &[Array],
    max_elems_per_end: usize,
    hasher: &mut Sha256,
) -> Result<(), QwenTrainingError> {
    let cap = i32::try_from(max_elems_per_end.max(1)).unwrap_or(i32::MAX);
    hasher.update((arrays.len() as u64).to_le_bytes());
    for arr in arrays {
        hasher.update((arr.ndim() as u64).to_le_bytes());
        for &dim in arr.shape() {
            hasher.update((dim as i64).to_le_bytes());
        }
        hasher.update([dtype_tag(arr.dtype())]);
        let flat = arr.flatten(None, None)?;
        let total = flat.shape()[0];
        hasher.update((total as i64).to_le_bytes());
        if total > cap.saturating_mul(2) {
            let head = contiguous(&flat.try_index(..cap)?)?;
            let tail = contiguous(&flat.try_index((total - cap)..total)?)?;
            MlxExecPolicy::new()
                .materialize_all([&head, &tail])
                .map_err(Error::from)?;
            hash_array_raw_bytes(&head, hasher)?;
            hash_array_raw_bytes(&tail, hasher)?;
        } else {
            let c = contiguous(&flat)?;
            MlxExecPolicy::new().materialize(&c).map_err(Error::from)?;
            hash_array_raw_bytes(&c, hasher)?;
        }
    }
    Ok(())
}

fn hash_array_raw_bytes(arr: &Array, hasher: &mut Sha256) -> Result<(), QwenTrainingError> {
    match arr.dtype() {
        Dtype::Float32 => {
            for &v in arr.as_slice::<f32>() {
                hasher.update(v.to_le_bytes());
            }
        }
        Dtype::Bfloat16 => {
            for &v in arr.as_slice::<bf16>() {
                hasher.update(v.to_le_bytes());
            }
        }
        Dtype::Float16 => {
            for &v in arr.as_slice::<f16>() {
                hasher.update(v.to_le_bytes());
            }
        }
        Dtype::Int32 => {
            for &v in arr.as_slice::<i32>() {
                hasher.update(v.to_le_bytes());
            }
        }
        Dtype::Uint32 => {
            for &v in arr.as_slice::<u32>() {
                hasher.update(v.to_le_bytes());
            }
        }
        Dtype::Int64 => {
            for &v in arr.as_slice::<i64>() {
                hasher.update(v.to_le_bytes());
            }
        }
        Dtype::Uint8 => {
            hasher.update(arr.as_slice::<u8>());
        }
        other => {
            let f32_arr = contiguous(&arr.as_dtype(Dtype::Float32)?)?;
            MlxExecPolicy::new()
                .materialize(&f32_arr)
                .map_err(Error::from)?;
            hasher.update([dtype_tag(other)]);
            for &v in f32_arr.as_slice::<f32>() {
                hasher.update(v.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Deterministic SplitMix64 PRNG for LoRA initialization (zero external crate dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0)`.
    fn uniform_signed(&mut self) -> f32 {
        let bits = self.next_u64() >> 40; // 24 bits of mantissa
        let u01 = (bits as f32) / ((1u32 << 24) as f32);
        u01 * 2.0 - 1.0
    }
}
