//! Differentiable LoRA training path for Qwen4-MoE (`qwen4_moe_text`) and dense Qwen3.5 / Qwen3.8
//! (`qwen3_5_text`) on Candle CPU and CUDA (`SW-7296`, `SW-F383` E3).
//!
//! Operates directly on the shared [`Qwen35Model`] under [`candle_layers::op_mode::OpMode::Composable`]
//! without duplicating model weights or mutating any frozen base tensor:
//!
//! - **Master F32 LoRA parameters**: Trainable LoRA factors live as F32 [`candle_core::Var`]s on
//!   the training device in exact PEFT 0.22 layout — `[rank, in_features]` / `[out_features, rank]`
//!   for dense projections, and `[num_experts * rank, in_features]` /
//!   `[out_features, rank * num_experts]` for Qwen4 routed-expert `ParamWrapper` targets
//!   (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`).
//! - **Frozen base + differentiable routing/residual/sparse flow**: Base weights, MoE router
//!   weights, sparse-attention group indexer weights & discrete group selections, Qwen4 residual
//!   stream mixer weights, and disk-backed n-gram lookup tables stay frozen. Gradients flow
//!   cleanly through selected sparse groups, chosen experts (and differentiable top-k routing
//!   weights), residual streams, and Gated DeltaNet layers across every declared target in
//!   [`QwenLoraProjection::QWEN4`] and [`QwenLoraProjection::ALL`].
//! - **Manual per-layer segmented VJP gradient checkpointing**: Directly follows
//!   `candle-gen/src/train/gradient_checkpoint.rs` — stashes only detached layer boundary states
//!   during forward, then recomputes one layer at a time in reverse with fresh leaf boundary
//!   `Var`s and a scalar surrogate `Σ ⟨out, cot⟩`, keeping peak activation memory `O(L · boundary +
//!   1 layer)` so 67.7 GiB bf16 Qwen4-35B-A3B fits on a 96 GB CUDA card.
//! - **Pre-load training memory admission & bf16 enforcement**: Scans safetensors headers only
//!   (skipping disk-backed Qwen4 n-gram lookup tables, vision tower, and MTP head), refuses
//!   quantized/non-bf16 bases and insufficient VRAM/host/job budgets **before** loading weights.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var};
use candle_layers::op_mode::{with_op_mode, OpMode};
use core_llm::adapter::{
    QwenAdapterGeometry, QwenLayerKind, QwenLoraProjection, SafetensorsDType, ValidatedLlmAdapter,
};
use core_llm::training::{
    build_grpo_filtered_support_plan, grpo_logprob_temperature, grpo_support_requires_filtering,
    guard_grpo_log_delta, validate_grpo_sampling_support, GrpoFilteredSupportPlan,
    GrpoNumericalGuardActivations, LoraTrainingSpec, NativeTrainingJobSpec, PeftTensorPayload,
    SamplingSupport, TrainingBaseFamily, TrainingContractError,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use super::*;
use crate::primitives::attention::EAGER_ATTN_QUERY_CHUNK_SIZE;
use crate::primitives::gated_delta::{
    causal_depthwise_conv_traced, gated_delta_recurrence, rms_norm_gated, sensenova_depthwise_conv,
};
use crate::primitives::moe::ExpertPart;

/// Maximum sequence positions projected through `lm_head` + F32 log-softmax at once inside the
/// final checkpoint segment. Bounds vocab logits + backward memory on 248K-vocab Qwen4 models.
pub(crate) const LOSS_LM_HEAD_CHUNK_TOKENS: usize = 64;

/// Allocation domain that failed pre-load training admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryDomain {
    DeviceVram,
    HostRam,
    JobBudget,
}

/// Base weight precision policy enforced at admission and trainer attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BaseDtypePolicy {
    /// Production native LoRA training policy: strictly BF16 dense base weights only.
    #[default]
    Bf16Only,
    /// Proof/test-only policy allowing F32 dense proof bases (e.g. CPU finite-difference parity
    /// and `release/qwen38-lora-micro-reference.json`) while still refusing quantized / F16 bases.
    AllowF32ProofBase,
}

impl BaseDtypePolicy {
    #[inline]
    fn allows_f32(self) -> bool {
        matches!(self, Self::AllowF32ProofBase)
    }
}

/// Transparent byte-level pre-load memory estimate for native Qwen LoRA training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QwenTrainingMemoryEstimate {
    /// Device bytes for loaded language-model base weights (excluding disk-backed Qwen4 n-gram
    /// lookup tables, vision tower, and MTP head).
    pub base_weight_bytes: u64,
    /// Host staging bytes needed to read the largest checkpoint shard (or full CPU copy off CUDA).
    pub host_staging_bytes: u64,
    /// Master F32 LoRA parameter bytes (`lora_A` + `lora_B`) across all resolved targets.
    pub lora_param_bytes: u64,
    /// Master F32 LoRA gradient bytes (1× `lora_param_bytes`).
    pub lora_grad_bytes: u64,
    /// Master F32 AdamW optimizer moments (`m` + `v` = 2× `lora_param_bytes`).
    pub optimizer_state_bytes: u64,
    /// Checkpointed activation working set (stashed layer boundary states + single recomputed
    /// layer forward/backward working set + chunked LM-head/cross-entropy working set).
    pub activation_working_bytes: u64,
    /// Explicit CUDA allocator / cuBLAS workspace / fragmentation reserve bytes.
    pub reserve_bytes: u64,
    /// Total device bytes required.
    pub total_device_bytes: u64,
    /// Total host RAM bytes required.
    pub total_host_bytes: u64,
    /// Number of resolved `(layer, projection)` LoRA targets.
    pub resolved_target_count: usize,
    /// Total scalar trainable LoRA parameters.
    pub trainable_param_count: u64,
}

/// Available memory budgets checked prior to loading base weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingMemoryBudget {
    /// Available device VRAM bytes (`Some` on CUDA, `None` on CPU).
    pub available_device_bytes: Option<u64>,
    /// Available host RAM bytes.
    pub available_host_bytes: u64,
    /// Job-level memory budget from [`NativeTrainingJobSpec::memory_budget_bytes`].
    pub job_budget_bytes: u64,
}

impl TrainingMemoryBudget {
    /// Assemble a fail-closed training memory budget from probed hardware availability and any
    /// operational override (`SCENEWORKS_LLM_AVAILABLE_MEMORY_BYTES`).
    ///
    /// Fails closed whenever host memory (or device VRAM on CUDA) cannot be determined, and caps
    /// the execution-memory domain (CUDA VRAM on CUDA, host RAM on CPU) through
    /// [`core_llm::effective_memory_budget`], matching `provider/admission.rs`.
    pub fn from_probed(
        is_cuda: bool,
        probed_host: Option<u64>,
        probed_device: Option<u64>,
        operational_override: Option<u64>,
        job_budget_bytes: u64,
    ) -> std::result::Result<Self, QwenTrainingError> {
        let raw_host = probed_host.ok_or_else(|| QwenTrainingError::MemoryProbeFailed {
            reason: "unable to query available host RAM before loading weights".into(),
        })?;
        let (available_device_bytes, available_host_bytes) = if is_cuda {
            let raw_device = probed_device.ok_or_else(|| QwenTrainingError::MemoryProbeFailed {
                reason: "unable to query CUDA device memory before loading weights".into(),
            })?;
            let capped_device =
                core_llm::effective_memory_budget(Some(raw_device), operational_override).map_err(
                    |e| QwenTrainingError::MemoryProbeFailed {
                        reason: e.to_string(),
                    },
                )?;
            (Some(capped_device), raw_host)
        } else {
            let capped_host =
                core_llm::effective_memory_budget(Some(raw_host), operational_override).map_err(
                    |e| QwenTrainingError::MemoryProbeFailed {
                        reason: e.to_string(),
                    },
                )?;
            (None, capped_host)
        };
        Ok(Self {
            available_device_bytes,
            available_host_bytes,
            job_budget_bytes,
        })
    }

    /// Probe the live host RAM and (on CUDA) live device VRAM before loading weights, failing
    /// closed when availability cannot be read and honoring
    /// [`core_llm::operational_memory_override`].
    pub fn probe(
        device: &Device,
        job_budget_bytes: u64,
    ) -> std::result::Result<Self, QwenTrainingError> {
        let operational_override = core_llm::operational_memory_override().map_err(|e| {
            QwenTrainingError::MemoryProbeFailed {
                reason: e.to_string(),
            }
        })?;
        let probed_host = core_llm::available_host_memory_bytes();
        let probed_device = if device.is_cuda() {
            CudaMemorySnapshot::query(device)?.map(|snap| snap.usable_free_bytes)
        } else {
            None
        };
        Self::from_probed(
            device.is_cuda(),
            probed_host,
            probed_device,
            operational_override,
            job_budget_bytes,
        )
    }
}

/// Typed fail-closed errors for the Candle differentiable Qwen training path.
#[derive(Debug, Error)]
pub enum QwenTrainingError {
    #[error("training contract error: {0}")]
    Contract(#[from] TrainingContractError),

    #[error(
        "insufficient {domain:?} memory before loading weights: required {required_bytes} bytes \
         exceeds available {available_bytes} bytes (base={base}B, lora={lora}B, grads={grads}B, \
         optim={optim}B, activations={act}B, reserve={reserve}B, host_staging={staging}B)",
        base = breakdown.base_weight_bytes,
        lora = breakdown.lora_param_bytes,
        grads = breakdown.lora_grad_bytes,
        optim = breakdown.optimizer_state_bytes,
        act = breakdown.activation_working_bytes,
        reserve = breakdown.reserve_bytes,
        staging = breakdown.host_staging_bytes
    )]
    InsufficientMemory {
        domain: MemoryDomain,
        required_bytes: u64,
        available_bytes: u64,
        breakdown: QwenTrainingMemoryEstimate,
    },

    #[error("native LoRA training requires a dense bf16 base model: {reason}")]
    NonBf16Base { reason: String },

    #[error("unsupported Qwen training device: {reason}")]
    UnsupportedDevice { reason: String },

    #[error("failed to probe host/device memory before load: {reason}")]
    MemoryProbeFailed { reason: String },

    #[error("unsupported Qwen training architecture: {reason}")]
    UnsupportedArchitecture { reason: String },

    #[error("unsupported LoRA target layer {layer} `{projection}`: {reason}")]
    UnsupportedTarget {
        layer: usize,
        projection: String,
        reason: String,
    },

    #[error("invalid training batch: {reason}")]
    InvalidBatch { reason: String },

    #[error("empty or zero-weight loss mask: {reason}")]
    EmptyLossMask { reason: String },

    #[error("invalid LoRA tensor `{key}`: {reason}")]
    InvalidLoraTensor { key: String, reason: String },

    #[error("checkpoint inspection failed: {0}")]
    Checkpoint(String),

    #[error("engine error: {0}")]
    Engine(#[from] Error),

    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
}

pub type TrainingResult<T> = std::result::Result<T, QwenTrainingError>;

impl From<QwenTrainingError> for Error {
    fn from(err: QwenTrainingError) -> Self {
        match err {
            QwenTrainingError::Engine(e) => e,
            QwenTrainingError::Candle(e) => Error::Candle(e),
            QwenTrainingError::NonBf16Base { reason }
            | QwenTrainingError::UnsupportedDevice { reason }
            | QwenTrainingError::UnsupportedArchitecture { reason } => Error::Unsupported(reason),
            other => Error::Config(other.to_string()),
        }
    }
}

/// Measured CUDA VRAM snapshot queried through [`candle_layers::exec_policy::CandleExecPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaMemorySnapshot {
    pub total_bytes: u64,
    pub driver_free_bytes: u64,
    pub driver_used_bytes: u64,
    pub pool_reserved_bytes: Option<u64>,
    pub pool_used_bytes: Option<u64>,
    pub pool_high_water_bytes: Option<u64>,
    pub usable_free_bytes: u64,
}

impl CudaMemorySnapshot {
    /// Synchronize `device` via [`candle_layers::exec_policy::CandleExecPolicy`] and query CUDA
    /// driver + async memory pool counters. Returns `Ok(None)` on non-CUDA devices or builds.
    pub fn query(device: &Device) -> TrainingResult<Option<Self>> {
        if !device.is_cuda() {
            return Ok(None);
        }
        #[cfg(not(feature = "cuda"))]
        {
            Ok(None)
        }
        #[cfg(feature = "cuda")]
        {
            use candle_layers::exec_policy::CandleExecPolicy;
            use candle_layers::gen_core::exec_policy::ExecPolicy;

            ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()))
                .map_err(|e| QwenTrainingError::Checkpoint(format!("CUDA sync failed: {e}")))?;

            let cuda = device
                .as_cuda_device()
                .map_err(|e| QwenTrainingError::Checkpoint(format!("CUDA device access: {e}")))?;
            let stream = cuda.cuda_stream();
            let context = stream.context();
            context
                .bind_to_thread()
                .map_err(|e| QwenTrainingError::Checkpoint(format!("CUDA bind failed: {e}")))?;
            let (free, total) = context
                .mem_get_info()
                .map_err(|e| QwenTrainingError::Checkpoint(format!("cuMemGetInfo failed: {e}")))?;
            let free = free as u64;
            let total = total as u64;
            let driver_used_bytes = total.saturating_sub(free);

            let (pool_reserved_bytes, pool_used_bytes, pool_high_water_bytes) =
                query_cuda_pool(context);

            let pool_reusable = match (pool_reserved_bytes, pool_used_bytes) {
                (Some(reserved), Some(used)) => reserved.saturating_sub(used),
                _ => 0,
            };
            let usable_free_bytes = free.saturating_add(pool_reusable).min(total);
            Ok(Some(Self {
                total_bytes: total,
                driver_free_bytes: free,
                driver_used_bytes,
                pool_reserved_bytes,
                pool_used_bytes,
                pool_high_water_bytes,
                usable_free_bytes,
            }))
        }
    }
}

pub(crate) fn trim_cuda_mem_pool(device: &Device) {
    crate::tp::trim_cuda_mem_pools(std::slice::from_ref(device));
}

#[cfg(feature = "cuda")]
fn query_cuda_pool(
    context: &candle_core::cuda_backend::cudarc::driver::CudaContext,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    use candle_core::cuda_backend::cudarc::driver::{result, sys};

    if !context.has_async_alloc() {
        return (None, None, None);
    }
    // SAFETY: live context is bound to the current thread, `cu_device` belongs to it,
    // `get_mem_pool` returns the device's live current pool, and each output pointer has the
    // u64 type required by these CUDA memory-pool attributes.
    unsafe {
        let Ok(pool) = result::device::get_mem_pool(context.cu_device()) else {
            return (None, None, None);
        };
        let read_attr = |attr: sys::CUmemPool_attribute| -> Option<u64> {
            let mut val = 0u64;
            result::mem_pool::get_attribute(pool, attr, (&mut val as *mut u64).cast())
                .ok()
                .map(|()| val)
        };
        (
            read_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT),
            read_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT),
            read_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH),
        )
    }
}

/// Build [`QwenAdapterGeometry`] directly from a loaded [`Qwen35Config`].
pub fn adapter_geometry_from_config(cfg: &Qwen35Config) -> QwenAdapterGeometry {
    let is_qwen4 = cfg.qwen4.is_some();
    let model_type = if is_qwen4 {
        "qwen4_moe_text".to_string()
    } else {
        "qwen3_5_text".to_string()
    };
    let (num_experts, moe_intermediate_size, intermediate_size) = match &cfg.moe {
        Some(moe) => (
            moe.num_experts.max(0) as usize,
            moe.moe_intermediate_size.max(0) as usize,
            moe.shared_expert_intermediate_size.max(0) as usize,
        ),
        None => (0, 0, cfg.intermediate_size.max(0) as usize),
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
        model_type,
        base_name_or_path: None,
        num_hidden_layers: cfg.num_layers,
        hidden_size: cfg.hidden_size.max(0) as usize,
        intermediate_size,
        num_experts,
        moe_intermediate_size,
        num_attention_heads: cfg.num_heads.max(0) as usize,
        num_key_value_heads: cfg.num_kv_heads.max(0) as usize,
        head_dim: cfg.head_dim.max(0) as usize,
        attn_output_gate: true,
        linear_num_key_heads: cfg.linear_num_key_heads.max(0) as usize,
        linear_num_value_heads: cfg.linear_num_value_heads.max(0) as usize,
        linear_key_head_dim: cfg.linear_key_head_dim.max(0) as usize,
        linear_value_head_dim: cfg.linear_value_head_dim.max(0) as usize,
        linear_conv_kernel_dim: cfg.linear_conv_kernel_dim.max(0) as usize,
        vocab_size: cfg.vocab_size.max(0) as usize,
        rms_norm_eps: f64::from(cfg.rms_norm_eps),
        rope_theta: f64::from(cfg.rope_theta),
        partial_rotary_factor: f64::from(cfg.partial_rotary_factor),
        layer_types,
    }
}

/// Whether a checkpoint tensor is excluded from native language-model LoRA training loads:
/// disk-backed Qwen4 n-gram lookup tables, vision tower weights, and MTP head weights.
pub fn is_training_skipped_tensor(name: &str) -> bool {
    core_llm::qwen4::is_table_tensor(name)
        || name.starts_with("model.visual.")
        || name.starts_with("visual.")
        || name.starts_with("mtp.")
}

fn is_quantized_tensor_key(name: &str) -> bool {
    name.ends_with(".scales")
        || name.ends_with(".biases")
        || name.ends_with(".qweight")
        || name.ends_with(".weight_scale")
        || name.ends_with(".weight_scale_inv")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".input_scale")
        || name.ends_with(".qzeros")
}

fn is_f32_resident_in_decoder(name: &str) -> bool {
    name.ends_with("A_log")
        || name.ends_with("dt_bias")
        || name.ends_with("conv1d.weight")
        || name.contains("norm")
        || name.contains("layernorm")
        || name.contains("layer_multipliers")
        || name.contains("ngram_heads_")
}

fn collect_safetensors_shards(snapshot_dir: &Path) -> TrainingResult<Vec<PathBuf>> {
    if !snapshot_dir.exists() {
        return Err(QwenTrainingError::Checkpoint(format!(
            "snapshot path `{}` does not exist",
            snapshot_dir.display()
        )));
    }
    if crate::gguf::is_gguf_file_path(snapshot_dir) {
        return Err(QwenTrainingError::NonBf16Base {
            reason: format!(
                "GGUF checkpoint `{}` is quantized/non-bf16 and unsupported for native LoRA training",
                snapshot_dir.display()
            ),
        });
    }
    if !snapshot_dir.is_dir() {
        return Err(QwenTrainingError::Checkpoint(format!(
            "snapshot path `{}` must be a directory containing config.json and *.safetensors",
            snapshot_dir.display()
        )));
    }

    let index_path = snapshot_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path).map_err(|e| {
            QwenTrainingError::Checkpoint(format!("failed to read {}: {e}", index_path.display()))
        })?;
        let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
            QwenTrainingError::Checkpoint(format!("invalid JSON in {}: {e}", index_path.display()))
        })?;
        let weight_map = parsed
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                QwenTrainingError::Checkpoint(format!(
                    "{} missing `weight_map` object",
                    index_path.display()
                ))
            })?;
        let mut names = BTreeSet::new();
        for (tensor_name, shard_val) in weight_map {
            if is_training_skipped_tensor(tensor_name) {
                continue;
            }
            let shard = shard_val.as_str().ok_or_else(|| {
                QwenTrainingError::Checkpoint(format!(
                    "{} has non-string shard for `{tensor_name}`",
                    index_path.display()
                ))
            })?;
            names.insert(shard.to_string());
        }
        let mut shards = Vec::with_capacity(names.len());
        for shard in names {
            let p = snapshot_dir.join(&shard);
            if !p.is_file() {
                return Err(QwenTrainingError::Checkpoint(format!(
                    "missing referenced safetensors shard `{}`",
                    p.display()
                )));
            }
            shards.push(p);
        }
        if shards.is_empty() {
            return Err(QwenTrainingError::Checkpoint(format!(
                "no language-model safetensors shards found in `{}`",
                snapshot_dir.display()
            )));
        }
        return Ok(shards);
    }

    let mut shards = Vec::new();
    for entry in std::fs::read_dir(snapshot_dir).map_err(|e| {
        QwenTrainingError::Checkpoint(format!("failed to read {}: {e}", snapshot_dir.display()))
    })? {
        let entry = entry.map_err(|e| {
            QwenTrainingError::Checkpoint(format!(
                "failed to read directory entry in {}: {e}",
                snapshot_dir.display()
            ))
        })?;
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(QwenTrainingError::Checkpoint(format!(
            "no *.safetensors files found in `{}`",
            snapshot_dir.display()
        )));
    }
    Ok(shards)
}

fn check_config_not_quantized(config: &Value) -> TrainingResult<()> {
    for ptr in [
        "/quantization",
        "/quantization_config",
        "/text_config/quantization",
        "/text_config/quantization_config",
        "/prism",
    ] {
        if let Some(v) = config.pointer(ptr) {
            if !v.is_null() {
                return Err(QwenTrainingError::NonBf16Base {
                    reason: format!("checkpoint config declares `{ptr}` ({v})"),
                });
            }
        }
    }
    if let Some(dtype) = config
        .pointer("/text_config/dtype")
        .or_else(|| config.pointer("/text_config/torch_dtype"))
        .or_else(|| config.get("dtype"))
        .or_else(|| config.get("torch_dtype"))
        .and_then(Value::as_str)
    {
        let lower = dtype.trim().to_ascii_lowercase();
        if !matches!(lower.as_str(), "bfloat16" | "bf16" | "float32" | "f32") {
            return Err(QwenTrainingError::NonBf16Base {
                reason: format!("checkpoint config declares unsupported dtype `{dtype}`"),
            });
        }
    }
    Ok(())
}

/// Scan safetensors JSON headers only (never loading weight payloads) and compute exact pre-load
/// memory requirements for native LoRA training of a Qwen4-MoE or dense Qwen3.8 checkpoint.
///
/// Enforces:
/// - [`NativeTrainingJobSpec::validate`] and exact `config.json` SHA-256 + geometry cross-check.
/// - Strict BF16 base weights (refusing quantized, GGUF, Prism, ModelOpt, F16, FP8, and
///   non-proof F32 weight matrices).
/// - Exact serving target resolution from [`LoraTrainingSpec::resolve_targets_for_geometry`].
#[allow(clippy::too_many_arguments)]
pub fn estimate_qwen_training_memory(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    batch_size: usize,
    seq_len: usize,
    compute_dtype: DType,
    is_cuda: bool,
    policy: BaseDtypePolicy,
) -> TrainingResult<QwenTrainingMemoryEstimate> {
    job.validate()?;
    if batch_size == 0 {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "batch_size must be >= 1".into(),
        });
    }
    if seq_len < 2 {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!("seq_len ({seq_len}) must be >= 2 for causal LM training"),
        });
    }
    if seq_len > job.max_seq_len {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "seq_len ({seq_len}) exceeds job.max_seq_len ({})",
                job.max_seq_len
            ),
        });
    }
    if is_cuda {
        if compute_dtype != DType::BF16 {
            return Err(QwenTrainingError::NonBf16Base {
                reason: format!(
                    "CUDA native LoRA training requires BF16 compute dtype, got {compute_dtype:?}"
                ),
            });
        }
    } else {
        if compute_dtype == DType::BF16 {
            return Err(QwenTrainingError::UnsupportedDevice {
                reason: "BF16 native LoRA training requires CUDA; CPU execution only supports \
                         F32 proof bases under BaseDtypePolicy::AllowF32ProofBase"
                    .into(),
            });
        }
        if !policy.allows_f32() || !job.base.proof_base {
            return Err(QwenTrainingError::UnsupportedDevice {
                reason:
                    "CPU training requires BaseDtypePolicy::AllowF32ProofBase with a proof_base \
                         job spec; BF16 production training requires CUDA"
                        .into(),
            });
        }
        if compute_dtype != DType::F32 {
            return Err(QwenTrainingError::NonBf16Base {
                reason: format!(
                    "CPU proof LoRA training requires F32 compute dtype, got {compute_dtype:?}"
                ),
            });
        }
    }

    let shards = collect_safetensors_shards(snapshot_dir)?;
    let config_path = snapshot_dir.join("config.json");
    let (geometry, actual_config_sha) = QwenAdapterGeometry::from_config_path(&config_path)
        .map_err(|e| {
            QwenTrainingError::Checkpoint(format!("failed to parse {}: {e}", config_path.display()))
        })?;
    let config_raw = std::fs::read_to_string(&config_path).map_err(|e| {
        QwenTrainingError::Checkpoint(format!("failed to read {}: {e}", config_path.display()))
    })?;
    let config_json: Value = serde_json::from_str(&config_raw).map_err(|e| {
        QwenTrainingError::Checkpoint(format!("invalid JSON in {}: {e}", config_path.display()))
    })?;
    check_config_not_quantized(&config_json)?;
    job.base
        .validate_against_geometry(&geometry, &actual_config_sha)?;

    let cfg = Qwen35Config::from_json(&config_json)?;
    let allow_f32_weights = policy.allows_f32() && job.base.proof_base;

    let mut base_weight_bytes = 0u64;
    let mut host_staging_bytes = 0u64;
    let mut loaded_tensor_count = 0usize;
    let compute_elem = compute_dtype.size_in_bytes() as u64;

    for shard in &shards {
        let header = crate::provider::read_safetensors_header(shard)?;
        let mut shard_read_bytes = 0u64;
        for (name, entry) in &header {
            if name == "__metadata__" || is_training_skipped_tensor(name) {
                continue;
            }
            if is_quantized_tensor_key(name) {
                return Err(QwenTrainingError::NonBf16Base {
                    reason: format!(
                        "checkpoint contains quantized parameter `{name}` in {}",
                        shard.display()
                    ),
                });
            }
            let dtype_str = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| {
                QwenTrainingError::Checkpoint(format!(
                    "tensor `{name}` in {} missing `dtype`",
                    shard.display()
                ))
            })?;
            let shape_vals = entry
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    QwenTrainingError::Checkpoint(format!(
                        "tensor `{name}` in {} missing `shape`",
                        shard.display()
                    ))
                })?;
            let mut elems = 1u64;
            for dim in shape_vals {
                let d = dim.as_u64().ok_or_else(|| {
                    QwenTrainingError::Checkpoint(format!(
                        "tensor `{name}` in {} has invalid shape dim",
                        shard.display()
                    ))
                })?;
                elems = elems.checked_mul(d).ok_or_else(|| {
                    QwenTrainingError::Checkpoint(format!("shape overflow for `{name}`"))
                })?;
            }
            let rank = shape_vals.len();
            let raw_bytes = entry
                .get("data_offsets")
                .and_then(Value::as_array)
                .and_then(|arr| arr.get(1)?.as_u64()?.checked_sub(arr.first()?.as_u64()?))
                .ok_or_else(|| {
                    QwenTrainingError::Checkpoint(format!(
                        "tensor `{name}` in {} missing valid `data_offsets`",
                        shard.display()
                    ))
                })?;

            // Enforce BF16-base-only on every loaded tensor:
            // - Integer metadata (I64/I32) for Qwen4 PLE offsets is allowed.
            // - 1D norm/GDN scalars (`A_log`, `dt_bias`, `*_norm.weight`) may be stored BF16 or F32.
            // - All 2D/3D weight matrices must be BF16 (or F32 only when explicitly opt-in proof_base).
            match dtype_str {
                "BF16" => {}
                "F32" if rank <= 1 || is_f32_resident_in_decoder(name) || allow_f32_weights => {}
                "I64" | "I32" if is_f32_resident_in_decoder(name) => {}
                other => {
                    return Err(QwenTrainingError::NonBf16Base {
                        reason: format!(
                            "tensor `{name}` (rank {rank}) has dtype `{other}`; native LoRA training requires dense BF16 weights"
                        ),
                    });
                }
            }

            loaded_tensor_count += 1;
            shard_read_bytes = shard_read_bytes.saturating_add(raw_bytes);
            let resident_elem = if is_f32_resident_in_decoder(name) {
                4u64
            } else {
                compute_elem
            };
            let tensor_resident = elems.checked_mul(resident_elem).ok_or_else(|| {
                QwenTrainingError::Checkpoint(format!("byte size overflow for `{name}`"))
            })?;
            base_weight_bytes = base_weight_bytes.saturating_add(tensor_resident);
        }
        host_staging_bytes = host_staging_bytes.max(shard_read_bytes);
    }

    if loaded_tensor_count == 0 {
        return Err(QwenTrainingError::Checkpoint(format!(
            "snapshot `{}` contains zero language-model tensors",
            snapshot_dir.display()
        )));
    }

    // Resolve LoRA targets and per-target `(rank, alpha, scale)` through the exact core-llm
    // serving `PeftLoraConfig` matcher (including Qwen4 regex overrides and unmatched-key refusal).
    let targets = job
        .lora
        .resolve_target_specs_for_geometry(job.base.family, &geometry)?;
    let num_experts = geometry.num_experts.max(1) as u64;
    let mut trainable_param_count = 0u64;
    for target in &targets {
        let layer = target.layer;
        let proj = target.projection;
        let rank = target.rank;
        let (out_dim, in_dim) =
            proj.projection_shape(&geometry)
                .map_err(|e| QwenTrainingError::UnsupportedTarget {
                    layer,
                    projection: proj.peft_suffix().to_string(),
                    reason: e.to_string(),
                })?;
        let packed_rank = if proj.is_expert_parameter() {
            (rank as u64).checked_mul(num_experts)
        } else {
            Some(rank as u64)
        }
        .ok_or_else(|| QwenTrainingError::Checkpoint("LoRA rank overflow".into()))?;
        let a_elems = packed_rank
            .checked_mul(in_dim as u64)
            .ok_or_else(|| QwenTrainingError::Checkpoint("LoRA A elem overflow".into()))?;
        let b_elems = (out_dim as u64)
            .checked_mul(packed_rank)
            .ok_or_else(|| QwenTrainingError::Checkpoint("LoRA B elem overflow".into()))?;
        trainable_param_count = trainable_param_count
            .saturating_add(a_elems)
            .saturating_add(b_elems);
    }

    let lora_param_bytes = trainable_param_count.saturating_mul(4); // master F32
    let lora_grad_bytes = lora_param_bytes; // 1× F32 grads
    let optimizer_state_bytes = lora_param_bytes.saturating_mul(2); // F32 AdamW m + v

    // Checkpointed activation working set:
    // 1. Stashed boundary states across `(num_layers + 1)` boundaries: [B, S, stream_width].
    let streams = cfg
        .qwen4
        .as_ref()
        .map_or(1u64, |q4| q4.residual_streams.count as u64);
    let hidden = geometry.hidden_size as u64;
    let stream_width = streams.saturating_mul(hidden);
    let bs = (batch_size as u64).saturating_mul(seq_len as u64);
    let stashed_boundaries = ((geometry.num_hidden_layers as u64) + 1)
        .saturating_mul(bs)
        .saturating_mul(stream_width)
        .saturating_mul(compute_elem);

    // 2. One recomputed layer's peak activations (forward + backward autograd graph for 1 layer):
    //    - Attention: QKV + scores tile (bounded by EAGER_ATTN_QUERY_CHUNK_SIZE)
    let heads = geometry.num_attention_heads as u64;
    let head_dim = geometry.head_dim as u64;
    let q_chunk = (seq_len as u64).min(EAGER_ATTN_QUERY_CHUNK_SIZE as u64);
    let attn_tile = (batch_size as u64)
        .saturating_mul(heads)
        .saturating_mul(q_chunk)
        .saturating_mul(seq_len as u64)
        .saturating_mul(4)
        .saturating_mul(3); // scores + softmax probs + backward grad
    let attn_proj = bs
        .saturating_mul(heads.saturating_mul(head_dim).saturating_mul(6))
        .saturating_mul(compute_elem);
    //    - GDN: chunk state + Q/K/V/g/beta in F32
    let gdn_v = (geometry.linear_num_value_heads as u64)
        .saturating_mul(geometry.linear_value_head_dim as u64);
    let gdn_k =
        (geometry.linear_num_key_heads as u64).saturating_mul(geometry.linear_key_head_dim as u64);
    let gdn_state = (batch_size as u64)
        .saturating_mul(geometry.linear_num_value_heads as u64)
        .saturating_mul(geometry.linear_value_head_dim as u64)
        .saturating_mul(geometry.linear_key_head_dim as u64)
        .saturating_mul(4)
        .saturating_mul(8);
    let gdn_acts = bs
        .saturating_mul(
            gdn_v
                .saturating_mul(4)
                .saturating_add(gdn_k.saturating_mul(2)),
        )
        .saturating_mul(4);
    //    - FFN / MoE: active routed slots (top_k) + shared expert + residual stream intermediates
    let top_k = cfg
        .moe
        .as_ref()
        .map_or(1u64, |m| m.experts_per_tok.max(1) as u64);
    let ffn_width = if geometry.num_experts > 0 {
        top_k
            .saturating_mul(geometry.moe_intermediate_size as u64)
            .saturating_add(geometry.intermediate_size as u64)
    } else {
        geometry.intermediate_size as u64
    };
    let ffn_acts = bs
        .saturating_mul(
            ffn_width
                .saturating_mul(4)
                .saturating_add(stream_width.saturating_mul(6)),
        )
        .saturating_mul(compute_elem)
        .saturating_mul(2); // forward + backward
    let one_layer_peak = attn_tile
        .saturating_add(attn_proj)
        .max(gdn_state.saturating_add(gdn_acts))
        .saturating_add(ffn_acts);

    // 3. Per-chunk LM head + F32 log-softmax + loss backward working set.
    //    `chunked_head_loss_and_cotangent` runs `.backward()` on one `LOSS_LM_HEAD_CHUNK_TOKENS`
    //    chunk at a time and drops its `GradStore` before starting the next chunk, so peak live
    //    vocab-wide buffers are strictly 1 chunk: `logits` (`compute_elem`) + 4 F32 buffers
    //    (`shifted`, `exp`, `log_probs`, and `dL/dlogits`) = `(compute_elem + 16)` bytes/entry
    //    (~286 MB / 273 MiB on BF16 248,320 vocab).
    let loss_chunk_rows =
        bs.min((batch_size as u64).saturating_mul(LOSS_LM_HEAD_CHUNK_TOKENS as u64));
    let loss_working = loss_chunk_rows
        .saturating_mul(geometry.vocab_size as u64)
        .saturating_mul(compute_elem.saturating_add(16));

    let activation_working_bytes = stashed_boundaries
        .saturating_add(one_layer_peak)
        .saturating_add(loss_working);

    // Explicit allocator / cuBLAS / fragmentation reserve:
    // - On CUDA: 5% of base weights capped at 4 GiB (for 67.7 GiB Qwen4 -> ~3.38 GiB; for tiny
    //   models -> scales cleanly with base + working set).
    // - On CPU: 5% overhead for intermediate Vec/tensor staging.
    let reserve_bytes = if is_cuda {
        (base_weight_bytes / 20)
            .clamp(32 << 20, 4u64 << 30)
            .min(base_weight_bytes.saturating_mul(2).max(64 << 20))
    } else {
        (base_weight_bytes / 20).max(4 << 20)
    };

    let total_device_bytes = base_weight_bytes
        .saturating_add(lora_param_bytes)
        .saturating_add(lora_grad_bytes)
        .saturating_add(optimizer_state_bytes)
        .saturating_add(activation_working_bytes)
        .saturating_add(reserve_bytes);

    let total_host_bytes = if is_cuda {
        // Host holds one safetensors shard buffer during streaming load + small overhead.
        host_staging_bytes
            .saturating_add(host_staging_bytes / 8)
            .max(64 << 20)
    } else {
        // On CPU, device memory IS host memory plus shard staging buffer.
        total_device_bytes.saturating_add(host_staging_bytes)
    };

    Ok(QwenTrainingMemoryEstimate {
        base_weight_bytes,
        host_staging_bytes,
        lora_param_bytes,
        lora_grad_bytes,
        optimizer_state_bytes,
        activation_working_bytes,
        reserve_bytes,
        total_device_bytes,
        total_host_bytes,
        resolved_target_count: targets.len(),
        trainable_param_count,
    })
}

/// Perform full pre-load training memory admission and bf16 validation **before** any weight file
/// payload is read from disk. Returns [`QwenTrainingError::InsufficientMemory`] with exact byte
/// breakdown if any allocation domain is insufficient.
#[allow(clippy::too_many_arguments)]
pub fn admit_qwen_training_before_load(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    batch_size: usize,
    seq_len: usize,
    compute_dtype: DType,
    is_cuda: bool,
    policy: BaseDtypePolicy,
    budget: TrainingMemoryBudget,
) -> TrainingResult<QwenTrainingMemoryEstimate> {
    let estimate = estimate_qwen_training_memory(
        snapshot_dir,
        job,
        batch_size,
        seq_len,
        compute_dtype,
        is_cuda,
        policy,
    )?;

    check_training_budget(estimate, budget)
}

pub(crate) fn check_training_budget(
    estimate: QwenTrainingMemoryEstimate,
    budget: TrainingMemoryBudget,
) -> TrainingResult<QwenTrainingMemoryEstimate> {
    if estimate.total_device_bytes > budget.job_budget_bytes {
        return Err(QwenTrainingError::InsufficientMemory {
            domain: MemoryDomain::JobBudget,
            required_bytes: estimate.total_device_bytes,
            available_bytes: budget.job_budget_bytes,
            breakdown: estimate,
        });
    }
    if let Some(avail_vram) = budget.available_device_bytes {
        if estimate.total_device_bytes > avail_vram {
            return Err(QwenTrainingError::InsufficientMemory {
                domain: MemoryDomain::DeviceVram,
                required_bytes: estimate.total_device_bytes,
                available_bytes: avail_vram,
                breakdown: estimate,
            });
        }
    }
    if estimate.total_host_bytes > budget.available_host_bytes {
        return Err(QwenTrainingError::InsufficientMemory {
            domain: MemoryDomain::HostRam,
            required_bytes: estimate.total_host_bytes,
            available_bytes: budget.available_host_bytes,
            breakdown: estimate,
        });
    }
    Ok(estimate)
}

/// Admit and load a Qwen4 or Qwen3.8 checkpoint strictly for native LoRA training, skipping
/// disk-backed Qwen4 n-gram tables, vision tower weights, and MTP head weights.
#[allow(clippy::too_many_arguments)]
pub fn load_qwen_for_training(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    batch_size: usize,
    seq_len: usize,
    device: &Device,
    policy: BaseDtypePolicy,
    budget: TrainingMemoryBudget,
) -> TrainingResult<(Qwen35Model, QwenTrainingMemoryEstimate)> {
    let dtype = if device.is_cuda() {
        DType::BF16
    } else if policy.allows_f32() && job.base.proof_base {
        DType::F32
    } else {
        DType::BF16
    };
    let estimate = admit_qwen_training_before_load(
        snapshot_dir,
        job,
        batch_size,
        seq_len,
        dtype,
        device.is_cuda(),
        policy,
        budget,
    )?;
    let cfg_path = snapshot_dir.join("config.json");
    let cfg_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&cfg_path).map_err(|e| {
            QwenTrainingError::Checkpoint(format!("failed to read {}: {e}", cfg_path.display()))
        })?)
        .map_err(|e| {
            QwenTrainingError::Checkpoint(format!("invalid JSON in {}: {e}", cfg_path.display()))
        })?;
    let cfg = Qwen35Config::from_json(&cfg_val)?;
    let mut weights = Weights::from_dir_without(snapshot_dir, device, is_training_skipped_tensor)?;
    let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    };
    let model = if device.is_cuda() {
        Qwen35Model::from_weights_format_consuming(&mut weights, prefix, cfg, None)?
    } else {
        Qwen35Model::from_weights_dtype(&weights, prefix, cfg, None, dtype)?
    };
    validate_model_for_training(&model, policy)?;
    Ok((model, estimate))
}

/// Validate a loaded [`Qwen35Model`] is eligible for native bf16 (or opt-in F32 proof) LoRA
/// training: resident single-device stack, unquantized, non-Prism, no SenseNova-Loop, no
/// pre-installed inference adapters, and all base weights match `policy`.
pub fn validate_model_for_training(
    model: &Qwen35Model,
    policy: BaseDtypePolicy,
) -> TrainingResult<()> {
    if model.quantized {
        return Err(QwenTrainingError::NonBf16Base {
            reason: "loaded Qwen35Model is quantized; native LoRA training requires dense bf16 base weights".into(),
        });
    }
    if model.prism {
        return Err(QwenTrainingError::NonBf16Base {
            reason: "Prism-packed Qwen35Model is unsupported for native LoRA training".into(),
        });
    }
    if model.cfg.sensenova_loop.is_some() {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "SenseNova-Loop residual routers are unsupported for Qwen LoRA training".into(),
        });
    }
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "native LoRA training requires a single-device resident decoder stack (TP2/Sequential unsupported)".into(),
        });
    };
    let allow_f32 = policy.allows_f32();
    let check_dt = |name: &str, dt: DType| -> TrainingResult<()> {
        if dt == DType::BF16 || (allow_f32 && dt == DType::F32) {
            Ok(())
        } else {
            Err(QwenTrainingError::NonBf16Base {
                reason: format!("base tensor `{name}` has dtype {dt:?}; expected BF16"),
            })
        }
    };
    check_dt("compute_dtype", model.dtype)?;
    match &model.embed_tokens {
        QwenEmbedding::Dense(w) => check_dt("embed_tokens", w.dtype())?,
        QwenEmbedding::Q8(_) | QwenEmbedding::Prism(_) => {
            return Err(QwenTrainingError::NonBf16Base {
                reason: "quantized/Prism embed_tokens is unsupported for native LoRA training"
                    .into(),
            });
        }
    }
    let head =
        model
            .lm_head
            .as_ref()
            .ok_or_else(|| QwenTrainingError::UnsupportedArchitecture {
                reason: "headless Qwen35Model cannot compute causal LM training loss".into(),
            })?;
    match head.as_ref() {
        Projection::Dense(l) => check_dt("lm_head", l.weight().dtype())?,
        other => {
            return Err(QwenTrainingError::NonBf16Base {
                reason: format!("lm_head is {:?}; expected dense BF16", other.kind()),
            });
        }
    }
    if let Some(q4) = &model.qwen4 {
        q4.mixer.ensure_dense_base_dtype(allow_f32).map_err(|e| {
            QwenTrainingError::NonBf16Base {
                reason: e.to_string(),
            }
        })?;
    }
    for (idx, layer) in layers.iter().enumerate() {
        if layer.has_qwen4_adapter() {
            return Err(QwenTrainingError::UnsupportedArchitecture {
                reason: format!("layer {idx} already has an inference Qwen4 adapter installed; clear it before training"),
            });
        }
        if let Residual::Streams(streams) = &layer.residual {
            streams.ensure_dense_base_dtype(allow_f32).map_err(|e| {
                QwenTrainingError::NonBf16Base {
                    reason: e.to_string(),
                }
            })?;
        }
        match &layer.mixer {
            Mixer::Attn(a) => {
                a.qkv
                    .ensure_dense_base_dtype(&format!("layers.{idx}.self_attn.qkv"), allow_f32)
                    .map_err(|e| QwenTrainingError::NonBf16Base {
                        reason: e.to_string(),
                    })?;
                match &a.o_proj {
                    Projection::Dense(l) => check_dt(
                        &format!("layers.{idx}.self_attn.o_proj"),
                        l.weight().dtype(),
                    )?,
                    other => {
                        return Err(QwenTrainingError::NonBf16Base {
                            reason: format!("layers.{idx}.self_attn.o_proj is {:?}", other.kind()),
                        });
                    }
                }
            }
            Mixer::Delta(d) => {
                d.in_proj
                    .ensure_dense_base_dtype(
                        &format!("layers.{idx}.linear_attn.in_proj"),
                        allow_f32,
                    )
                    .map_err(|e| QwenTrainingError::NonBf16Base {
                        reason: e.to_string(),
                    })?;
                match &d.out_proj {
                    Projection::Dense(l) => check_dt(
                        &format!("layers.{idx}.linear_attn.out_proj"),
                        l.weight().dtype(),
                    )?,
                    other => {
                        return Err(QwenTrainingError::NonBf16Base {
                            reason: format!(
                                "layers.{idx}.linear_attn.out_proj is {:?}",
                                other.kind()
                            ),
                        });
                    }
                }
            }
        }
        match &layer.ffn {
            Ffn::Dense(m) => {
                m.gate_up
                    .ensure_dense_base_dtype(&format!("layers.{idx}.mlp.gate_up"), allow_f32)
                    .map_err(|e| QwenTrainingError::NonBf16Base {
                        reason: e.to_string(),
                    })?;
                match &m.down {
                    Projection::Dense(l) => {
                        check_dt(&format!("layers.{idx}.mlp.down_proj"), l.weight().dtype())?
                    }
                    other => {
                        return Err(QwenTrainingError::NonBf16Base {
                            reason: format!("layers.{idx}.mlp.down_proj is {:?}", other.kind()),
                        });
                    }
                }
            }
            Ffn::Moe(moe) => {
                moe.ensure_dense_base_dtype(allow_f32).map_err(|e| {
                    QwenTrainingError::NonBf16Base {
                        reason: e.to_string(),
                    }
                })?;
            }
        }
    }
    Ok(())
}

/// Deterministic splitmix64 PRNG for reproducible LoRA initialization without external RNG deps.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-bound, bound]`.
    fn next_uniform(&mut self, bound: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * bound
    }
}

/// Stable per-target seeding, including the optional proof-only nonzero B.
pub(crate) fn init_lora_pair(
    device: &Device,
    init_seed: u64,
    layer: usize,
    target_idx: usize,
    (out_features, in_features): (usize, usize),
    packed_rank: usize,
    nonzero_b: bool,
) -> TrainingResult<(Var, Var)> {
    let target_seed = init_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(((layer as u64) << 16) ^ (target_idx as u64 + 1));
    let mut rng = SplitMix64::new(target_seed);
    let a_bound = (1.0f32 / (in_features as f32).sqrt()).min(0.1);
    let a_vals: Vec<f32> = (0..packed_rank * in_features)
        .map(|_| rng.next_uniform(a_bound))
        .collect();
    let lora_a = Var::from_tensor(&Tensor::from_vec(
        a_vals,
        (packed_rank, in_features),
        device,
    )?)?;

    let lora_b = if nonzero_b {
        let b_bound = (0.05f32 / (packed_rank as f32).sqrt()).min(0.05);
        let b_vals: Vec<f32> = (0..out_features * packed_rank)
            .map(|_| rng.next_uniform(b_bound))
            .collect();
        Var::from_tensor(&Tensor::from_vec(
            b_vals,
            (out_features, packed_rank),
            device,
        )?)?
    } else {
        Var::zeros((out_features, packed_rank), DType::F32, device)?
    };

    Ok((lora_a, lora_b))
}

/// One trainable LoRA target bound to `(layer, projection)` with master F32 `Var`s.
#[derive(Clone, Debug)]
pub struct TrainableLoraTarget {
    pub layer: usize,
    pub projection: QwenLoraProjection,
    pub rank: u32,
    pub alpha: f64,
    pub scale: f64,
    pub in_features: usize,
    pub out_features: usize,
    /// `0` for dense targets; `num_experts` for Qwen4 routed-expert `ParamWrapper` targets.
    pub num_experts: usize,
    /// Master F32 `lora_A`: `[rank, in_features]` (dense) or `[num_experts * rank, in_features]` (expert).
    pub lora_a: Var,
    /// Master F32 `lora_B`: `[out_features, rank]` (dense) or `[out_features, rank * num_experts]` (expert).
    pub lora_b: Var,
}

impl TrainableLoraTarget {
    /// Whether this target is a Qwen4 fused routed-expert `ParamWrapper` target.
    #[inline]
    pub fn is_expert(&self) -> bool {
        self.num_experts > 0
    }

    /// Differentiable LoRA residual `scale * ((x_f32 @ A^T) @ B^T)` cast to `out_dtype`, matching
    /// HuggingFace PEFT and `candle_layers::adapt::scaled_lora` precision semantics.
    pub fn linear_residual(&self, x: &Tensor, out_dtype: DType) -> TrainingResult<Tensor> {
        self.linear_residual_mode(x, out_dtype, false)
    }

    fn linear_residual_mode(
        &self,
        x: &Tensor,
        out_dtype: DType,
        no_grad: bool,
    ) -> TrainingResult<Tensor> {
        let orig_dims = x.dims();
        let in_dim = *orig_dims
            .last()
            .ok_or_else(|| QwenTrainingError::InvalidBatch {
                reason: "empty activation rank in linear_residual".into(),
            })?;
        if in_dim != self.in_features {
            return Err(QwenTrainingError::InvalidLoraTensor {
                key: format!("layers.{}.{}", self.layer, self.projection.peft_suffix()),
                reason: format!(
                    "activation in_features {in_dim} != LoRA in_features {}",
                    self.in_features
                ),
            });
        }
        let rows = x.elem_count() / in_dim;
        let x32 = x
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((rows, in_dim))?;
        let a = if no_grad {
            self.lora_a.as_tensor().detach()
        } else {
            self.lora_a.as_tensor().clone()
        };
        let b = if no_grad {
            self.lora_b.as_tensor().detach()
        } else {
            self.lora_b.as_tensor().clone()
        };
        let a_t = a.contiguous()?.t()?; // [in, r]
        let b_t = b.contiguous()?.t()?; // [r, out]
        let y32 = (x32.matmul(&a_t)?.matmul(&b_t)? * self.scale)?;
        let mut out_dims = orig_dims.to_vec();
        *out_dims.last_mut().expect("non-empty dims") = self.out_features;
        let out = y32.reshape(out_dims)?;
        if out.dtype() == out_dtype {
            Ok(out)
        } else {
            Ok(out.to_dtype(out_dtype)?)
        }
    }

    /// Differentiable routed-expert `ParamWrapper` LoRA residual for expert `e` on `x` `[n, in]`.
    ///
    /// Exact PEFT 0.22 `ParamWrapper` layout:
    /// - `lora_A` is `[E * r, in]` (expert-major) -> slice `[e*r .. (e+1)*r, :]`
    /// - `lora_B` is `[out, r * E]` (expert interleaved inside rank) ->
    ///   `reshape((out, r, E)).narrow(2, e, 1).squeeze(2)`
    pub fn expert_residual(
        &self,
        expert_idx: usize,
        x: &Tensor,
        out_dtype: DType,
    ) -> TrainingResult<Tensor> {
        self.expert_residual_mode(expert_idx, x, out_dtype, false, None)
    }

    fn expert_residual_mode(
        &self,
        expert_idx: usize,
        x: &Tensor,
        out_dtype: DType,
        no_grad: bool,
        leaf_collector: Option<&ExpertLeafCollector>,
    ) -> TrainingResult<Tensor> {
        if !self.is_expert() || expert_idx >= self.num_experts {
            return Err(QwenTrainingError::InvalidLoraTensor {
                key: format!("layers.{}.{}", self.layer, self.projection.peft_suffix()),
                reason: format!(
                    "expert index {expert_idx} out of range for num_experts {}",
                    self.num_experts
                ),
            });
        }
        let (rows, in_dim) = x.dims2()?;
        if in_dim != self.in_features {
            return Err(QwenTrainingError::InvalidLoraTensor {
                key: format!("layers.{}.{}", self.layer, self.projection.peft_suffix()),
                reason: format!(
                    "expert activation in_features {in_dim} != LoRA in_features {}",
                    self.in_features
                ),
            });
        }
        let r = self.rank as usize;
        let x32 = x
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((rows, in_dim))?;
        let (a_e, b_e) = if let Some(collector) = leaf_collector {
            // Per-expert leaf `Var`s avoid Candle's `narrow.backward()` allocating a full
            // `[E * r, in]` / `[out, r * E]` zero-padded tensor per active expert (saving ~18 GiB
            // peak VRAM on 256-expert Qwen4-35B-A3B while producing bit-identical gradients).
            let a_slice = self
                .lora_a
                .as_tensor()
                .detach()
                .narrow(0, expert_idx * r, r)?
                .contiguous()?;
            let b_slice = self
                .lora_b
                .as_tensor()
                .detach()
                .reshape((self.out_features, r, self.num_experts))?
                .narrow(2, expert_idx, 1)?
                .squeeze(2)?
                .contiguous()?;
            let va = Var::from_tensor(&a_slice)?;
            let vb = Var::from_tensor(&b_slice)?;
            let a_t = va.as_tensor().clone();
            let b_t = vb.as_tensor().clone();
            collector.borrow_mut().push((expert_idx, va, vb));
            (a_t, b_t)
        } else {
            let a_src = if no_grad {
                self.lora_a.as_tensor().detach()
            } else {
                self.lora_a.as_tensor().clone()
            };
            let b_src = if no_grad {
                self.lora_b.as_tensor().detach()
            } else {
                self.lora_b.as_tensor().clone()
            };
            let a_slice = a_src.narrow(0, expert_idx * r, r)?.contiguous()?;
            let b_slice = b_src
                .reshape((self.out_features, r, self.num_experts))?
                .narrow(2, expert_idx, 1)?
                .squeeze(2)?
                .contiguous()?;
            (a_slice, b_slice)
        };
        let y32 = (x32.matmul(&a_e.t()?)?.matmul(&b_e.t()?)? * self.scale)?;
        if y32.dtype() == out_dtype {
            Ok(y32)
        } else {
            Ok(y32.to_dtype(out_dtype)?)
        }
    }
}

/// Per-layer index into `QwenTrainableLora::targets` for O(1) lookup during forward/recompute.
#[derive(Clone, Debug, Default)]
struct LayerTargetSlots {
    /// `[Q, K, V, O]` for full-attention layers.
    attn: [Option<usize>; 4],
    /// `[InProjQkv, InProjZ, InProjA, InProjB, OutProj]` for Gated DeltaNet layers.
    delta: [Option<usize>; 5],
    /// `[Gate, Up, Down]` for dense Qwen3.8 MLP layers.
    mlp_dense: [Option<usize>; 3],
    /// `[SharedGate, SharedUp, SharedDown]` for Qwen4 MoE shared expert.
    moe_shared: [Option<usize>; 3],
    /// Routed `mlp.experts.gate_up_proj` for Qwen4 MoE.
    moe_gate_up: Option<usize>,
    /// Routed `mlp.experts.down_proj` for Qwen4 MoE.
    moe_down: Option<usize>,
}

/// Complete set of trainable F32 LoRA parameters attached logically to a frozen [`Qwen35Model`].
#[derive(Clone, Debug)]
pub struct QwenTrainableLora {
    family: TrainingBaseFamily,
    targets: Vec<TrainableLoraTarget>,
    layer_slots: Vec<LayerTargetSlots>,
    num_layers: usize,
}

impl QwenTrainableLora {
    /// Initialize trainable F32 LoRA parameters from a validated [`NativeTrainingJobSpec`]
    /// (standard LoRA init: deterministic `lora_A` from `job.lora.init_seed`, zeros `lora_B`).
    pub fn init_from_job(
        model: &Qwen35Model,
        job: &NativeTrainingJobSpec,
        policy: BaseDtypePolicy,
    ) -> TrainingResult<Self> {
        job.validate()?;
        Self::init_for_spec(model, job.base.family, &job.lora, policy, false)
    }

    /// Initialize trainable F32 LoRA parameters for a [`LoraTrainingSpec`].
    ///
    /// Set `nonzero_b = false` for standard LoRA training (`B = 0`), or `nonzero_b = true` for
    /// numerical gradient-parity proofs where both `dL/dA` and `dL/dB` must be simultaneously
    /// non-zero at step 0.
    pub fn init_for_spec(
        model: &Qwen35Model,
        family: TrainingBaseFamily,
        lora_spec: &LoraTrainingSpec,
        policy: BaseDtypePolicy,
        nonzero_b: bool,
    ) -> TrainingResult<Self> {
        validate_model_for_training(model, policy)?;
        lora_spec.validate(family)?;
        let geometry = adapter_geometry_from_config(&model.cfg);
        match (family, model.cfg.qwen4.is_some()) {
            (TrainingBaseFamily::Glimmer, _) => {
                return Err(QwenTrainingError::UnsupportedArchitecture {
                    reason: "Glimmer cannot use the Qwen trainer".into(),
                })
            }
            (TrainingBaseFamily::Qwen4Moe, true) | (TrainingBaseFamily::Qwen38Dense, false) => {}
            (TrainingBaseFamily::Qwen4Moe, false) => {
                return Err(QwenTrainingError::UnsupportedArchitecture {
                    reason: "job specifies Qwen4Moe, but loaded model is dense Qwen3.5/3.8".into(),
                });
            }
            (TrainingBaseFamily::Qwen38Dense, true) => {
                return Err(QwenTrainingError::UnsupportedArchitecture {
                    reason: "job specifies Qwen38Dense, but loaded model is Qwen4MoE".into(),
                });
            }
        }
        let resolved = lora_spec.resolve_target_specs_for_geometry(family, &geometry)?;
        let num_layers = geometry.num_hidden_layers;
        let mut layer_slots = vec![LayerTargetSlots::default(); num_layers];
        let mut targets = Vec::with_capacity(resolved.len());

        for (target_idx, spec) in resolved.into_iter().enumerate() {
            let layer = spec.layer;
            let proj = spec.projection;
            let (out_features, in_features) =
                verify_layer_projection_dims(model, layer, proj, &geometry)?;
            let rank = spec.rank;
            let alpha = spec.alpha;
            let scale = spec.scale;
            if rank == 0 || !scale.is_finite() {
                return Err(QwenTrainingError::InvalidLoraTensor {
                    key: format!("layers.{layer}.{}", proj.peft_suffix()),
                    reason: format!("invalid rank {rank} or non-finite scale {scale}"),
                });
            }
            let num_experts = if proj.is_expert_parameter() {
                geometry.num_experts
            } else {
                0
            };
            let packed_rank = (rank as usize)
                .checked_mul(num_experts.max(1))
                .ok_or_else(|| QwenTrainingError::InvalidLoraTensor {
                    key: format!("layers.{layer}.{}", proj.peft_suffix()),
                    reason: "rank * num_experts overflow".into(),
                })?;

            let (lora_a, lora_b) = init_lora_pair(
                &model.device,
                lora_spec.init_seed,
                layer,
                target_idx,
                (out_features, in_features),
                packed_rank,
                nonzero_b,
            )?;

            install_slot(&mut layer_slots[layer], proj, target_idx)?;
            targets.push(TrainableLoraTarget {
                layer,
                projection: proj,
                rank,
                alpha,
                scale,
                in_features,
                out_features,
                num_experts,
                lora_a,
                lora_b,
            });
        }

        Ok(Self {
            family,
            targets,
            layer_slots,
            num_layers,
        })
    }

    /// Load validated PEFT 0.22 LoRA weights directly into master F32 trainable [`Var`]s.
    pub fn from_peft_weights(
        model: &Qwen35Model,
        validated: &ValidatedLlmAdapter,
        adapter_weights: &Weights,
        policy: BaseDtypePolicy,
    ) -> TrainingResult<Self> {
        validate_model_for_training(model, policy)?;
        let geometry = adapter_geometry_from_config(&model.cfg);
        let family = if model.cfg.qwen4.is_some() {
            TrainingBaseFamily::Qwen4Moe
        } else {
            TrainingBaseFamily::Qwen38Dense
        };
        if validated.geometry.num_hidden_layers != geometry.num_hidden_layers
            || validated.geometry.num_experts != geometry.num_experts
            || validated.projections.is_empty()
        {
            return Err(QwenTrainingError::UnsupportedArchitecture {
                reason: "validated PEFT adapter geometry does not match loaded Qwen35Model".into(),
            });
        }
        let mut layer_slots = vec![LayerTargetSlots::default(); geometry.num_hidden_layers];
        let mut seen = BTreeSet::new();
        let mut targets = Vec::with_capacity(validated.projections.len());

        for item in &validated.projections {
            if !seen.insert((item.layer, item.projection)) {
                return Err(QwenTrainingError::InvalidLoraTensor {
                    key: item.lora_a_key.clone(),
                    reason: format!(
                        "duplicate target layer {} `{}`",
                        item.layer,
                        item.projection.peft_suffix()
                    ),
                });
            }
            let (out_features, in_features) =
                verify_layer_projection_dims(model, item.layer, item.projection, &geometry)?;
            if (out_features, in_features) != (item.out_features, item.in_features)
                || item.rank == 0
                || !item.scale.is_finite()
            {
                return Err(QwenTrainingError::InvalidLoraTensor {
                    key: item.lora_a_key.clone(),
                    reason: format!(
                        "shape/rank/scale mismatch for layer {} `{}`",
                        item.layer,
                        item.projection.peft_suffix()
                    ),
                });
            }
            let num_experts = if item.projection.is_expert_parameter() {
                geometry.num_experts
            } else {
                0
            };
            let packed_rank = (item.rank as usize)
                .checked_mul(num_experts.max(1))
                .ok_or_else(|| QwenTrainingError::InvalidLoraTensor {
                    key: item.lora_a_key.clone(),
                    reason: "rank * num_experts overflow".into(),
                })?;

            let raw_a = adapter_weights
                .require(&item.lora_a_key)?
                .to_device(&model.device)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            let raw_b = adapter_weights
                .require(&item.lora_b_key)?
                .to_device(&model.device)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            if raw_a.dims2()? != (packed_rank, in_features)
                || raw_b.dims2()? != (out_features, packed_rank)
            {
                return Err(QwenTrainingError::InvalidLoraTensor {
                    key: item.lora_a_key.clone(),
                    reason: format!(
                        "expected A [{packed_rank}, {in_features}] B [{out_features}, {packed_rank}], got A {:?} B {:?}",
                        raw_a.dims(),
                        raw_b.dims()
                    ),
                });
            }

            let target_idx = targets.len();
            install_slot(&mut layer_slots[item.layer], item.projection, target_idx)?;
            targets.push(TrainableLoraTarget {
                layer: item.layer,
                projection: item.projection,
                rank: item.rank,
                alpha: item.lora_alpha,
                scale: item.scale,
                in_features,
                out_features,
                num_experts,
                lora_a: Var::from_tensor(&raw_a)?,
                lora_b: Var::from_tensor(&raw_b)?,
            });
        }

        Ok(Self {
            family,
            targets,
            layer_slots,
            num_layers: geometry.num_hidden_layers,
        })
    }

    pub fn family(&self) -> TrainingBaseFamily {
        self.family
    }

    pub fn targets(&self) -> &[TrainableLoraTarget] {
        &self.targets
    }

    pub fn trainable_vars(&self) -> Vec<Var> {
        let mut vars = Vec::with_capacity(self.targets.len() * 2);
        for t in &self.targets {
            vars.push(t.lora_a.clone());
            vars.push(t.lora_b.clone());
        }
        vars
    }

    pub fn param_count(&self) -> u64 {
        self.targets
            .iter()
            .map(|t| (t.lora_a.elem_count() + t.lora_b.elem_count()) as u64)
            .sum()
    }

    pub fn param_bytes(&self) -> u64 {
        self.param_count().saturating_mul(4)
    }

    /// Canonical PEFT 0.22 `(lora_A, lora_B)` safetensors keys aligned with [`Self::targets`].
    pub fn peft_keys(&self) -> Vec<(String, String)> {
        let declared: BTreeSet<(usize, QwenLoraProjection)> = self
            .targets
            .iter()
            .map(|t| (t.layer, t.projection))
            .collect();
        self.targets
            .iter()
            .map(|t| core_llm::training::peft_tensor_keys(t.layer, t.projection, &declared))
            .collect()
    }

    /// Export all trainable LoRA tensors as F32 [`PeftTensorPayload`]s ready for
    /// [`core_llm::training::write_peft_adapter`].
    pub fn export_peft_payloads(&self) -> TrainingResult<Vec<PeftTensorPayload>> {
        self.export_peft_payloads_with_dtype(SafetensorsDType::F32)
    }

    /// Export all trainable LoRA tensors as [`PeftTensorPayload`]s in `export_dtype` (`F32` or
    /// `BF16`) ready for [`core_llm::training::write_peft_adapter`].
    pub fn export_peft_payloads_with_dtype(
        &self,
        export_dtype: SafetensorsDType,
    ) -> TrainingResult<Vec<PeftTensorPayload>> {
        if !matches!(export_dtype, SafetensorsDType::F32 | SafetensorsDType::BF16) {
            return Err(QwenTrainingError::Contract(
                TrainingContractError::InvalidJobSpec {
                    reason: format!(
                        "unsupported PEFT export dtype `{}` (expected F32 or BF16)",
                        export_dtype.as_str()
                    ),
                },
            ));
        }
        let mut out = Vec::with_capacity(self.targets.len());
        for t in &self.targets {
            let a_vec = t
                .lora_a
                .as_tensor()
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let b_vec = t
                .lora_b
                .as_tensor()
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            out.push(PeftTensorPayload {
                layer: t.layer,
                projection: t.projection,
                dtype: export_dtype,
                rank: t.rank,
                in_features: t.in_features,
                out_features: t.out_features,
                lora_a_bytes: encode_factor(&a_vec, export_dtype),
                lora_b_bytes: encode_factor(&b_vec, export_dtype),
            });
        }
        Ok(out)
    }
}

pub(crate) fn encode_factor(vals: &[f32], export_dtype: SafetensorsDType) -> Vec<u8> {
    match export_dtype {
        SafetensorsDType::F32 => {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes
        }
        SafetensorsDType::BF16 => {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            bytes
        }
        _ => unreachable!("export_dtype validated above"),
    }
}

fn verify_layer_projection_dims(
    model: &Qwen35Model,
    layer_idx: usize,
    proj: QwenLoraProjection,
    geometry: &QwenAdapterGeometry,
) -> TrainingResult<(usize, usize)> {
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "resident decoder stack required".into(),
        });
    };
    let layer = layers
        .get(layer_idx)
        .ok_or_else(|| QwenTrainingError::UnsupportedTarget {
            layer: layer_idx,
            projection: proj.peft_suffix().to_string(),
            reason: format!("layer index out of range ({} layers)", layers.len()),
        })?;
    let expected =
        proj.projection_shape(geometry)
            .map_err(|e| QwenTrainingError::UnsupportedTarget {
                layer: layer_idx,
                projection: proj.peft_suffix().to_string(),
                reason: e.to_string(),
            })?;
    let actual = match (&layer.mixer, &layer.ffn, proj) {
        (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnQProj) => a.qkv.part_dims(0),
        (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnKProj) => a.qkv.part_dims(1),
        (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnVProj) => a.qkv.part_dims(2),
        (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnOProj) => Some(a.o_proj.dims()),
        (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjQkv) => d.in_proj.part_dims(0),
        (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjZ) => d.in_proj.part_dims(1),
        (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjA) => d.in_proj.part_dims(2),
        (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjB) => d.in_proj.part_dims(3),
        (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnOutProj) => Some(d.out_proj.dims()),
        (_, Ffn::Dense(m), QwenLoraProjection::MlpGateProj) => m.gate_up.part_dims(0),
        (_, Ffn::Dense(m), QwenLoraProjection::MlpUpProj) => m.gate_up.part_dims(1),
        (_, Ffn::Dense(m), QwenLoraProjection::MlpDownProj) => Some(m.down.dims()),
        (_, Ffn::Moe(moe), QwenLoraProjection::MlpSharedExpertGateProj) => {
            Some(moe.shared_dims(ExpertPart::Gate))
        }
        (_, Ffn::Moe(moe), QwenLoraProjection::MlpSharedExpertUpProj) => {
            Some(moe.shared_dims(ExpertPart::Up))
        }
        (_, Ffn::Moe(moe), QwenLoraProjection::MlpSharedExpertDownProj) => {
            Some(moe.shared_dims(ExpertPart::Down))
        }
        (_, Ffn::Moe(moe), QwenLoraProjection::MlpExpertsGateUpProj) => {
            let (inter, hidden) = moe.expert_dims();
            Some((2 * inter, hidden))
        }
        (_, Ffn::Moe(moe), QwenLoraProjection::MlpExpertsDownProj) => {
            let (inter, hidden) = moe.expert_dims();
            Some((hidden, inter))
        }
        _ => None,
    }
    .ok_or_else(|| QwenTrainingError::UnsupportedTarget {
        layer: layer_idx,
        projection: proj.peft_suffix().to_string(),
        reason: "layer does not contain this projection".into(),
    })?;
    if actual != expected {
        return Err(QwenTrainingError::UnsupportedTarget {
            layer: layer_idx,
            projection: proj.peft_suffix().to_string(),
            reason: format!("model dims {actual:?} disagree with geometry dims {expected:?}"),
        });
    }
    Ok(actual)
}

fn install_slot(
    slots: &mut LayerTargetSlots,
    proj: QwenLoraProjection,
    idx: usize,
) -> TrainingResult<()> {
    let slot = match proj {
        QwenLoraProjection::SelfAttnQProj => &mut slots.attn[0],
        QwenLoraProjection::SelfAttnKProj => &mut slots.attn[1],
        QwenLoraProjection::SelfAttnVProj => &mut slots.attn[2],
        QwenLoraProjection::SelfAttnOProj => &mut slots.attn[3],
        QwenLoraProjection::LinearAttnInProjQkv => &mut slots.delta[0],
        QwenLoraProjection::LinearAttnInProjZ => &mut slots.delta[1],
        QwenLoraProjection::LinearAttnInProjA => &mut slots.delta[2],
        QwenLoraProjection::LinearAttnInProjB => &mut slots.delta[3],
        QwenLoraProjection::LinearAttnOutProj => &mut slots.delta[4],
        QwenLoraProjection::MlpGateProj => &mut slots.mlp_dense[0],
        QwenLoraProjection::MlpUpProj => &mut slots.mlp_dense[1],
        QwenLoraProjection::MlpDownProj => &mut slots.mlp_dense[2],
        QwenLoraProjection::MlpSharedExpertGateProj => &mut slots.moe_shared[0],
        QwenLoraProjection::MlpSharedExpertUpProj => &mut slots.moe_shared[1],
        QwenLoraProjection::MlpSharedExpertDownProj => &mut slots.moe_shared[2],
        QwenLoraProjection::MlpExpertsGateUpProj => &mut slots.moe_gate_up,
        QwenLoraProjection::MlpExpertsDownProj => &mut slots.moe_down,
    };
    if slot.replace(idx).is_some() {
        return Err(QwenTrainingError::InvalidLoraTensor {
            key: proj.peft_suffix().to_string(),
            reason: "duplicate projection slot".into(),
        });
    }
    Ok(())
}

/// Validated aligned causal-LM training batch `[B, S]`.
#[derive(Clone, Debug)]
pub struct TrainingBatch {
    pub input_ids: Vec<Vec<u32>>,
    pub target_ids: Vec<Vec<u32>>,
    pub loss_mask: Vec<Vec<f32>>,
}

impl TrainingBatch {
    /// Construct an aligned `[B, S]` batch where `logits[b, s]` predicts `target_ids[b, s]` with
    /// non-negative weight `loss_mask[b, s]`.
    pub fn new(
        input_ids: Vec<Vec<u32>>,
        target_ids: Vec<Vec<u32>>,
        loss_mask: Vec<Vec<f32>>,
    ) -> TrainingResult<Self> {
        let batch = Self {
            input_ids,
            target_ids,
            loss_mask,
        };
        batch.validate_shapes()?;
        Ok(batch)
    }

    /// Build an aligned causal-LM next-token prediction batch from full token sequences `[B, T]`
    /// (`T >= 2`) and per-token supervision masks `[B, T]`:
    /// `inputs = seq[..T-1]`, `targets = seq[1..]`, `loss_mask = mask[1..]`.
    pub fn from_causal_sequences(
        sequences: &[&[u32]],
        supervised_mask: &[&[f32]],
    ) -> TrainingResult<Self> {
        if sequences.is_empty() || sequences.len() != supervised_mask.len() {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "batch mismatch: {} sequences vs {} masks",
                    sequences.len(),
                    supervised_mask.len()
                ),
            });
        }
        let seq_len = sequences[0].len();
        if seq_len < 2 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("causal sequence length ({seq_len}) must be >= 2"),
            });
        }
        let mut input_ids = Vec::with_capacity(sequences.len());
        let mut target_ids = Vec::with_capacity(sequences.len());
        let mut loss_mask = Vec::with_capacity(sequences.len());
        for (i, (&seq, &mask)) in sequences.iter().zip(supervised_mask.iter()).enumerate() {
            if seq.len() != seq_len || mask.len() != seq_len {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "row {i} has lengths ({}, {}), expected ({seq_len}, {seq_len})",
                        seq.len(),
                        mask.len()
                    ),
                });
            }
            input_ids.push(seq[..seq_len - 1].to_vec());
            target_ids.push(seq[1..].to_vec());
            loss_mask.push(mask[1..].to_vec());
        }
        Self::new(input_ids, target_ids, loss_mask)
    }

    pub fn batch_size(&self) -> usize {
        self.input_ids.len()
    }

    pub fn seq_len(&self) -> usize {
        self.input_ids.first().map_or(0, Vec::len)
    }

    fn validate_shapes(&self) -> TrainingResult<(usize, f64)> {
        if self.input_ids.is_empty() {
            return Err(QwenTrainingError::InvalidBatch {
                reason: "batch must contain at least one sequence".into(),
            });
        }
        if self.target_ids.len() != self.input_ids.len()
            || self.loss_mask.len() != self.input_ids.len()
        {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!(
                    "batch size mismatch: inputs={}, targets={}, masks={}",
                    self.input_ids.len(),
                    self.target_ids.len(),
                    self.loss_mask.len()
                ),
            });
        }
        let s = self.input_ids[0].len();
        if s == 0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: "sequence length must be >= 1".into(),
            });
        }
        let mut mask_sum = 0.0f64;
        let mut supervised_tokens = 0usize;
        for b in 0..self.input_ids.len() {
            if self.input_ids[b].len() != s
                || self.target_ids[b].len() != s
                || self.loss_mask[b].len() != s
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "row {b} length mismatch: inputs={}, targets={}, mask={}, expected {s}",
                        self.input_ids[b].len(),
                        self.target_ids[b].len(),
                        self.loss_mask[b].len()
                    ),
                });
            }
            for (pos, &m) in self.loss_mask[b].iter().enumerate() {
                if !m.is_finite() || m < 0.0 {
                    return Err(QwenTrainingError::InvalidBatch {
                        reason: format!(
                            "invalid loss_mask[{b}][{pos}] = {m} (must be finite >= 0)"
                        ),
                    });
                }
                if m > 0.0 {
                    supervised_tokens += 1;
                    mask_sum += f64::from(m);
                }
            }
        }
        if supervised_tokens == 0 || mask_sum <= 0.0 {
            return Err(QwenTrainingError::EmptyLossMask {
                reason: "loss_mask contains zero positive supervised positions".into(),
            });
        }
        Ok((supervised_tokens, mask_sum))
    }

    pub fn validate_for_model(
        &self,
        vocab_size: usize,
        max_seq_len: Option<usize>,
    ) -> TrainingResult<(usize, f64)> {
        let (supervised_tokens, mask_sum) = self.validate_shapes()?;
        let s = self.seq_len();
        if let Some(limit) = max_seq_len {
            if s > limit {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("sequence length {s} exceeds max_seq_len {limit}"),
                });
            }
        }
        for (b, (ins, tgts)) in self.input_ids.iter().zip(&self.target_ids).enumerate() {
            for (pos, (&inp, &tgt)) in ins.iter().zip(tgts).enumerate() {
                if inp as usize >= vocab_size {
                    return Err(QwenTrainingError::InvalidBatch {
                        reason: format!(
                            "input_ids[{b}][{pos}] = {inp} out of range for vocab_size {vocab_size}"
                        ),
                    });
                }
                if tgt as usize >= vocab_size {
                    return Err(QwenTrainingError::InvalidBatch {
                        reason: format!(
                            "target_ids[{b}][{pos}] = {tgt} out of range for vocab_size {vocab_size}"
                        ),
                    });
                }
            }
        }
        Ok((supervised_tokens, mask_sum))
    }
}

/// Output of one differentiable forward + backward pass.
pub struct BackwardOutput {
    pub loss: f32,
    pub grads: GradStore,
    pub grad_norm: f64,
    pub supervised_tokens: usize,
}

type ExpertLeafCollector = std::cell::RefCell<Vec<(usize, Var, Var)>>;

#[derive(Default)]
struct LayerExpertLeaves {
    gate_up: ExpertLeafCollector,
    down: ExpertLeafCollector,
}

fn scatter_expert_leaf_grads(
    target: &TrainableLoraTarget,
    leaves: &[(usize, Var, Var)],
    local_grads: &GradStore,
    master: &mut GradStore,
) -> TrainingResult<()> {
    if leaves.is_empty() {
        return Ok(());
    }
    let dev = target.lora_a.as_tensor().device();
    let r = target.rank as usize;
    let num_experts = target.num_experts;
    let packed_rank = num_experts * r;

    let mut a_rows: Vec<u32> = Vec::with_capacity(leaves.len() * r);
    let mut a_chunks: Vec<Tensor> = Vec::with_capacity(leaves.len());
    let mut b_cols: Vec<u32> = Vec::with_capacity(leaves.len() * r);
    let mut b_t_chunks: Vec<Tensor> = Vec::with_capacity(leaves.len());

    for (e, va, vb) in leaves {
        if let Some(ga) = local_grads.get(va.as_tensor()) {
            let ga = ga.detach().to_dtype(DType::F32)?.contiguous()?;
            for k in 0..r {
                a_rows.push((e * r + k) as u32);
            }
            a_chunks.push(ga);
        }
        if let Some(gb) = local_grads.get(vb.as_tensor()) {
            let gb_t = gb.detach().to_dtype(DType::F32)?.t()?.contiguous()?; // [r, out]
            for k in 0..r {
                b_cols.push((k * num_experts + e) as u32);
            }
            b_t_chunks.push(gb_t);
        }
    }

    if !a_chunks.is_empty() {
        let idx_a = Tensor::from_vec(a_rows, (a_chunks.len() * r,), dev)?;
        let cat_a = Tensor::cat(&a_chunks, 0)?;
        let full_ga = Tensor::zeros((packed_rank, target.in_features), DType::F32, dev)?
            .index_add(&idx_a, &cat_a, 0)?;
        accumulate_grad(master, &target.lora_a, &full_ga)?;
    }
    if !b_t_chunks.is_empty() {
        let idx_b = Tensor::from_vec(b_cols, (b_t_chunks.len() * r,), dev)?;
        let cat_b_t = Tensor::cat(&b_t_chunks, 0)?;
        let full_gb = Tensor::zeros((packed_rank, target.out_features), DType::F32, dev)?
            .index_add(&idx_b, &cat_b_t, 0)?
            .t()?
            .contiguous()?;
        accumulate_grad(master, &target.lora_b, &full_gb)?;
    }
    Ok(())
}

fn add_linear_lora(
    lora: &QwenTrainableLora,
    slot: Option<usize>,
    x: &Tensor,
    base: Tensor,
    no_grad: bool,
) -> TrainingResult<Tensor> {
    match slot {
        Some(idx) => {
            let delta = lora.targets[idx].linear_residual_mode(x, base.dtype(), no_grad)?;
            Ok((&base + delta)?)
        }
        None => Ok(base),
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_attention_trainable(
    attn: &Qwen35Attention,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    index: Option<&qwen4::GroupIndex>,
    lora: &QwenTrainableLora,
    slots: &LayerTargetSlots,
    no_grad: bool,
) -> TrainingResult<Tensor> {
    let (b, s, _) = x.dims3()?;
    let (nh, nkv, hd) = (attn.num_heads, attn.num_kv_heads, attn.head_dim);

    // Frozen sparse-attention group selection (only depends on detached x and frozen indexer).
    let selections = match index {
        Some(idx) => idx.select_full(x, cos, sin)?,
        None => (0..b).map(|_| None).collect(),
    };

    // Native horizontally-fused QKV base projection + trainable F32 LoRA residuals.
    let [qg_base, k_base, v_base] = attn.qkv.forward_split(x)?;
    let qg_flat = add_linear_lora(lora, slots.attn[0], x, qg_base, no_grad)?;
    let k_flat = add_linear_lora(lora, slots.attn[1], x, k_base, no_grad)?;
    let v_flat = add_linear_lora(lora, slots.attn[2], x, v_base, no_grad)?;

    let qg = qg_flat.reshape((b, s, nh, 2 * hd))?;
    let q = qg.narrow(3, 0, hd)?.contiguous()?;
    let gate = qg
        .narrow(3, hd, hd)?
        .contiguous()?
        .reshape((b, s, nh * hd))?;
    let k = k_flat.reshape((b, s, nkv, hd))?;
    let v = v_flat.reshape((b, s, nkv, hd))?;

    // Under OpMode::Composable, rms_norm_rope uses pure differentiable op chains.
    let q = rms_norm_rope(&q, &attn.q_norm, attn.eps, cos, sin, false)?
        .transpose(1, 2)?
        .contiguous()?;
    let k = rms_norm_rope(&k, &attn.k_norm, attn.eps, cos, sin, false)?
        .transpose(1, 2)?
        .contiguous()?;
    let v = v.transpose(1, 2)?.contiguous()?;

    // Route ALL attention (both dense causal and Qwen4 sparse-selected) through AttentionOp via
    // `sdpa_gqa_causal` / `Selection::attend` (`sdpa_gqa`).
    let any_sparse = selections.iter().any(Option::is_some);
    let out = if !any_sparse {
        sdpa_gqa_causal(&q, &k, &v, attn.scale)?
    } else {
        let mut ordinals = qwen4::Ordinals::default();
        let mut per_seq = Vec::with_capacity(b);
        for (bi, selection) in selections.into_iter().enumerate() {
            let qi = q.narrow(0, bi, 1)?;
            let ki = k.narrow(0, bi, 1)?;
            let vi = v.narrow(0, bi, 1)?;
            let oi = match selection {
                Some(sel) => sel.attend(&qi, &ki, &vi, attn.scale, &mut ordinals)?,
                None => sdpa_gqa_causal(&qi, &ki, &vi, attn.scale)?,
            };
            per_seq.push(oi);
        }
        if per_seq.len() == 1 {
            per_seq.pop().expect("batch 1")
        } else {
            let refs: Vec<&Tensor> = per_seq.iter().collect();
            Tensor::cat(&refs, 0)?
        }
    };

    let merged = out
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, s, nh * hd))?;
    let gated = merged.broadcast_mul(&gate_sigmoid(&gate, attn.round_once)?)?;
    let o_base = attn.o_proj.forward(&gated)?;
    add_linear_lora(lora, slots.attn[3], &gated, o_base, no_grad)
}

fn forward_delta_trainable(
    delta: &GatedDeltaNet,
    x: &Tensor,
    lora: &QwenTrainableLora,
    slots: &LayerTargetSlots,
    no_grad: bool,
) -> TrainingResult<Tensor> {
    let (b, s, _) = x.dims3()?;
    // Native horizontally-fused 4-way (or paired) DeltaInProj + trainable F32 LoRA residuals.
    let [mixed_base, z_base, a_base, b_base] = delta.in_proj.forward_split(x)?;
    let mixed = add_linear_lora(lora, slots.delta[0], x, mixed_base, no_grad)?;
    let z_flat = add_linear_lora(lora, slots.delta[1], x, z_base, no_grad)?;
    let a_in = add_linear_lora(lora, slots.delta[2], x, a_base, no_grad)?;
    let b_in = add_linear_lora(lora, slots.delta[3], x, b_base, no_grad)?;

    let dt = mixed.dtype();
    let z = z_flat.reshape((b, s, delta.num_v_heads, delta.head_v_dim))?;
    let conv_state = Tensor::zeros((b, delta.conv_kernel - 1, delta.conv_dim), dt, x.device())?;
    let (conv_out, _) = if delta.f32_gate.is_some() {
        sensenova_depthwise_conv(&mixed, &delta.conv_weight, &conv_state)?
    } else {
        causal_depthwise_conv_traced(&mixed, &delta.conv_weight, &conv_state)?
    };
    let (q, k, v, g, beta) = delta.prepare_recurrence_inputs(&conv_out, &a_in, &b_in, b, s, dt)?;
    let (y, _final_state) = gated_delta_recurrence(&q, &k, &v, &g, &beta, None)?;

    let out = if let Some(gate) = delta.f32_gate {
        f32_gated_norm(&y, &delta.norm_weight, &z, gate, delta.eps)?
    } else {
        rms_norm_gated(&y.to_dtype(dt)?, &delta.norm_weight, &z, delta.eps)?
    };
    let y_flat = out.reshape((b, s, delta.value_dim))?;
    let out_base = delta.out_proj.forward(&y_flat)?;
    add_linear_lora(lora, slots.delta[4], &y_flat, out_base, no_grad)
}

fn forward_ffn_trainable(
    ffn: &Ffn,
    x: &Tensor,
    lora: &QwenTrainableLora,
    slots: &LayerTargetSlots,
    no_grad: bool,
    expert_leaves: Option<&LayerExpertLeaves>,
) -> TrainingResult<Tensor> {
    match ffn {
        Ffn::Dense(mlp) => {
            let [gate_base, up_base] = mlp.gate_up.forward_split(x)?;
            let gate = add_linear_lora(lora, slots.mlp_dense[0], x, gate_base, no_grad)?;
            let up = add_linear_lora(lora, slots.mlp_dense[1], x, up_base, no_grad)?;
            let h = swiglu(&gate, &up)?;
            let down_base = mlp.down.forward(&h)?;
            add_linear_lora(lora, slots.mlp_dense[2], &h, down_base, no_grad)
        }
        Ffn::Moe(moe) => {
            let shared_residual =
                |part: ExpertPart, inp: &Tensor, out_dt: DType| -> Result<Option<Tensor>> {
                    let slot = match part {
                        ExpertPart::Gate => slots.moe_shared[0],
                        ExpertPart::Up => slots.moe_shared[1],
                        ExpertPart::Down => slots.moe_shared[2],
                    };
                    match slot {
                        Some(idx) => Ok(Some(
                            lora.targets[idx]
                                .linear_residual_mode(inp, out_dt, no_grad)
                                .map_err(Error::from)?,
                        )),
                        None => Ok(None),
                    }
                };
            let routed_gate_up =
                |expert: usize, inp: &Tensor, out_dt: DType| -> Result<Option<Tensor>> {
                    match slots.moe_gate_up {
                        Some(idx) => Ok(Some(
                            lora.targets[idx]
                                .expert_residual_mode(
                                    expert,
                                    inp,
                                    out_dt,
                                    no_grad,
                                    expert_leaves.map(|l| &l.gate_up),
                                )
                                .map_err(Error::from)?,
                        )),
                        None => Ok(None),
                    }
                };
            let routed_down =
                |expert: usize, inp: &Tensor, out_dt: DType| -> Result<Option<Tensor>> {
                    match slots.moe_down {
                        Some(idx) => Ok(Some(
                            lora.targets[idx]
                                .expert_residual_mode(
                                    expert,
                                    inp,
                                    out_dt,
                                    no_grad,
                                    expert_leaves.map(|l| &l.down),
                                )
                                .map_err(Error::from)?,
                        )),
                        None => Ok(None),
                    }
                };
            Ok(moe.forward_trainable(x, &shared_residual, &routed_gate_up, &routed_down)?)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_trainable(
    layer: &DecoderLayer,
    h: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    lookup_rows: Option<&Tensor>,
    lora: &QwenTrainableLora,
    slots: &LayerTargetSlots,
    no_grad: bool,
    expert_leaves: Option<&LayerExpertLeaves>,
) -> TrainingResult<Tensor> {
    match &layer.residual {
        Residual::Streams(streams_block) => {
            let streams = match (&streams_block.lookup, lookup_rows) {
                (Some(lookup), Some(rows)) => (h + lookup.forward_full(h, rows)?)?,
                (None, None) => h.clone(),
                _ => {
                    return Err(QwenTrainingError::UnsupportedArchitecture {
                        reason: "Qwen4 lookup layer / pre-fetched table rows mismatch".into(),
                    });
                }
            };
            let (mixed_attn, inject_attn) = streams_block.attention.prepare_around(&streams)?;
            let mixer_out = match &layer.mixer {
                Mixer::Attn(a) => forward_attention_trainable(
                    a,
                    &mixed_attn,
                    cos,
                    sin,
                    streams_block.index.as_ref(),
                    lora,
                    slots,
                    no_grad,
                )?,
                Mixer::Delta(d) => forward_delta_trainable(d, &mixed_attn, lora, slots, no_grad)?,
            };
            let streams =
                streams_block
                    .attention
                    .finish_around(&streams, &mixer_out, &inject_attn)?;

            let (mixed_mlp, inject_mlp) = streams_block.mlp.prepare_around(&streams)?;
            let mlp_out =
                forward_ffn_trainable(&layer.ffn, &mixed_mlp, lora, slots, no_grad, expert_leaves)?;
            Ok(streams_block
                .mlp
                .finish_around(&streams, &mlp_out, &inject_mlp)?)
        }
        Residual::Norms(norms) => {
            if norms.routers.is_some() {
                return Err(QwenTrainingError::UnsupportedArchitecture {
                    reason: "SenseNova-Loop routers are unsupported in Qwen training".into(),
                });
            }
            let x_norm = rms_norm(h, &norms.input_ln, layer.eps)?;
            let mixer_out = match &layer.mixer {
                Mixer::Attn(a) => {
                    forward_attention_trainable(a, &x_norm, cos, sin, None, lora, slots, no_grad)?
                }
                Mixer::Delta(d) => forward_delta_trainable(d, &x_norm, lora, slots, no_grad)?,
            };
            let (h_mid, mlp_norm) = rms_norm_residual(&mixer_out, h, &norms.post_ln, layer.eps)?;
            let mlp_out =
                forward_ffn_trainable(&layer.ffn, &mlp_norm, lora, slots, no_grad, expert_leaves)?;
            Ok((&h_mid + mlp_out)?)
        }
    }
}

struct PreparedInputs {
    initial_h: Tensor,
    cos: Tensor,
    sin: Tensor,
    /// Per-layer pre-fetched frozen Qwen4 n-gram lookup rows (`None` for non-lookup layers).
    layer_lookup_rows: Vec<Option<Tensor>>,
}

fn prepare_sequence_inputs(
    model: &Qwen35Model,
    input_ids: &[Vec<u32>],
) -> TrainingResult<PreparedInputs> {
    let b = input_ids.len();
    let s = input_ids[0].len();
    let vocab = model.cfg.vocab_size as usize;
    let mut flat_ids = Vec::with_capacity(b * s);
    for (row_idx, row) in input_ids.iter().enumerate() {
        if row.len() != s {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("row {row_idx} length {} != {s}", row.len()),
            });
        }
        for &tok in row {
            if tok as usize >= vocab {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("input token id {tok} >= vocab_size {vocab}"),
                });
            }
            flat_ids.push(tok);
        }
    }

    let embeds = model.embed_host_ids(&flat_ids, b)?;
    let positions: Vec<i32> = (0..b).flat_map(|_| 0..s as i32).collect();
    let (cos, sin) = model
        .rope
        .cos_sin_at(&positions, model.dtype, &model.device)?;
    let rd = model.rope.dim();
    let cos = cos.reshape((b, s, rd))?;
    let sin = sin.reshape((b, s, rd))?;

    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "resident decoder stack required".into(),
        });
    };

    let (initial_h, layer_lookup_rows) = match (&model.qwen4, &model.cfg.qwen4) {
        (Some(q4), Some(q4_cfg)) => {
            let h = qwen4::widen(&embeds, q4.streams)?;
            let slices: Vec<&[u32]> = input_ids.iter().map(Vec::as_slice).collect();
            let mut fetched = q4
                .table_rows_full(q4_cfg, &slices, model.dtype, &model.device)?
                .into_iter();
            let mut per_layer = Vec::with_capacity(layers.len());
            for layer in layers {
                let has_lookup =
                    matches!(&layer.residual, Residual::Streams(st) if st.lookup.is_some());
                per_layer.push(if has_lookup {
                    Some(fetched.next().ok_or_else(|| {
                        QwenTrainingError::UnsupportedArchitecture {
                            reason: "Qwen4 lookup table count mismatch".into(),
                        }
                    })?)
                } else {
                    None
                });
            }
            (h, per_layer)
        }
        (None, None) => (embeds, vec![None; layers.len()]),
        _ => {
            return Err(QwenTrainingError::UnsupportedArchitecture {
                reason: "inconsistent Qwen4 decoder state".into(),
            });
        }
    };

    Ok(PreparedInputs {
        initial_h: initial_h.detach(),
        cos: cos.detach(),
        sin: sin.detach(),
        layer_lookup_rows,
    })
}

/// Differentiable full-sequence forward returning `[B, S, vocab]` logits with LoRA residuals
/// active on the autograd tape under [`OpMode::Composable`].
pub fn forward_logits(
    model: &Qwen35Model,
    lora: &QwenTrainableLora,
    input_ids: &[Vec<u32>],
) -> TrainingResult<Tensor> {
    if input_ids.is_empty() || input_ids[0].is_empty() {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "input_ids must be non-empty".into(),
        });
    }
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "resident decoder stack required".into(),
        });
    };
    if layers.len() != lora.num_layers {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: format!(
                "LoRA layer count {} does not match model layer count {}",
                lora.num_layers,
                layers.len()
            ),
        });
    }
    let prep = prepare_sequence_inputs(model, input_ids)?;
    with_op_mode(OpMode::Composable, || {
        let mut h = prep.initial_h;
        for (i, layer) in layers.iter().enumerate() {
            h = forward_layer_trainable(
                layer,
                &h,
                &prep.cos,
                &prep.sin,
                prep.layer_lookup_rows[i].as_ref(),
                lora,
                &lora.layer_slots[i],
                false,
                None,
            )?;
        }
        let h_final = match &model.qwen4 {
            Some(q4) => q4.mixer.mix(&h)?,
            None => model.normalize(&h)?,
        };
        let logits = __model_proof_output!(model.project_normalized(&h_final))?;
        Ok(logits)
    })
}

/// Differentiable masked cross-entropy loss over aligned `logits` `[B, S, V]`, `target_ids`
/// `[B, S]`, and `loss_mask` `[B, S]` (F32, `>= 0`, non-zero sum), computed in F32 for exact
/// numerical stability.
pub fn masked_cross_entropy_loss(
    logits: &Tensor,
    target_ids: &[Vec<u32>],
    loss_mask: &[Vec<f32>],
) -> TrainingResult<Tensor> {
    let (b, s, vocab) = logits.dims3()?;
    if target_ids.len() != b || loss_mask.len() != b {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "logits batch {b} disagrees with targets {} / masks {}",
                target_ids.len(),
                loss_mask.len()
            ),
        });
    }
    let mut flat_targets = Vec::with_capacity(b * s);
    let mut flat_mask = Vec::with_capacity(b * s);
    let mut mask_sum = 0.0f64;
    for bi in 0..b {
        if target_ids[bi].len() != s || loss_mask[bi].len() != s {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("row {bi} sequence length disagrees with logits seq_len {s}"),
            });
        }
        for pos in 0..s {
            let t = target_ids[bi][pos];
            if t as usize >= vocab {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("target id {t} >= vocab_size {vocab}"),
                });
            }
            let m = loss_mask[bi][pos];
            if !m.is_finite() || m < 0.0 {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("invalid loss_mask[{bi}][{pos}] = {m}"),
                });
            }
            flat_targets.push(t);
            flat_mask.push(m);
            mask_sum += f64::from(m);
        }
    }
    if mask_sum <= 0.0 {
        return Err(QwenTrainingError::EmptyLossMask {
            reason: "loss_mask has zero total weight".into(),
        });
    }
    let dev = logits.device();
    let n = b * s;
    let logits_2d = logits.reshape((n, vocab))?.to_dtype(DType::F32)?;
    let max_val = logits_2d.max_keepdim(1)?.detach();
    let shifted = logits_2d.broadcast_sub(&max_val)?;
    let lse = shifted.exp()?.sum_keepdim(1)?.log()?;
    let log_probs = shifted.broadcast_sub(&lse)?;
    let targets_col = Tensor::from_vec(flat_targets, (n, 1), dev)?;
    let mask_vec = Tensor::from_vec(flat_mask, (n,), dev)?;
    let picked = log_probs.gather(&targets_col, 1)?.squeeze(1)?;
    let weighted_nll = picked.neg()?.mul(&mask_vec)?.sum_all()?;
    Ok((weighted_nll * (1.0 / mask_sum))?)
}

/// Native decoders supply their own normalization, language head and logit transform.
/// The bounded loss, sampler math and head VJP are common.
pub(crate) trait TrainingHead {
    fn vocab(&self) -> usize;
    fn project(&self, hidden: &Tensor) -> TrainingResult<Tensor>;
    fn chunk_gradient(&self, grads: &GradStore, hidden: &Var) -> TrainingResult<Tensor> {
        Ok(match grads.get(hidden.as_tensor()) {
            Some(g) => g.detach().to_dtype(hidden.dtype())?,
            None => hidden.as_tensor().zeros_like()?,
        })
    }
    fn check_chunk(&self) -> TrainingResult<()> {
        Ok(())
    }
}

impl TrainingHead for Qwen35Model {
    fn vocab(&self) -> usize {
        self.cfg.vocab_size as usize
    }
    fn project(&self, hidden: &Tensor) -> TrainingResult<Tensor> {
        let h_norm = match &self.qwen4 {
            Some(q4) => q4.mixer.mix(hidden)?,
            None => self.normalize(hidden)?,
        };
        Ok(__model_proof_output!(self.project_normalized(&h_norm))?)
    }
}

/// Chunked final norm/mixer + `lm_head` + masked cross-entropy loss and boundary cotangent over
/// detached `[B, S, stream_width]` state `h`.
///
/// Runs `.backward()` **per chunk** of at most `LOSS_LM_HEAD_CHUNK_TOKENS` tokens, wrapping each
/// detached chunk slice in a fresh leaf [`Var`], scaling `chunk_nll` by `1.0 / mask_sum`,
/// extracting the detached chunk cotangent (or zeros for an unmasked chunk), and dropping the
/// chunk's `GradStore` and vocab-sized intermediates before advancing to the next chunk. Peak
/// vocab memory is strictly `O(1 chunk)` regardless of sequence length `S`.
pub(crate) fn chunked_head_loss_and_cotangent(
    model: &impl TrainingHead,
    h_detached: &Tensor,
    target_ids: &[Vec<u32>],
    loss_mask: &[Vec<f32>],
    mask_sum: f64,
) -> TrainingResult<(f32, Tensor)> {
    let (b, s, stream_width) = h_detached.dims3()?;
    let h_dtype = h_detached.dtype();
    let vocab = model.vocab();
    let dev = h_detached.device();
    let mut total_loss_f64 = 0.0f64;
    let mut any_supervised = false;
    let mut cot_chunks: Vec<Tensor> = Vec::with_capacity(s.div_ceil(LOSS_LM_HEAD_CHUNK_TOKENS));

    for start in (0..s).step_by(LOSS_LM_HEAD_CHUNK_TOKENS) {
        model.check_chunk()?;
        let len = LOSS_LM_HEAD_CHUNK_TOKENS.min(s - start);
        let mut chunk_targets = Vec::with_capacity(b * len);
        let mut chunk_mask = Vec::with_capacity(b * len);
        let mut chunk_has_weight = false;
        for bi in 0..b {
            for pos in start..start + len {
                let m = loss_mask[bi][pos];
                if m > 0.0 {
                    chunk_has_weight = true;
                }
                chunk_targets.push(target_ids[bi][pos]);
                chunk_mask.push(m);
            }
        }
        if !chunk_has_weight {
            cot_chunks.push(Tensor::zeros((b, len, stream_width), h_dtype, dev)?);
            continue;
        }
        any_supervised = true;

        let h_slice = h_detached.narrow(1, start, len)?.contiguous()?.detach();
        let h_chunk_var = Var::from_tensor(&h_slice)?;
        let logits = model.project(h_chunk_var.as_tensor())?;
        let n = b * len;
        let logits_2d = logits.reshape((n, vocab))?.to_dtype(DType::F32)?;
        let max_val = logits_2d.max_keepdim(1)?.detach();
        let shifted = logits_2d.broadcast_sub(&max_val)?;
        let lse = shifted.exp()?.sum_keepdim(1)?.log()?;
        let log_probs = shifted.broadcast_sub(&lse)?;
        let targets_col = Tensor::from_vec(chunk_targets, (n, 1), dev)?;
        let mask_vec = Tensor::from_vec(chunk_mask, (n,), dev)?;
        let picked = log_probs.gather(&targets_col, 1)?.squeeze(1)?;
        let chunk_nll = picked.neg()?.mul(&mask_vec)?.sum_all()?;
        let chunk_loss = (chunk_nll * (1.0 / mask_sum))?;
        total_loss_f64 += f64::from(chunk_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?);

        let chunk_grads = chunk_loss.backward()?;
        let g_chunk = model.chunk_gradient(&chunk_grads, &h_chunk_var)?;
        // Drop chunk autograd graph & vocab-sized tensors before moving to the next chunk.
        drop(chunk_grads);
        drop(chunk_loss);
        drop(picked);
        drop(log_probs);
        drop(lse);
        drop(shifted);
        drop(logits_2d);
        drop(logits);
        drop(h_chunk_var);
        cot_chunks.push(g_chunk);
    }

    if !any_supervised {
        return Err(QwenTrainingError::EmptyLossMask {
            reason: "no supervised tokens in loss chunks".into(),
        });
    }
    let cot = if cot_chunks.len() == 1 {
        cot_chunks.pop().expect("single chunk")
    } else {
        Tensor::cat(&cot_chunks, 1)?
    };
    Ok((total_loss_f64 as f32, cot))
}

fn compute_grad_norm(grads: &GradStore, vars: &[Var]) -> TrainingResult<f64> {
    let mut sum_sq = 0.0f64;
    for v in vars {
        if let Some(g) = grads.get(v.as_tensor()) {
            let sq = g
                .to_dtype(DType::F32)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()?;
            sum_sq += f64::from(sq);
        }
    }
    Ok(sum_sq.sqrt())
}

fn accumulate_grad(store: &mut GradStore, var: &Var, grad: &Tensor) -> TrainingResult<()> {
    let t = var.as_tensor();
    let g = grad.detach().to_dtype(DType::F32)?;
    let updated = match store.get(t) {
        Some(prev) => (prev + &g)?.detach(),
        None => g,
    };
    store.insert(t, updated);
    Ok(())
}

/// Monolithic (uncheckpointed) differentiable forward + masked cross-entropy loss + backward.
///
/// Useful as an exact autograd oracle against [`forward_and_backward_checkpointed`] on small
/// models. For full-scale models (Qwen4-35B-A3B / Qwen3.8-27B), always use
/// [`forward_and_backward_checkpointed`].
pub fn forward_and_backward_monolithic(
    model: &Qwen35Model,
    lora: &QwenTrainableLora,
    batch: &TrainingBatch,
) -> TrainingResult<BackwardOutput> {
    let (supervised_tokens, _mask_sum) =
        batch.validate_for_model(model.cfg.vocab_size as usize, None)?;
    with_op_mode(OpMode::Composable, || {
        let logits = forward_logits(model, lora, &batch.input_ids)?;
        let loss_tensor = masked_cross_entropy_loss(&logits, &batch.target_ids, &batch.loss_mask)?;
        let loss = loss_tensor.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let grads = loss_tensor.backward()?;
        let vars = lora.trainable_vars();
        let grad_norm = compute_grad_norm(&grads, &vars)?;
        Ok(BackwardOutput {
            loss,
            grads,
            grad_norm,
            supervised_tokens,
        })
    })
}

/// Manual per-layer segmented VJP gradient-checkpointed forward + backward (`SW-7296`).
///
/// Mirrors `candle-gen/src/train/gradient_checkpoint.rs`:
/// 1. **Stash forward**: Runs layers `0..L` under [`OpMode::Composable`], detaching each layer's
///    `[B, S, stream_width]` output so internal layer graphs drop immediately; evaluates the final
///    chunked LM-head + masked cross-entropy loss.
/// 2. **Recompute backward**: Wraps `states[L]` in a fresh leaf `Var`, runs the final loss
///    segment's `.backward()` to obtain `dL/d(states[L])`; then iterates `i = L-1..=0`, wrapping
///    `states[i]` in a fresh leaf `Var`, recomputing layer `i`, forming the F32 surrogate
///    `s = Σ ⟨out, cot⟩`, calling `s.backward()`, accumulating all LoRA `Var` gradients in F32
///    into `master`, passing `dL/d(states[i])` backward as the next cotangent, and dropping layer
///    `i`'s local autograd graph.
pub fn forward_and_backward_checkpointed(
    model: &Qwen35Model,
    lora: &QwenTrainableLora,
    batch: &TrainingBatch,
) -> TrainingResult<BackwardOutput> {
    let (supervised_tokens, mask_sum) =
        batch.validate_for_model(model.cfg.vocab_size as usize, None)?;
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "resident decoder stack required".into(),
        });
    };
    if layers.len() != lora.num_layers {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: format!(
                "LoRA layer count {} does not match model layer count {}",
                lora.num_layers,
                layers.len()
            ),
        });
    }

    let prep = prepare_sequence_inputs(model, &batch.input_ids)?;

    with_op_mode(OpMode::Composable, || {
        // 1. Stash forward: retain ONLY detached boundary tensors across layers, running with
        //    `no_grad = true` so Candle builds zero autograd tape during the forward stash pass.
        let mut states = stash_forward_layers(layers, &prep, lora, &model.device)?;

        // 2. Final segment (true per-chunk final norm/mixer + LM head + masked CE loss):
        //    runs `.backward()` per `LOSS_LM_HEAD_CHUNK_TOKENS` chunk on a fresh leaf `Var` and
        //    drops each chunk's `GradStore` before starting the next chunk so peak vocab VRAM is
        //    bounded to O(1 chunk).
        let final_state = states.pop().expect("final layer state");
        let (loss, cot) = chunked_head_loss_and_cotangent(
            model,
            &final_state,
            &batch.target_ids,
            &batch.loss_mask,
            mask_sum,
        )?;
        drop(final_state);
        trim_cuda_mem_pool(&model.device);

        // 3. Reverse per-layer recompute VJP using per-expert leaf `Var`s so routed MoE backward
        //    allocates O(active_experts * r) instead of O(active_experts * num_experts * r).
        let master = backward_layers_checkpointed(layers, states, &prep, lora, cot, &model.device)?;

        let vars = lora.trainable_vars();
        let grad_norm = compute_grad_norm(&master, &vars)?;
        Ok(BackwardOutput {
            loss,
            grads: master,
            grad_norm,
            supervised_tokens,
        })
    })
}

fn stash_forward_layers(
    layers: &[DecoderLayer],
    prep: &PreparedInputs,
    lora: &QwenTrainableLora,
    device: &Device,
) -> TrainingResult<Vec<Tensor>> {
    let mut states: Vec<Tensor> = Vec::with_capacity(layers.len() + 1);
    states.push(prep.initial_h.detach());
    for (i, layer) in layers.iter().enumerate() {
        let out = forward_layer_trainable(
            layer,
            states.last().expect("at least initial state"),
            &prep.cos,
            &prep.sin,
            prep.layer_lookup_rows[i].as_ref(),
            lora,
            &lora.layer_slots[i],
            true,
            None,
        )?;
        states.push(out.detach());
    }
    trim_cuda_mem_pool(device);
    Ok(states)
}

fn backward_layers_checkpointed(
    layers: &[DecoderLayer],
    mut states: Vec<Tensor>,
    prep: &PreparedInputs,
    lora: &QwenTrainableLora,
    mut cot: Tensor,
    device: &Device,
) -> TrainingResult<GradStore> {
    debug_assert_eq!(
        states.len(),
        layers.len(),
        "states must hold one input boundary tensor per layer (final output popped)"
    );
    let mut master = GradStore::default();
    for i in (0..layers.len()).rev() {
        let layer_in = states.pop().expect("layer input state");
        let in_var = Var::from_tensor(&layer_in)?;
        drop(layer_in);
        let expert_leaves = LayerExpertLeaves::default();
        let out = forward_layer_trainable(
            &layers[i],
            in_var.as_tensor(),
            &prep.cos,
            &prep.sin,
            prep.layer_lookup_rows[i].as_ref(),
            lora,
            &lora.layer_slots[i],
            false,
            Some(&expert_leaves),
        )?;
        let surrogate =
            (out.to_dtype(DType::F32)? * cot.detach().to_dtype(DType::F32)?)?.sum_all()?;
        let local_grads = surrogate.backward()?;

        // Pass boundary cotangent to layer i - 1.
        cot = match local_grads.get(in_var.as_tensor()) {
            Some(g) => g.detach(),
            None => in_var.as_tensor().zeros_like()?,
        };

        // Accumulate gradients for every dense LoRA Var attached to layer i.
        let slots = &lora.layer_slots[i];
        let dense_target_indices = slots
            .attn
            .into_iter()
            .chain(slots.delta)
            .chain(slots.mlp_dense)
            .chain(slots.moe_shared)
            .flatten();
        for target_idx in dense_target_indices {
            let target = &lora.targets[target_idx];
            if let Some(ga) = local_grads.get(target.lora_a.as_tensor()) {
                accumulate_grad(&mut master, &target.lora_a, ga)?;
            }
            if let Some(gb) = local_grads.get(target.lora_b.as_tensor()) {
                accumulate_grad(&mut master, &target.lora_b, gb)?;
            }
        }
        // Scatter-add per-expert leaf gradients into the packed Qwen4 ParamWrapper targets.
        if let Some(idx) = slots.moe_gate_up {
            scatter_expert_leaf_grads(
                &lora.targets[idx],
                &expert_leaves.gate_up.borrow(),
                &local_grads,
                &mut master,
            )?;
        }
        if let Some(idx) = slots.moe_down {
            scatter_expert_leaf_grads(
                &lora.targets[idx],
                &expert_leaves.down.borrow(),
                &local_grads,
                &mut master,
            )?;
        }
        // Drop local recompute graph and trim CUDA async pool immediately to keep peak VRAM O(1 layer).
        drop(expert_leaves);
        drop(local_grads);
        drop(surrogate);
        drop(out);
        drop(in_var);
        trim_cuda_mem_pool(device);
    }
    Ok(master)
}

/// Inputs for one differentiable GRPO rollout turn on Candle CPU or CUDA.
pub(crate) struct CandleGrpoTurnInput<'a> {
    pub input_ids: &'a [u32],
    pub prompt_len: usize,
    pub sampled_ids: &'a [u32],
    pub behavior_logprobs: &'a [f32],
    pub ref_logprobs: Option<&'a [f32]>,
    pub sampled_action_mask: &'a [f32],
    pub sampling_support: &'a SamplingSupport,
    pub advantage: f64,
    pub clip_eps_low: f64,
    pub clip_eps_high: f64,
    pub kl_beta: f64,
    pub group_token_denom: f64,
}

fn candle_processed_selected_logprobs(
    scaled: &Tensor,
    sampled_ids: &[u32],
    plan: Option<&GrpoFilteredSupportPlan>,
) -> TrainingResult<Tensor> {
    let (n, _vocab) = scaled.dims2()?;
    let dev = scaled.device();
    match plan {
        None => {
            let max_val = scaled.max_keepdim(1)?.detach();
            let shifted = scaled.broadcast_sub(&max_val)?;
            let lse = shifted.exp()?.sum_keepdim(1)?.log()?;
            let log_probs = shifted.broadcast_sub(&lse)?;
            let targets_col = Tensor::from_vec(sampled_ids.to_vec(), (n, 1), dev)?;
            Ok(log_probs.gather(&targets_col, 1)?.squeeze(1)?)
        }
        Some(plan) => {
            let k_max = plan.max_support_len;
            let idx_t = Tensor::from_vec(plan.indices_u32.clone(), (n, k_max), dev)?;
            let valid_t = Tensor::from_vec(plan.valid_mask.clone(), (n, k_max), dev)?;
            let target_slot_t = Tensor::from_vec(plan.target_slots_u32.clone(), (n, 1), dev)?;
            let gathered = scaled.gather(&idx_t, 1)?;
            let max_val = gathered.max_keepdim(1)?.detach();
            let shifted = gathered.broadcast_sub(&max_val)?;
            let exp_valid = (shifted.exp()? * valid_t)?;
            let lse = exp_valid.sum_keepdim(1)?.log()?;
            let target_shifted = shifted.gather(&target_slot_t, 1)?;
            Ok((target_shifted - lse)?.squeeze(1)?)
        }
    }
}

/// Outputs for one differentiable GRPO rollout turn on Candle CPU or CUDA.
pub(crate) struct CandleGrpoTurnOutput {
    pub total_loss_contrib: f64,
    pub policy_loss_sum: f64,
    pub kl_sum: f64,
    pub clipped_tokens: usize,
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
    pub grads: GradStore,
}

/// Differentiable Candle GRPO clipped surrogate + optional Schulman k3 KL loss breakdown over
/// `[G, vocab]` logits matching `core_llm::training::grpo_reference_group_loss_f64`.
pub struct CandleGrpoLossBreakdown {
    #[cfg(test)]
    pub(crate) processed: Vec<f32>,
    pub total_loss: Tensor,
    pub policy_loss_sum: f64,
    pub kl_sum: f64,
    pub clipped_tokens: usize,
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// Differentiable Candle GRPO clipped surrogate + optional Schulman k3 KL loss over `[G, V]`
/// logits matching `core_llm::training::grpo_reference_group_loss_f64`.
///
/// Uses a detached active-clip indicator so on-policy ties (`ratio == 1.0`) have exact analytical
/// gradients without `minimum()` tie-breaking ambiguity.
#[allow(clippy::too_many_arguments)]
pub fn candle_grpo_surrogate_and_kl_loss_tensors(
    logits_2d: &Tensor,
    sampled_ids: &[u32],
    behavior_logprobs: &[f32],
    ref_logprobs: Option<&[f32]>,
    sampled_action_mask: &[f32],
    sampling_support: &SamplingSupport,
    advantage: f64,
    clip_eps_low: f64,
    clip_eps_high: f64,
    kl_beta: f64,
    token_denom: f64,
) -> TrainingResult<CandleGrpoLossBreakdown> {
    validate_grpo_sampling_support(sampling_support, 0)?;
    let temperature = grpo_logprob_temperature(sampling_support);
    let (n, vocab) = logits_2d.dims2()?;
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
    if n == 0
        || sampled_ids.len() != n
        || behavior_logprobs.len() != n
        || sampled_action_mask.len() != n
    {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "GRPO chunk length mismatch: logits={n}, sampled={}, old_lp={}, mask={}",
                sampled_ids.len(),
                behavior_logprobs.len(),
                sampled_action_mask.len()
            ),
        });
    }
    if let Some(refs) = ref_logprobs {
        if refs.len() != n {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("GRPO chunk ref_logprobs len {} != {n}", refs.len()),
            });
        }
    }
    if kl_beta > 0.0 && ref_logprobs.is_none() {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "ref_logprobs required when kl_beta > 0".to_string(),
        });
    }
    for (idx, &tok) in sampled_ids.iter().enumerate() {
        if tok as usize >= vocab {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("sampled_ids[{idx}] = {tok} >= vocab_size {vocab}"),
            });
        }
    }

    let dev = logits_2d.device();
    let logits_f32 = logits_2d.to_dtype(DType::F32)?;
    let plan = if grpo_support_requires_filtering(sampling_support) {
        let host_logits = logits_f32
            .detach()
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let rows: Vec<&[f32]> = host_logits.chunks_exact(vocab).collect();
        build_grpo_filtered_support_plan(&rows, sampled_ids, sampling_support)?
    } else {
        None
    };

    // Fail closed on any required (masked-in) zero-support action BEFORE constructing autograd
    // loss terms, while ignoring masked-out tokens and ignoring unused references when kl_beta == 0.
    for i in 0..n {
        let mask_f32 = sampled_action_mask[i];
        if !mask_f32.is_finite() || mask_f32 < 0.0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("sampled_action_mask[{i}] must be finite and >= 0, got {mask_f32}"),
            });
        }
        if mask_f32 == 0.0 {
            continue;
        }
        if let Some(p) = &plan {
            if !p.in_support[i] {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "current".to_string(),
                    step: i,
                    token_id: Some(sampled_ids[i]),
                    reason: "required action falls outside filtered current policy support"
                        .to_string(),
                }
                .into());
            }
        }
        let old_lp = behavior_logprobs[i];
        if old_lp == f32::NEG_INFINITY {
            return Err(TrainingContractError::GrpoZeroSupportAction {
                distribution: "behavior".to_string(),
                step: i,
                token_id: Some(sampled_ids[i]),
                reason: "required action has zero probability (-inf logprob) under behavior policy"
                    .to_string(),
            }
            .into());
        }
        if !old_lp.is_finite() || old_lp > 0.0 {
            return Err(QwenTrainingError::InvalidBatch {
                reason: format!("behavior_logprobs[{i}] must be finite and <= 0.0, got {old_lp}"),
            });
        }
        if kl_beta > 0.0 {
            let ref_lp = ref_logprobs.expect("checked above")[i];
            if ref_lp == f32::NEG_INFINITY {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "reference".to_string(),
                    step: i,
                    token_id: Some(sampled_ids[i]),
                    reason:
                        "required action falls outside filtered frozen reference support with kl_beta > 0"
                            .to_string(),
                }
                .into());
            }
            if !ref_lp.is_finite() || ref_lp > 0.0 {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!("ref_logprobs[{i}] must be finite and <= 0.0, got {ref_lp}"),
                });
            }
        }
    }

    let scaled = (&logits_f32 * (1.0 / temperature))?;
    let cur_lp = candle_processed_selected_logprobs(&scaled, sampled_ids, plan.as_ref())?;

    // Compute detached clip & numerical-guard decisions in f64 on host using the single canonical
    // `guard_grpo_log_delta` contract for exact tie-free analytical derivatives.
    let mut cur_lp_host = cur_lp.detach().to_device(&Device::Cpu)?.to_vec1::<f32>()?;
    if let Some(p) = &plan {
        for (i, lp) in cur_lp_host.iter_mut().enumerate() {
            if !p.in_support[i] {
                *lp = f32::NEG_INFINITY;
            }
        }
    }
    let lo = 1.0 - clip_eps_low;
    let hi = 1.0 + clip_eps_high;

    let mut old_lp_safe = Vec::with_capacity(n);
    let mut ref_lp_safe = Vec::with_capacity(if kl_beta > 0.0 { n } else { 0 });
    let mut ratio_grad_mask = Vec::with_capacity(n);
    let mut ratio_clamped_const = Vec::with_capacity(n);
    let mut kl_grad_mask = Vec::with_capacity(if kl_beta > 0.0 { n } else { 0 });
    let mut kl_clamped_const = Vec::with_capacity(if kl_beta > 0.0 { n } else { 0 });
    let mut unclipped_w = Vec::with_capacity(n);
    let mut clipped_const = Vec::with_capacity(n);
    let mut clipped_tokens = 0usize;
    let mut policy_loss_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut guard_activations = GrpoNumericalGuardActivations::default();

    for i in 0..n {
        let mask_i = f64::from(sampled_action_mask[i]);
        if mask_i == 0.0 {
            // Masked-out step: feed finite neutral values so `-inf`/`NaN` never enters autograd.
            old_lp_safe.push(0.0f32);
            ratio_grad_mask.push(0.0f32);
            ratio_clamped_const.push(0.0f32);
            unclipped_w.push(0.0f32);
            clipped_const.push(0.0f32);
            if kl_beta > 0.0 {
                ref_lp_safe.push(0.0f32);
                kl_grad_mask.push(0.0f32);
                kl_clamped_const.push(0.0f32);
            }
            continue;
        }
        let cur_i = f64::from(cur_lp_host[i]);
        let old_i = f64::from(behavior_logprobs[i]);
        old_lp_safe.push(behavior_logprobs[i]);

        let ratio_guard = guard_grpo_log_delta(cur_i - old_i)?;
        if ratio_guard.activated {
            guard_activations.log_ratio = guard_activations.log_ratio.saturating_add(1);
            ratio_grad_mask.push(0.0f32);
            ratio_clamped_const.push(ratio_guard.guarded_delta as f32);
        } else {
            ratio_grad_mask.push(1.0f32);
            ratio_clamped_const.push(0.0f32);
        }
        let ratio_i = ratio_guard.guarded_delta.exp();
        let clipped_r = ratio_i.clamp(lo, hi);
        let is_clipped = (advantage > 0.0 && ratio_i > hi) || (advantage < 0.0 && ratio_i < lo);
        if is_clipped {
            unclipped_w.push(0.0f32);
            clipped_const.push((-(clipped_r * advantage) * mask_i) as f32);
            clipped_tokens += 1;
            policy_loss_sum += -(clipped_r * advantage) * mask_i;
        } else {
            unclipped_w.push(((-advantage) * mask_i) as f32);
            clipped_const.push(0.0f32);
            policy_loss_sum += -(ratio_i * advantage) * mask_i;
        }
        if kl_beta > 0.0 {
            let ref_i = f64::from(ref_logprobs.expect("checked above")[i]);
            ref_lp_safe.push(ref_logprobs.expect("checked above")[i]);
            let kl_guard = guard_grpo_log_delta(ref_i - cur_i)?;
            if kl_guard.activated {
                guard_activations.kl_delta = guard_activations.kl_delta.saturating_add(1);
                kl_grad_mask.push(0.0f32);
                kl_clamped_const.push(kl_guard.guarded_delta as f32);
            } else {
                kl_grad_mask.push(1.0f32);
                kl_clamped_const.push(0.0f32);
            }
            kl_sum +=
                (kl_guard.guarded_delta.exp() - kl_guard.guarded_delta - 1.0).max(0.0) * mask_i;
        }
    }

    let old_lp_t = Tensor::from_vec(old_lp_safe, (n,), dev)?;
    let ratio_grad_mask_t = Tensor::from_vec(ratio_grad_mask, (n,), dev)?;
    let ratio_clamped_const_t = Tensor::from_vec(ratio_clamped_const, (n,), dev)?;
    let log_ratio = (((&cur_lp - &old_lp_t)? * ratio_grad_mask_t)? + ratio_clamped_const_t)?;
    let ratio = log_ratio.exp()?;
    let unclipped_w_t = Tensor::from_vec(unclipped_w, (n,), dev)?;
    let clipped_const_t = Tensor::from_vec(clipped_const, (n,), dev)?;
    let policy_tok_loss = ((ratio * unclipped_w_t)? + clipped_const_t)?;
    let policy_sum_t = policy_tok_loss.sum_all()?;

    let total_sum_t = if kl_beta > 0.0 {
        let ref_lp_t = Tensor::from_vec(ref_lp_safe, (n,), dev)?;
        let mask_t = Tensor::from_vec(sampled_action_mask.to_vec(), (n,), dev)?;
        let kl_grad_mask_t = Tensor::from_vec(kl_grad_mask, (n,), dev)?;
        let kl_clamped_const_t = Tensor::from_vec(kl_clamped_const, (n,), dev)?;
        let kl_delta = (((&ref_lp_t - &cur_lp)? * kl_grad_mask_t)? + kl_clamped_const_t)?;
        let kl_tok = ((kl_delta.exp()? - &kl_delta)? - 1.0)?;
        let kl_sum_t = (kl_tok * mask_t)?.sum_all()?;
        (&policy_sum_t + (kl_sum_t * kl_beta)?)?
    } else {
        policy_sum_t
    };

    let total_loss = (total_sum_t * (1.0 / token_denom))?;
    Ok(CandleGrpoLossBreakdown {
        #[cfg(test)]
        processed: cur_lp_host,
        total_loss,
        policy_loss_sum,
        kl_sum,
        clipped_tokens,
        numerical_guard_activations: guard_activations,
    })
}

/// Compute frozen-base reference log-probabilities under `sampling_support` over ONLY
/// `[prompt_len - 1 .. prompt_len - 1 + G]` with zero LoRA overlay and O(1 chunk) VRAM.
pub(crate) fn grpo_turn_ref_logprobs(
    model: &Qwen35Model,
    lora: &QwenTrainableLora,
    input_ids: &[u32],
    prompt_len: usize,
    sampled_ids: &[u32],
    sampling_support: &SamplingSupport,
) -> TrainingResult<Vec<f32>> {
    validate_grpo_sampling_support(sampling_support, 0)?;
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "resident decoder stack required".into(),
        });
    };
    let g = sampled_ids.len();
    if prompt_len == 0 || g == 0 || prompt_len - 1 + g != input_ids.len() {
        return Err(QwenTrainingError::InvalidBatch {
            reason: format!(
                "invalid GRPO ref turn slice: prompt_len={prompt_len}, sampled={g}, input_len={}",
                input_ids.len()
            ),
        });
    }
    let prep = prepare_sequence_inputs(model, &[input_ids.to_vec()])?;
    let empty_slots = LayerTargetSlots::default();

    with_op_mode(OpMode::Composable, || {
        let mut h = prep.initial_h.detach();
        for (i, layer) in layers.iter().enumerate() {
            h = forward_layer_trainable(
                layer,
                &h,
                &prep.cos,
                &prep.sin,
                prep.layer_lookup_rows[i].as_ref(),
                lora,
                &empty_slots,
                true,
                None,
            )?
            .detach();
        }
        trim_cuda_mem_pool(&model.device);

        let out = chunked_reference_logprobs(model, &h, prompt_len, sampled_ids, sampling_support)?;
        drop(h);
        trim_cuda_mem_pool(&model.device);
        Ok(out)
    })
}

pub(crate) fn chunked_reference_logprobs(
    model: &impl TrainingHead,
    h: &Tensor,
    prompt_len: usize,
    sampled_ids: &[u32],
    sampling_support: &SamplingSupport,
) -> TrainingResult<Vec<f32>> {
    let g = sampled_ids.len();
    let vocab = model.vocab();
    let tail_start = prompt_len - 1;
    let mut out = Vec::with_capacity(g);
    let mut offset = 0usize;
    while offset < g {
        model.check_chunk()?;
        let len = LOSS_LM_HEAD_CHUNK_TOKENS.min(g - offset);
        let h_chunk = h
            .narrow(1, tail_start + offset, len)?
            .contiguous()?
            .detach();
        let logits = model.project(&h_chunk)?;
        let logits_f32 = logits.reshape((len, vocab))?.to_dtype(DType::F32)?;
        let chunk_ids = &sampled_ids[offset..offset + len];
        let picked = reference_logprobs_for_chunk(&logits_f32, chunk_ids, sampling_support)?;
        out.extend_from_slice(&picked);
        offset += len;
    }
    Ok(out)
}

/// Projected, detached FP32 reference rows may be shared by actions with
/// identical teacher-forced inputs. Each action keeps its own support.
pub(crate) fn reference_logprobs_for_chunk(
    logits_f32: &Tensor,
    chunk_ids: &[u32],
    sampling_support: &SamplingSupport,
) -> TrainingResult<Vec<f32>> {
    let temperature = grpo_logprob_temperature(sampling_support);
    let (n, vocab) = logits_f32.dims2()?;
    if n == 0 || n != chunk_ids.len() || vocab == 0 || logits_f32.dtype() != DType::F32 {
        return Err(QwenTrainingError::InvalidBatch {
            reason: "expected one FP32 reference row per GRPO action".into(),
        });
    }
    let plan = if grpo_support_requires_filtering(sampling_support) {
        let host_logits = logits_f32
            .detach()
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let rows: Vec<&[f32]> = host_logits.chunks_exact(vocab).collect();
        build_grpo_filtered_support_plan(&rows, chunk_ids, sampling_support)?
    } else {
        None
    };
    let scaled = (logits_f32 * (1.0 / temperature))?;
    let mut picked = candle_processed_selected_logprobs(&scaled, chunk_ids, plan.as_ref())?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;
    if let Some(p) = &plan {
        for (i, lp) in picked.iter_mut().enumerate() {
            if !p.in_support[i] {
                *lp = f32::NEG_INFINITY;
            }
        }
    }
    Ok(picked)
}

/// Manual per-layer segmented VJP gradient-checkpointed GRPO forward + backward over one rollout
/// turn, projecting `lm_head` ONLY over `[prompt_len - 1 .. prompt_len - 1 + G]` in bounded
/// `LOSS_LM_HEAD_CHUNK_TOKENS` chunks.
pub(crate) fn grpo_turn_forward_and_backward_checkpointed(
    model: &Qwen35Model,
    lora: &QwenTrainableLora,
    turn: &CandleGrpoTurnInput<'_>,
) -> TrainingResult<CandleGrpoTurnOutput> {
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "resident decoder stack required".into(),
        });
    };
    if layers.len() != lora.num_layers {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: format!(
                "LoRA layer count {} does not match model layer count {}",
                lora.num_layers,
                layers.len()
            ),
        });
    }
    let g = turn.sampled_ids.len();
    if turn.prompt_len == 0
        || g == 0
        || turn.prompt_len - 1 + g != turn.input_ids.len()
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

    let prep = prepare_sequence_inputs(model, &[turn.input_ids.to_vec()])?;

    with_op_mode(OpMode::Composable, || {
        // 1. Stash forward: retain ONLY detached boundary tensors across layers with `no_grad = true`.
        let mut states = stash_forward_layers(layers, &prep, lora, &model.device)?;
        let h_last = states.pop().expect("final layer state");
        let GrpoHeadOutput {
            total_loss_contrib,
            policy_loss_sum,
            kl_sum,
            clipped_tokens,
            numerical_guard_activations,
            cot,
        } = chunked_grpo_loss_and_cotangent(model, h_last, turn)?;
        // 3. Reverse per-layer checkpointed VJP using per-expert leaf `Var`s.
        let master = backward_layers_checkpointed(layers, states, &prep, lora, cot, &model.device)?;

        Ok(CandleGrpoTurnOutput {
            total_loss_contrib,
            policy_loss_sum,
            kl_sum,
            clipped_tokens,
            numerical_guard_activations,
            grads: master,
        })
    })
}

pub(crate) struct GrpoHeadOutput {
    pub total_loss_contrib: f64,
    pub policy_loss_sum: f64,
    pub kl_sum: f64,
    pub clipped_tokens: usize,
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
    pub cot: Tensor,
}

pub(crate) fn chunked_grpo_loss_and_cotangent(
    model: &impl TrainingHead,
    h_last: Tensor,
    turn: &CandleGrpoTurnInput<'_>,
) -> TrainingResult<GrpoHeadOutput> {
    let g = turn.sampled_ids.len();
    let vocab = model.vocab();
    let (b, _s, stream_width) = h_last.dims3()?;
    let h_dtype = h_last.dtype();
    let dev = h_last.device().clone();

    // 2. Chunked GRPO tail loss + cotangent ONLY over `[prompt_len - 1 .. prompt_len - 1 + G]`.
    let tail_start = turn.prompt_len - 1;
    let mut cot_chunks: Vec<Tensor> = Vec::new();
    if tail_start > 0 {
        cot_chunks.push(Tensor::zeros((b, tail_start, stream_width), h_dtype, &dev)?);
    }

    let mut total_loss_contrib = 0.0f64;
    let mut policy_loss_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut clipped_tokens = 0usize;
    let mut numerical_guard_activations = GrpoNumericalGuardActivations::default();

    let mut offset = 0usize;
    while offset < g {
        model.check_chunk()?;
        let len = LOSS_LM_HEAD_CHUNK_TOKENS.min(g - offset);
        let h_slice = h_last
            .narrow(1, tail_start + offset, len)?
            .contiguous()?
            .detach();
        let h_chunk_var = Var::from_tensor(&h_slice)?;
        let logits = model.project(h_chunk_var.as_tensor())?;
        let logits_2d = logits.reshape((len, vocab))?;
        let breakdown = candle_grpo_surrogate_and_kl_loss_tensors(
            &logits_2d,
            &turn.sampled_ids[offset..offset + len],
            &turn.behavior_logprobs[offset..offset + len],
            turn.ref_logprobs.map(|r| &r[offset..offset + len]),
            &turn.sampled_action_mask[offset..offset + len],
            turn.sampling_support,
            turn.advantage,
            turn.clip_eps_low,
            turn.clip_eps_high,
            turn.kl_beta,
            turn.group_token_denom,
        )?;

        total_loss_contrib += f64::from(
            breakdown
                .total_loss
                .to_dtype(DType::F32)?
                .to_scalar::<f32>()?,
        );
        policy_loss_sum += breakdown.policy_loss_sum;
        kl_sum += breakdown.kl_sum;
        clipped_tokens = clipped_tokens.saturating_add(breakdown.clipped_tokens);
        numerical_guard_activations =
            numerical_guard_activations.saturating_add(breakdown.numerical_guard_activations);

        let chunk_grads = breakdown.total_loss.backward()?;
        let g_chunk = model.chunk_gradient(&chunk_grads, &h_chunk_var)?;
        drop(chunk_grads);
        drop(breakdown);
        drop(logits_2d);
        drop(logits);
        drop(h_chunk_var);
        cot_chunks.push(g_chunk);
        offset += len;
    }
    drop(h_last);
    trim_cuda_mem_pool(&dev);

    let cot = if cot_chunks.len() == 1 {
        cot_chunks.pop().expect("single chunk")
    } else {
        Tensor::cat(&cot_chunks, 1)?
    };
    drop(cot_chunks);

    Ok(GrpoHeadOutput {
        total_loss_contrib,
        policy_loss_sum,
        kl_sum,
        clipped_tokens,
        numerical_guard_activations,
        cot,
    })
}

/// Collect every frozen base tensor of `model` in deterministic order.
fn collect_all_frozen_base_tensors(model: &Qwen35Model) -> TrainingResult<Vec<Tensor>> {
    let Qwen35Stack::Resident(layers) = &model.stack else {
        return Err(QwenTrainingError::UnsupportedArchitecture {
            reason: "frozen base audit requires resident decoder stack".into(),
        });
    };
    let mut out = Vec::new();
    match &model.embed_tokens {
        QwenEmbedding::Dense(w) => out.push(w.clone()),
        _ => {
            return Err(QwenTrainingError::NonBf16Base {
                reason: "frozen base audit requires dense embed_tokens".into(),
            });
        }
    }
    if let Some(norm) = &model.norm {
        out.push(norm.clone());
    }
    if let Some(q4) = &model.qwen4 {
        q4.mixer.collect_frozen_tensors(&mut out)?;
    }
    if let Some(head) = &model.lm_head {
        match head.as_ref() {
            Projection::Dense(l) => {
                out.push(l.weight().clone());
                if let Some(b) = l.bias() {
                    out.push(b.clone());
                }
            }
            other => {
                return Err(QwenTrainingError::NonBf16Base {
                    reason: format!(
                        "frozen base audit requires dense lm_head, got {:?}",
                        other.kind()
                    ),
                });
            }
        }
    }
    for layer in layers {
        match &layer.residual {
            Residual::Streams(st) => st.collect_frozen_tensors(&mut out)?,
            Residual::Norms(norms) => {
                out.push(norms.input_ln.clone());
                out.push(norms.post_ln.clone());
            }
        }
        match &layer.mixer {
            Mixer::Attn(a) => {
                a.qkv.collect_base_tensors(&mut out)?;
                if let Projection::Dense(l) = &a.o_proj {
                    out.push(l.weight().clone());
                    out.extend(l.bias().cloned());
                }
                out.push(a.q_norm.clone());
                out.push(a.k_norm.clone());
            }
            Mixer::Delta(d) => {
                d.in_proj.collect_base_tensors(&mut out)?;
                if let Projection::Dense(l) = &d.out_proj {
                    out.push(l.weight().clone());
                    out.extend(l.bias().cloned());
                }
                out.push(d.conv_weight.clone());
                out.push(d.a_log.clone());
                out.push(d.dt_bias.clone());
                out.push(d.norm_weight.clone());
            }
        }
        match &layer.ffn {
            Ffn::Dense(m) => {
                m.gate_up.collect_base_tensors(&mut out)?;
                if let Projection::Dense(l) = &m.down {
                    out.push(l.weight().clone());
                    out.extend(l.bias().cloned());
                }
            }
            Ffn::Moe(moe) => moe.collect_frozen_tensors(&mut out)?,
        }
    }
    Ok(out)
}

pub(crate) fn hash_tensor_bytes(
    hasher: &mut Sha256,
    t: &Tensor,
    max_elems: Option<usize>,
) -> TrainingResult<()> {
    let flat = t.flatten_all()?;
    let total = flat.elem_count();
    let slices: Vec<Tensor> = match max_elems {
        Some(cap) if total > cap * 2 => {
            vec![flat.narrow(0, 0, cap)?, flat.narrow(0, total - cap, cap)?]
        }
        _ => vec![flat],
    };
    hasher.update((total as u64).to_le_bytes());
    for slice in slices {
        let cpu = slice.to_device(&Device::Cpu)?;
        match cpu.dtype() {
            DType::F32 => {
                for v in cpu.to_vec1::<f32>()? {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            DType::BF16 => {
                for v in cpu.to_vec1::<half::bf16>()? {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            DType::F16 => {
                for v in cpu.to_vec1::<half::f16>()? {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            DType::U8 => {
                hasher.update(cpu.to_vec1::<u8>()?);
            }
            DType::U32 => {
                for v in cpu.to_vec1::<u32>()? {
                    hasher.update(v.to_le_bytes());
                }
            }
            DType::I64 => {
                for v in cpu.to_vec1::<i64>()? {
                    hasher.update(v.to_le_bytes());
                }
            }
            other => {
                for v in cpu.to_dtype(DType::F32)?.to_vec1::<f32>()? {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                let _ = other;
            }
        }
    }
    Ok(())
}

/// Compute a bit-exact SHA-256 digest over EVERY byte of EVERY frozen base tensor in `model`.
pub fn frozen_base_sha256_all(model: &Qwen35Model) -> TrainingResult<String> {
    let tensors = collect_all_frozen_base_tensors(model)?;
    let mut hasher = Sha256::new();
    for t in &tensors {
        hash_tensor_bytes(&mut hasher, t, None)?;
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Compute a fast head+tail SHA-256 fingerprint over EVERY frozen base tensor in `model`
/// (up to `max_elems_per_end` from head and tail of each tensor) for 67.7 GiB CUDA models.
pub fn frozen_base_sha256_sampled(
    model: &Qwen35Model,
    max_elems_per_end: usize,
) -> TrainingResult<String> {
    let tensors = collect_all_frozen_base_tensors(model)?;
    let mut hasher = Sha256::new();
    for t in &tensors {
        hash_tensor_bytes(&mut hasher, t, Some(max_elems_per_end))?;
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub mod grpo;
pub mod supervised;

pub use grpo::{
    run_grpo_job_from_snapshot, run_grpo_job_on_model, run_grpo_job_on_model_with_provider,
};
pub use supervised::{
    load_lora_from_peft_dir, run_supervised_lora_job_from_snapshot,
    run_supervised_lora_job_on_model, CandleAdamW, CandleAdamWStepOutcome,
};

#[cfg(test)]
mod tests;
