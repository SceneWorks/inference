//! Tensor-free native LoRA training, rollout interchange, GRPO group validation, PEFT export,
//! and atomic committed resume contracts for Qwen4-35B-A3B, Qwen3.8-27B and Muse Glimmer 1.5 (`SW-7294`).
//!
//! This module is strictly tensor-free and `gen-ai`-free so both `mlx-llm` and `candle-llm`
//! (and DevWorks interchange producers) share one deterministic contract for:
//! - Versioned DevWorks rollout & supervised interchange (`devworks.rollout_interchange.v1`).
//! - GRPO group validation, flat-reward no-update detection, and clipped surrogate math.
//! - Native training job identity binding exact bf16 base model, serving-contract-validated LoRA
//!   targets, tokenizer/chat template, dataset/rollout digest, optimizer, and seed.
//! - Strictly separated PEFT output (`adapter_config.json` + `adapter_model.safetensors`) and
//!   atomic committed resume state (`resume_state.json`, `optimizer_state.safetensors`,
//!   `policy_state.json`, `complete.json` SHA-256 manifest).

pub mod checkpoint;
pub mod glimmer_objective;
mod glimmer_update;
pub mod grpo;
pub mod grpo_runtime;
pub mod interchange;
pub mod job;
pub mod peft_export;
pub mod runtime;
pub mod sampling;

#[cfg(test)]
pub(crate) mod glimmer_tests;
#[cfg(test)]
mod tests;

use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub use checkpoint::{
    compute_checkpoint_digest, ensure_disjoint_artifact_dirs, ensure_new_checkpoint_dirs,
    read_and_validate_resume, read_and_validate_resume_with_pins, read_committed_optimizer_bytes,
    read_committed_peft_weights_bytes, verify_committed_optimizer_bytes,
    verify_committed_peft_bytes, verify_committed_peft_identity, write_cancelled_resume,
    write_committed_resume, CheckpointStatus, CommittedResumeReceipt, ManifestFileEntry,
    PolicyResumeState, ResumeManifest, ResumeState, ResumeWriteInput, RngResumeState,
    TrainingMetricsSnapshot, ValidatedResumeBundle, RESUME_COMPLETE_FILENAME,
    RESUME_OPTIMIZER_FILENAME, RESUME_POLICY_FILENAME, RESUME_STATE_FILENAME,
};
pub use glimmer_update::{
    stage_glimmer_grpo_update, GlimmerGrpoCommit, GlimmerGrpoStage, GlimmerGrpoUpdateReport,
    GlimmerGrpoUpdateStatus,
};
pub use grpo::{
    clipped_surrogate_token_objective, compute_group_advantages,
    compute_grpo_reference_token_logprobs_f64, grpo_logprob_temperature,
    grpo_reference_group_loss_f64, grpo_sequence_loss, grpo_support_requires_filtering,
    guard_grpo_log_delta, importance_ratio, kl_penalty_approx, kl_penalty_approx_guarded,
    validate_grpo_group, validate_grpo_sampling_support, GrpoGroupConfig, GrpoGroupEligibility,
    GrpoKlEvaluation, GrpoLogDeltaGuard, GrpoLossParams, GrpoNumericalGuardActivations,
    GrpoReferenceLossBreakdown, GrpoSequenceLossSummary, GrpoTokenObjective,
    GrpoTurnReferenceInput, GRPO_LOG_RATIO_CLAMP,
};
pub use grpo_runtime::{
    grade_devworks_episode_in_throwaway_workspace, next_grpo_policy_version,
    validate_grpo_job_and_bundle, validate_grpo_job_spec, validate_grpo_resume_invariants,
    DevWorksGrpoTaskSpec, DevWorksRewardWitness, DevWorksRubricCheck, DevWorksRubricKind,
    GrpoGroupStepRecord, GrpoJobOptions, GrpoJobReport, GrpoJobStatus, GrpoProvenanceAccumulator,
    GrpoProvenanceReport, GrpoResourceProvenance, GrpoRewardProvenance, GrpoSamplingProvenance,
    TrustedRolloutPermissionAuthority, DEVWORKS_REWARD_WITNESS_SCHEMA_VERSION,
};
pub use interchange::{
    DataPermissionBinding, DatasetSplitKind, EpisodeOutcomeKind, PolicyIdentity, RewardRecord,
    RolloutEpisode, RolloutInterchangeBundle, RolloutTurn, SamplingSupport, SamplingSupportKind,
    SupervisedDatasetBundle, SupervisedExample, TaskIdentity, TemplateIdentity, ToolReceiptRef,
    TrainingBaseFamily, TrainingDestinationKind, ValidatedRolloutBundle, ValidatedSupervisedBundle,
};
pub use job::{
    GrpoSpec, LoraTrainingSpec, NativeTrainingJobIdentity, NativeTrainingJobSpec, OptimizerSpec,
    ResolvedTrainingTarget, TrainingBaseSpec, TrainingObjectiveKind,
};
pub use peft_export::{
    encode_safetensors, peft_expert_stem, peft_tensor_keys, write_peft_adapter, PeftExportConfig,
    PeftExportReceipt, PeftTensorPayload, SafetensorsWriteEntry,
};
pub use runtime::{
    cancelled_resume_dir_for, checkpoint_artifact_dirs, decode_adamw_state_safetensors,
    encode_adamw_state_safetensors, encode_adamw_state_with_master_params_safetensors,
    validate_supervised_dataset_for_job, validate_supervised_resume_invariants,
    verify_master_matches_peft_values, verify_resume_peft_binding, write_cancelled_resume_unique,
    AdamWMomentEntry, DecodedAdamWState, ResumeSource, SupervisedJobOptions, SupervisedJobPlan,
    SupervisedJobReport, SupervisedJobStatus, SupervisedStepRecord, SupervisedTrainingSample,
    TrainingCancelFlag, TrainingRngCursor, ValidatedSupervisedSequence, ADAMW_MASTER_PREFIX,
    ADAMW_M_PREFIX, ADAMW_V_PREFIX, TRAINING_RNG_STREAM_VERSION,
};
pub use sampling::{
    apply_penalties_and_mask, build_action_mask, build_grpo_filtered_support_plan,
    config_has_persisted_quantization, default_policy_version, observe_glimmer_policy_base,
    observe_glimmer_policy_base_for_chat, observe_snapshot_policy_base, processed_log_probs_f64,
    processed_token_logprob_f64, sample_processed_with_logprob, tensor_key_indicates_quantization,
    GrpoFilteredSupportPlan, ObservedBasePolicy,
};

/// Schema version of the DevWorks rollout and supervised interchange format (`DW-475`).
pub const ROLLOUT_INTERCHANGE_SCHEMA_VERSION: &str = "devworks.rollout_interchange.v1";

/// Schema version of the native SceneWorks LoRA training job specification.
pub const NATIVE_TRAINING_JOB_SCHEMA_VERSION: &str = "sceneworks.llm_lora_job.v1";

/// Schema version of the native SceneWorks LoRA resume state and manifest.
pub const NATIVE_RESUME_STATE_SCHEMA_VERSION: &str = "sceneworks.llm_lora_resume.v1";

/// Official HuggingFace repository for the Qwen4-35B-A3B bf16 base model.
pub const QWEN4_OFFICIAL_BASE_REPO: &str = "Qwen/Qwen4-35B-A3B";

/// Official immutable HuggingFace revision for the Qwen4-35B-A3B bf16 base model.
pub const QWEN4_OFFICIAL_BASE_REVISION: &str = "849378c8db0d4537b7c6731738147378729d8920";

/// Official SHA-256 of `config.json` in `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920`.
pub const QWEN4_OFFICIAL_BASE_CONFIG_SHA256: &str =
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba";

/// Official HuggingFace repository for the Qwen3.8-27B bf16 base model.
pub const QWEN38_OFFICIAL_BASE_REPO: &str = crate::adapter::QWEN38_PI_BASE_MODEL_ID;

/// Official immutable HuggingFace revision for the Qwen3.8-27B bf16 base model.
pub const QWEN38_OFFICIAL_BASE_REVISION: &str = crate::adapter::QWEN38_PI_BASE_REVISION;

/// Official SHA-256 of `config.json` in `Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
pub const QWEN38_OFFICIAL_BASE_CONFIG_SHA256: &str = crate::adapter::QWEN38_PI_BASE_CONFIG_SHA256;

/// Typed fail-closed errors returned by training job, interchange, GRPO, PEFT export,
/// and checkpoint resume contract validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TrainingContractError {
    #[error("unsupported schema version `{found}` (expected `{expected}`)")]
    SchemaVersionMismatch { expected: String, found: String },

    #[error("empty or invalid required field `{field}`: {reason}")]
    InvalidField { field: String, reason: String },

    #[error("invalid SHA-256 digest in `{field}`: `{value}`")]
    InvalidDigest { field: String, value: String },

    #[error("dataset split `sealed_final` is strictly forbidden for training")]
    SealedFinalSplitForbidden,

    #[error("data permission denied: {reason}")]
    PermissionDenied { reason: String },

    #[error("invalid rollout turn {turn_index}: {reason}")]
    InvalidRolloutTurn { turn_index: u32, reason: String },

    #[error("invalid supervised example `{example_id}`: {reason}")]
    InvalidSupervisedExample { example_id: String, reason: String },

    #[error("GRPO group `{group_id}` refused: {reason}")]
    InvalidGrpoGroup { group_id: String, reason: String },

    #[error("GRPO zero-support action on {distribution} policy at step {step}{}: {reason}", token_id.map(|id| format!(" (token {id})")).unwrap_or_default())]
    GrpoZeroSupportAction {
        distribution: String,
        step: usize,
        token_id: Option<u32>,
        reason: String,
    },

    #[error("unsupported GRPO sampling support on turn {turn_index}: {reason}")]
    UnsupportedSamplingSupport { turn_index: u32, reason: String },

    #[error("invalid base model specification: {reason}")]
    InvalidBaseSpec { reason: String },

    #[error("unsupported LoRA target `{target}` for {family:?}: {reason}")]
    UnsupportedLoraTarget {
        family: TrainingBaseFamily,
        target: String,
        reason: String,
    },

    #[error("invalid LoRA configuration: {reason}")]
    InvalidLoraSpec { reason: String },

    #[error("invalid optimizer or job specification: {reason}")]
    InvalidJobSpec { reason: String },

    #[error("PEFT export error: {reason}")]
    PeftExportFailed { reason: String },

    #[error("resume directory `{resume_dir}` overlaps PEFT adapter directory `{peft_dir}`")]
    OverlappingArtifactDirectories {
        peft_dir: String,
        resume_dir: String,
    },

    #[error("incomplete or uncommitted checkpoint at `{path}`: {reason}")]
    IncompleteCheckpoint { path: String, reason: String },

    #[error("checkpoint at `{path}` has non-resumable status `{status:?}`")]
    NonResumableCheckpointStatus {
        path: String,
        status: CheckpointStatus,
    },

    #[error("corrupt checkpoint at `{path}`: {reason}")]
    CorruptCheckpoint { path: String, reason: String },

    #[error("symlink refused inside checkpoint at `{path}`")]
    SymlinkNotAllowed { path: String },

    #[error("base model identity conflict: expected `{expected}`, found `{found}`")]
    ConflictingBaseIdentity { expected: String, found: String },

    #[error("tokenizer identity conflict: expected `{expected}`, found `{found}`")]
    ConflictingTokenizerIdentity { expected: String, found: String },

    #[error("chat template identity conflict: expected `{expected}`, found `{found}`")]
    ConflictingTemplateIdentity { expected: String, found: String },

    #[error("dataset/rollout identity conflict: expected `{expected}`, found `{found}`")]
    ConflictingDatasetIdentity { expected: String, found: String },

    #[error("policy identity conflict: expected `{expected}`, found `{found}`")]
    ConflictingPolicyIdentity { expected: String, found: String },

    #[error("job identity conflict: expected `{expected}`, found `{found}`")]
    ConflictingJobIdentity { expected: String, found: String },

    #[error("checkpoint digest conflict: expected `{expected}`, found `{found}`")]
    ConflictingCheckpointDigest { expected: String, found: String },

    #[error("PEFT adapter digest conflict: expected `{expected}`, found `{found}`")]
    ConflictingAdapterDigest { expected: String, found: String },

    #[error("training job cancelled at stage `{stage}`")]
    Cancelled { stage: String },

    #[error("I/O error at `{path}`: {reason}")]
    Io { path: String, reason: String },
}

impl From<TrainingContractError> for crate::Error {
    fn from(err: TrainingContractError) -> Self {
        match &err {
            TrainingContractError::Cancelled { .. } => crate::Error::Canceled,
            TrainingContractError::UnsupportedLoraTarget { .. }
            | TrainingContractError::UnsupportedSamplingSupport { .. }
            | TrainingContractError::SealedFinalSplitForbidden
            | TrainingContractError::PermissionDenied { .. } => {
                crate::Error::Unsupported(err.to_string())
            }
            TrainingContractError::IncompleteCheckpoint { .. }
            | TrainingContractError::NonResumableCheckpointStatus { .. }
            | TrainingContractError::CorruptCheckpoint { .. }
            | TrainingContractError::SymlinkNotAllowed { .. }
            | TrainingContractError::ConflictingBaseIdentity { .. }
            | TrainingContractError::ConflictingTokenizerIdentity { .. }
            | TrainingContractError::ConflictingTemplateIdentity { .. }
            | TrainingContractError::ConflictingDatasetIdentity { .. }
            | TrainingContractError::ConflictingPolicyIdentity { .. }
            | TrainingContractError::ConflictingJobIdentity { .. }
            | TrainingContractError::ConflictingCheckpointDigest { .. }
            | TrainingContractError::ConflictingAdapterDigest { .. } => {
                crate::Error::Load(err.to_string())
            }
            _ => crate::Error::InvalidRequest(err.to_string()),
        }
    }
}

/// Validate a required string field is non-empty after trimming.
pub(crate) fn require_non_empty<'a>(
    field: &str,
    value: &'a str,
) -> std::result::Result<&'a str, TrainingContractError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: field.to_string(),
            reason: "must not be empty".to_string(),
        });
    }
    Ok(trimmed)
}

/// Validate and normalize a SHA-256 digest (`<64 hex>` or `sha256:<64 hex>`) to lowercase 64-hex.
pub(crate) fn normalize_sha256_hex(
    field: &str,
    raw: &str,
) -> std::result::Result<String, TrainingContractError> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(TrainingContractError::InvalidDigest {
            field: field.to_string(),
            value: raw.to_string(),
        });
    }
    Ok(hex.to_ascii_lowercase())
}

/// Validate and normalize a SHA-256 digest into canonical `sha256:<64 lowercase hex>` form.
pub(crate) fn normalize_sha256_ref(
    field: &str,
    raw: &str,
) -> std::result::Result<String, TrainingContractError> {
    Ok(format!("sha256:{}", normalize_sha256_hex(field, raw)?))
}

/// Compute lowercase SHA-256 hex digest of a byte slice.
pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Compute lowercase SHA-256 hex digest of a file on disk using streaming reads.
pub fn sha256_file_hex(path: &Path) -> std::result::Result<String, TrainingContractError> {
    crate::adapter::stream_sha256_hex(path).map_err(|e| TrainingContractError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })
}

/// Compute a canonical `sha256:<hex>` digest over a serializable value using compact JSON.
/// Callers must ensure map keys are deterministically ordered (e.g., `BTreeMap`) and floating-point
/// fields are canonicalized (e.g., via IEEE-754 bit encoding) before calling.
pub(crate) fn canonical_json_sha256_ref<T: Serialize>(
    domain_tag: &str,
    value: &T,
) -> std::result::Result<String, TrainingContractError> {
    let payload = serde_json::to_vec(value).map_err(|e| TrainingContractError::InvalidField {
        field: domain_tag.to_string(),
        reason: format!("failed to serialize canonical digest payload: {e}"),
    })?;
    let mut hasher = Sha256::new();
    hasher.update(domain_tag.as_bytes());
    hasher.update(b"\n");
    hasher.update(&payload);
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

/// Normalize `-0.0` to `+0.0` before taking IEEE-754 `u64` bits for canonical hashing.
pub(crate) fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// Normalize `-0.0` to `+0.0` before taking IEEE-754 `u32` bits for canonical hashing.
pub(crate) fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0f32.to_bits()
    } else {
        value.to_bits()
    }
}
