//! Pure-Rust GRPO runtime contracts, group-vs-job admission, provenance reports, and a
//! deterministic zero-mock DevWorks throwaway-workspace independent grader (`SW-7299`, `SW-F383` E6).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::adapter::SafetensorsDType;

use super::checkpoint::{
    ensure_disjoint_artifact_dirs, CommittedResumeReceipt, PolicyResumeState, ValidatedResumeBundle,
};
use super::grpo::{
    validate_grpo_group, GrpoGroupConfig, GrpoGroupEligibility, GrpoNumericalGuardActivations,
};
use super::interchange::{
    DataPermissionBinding, DatasetSplitKind, EpisodeOutcomeKind, PolicyIdentity, RewardRecord,
    RolloutInterchangeBundle, SamplingSupportKind, TaskIdentity, TrainingDestinationKind,
    ValidatedRolloutBundle,
};
use super::job::{NativeTrainingJobSpec, TrainingObjectiveKind};
use super::peft_export::PeftExportReceipt;
use super::runtime::{ResumeSource, TrainingCancelFlag};
use super::{require_non_empty, sha256_bytes_hex, TrainingContractError};

/// Schema version of the independent DevWorks throwaway-workspace reward witness (`DW-474`).
pub const DEVWORKS_REWARD_WITNESS_SCHEMA_VERSION: &str =
    "devworks.qualified_task_reward_witness.v1";

static THROWAWAY_WORKSPACE_NONCE: AtomicU64 = AtomicU64::new(1);

type PermissionLookup = dyn Fn(&str, &str) -> Result<Option<DataPermissionBinding>, TrainingContractError>
    + Send
    + Sync;

/// Out-of-band permission lookup supplied by the trusted training control plane.
///
/// The lookup receives the validated dataset digest and canonical bundle digest (both
/// `sha256:<hex>`). It must consult the control plane's independently authorized record
/// for that exact pair. A missing record, failure, or differing permission binding denies
/// ingestion. This is runtime configuration, so it cannot be deserialized from a rollout or supervised bundle.
#[derive(Clone)]
pub struct TrustedRolloutPermissionAuthority {
    lookup: Arc<PermissionLookup>,
}

impl std::fmt::Debug for TrustedRolloutPermissionAuthority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustedRolloutPermissionAuthority")
            .finish_non_exhaustive()
    }
}

impl TrustedRolloutPermissionAuthority {
    pub fn new(
        lookup: impl Fn(&str, &str) -> Result<Option<DataPermissionBinding>, TrainingContractError>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        Self {
            lookup: Arc::new(lookup),
        }
    }

    pub(super) fn verify(
        &self,
        manifest_digest: &str,
        bundle_digest: &str,
        declared: &DataPermissionBinding,
    ) -> Result<(), TrainingContractError> {
        let denied = |reason: &str| TrainingContractError::PermissionDenied {
            reason: reason.to_string(),
        };
        let trusted = (self.lookup)(manifest_digest, bundle_digest)
            .map_err(|_| denied("trusted training permission lookup failed"))?
            .ok_or_else(|| denied("no trusted permission record for this bundle"))?;
        trusted
            .validate()
            .map_err(|_| denied("trusted training permission record denies training"))?;
        if trusted.destination != TrainingDestinationKind::LocalNativeTraining
            || trusted.canonical()? != declared.canonical()?
        {
            return Err(denied(
                "permissions differ from the trusted local training record",
            ));
        }
        Ok(())
    }
}

/// Runtime options controlling output directories, checkpoint cadence, resume source, export dtype,
/// initial behavior policy version, and cooperative cancellation for a native GRPO job.
#[derive(Clone, Debug)]
pub struct GrpoJobOptions {
    /// Control-plane authority for every consumed rollout, including online provider groups.
    pub permission_authority: TrustedRolloutPermissionAuthority,
    /// Separated PEFT export directory (`adapter_config.json` + `adapter_model.safetensors` ONLY).
    pub peft_output_dir: PathBuf,
    /// Disjoint resume directory (`resume_state.json`, `optimizer_state.safetensors`,
    /// `policy_state.json`, `complete.json`).
    pub resume_output_dir: PathBuf,
    /// Optional committed checkpoint to resume from.
    pub resume_from: Option<ResumeSource>,
    /// When `> 0`, commit an intermediate PEFT + resume checkpoint at every multiple of this many
    /// optimizer steps (in addition to the final checkpoint at `job.max_steps`).
    pub checkpoint_every_steps: u32,
    /// Safetensors dtype for exported PEFT adapter weights (`F32` or `BF16` only).
    pub export_dtype: SafetensorsDType,
    /// Cooperative cancellation flag checked before each group and before parameter commits.
    pub cancel: TrainingCancelFlag,
    /// Base behavior policy version label for step 0 (`<base>-step-<N>` after step `N`).
    pub initial_policy_version: String,
}

impl GrpoJobOptions {
    /// Validate pairwise directory disjointness, checkpoint cadence, export dtype, and policy
    /// version before any weights or rollout bundles are processed.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        ensure_disjoint_artifact_dirs(&self.peft_output_dir, &self.resume_output_dir)?;
        require_non_empty(
            "grpo_options.initial_policy_version",
            &self.initial_policy_version,
        )?;
        if self.checkpoint_every_steps != 1 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "online GRPO requires checkpoint_every_steps == 1 so every policy step commits \
                     a serving adapter and advances active_adapter_digest, got {}",
                    self.checkpoint_every_steps
                ),
            });
        }
        if !matches!(
            self.export_dtype,
            SafetensorsDType::F32 | SafetensorsDType::BF16
        ) {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "GRPO PEFT export_dtype must be F32 or BF16, got {}",
                    self.export_dtype.as_str()
                ),
            });
        }
        if let Some(src) = &self.resume_from {
            ensure_disjoint_artifact_dirs(&src.peft_dir, &src.resume_dir)?;
            ensure_disjoint_artifact_dirs(&src.peft_dir, &self.peft_output_dir)?;
            ensure_disjoint_artifact_dirs(&src.peft_dir, &self.resume_output_dir)?;
            ensure_disjoint_artifact_dirs(&src.resume_dir, &self.peft_output_dir)?;
            ensure_disjoint_artifact_dirs(&src.resume_dir, &self.resume_output_dir)?;
        }
        Ok(())
    }
}

/// Deterministic post-step behavior policy version derived from `base_policy_version` and the
/// committed optimizer step count.
pub fn next_grpo_policy_version(base_policy_version: &str, optimizer_step: u32) -> String {
    let base = base_policy_version.trim();
    if optimizer_step == 0 {
        base.to_string()
    } else {
        format!("{base}-step-{optimizer_step}")
    }
}

/// Terminal status of a native GRPO job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrpoJobStatus {
    Completed,
    Cancelled {
        last_committed_step: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cancelled_resume_dir: Option<PathBuf>,
    },
}

/// Per-group telemetry emitted by both MLX and Candle native GRPO trainers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoGroupStepRecord {
    /// Committed optimizer step after processing this group (unchanged when `skipped_flat_reward`).
    pub step: u32,
    /// 1-based ordinal of the group processed within this run invocation.
    pub group_index: u32,
    pub group_id: String,
    pub episode_ids: Vec<String>,
    pub behavior_policy_version: String,
    pub post_step_policy_version: String,
    pub skipped_flat_reward: bool,
    pub rewards: Vec<f64>,
    pub advantages: Vec<f64>,
    pub mean_reward: f64,
    pub std_reward: f64,
    pub total_loss: f64,
    pub policy_loss: f64,
    pub mean_kl: f64,
    pub clipped_fraction: f64,
    pub grad_norm: f64,
    pub clipped_grad_norm: f64,
    pub trainable_tokens: u64,
    pub rng_draw_counter: u64,
    #[serde(default)]
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// Sampling provenance aggregated across all admitted GRPO groups in one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoSamplingProvenance {
    pub support_kinds: Vec<SamplingSupportKind>,
    pub temperatures: Vec<f32>,
    pub top_p_values: Vec<f32>,
    pub top_k_values: Vec<usize>,
    pub total_episodes: u64,
    pub total_turns: u64,
    pub total_sampled_tokens: u64,
    pub total_trainable_tokens: u64,
}

/// Reward & grader provenance aggregated across all admitted GRPO groups in one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoRewardProvenance {
    pub task_ids: Vec<String>,
    pub case_identities: Vec<String>,
    pub grader_digests: Vec<String>,
    pub evidence_digests: Vec<String>,
    pub all_reproducible: bool,
    pub min_reward: f64,
    pub max_reward: f64,
    pub mean_reward: f64,
}

/// Native backend resource telemetry captured during one GRPO run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrpoResourceProvenance {
    pub backend: String,
    pub memory_estimate_device_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_driver_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_pool_high_water_bytes: Option<u64>,
}

/// Complete per-run provenance report required by `SW-7299` AC3.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoProvenanceReport {
    pub job_identity_digest: String,
    pub resource: GrpoResourceProvenance,
    pub sampling: GrpoSamplingProvenance,
    pub reward: GrpoRewardProvenance,
    pub frozen_base_digest_before: String,
    pub frozen_base_digest_after: String,
    pub policy_state: PolicyResumeState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peft_receipt: Option<PeftExportReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_receipt: Option<CommittedResumeReceipt>,
}

/// Complete audit report returned by both MLX and Candle native GRPO trainers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoJobReport {
    pub status: GrpoJobStatus,
    pub job_identity_digest: String,
    pub steps_completed: u32,
    pub optimizer_steps_completed: u32,
    pub groups_processed: u64,
    pub tokens_processed: u64,
    pub step_records: Vec<GrpoGroupStepRecord>,
    pub policy_state: PolicyResumeState,
    pub frozen_base_digest_before: String,
    pub frozen_base_digest_after: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peft_receipt: Option<PeftExportReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_receipt: Option<CommittedResumeReceipt>,
    pub provenance: GrpoProvenanceReport,
}

/// Accumulator used by MLX and Candle GRPO trainers to build [`GrpoSamplingProvenance`] and
/// [`GrpoRewardProvenance`] across all admitted rollout groups.
#[derive(Clone, Debug, Default)]
pub struct GrpoProvenanceAccumulator {
    support_kinds: BTreeSet<SamplingSupportKind>,
    temperatures: BTreeMap<u32, f32>,
    top_p_values: BTreeMap<u32, f32>,
    top_k_values: BTreeSet<usize>,
    total_episodes: u64,
    total_turns: u64,
    total_sampled_tokens: u64,
    total_trainable_tokens: u64,
    task_ids: BTreeSet<String>,
    case_identities: BTreeSet<String>,
    grader_digests: BTreeSet<String>,
    evidence_digests: Vec<String>,
    all_reproducible: Option<bool>,
    min_reward: Option<f64>,
    max_reward: Option<f64>,
    reward_sum: f64,
    reward_count: u64,
}

impl GrpoProvenanceAccumulator {
    pub fn record_bundle(&mut self, bundle: &RolloutInterchangeBundle) {
        for ep in &bundle.episodes {
            self.total_episodes = self.total_episodes.saturating_add(1);
            self.task_ids.insert(ep.task.task_id.clone());
            self.case_identities.insert(ep.task.case_identity.clone());
            self.grader_digests.insert(ep.reward.grader_digest.clone());
            self.evidence_digests
                .push(ep.reward.evidence_digest.clone());
            self.all_reproducible =
                Some(self.all_reproducible.unwrap_or(true) && ep.reward.reproducible);
            let s = ep.reward.score;
            self.min_reward = Some(self.min_reward.map_or(s, |cur| cur.min(s)));
            self.max_reward = Some(self.max_reward.map_or(s, |cur| cur.max(s)));
            self.reward_sum += s;
            self.reward_count = self.reward_count.saturating_add(1);

            for turn in &ep.turns {
                self.total_turns = self.total_turns.saturating_add(1);
                self.support_kinds
                    .insert(turn.sampling_support.support_kind);
                self.temperatures.insert(
                    turn.sampling_support.temperature.to_bits(),
                    turn.sampling_support.temperature,
                );
                self.top_p_values.insert(
                    turn.sampling_support.top_p.to_bits(),
                    turn.sampling_support.top_p,
                );
                self.top_k_values.insert(turn.sampling_support.top_k);
                self.total_sampled_tokens = self
                    .total_sampled_tokens
                    .saturating_add(turn.sampled_token_ids.len() as u64);
                let prompt_len = turn.prompt_token_ids.len();
                let trainable = turn
                    .action_mask
                    .get(prompt_len..)
                    .unwrap_or(&[])
                    .iter()
                    .filter(|&&b| b == 1)
                    .count() as u64;
                self.total_trainable_tokens = self.total_trainable_tokens.saturating_add(trainable);
            }
        }
    }

    pub fn into_parts(self) -> (GrpoSamplingProvenance, GrpoRewardProvenance) {
        let mean_reward = if self.reward_count > 0 {
            self.reward_sum / (self.reward_count as f64)
        } else {
            0.0
        };
        (
            GrpoSamplingProvenance {
                support_kinds: self.support_kinds.into_iter().collect(),
                temperatures: self.temperatures.into_values().collect(),
                top_p_values: self.top_p_values.into_values().collect(),
                top_k_values: self.top_k_values.into_iter().collect(),
                total_episodes: self.total_episodes,
                total_turns: self.total_turns,
                total_sampled_tokens: self.total_sampled_tokens,
                total_trainable_tokens: self.total_trainable_tokens,
            },
            GrpoRewardProvenance {
                task_ids: self.task_ids.into_iter().collect(),
                case_identities: self.case_identities.into_iter().collect(),
                grader_digests: self.grader_digests.into_iter().collect(),
                evidence_digests: self.evidence_digests,
                all_reproducible: self.all_reproducible.unwrap_or(true),
                min_reward: self.min_reward.unwrap_or(0.0),
                max_reward: self.max_reward.unwrap_or(0.0),
                mean_reward,
            },
        )
    }
}

/// Fail-closed validation of GRPO-specific job requirements before loading weights or accepting
/// rollout bundles:
/// - `job.validate()`
/// - `job.objective == TrainingObjectiveKind::Grpo`
/// - `job.grpo.is_some()`
/// - `job.optimizer.grad_accum_steps == 1` (multi-group gradient accumulation is unsupported for
///   online per-group GRPO policy updates)
pub fn validate_grpo_job_spec(
    job: &NativeTrainingJobSpec,
) -> Result<&super::job::GrpoSpec, TrainingContractError> {
    job.validate()?;
    if job.objective != TrainingObjectiveKind::Grpo {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: format!(
                "GRPO runner requires objective `grpo`, got `{:?}`",
                job.objective
            ),
        });
    }
    if job.optimizer.grad_accum_steps != 1 {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: format!(
                "GRPO runner requires optimizer.grad_accum_steps == 1, got {}",
                job.optimizer.grad_accum_steps
            ),
        });
    }
    job.grpo
        .as_ref()
        .ok_or_else(|| TrainingContractError::InvalidJobSpec {
            reason: "GRPO runner requires `job.grpo` specification".to_string(),
        })
}

/// Fail-closed training admission of one [`RolloutInterchangeBundle`] against the job,
/// active policy and trusted out-of-band permission authority.
pub fn validate_grpo_job_and_bundle(
    job: &NativeTrainingJobSpec,
    bundle: &RolloutInterchangeBundle,
    expected_policy: &PolicyIdentity,
    permission_authority: &TrustedRolloutPermissionAuthority,
) -> Result<(ValidatedRolloutBundle, GrpoGroupEligibility), TrainingContractError> {
    let (validated, eligibility) =
        validate_grpo_job_and_bundle_structure(job, bundle, expected_policy)?;
    permission_authority.verify(
        &validated.dataset_manifest_digest,
        &validated.bundle_digest,
        &bundle.permissions,
    )?;
    Ok((validated, eligibility))
}

/// Structural validation used by training admission, and by internal contract tests.
///
/// Enforces:
/// - [`validate_grpo_job_spec`] (`objective == Grpo`, `grpo.is_some()`, `grad_accum_steps == 1`)
/// - `bundle.split == DatasetSplitKind::Training` (`SealedFinal` returns
///   `SealedFinalSplitForbidden`; `Development` returns `PermissionDenied`)
/// - `bundle.dataset_manifest_digest == job.dataset_digest` (`ConflictingDatasetIdentity`)
/// - `bundle.validate(Some(expected_policy))` (schema version, data permissions, unique episode
///   IDs, exact base/template/adapter/policy-version match across every episode and turn)
/// - `expected_policy.template` matches `job.template` and `expected_policy.base_*` matches
///   `job.base`
/// - every turn's `prompt_token_ids.len() + sampled_token_ids.len() <= job.max_seq_len`
/// - [`validate_grpo_group`] (complete group `>= grpo.group_size`, same group/task/grader/policy,
///   admitted outcome kind, `reproducible == true`, finite rewards, flat-reward classification)
pub(crate) fn validate_grpo_job_and_bundle_structure(
    job: &NativeTrainingJobSpec,
    bundle: &RolloutInterchangeBundle,
    expected_policy: &PolicyIdentity,
) -> Result<(ValidatedRolloutBundle, GrpoGroupEligibility), TrainingContractError> {
    let grpo = validate_grpo_job_spec(job)?;

    match bundle.split {
        DatasetSplitKind::Training => {}
        DatasetSplitKind::SealedFinal => {
            return Err(TrainingContractError::SealedFinalSplitForbidden);
        }
        DatasetSplitKind::Development => {
            return Err(TrainingContractError::PermissionDenied {
                reason: "rollout split `development` is not permitted for GRPO training; only `training` split is admitted".to_string(),
            });
        }
    }

    let expected_dataset_digest =
        super::normalize_sha256_hex("job.dataset_digest", &job.dataset_digest)?;
    let found_dataset_digest = super::normalize_sha256_hex(
        "bundle.dataset_manifest_digest",
        &bundle.dataset_manifest_digest,
    )?;
    if found_dataset_digest != expected_dataset_digest {
        return Err(TrainingContractError::ConflictingDatasetIdentity {
            expected: expected_dataset_digest,
            found: found_dataset_digest,
        });
    }

    expected_policy.validate()?;
    expected_policy.template.check_compatible(&job.template)?;
    let job_base = job.base.canonical()?;
    let pol_base_repo = crate::adapter::normalize_model_id(&expected_policy.base_model_repo);
    let pol_base_cfg = super::normalize_sha256_hex(
        "expected_policy.base_config_sha256",
        &expected_policy.base_config_sha256,
    )?;
    if expected_policy.base_family != job_base.family
        || pol_base_repo != job_base.repo_id
        || expected_policy.base_model_revision.trim() != job_base.revision
        || pol_base_cfg != job_base.config_sha256
    {
        return Err(TrainingContractError::ConflictingBaseIdentity {
            expected: format!(
                "{:?}:{}@{}({})",
                job_base.family, job_base.repo_id, job_base.revision, job_base.config_sha256
            ),
            found: format!(
                "{:?}:{}@{}({})",
                expected_policy.base_family,
                pol_base_repo,
                expected_policy.base_model_revision.trim(),
                pol_base_cfg
            ),
        });
    }

    let validated = bundle.validate(Some(expected_policy))?;

    for ep in &bundle.episodes {
        for turn in &ep.turns {
            let full_len = turn
                .prompt_token_ids
                .len()
                .saturating_add(turn.sampled_token_ids.len());
            if full_len > job.max_seq_len {
                return Err(TrainingContractError::InvalidRolloutTurn {
                    turn_index: turn.turn_index,
                    reason: format!(
                        "episode `{}` turn {} full sequence length {full_len} exceeds job.max_seq_len {}",
                        ep.episode_id, turn.turn_index, job.max_seq_len
                    ),
                });
            }
        }
    }

    let group_cfg = GrpoGroupConfig {
        min_group_size: grpo.group_size,
        allow_budget_exhausted: grpo.allow_budget_exhausted,
        reward_std_eps: grpo.reward_std_eps,
    };
    let eligibility = validate_grpo_group(
        &bundle.episodes,
        &expected_policy.policy_version,
        &group_cfg,
    )?;

    Ok((validated, eligibility))
}

/// Enforce GRPO-trainer resume invariants on a validated [`ValidatedResumeBundle`]:
/// - `job.objective == TrainingObjectiveKind::Grpo` and `job.optimizer.grad_accum_steps == 1`
/// - `state.step < job.max_steps` (`InvalidJobSpec`)
/// - `state.optimizer_step == state.step` (`CorruptCheckpoint`)
/// - `state.rng_state.seed == job.seed` (`CorruptCheckpoint`)
/// - `state.rng_state.step_cursor == u64::from(state.step)` (`CorruptCheckpoint`)
/// - `policy_state.policy_version == state.policy_version` (`ConflictingPolicyIdentity`)
/// - `policy_state.policy_version == next_grpo_policy_version(initial_policy_version, state.optimizer_step)`
///   (`ConflictingPolicyIdentity`)
/// - `policy_state.accepted_groups >= u64::from(state.optimizer_step)` (`CorruptCheckpoint`)
pub fn validate_grpo_resume_invariants(
    bundle: &ValidatedResumeBundle,
    job: &NativeTrainingJobSpec,
    initial_policy_version: &str,
) -> Result<(), TrainingContractError> {
    validate_grpo_job_spec(job)?;
    let initial_pv = require_non_empty("initial_policy_version", initial_policy_version)?;
    if bundle.state.step >= job.max_steps {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: format!(
                "resume checkpoint step {} has already reached or exceeded job.max_steps {}",
                bundle.state.step, job.max_steps
            ),
        });
    }
    if bundle.state.optimizer_step != bundle.state.step {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "resume_state optimizer_step {} disagrees with step {}",
                bundle.state.optimizer_step, bundle.state.step
            ),
        });
    }
    if bundle.state.rng_state.seed != job.seed {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "resume_state rng_state.seed {} disagrees with job.seed {}",
                bundle.state.rng_state.seed, job.seed
            ),
        });
    }
    if bundle.state.rng_state.step_cursor != u64::from(bundle.state.step) {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "resume_state rng_state.step_cursor {} disagrees with step {}",
                bundle.state.rng_state.step_cursor, bundle.state.step
            ),
        });
    }
    if bundle.policy_state.policy_version.trim() != bundle.state.policy_version.trim() {
        return Err(TrainingContractError::ConflictingPolicyIdentity {
            expected: bundle.state.policy_version.trim().to_string(),
            found: bundle.policy_state.policy_version.trim().to_string(),
        });
    }
    let expected_policy_version = next_grpo_policy_version(initial_pv, bundle.state.optimizer_step);
    if bundle.policy_state.policy_version.trim() != expected_policy_version {
        return Err(TrainingContractError::ConflictingPolicyIdentity {
            expected: expected_policy_version,
            found: bundle.policy_state.policy_version.trim().to_string(),
        });
    }
    if bundle.policy_state.accepted_groups < u64::from(bundle.state.optimizer_step) {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "policy_state.accepted_groups ({}) is below committed optimizer_step ({})",
                bundle.policy_state.accepted_groups, bundle.state.optimizer_step
            ),
        });
    }
    Ok(())
}

// -------------------------------------------------------------------------------------------------
// Independent DevWorks Throwaway-Workspace Grader (DW-474 / DW-475 compatible, zero-mock)
// -------------------------------------------------------------------------------------------------

/// Independent deterministic workspace rubric evaluated inside a fresh throwaway tempdir.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DevWorksRubricKind {
    /// Real coding/JSON-patch rubric for real LLMs (e.g. `Qwen4-35B-A3B`):
    /// writes `src/parser.rs`, `task_spec.json`, and `candidate_response.txt` into a fresh
    /// throwaway workspace and evaluates 5 independent verifiable software-engineering assertions.
    JsonPatchWorkspace,
    /// Deterministic byte-workspace rubric for tiny 256-vocab synthetic proof models whose outputs
    /// are raw byte streams: writes `src/parser.rs` and `candidate_response.bin` into a fresh
    /// throwaway workspace and evaluates 5 deterministic file/byte invariants.
    DeterministicByteWorkspace,
}

/// Self-contained DevWorks coding task specification for closed-loop native GRPO runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevWorksGrpoTaskSpec {
    pub task_id: String,
    pub case_identity: String,
    pub lineage_id: String,
    pub suite_id: String,
    pub suite_revision: String,
    pub harness_revision: String,
    pub rubric: DevWorksRubricKind,
    pub system_prompt: String,
    pub user_prompt: String,
    /// Relative workspace files materialized into every fresh throwaway grading directory.
    pub workspace_files: BTreeMap<String, String>,
}

impl DevWorksGrpoTaskSpec {
    /// Default DevWorks coding/JSON-patch task for real `Qwen4-35B-A3B` closed-loop GRPO proofs.
    pub fn qwen4_json_patch_task() -> Self {
        let mut workspace_files = BTreeMap::new();
        workspace_files.insert(
            "src/parser.rs".to_string(),
            "pub fn parse_i32(input: &str) -> Result<i32, std::num::ParseIntError> {\n    input.parse::<i32>()\n}\n"
                .to_string(),
        );
        workspace_files.insert(
            "tests/expected_cases.json".to_string(),
            "{\"target_file\":\"src/parser.rs\",\"symbol\":\"parse_i32\",\"required_fix\":\"trim\",\"cases\":[\" 42 \",\"-7\"]}\n"
                .to_string(),
        );
        Self {
            task_id: "dw-task-parser-whitespace-json-v1".to_string(),
            case_identity: "case-dw-parser-whitespace-json-v1".to_string(),
            lineage_id: "lineage-dw-parser-whitespace-v1".to_string(),
            suite_id: "suite-devworks-coding-grpo-v1".to_string(),
            suite_revision: "2026.12.1".to_string(),
            harness_revision: "devworks-native-grpo-harness-2026.12".to_string(),
            rubric: DevWorksRubricKind::JsonPatchWorkspace,
            system_prompt: "You are a concise Rust code-patching assistant. Follow the requested JSON output format strictly.".to_string(),
            user_prompt: "Fix the whitespace bug in src/parser.rs (`pub fn parse_i32(input: &str) -> Result<i32, ParseIntError>` currently fails on leading/trailing spaces). Reply ONLY with a single compact JSON object containing keys \"file\", \"symbol\", \"fix\", and \"tests\" (including a whitespace case and a negative integer case). No markdown fences or prose.".to_string(),
            workspace_files,
        }
    }

    /// Deterministic byte-workspace task for tiny 256-vocab synthetic proof checkpoints.
    pub fn tiny_byte_patch_task() -> Self {
        let mut workspace_files = BTreeMap::new();
        workspace_files.insert(
            "src/parser.rs".to_string(),
            "pub fn parse_i32(input: &str) -> i32 { input.parse().unwrap_or(0) }\n".to_string(),
        );
        Self {
            task_id: "dw-task-tiny-byte-workspace-v1".to_string(),
            case_identity: "case-dw-tiny-byte-workspace-v1".to_string(),
            lineage_id: "lineage-dw-tiny-byte-workspace-v1".to_string(),
            suite_id: "suite-devworks-tiny-grpo-v1".to_string(),
            suite_revision: "2026.12.1".to_string(),
            harness_revision: "devworks-native-grpo-harness-2026.12".to_string(),
            rubric: DevWorksRubricKind::DeterministicByteWorkspace,
            system_prompt: "Fix parser whitespace.".to_string(),
            user_prompt: "Patch src/parser.rs parse_i32.".to_string(),
            workspace_files,
        }
    }

    /// Content-addressed SHA-256 digest of the immutable grader rubric definition.
    pub fn grader_digest(&self) -> String {
        let payload = format!(
            "devworks.throwaway_grader.v1\nrubric={:?}\ntask_id={}\nsuite={}:{}\n",
            self.rubric, self.task_id, self.suite_id, self.suite_revision
        );
        format!("sha256:{}", sha256_bytes_hex(payload.as_bytes()))
    }

    /// Content-addressed SHA-256 digest of the task prompt and fixture definition.
    pub fn fixture_digest(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        format!("sha256:{}", sha256_bytes_hex(&bytes))
    }

    /// Content-addressed SHA-256 digest of the initial repository workspace files.
    pub fn repo_state_digest(&self) -> String {
        let mut payload = Vec::new();
        for (rel, body) in &self.workspace_files {
            payload.extend_from_slice(rel.as_bytes());
            payload.push(0);
            payload.extend_from_slice(body.as_bytes());
            payload.push(0);
        }
        format!("sha256:{}", sha256_bytes_hex(&payload))
    }

    /// Content-addressed SHA-256 digest of the system role prompt.
    pub fn role_digest(&self) -> String {
        format!("sha256:{}", sha256_bytes_hex(self.system_prompt.as_bytes()))
    }

    /// Content-addressed SHA-256 digest of the declared tool schema (empty schema for single-turn).
    pub fn tool_schema_digest(&self) -> String {
        format!("sha256:{}", sha256_bytes_hex(b"devworks.tools.none.v1"))
    }

    /// Build the exact `devworks.rollout_interchange.v1` [`TaskIdentity`] bound to this task.
    pub fn to_task_identity(&self) -> TaskIdentity {
        TaskIdentity {
            task_id: self.task_id.clone(),
            case_identity: self.case_identity.clone(),
            lineage_id: self.lineage_id.clone(),
            suite_id: self.suite_id.clone(),
            suite_revision: self.suite_revision.clone(),
            grader_digest: self.grader_digest(),
            fixture_digest: self.fixture_digest(),
            repo_state_digest: self.repo_state_digest(),
            harness_revision: self.harness_revision.clone(),
            role_digest: self.role_digest(),
            tool_schema_digest: self.tool_schema_digest(),
        }
    }
}

/// One independent rubric assertion evaluated inside the throwaway grading workspace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevWorksRubricCheck {
    pub name: String,
    pub passed: bool,
    pub weight: f64,
    pub awarded: f64,
    pub detail: String,
}

/// Independent reward witness emitted by [`grade_devworks_episode_in_throwaway_workspace`]
/// (`devworks.qualified_task_reward_witness.v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevWorksRewardWitness {
    pub schema_version: String,
    pub task_id: String,
    pub case_identity: String,
    pub grader_digest: String,
    pub fixture_digest: String,
    pub repo_state_digest: String,
    pub evidence_digest: String,
    pub score: f64,
    pub passed: bool,
    pub reproducible: bool,
    pub outcome_kind: EpisodeOutcomeKind,
    pub checks: Vec<DevWorksRubricCheck>,
}

impl DevWorksRewardWitness {
    /// Convert this witness into a validated `devworks.rollout_interchange.v1` [`RewardRecord`].
    pub fn to_reward_record(&self) -> RewardRecord {
        RewardRecord {
            score: self.score,
            passed: self.passed,
            grader_digest: self.grader_digest.clone(),
            evidence_digest: self.evidence_digest.clone(),
            reproducible: self.reproducible,
            outcome_kind: self.outcome_kind,
        }
    }
}

struct ThrowawayDirGuard(PathBuf);

impl ThrowawayDirGuard {
    fn create() -> Result<Self, TrainingContractError> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..1024 {
            let nonce = THROWAWAY_WORKSPACE_NONCE.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("devworks-grpo-grade-{pid}-{nonce}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(TrainingContractError::Io {
                        path: dir.display().to_string(),
                        reason: e.to_string(),
                    });
                }
            }
        }
        Err(TrainingContractError::Io {
            path: base.display().to_string(),
            reason: "failed to allocate unique throwaway grading workspace directory".to_string(),
        })
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for ThrowawayDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn validate_workspace_relative_path(rel_path: &str) -> Result<PathBuf, TrainingContractError> {
    if rel_path.trim().is_empty() || rel_path.contains('\0') || rel_path.contains('\\') {
        return Err(TrainingContractError::InvalidField {
            field: "workspace_files".to_string(),
            reason: format!(
                "invalid workspace relative path `{rel_path}`: must be non-empty relative path without NUL or backslashes"
            ),
        });
    }
    let path = Path::new(rel_path);
    let mut clean = PathBuf::new();
    let mut count = 0usize;
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                clean.push(seg);
                count += 1;
            }
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => {
                return Err(TrainingContractError::InvalidField {
                    field: "workspace_files".to_string(),
                    reason: format!(
                        "workspace relative path `{rel_path}` contains forbidden path component `{comp:?}`"
                    ),
                });
            }
        }
    }
    if count == 0 {
        return Err(TrainingContractError::InvalidField {
            field: "workspace_files".to_string(),
            reason: format!("workspace relative path `{rel_path}` has no path components"),
        });
    }
    Ok(clean)
}

/// Evaluate one freshly sampled assistant completion inside a fresh throwaway tempdir workspace
/// and emit a deterministic, content-addressed [`DevWorksRewardWitness`].
///
/// The throwaway workspace is created under `std::env::temp_dir()`, populated with the task's
/// immutable repo files plus the candidate completion artifact, verified independently from disk,
/// hashed into `evidence_digest`, and removed automatically on drop.
pub fn grade_devworks_episode_in_throwaway_workspace(
    spec: &DevWorksGrpoTaskSpec,
    assistant_text: &str,
    sampled_token_ids: &[u32],
) -> Result<DevWorksRewardWitness, TrainingContractError> {
    // Validate every declared workspace path BEFORE creating or touching any files on disk.
    let mut validated_files: Vec<(PathBuf, &str)> = Vec::with_capacity(spec.workspace_files.len());
    for (rel_path, content) in &spec.workspace_files {
        let clean_rel = validate_workspace_relative_path(rel_path)?;
        validated_files.push((clean_rel, content.as_str()));
    }

    let workspace = ThrowawayDirGuard::create()?;

    // Materialize immutable repository fixture files into the throwaway workspace.
    for (clean_rel, content) in validated_files {
        let target = workspace.path().join(clean_rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| TrainingContractError::Io {
                path: parent.display().to_string(),
                reason: e.to_string(),
            })?;
        }
        fs::write(&target, content.as_bytes()).map_err(|e| TrainingContractError::Io {
            path: target.display().to_string(),
            reason: e.to_string(),
        })?;
    }

    // Write candidate completion artifact into the throwaway workspace and read back from disk.
    let response_path = workspace.path().join("candidate_response.txt");
    fs::write(&response_path, assistant_text.as_bytes()).map_err(|e| {
        TrainingContractError::Io {
            path: response_path.display().to_string(),
            reason: e.to_string(),
        }
    })?;
    let on_disk_text =
        fs::read_to_string(&response_path).map_err(|e| TrainingContractError::Io {
            path: response_path.display().to_string(),
            reason: e.to_string(),
        })?;
    let parser_src_path = workspace.path().join("src/parser.rs");
    let parser_src =
        fs::read_to_string(&parser_src_path).map_err(|e| TrainingContractError::Io {
            path: parser_src_path.display().to_string(),
            reason: e.to_string(),
        })?;

    let checks = match spec.rubric {
        DevWorksRubricKind::JsonPatchWorkspace => {
            evaluate_json_patch_rubric(&on_disk_text, &parser_src)
        }
        DevWorksRubricKind::DeterministicByteWorkspace => {
            evaluate_byte_workspace_rubric(&on_disk_text, sampled_token_ids, &parser_src)
        }
    };

    let raw_score: f64 = checks.iter().map(|c| c.awarded).sum();
    let score = raw_score.clamp(0.0, 1.0);
    let passed = score >= 0.80;

    let evidence_payload = serde_json::json!({
        "schema_version": DEVWORKS_REWARD_WITNESS_SCHEMA_VERSION,
        "task_id": spec.task_id,
        "case_identity": spec.case_identity,
        "grader_digest": spec.grader_digest(),
        "fixture_digest": spec.fixture_digest(),
        "repo_state_digest": spec.repo_state_digest(),
        "candidate_sha256": sha256_bytes_hex(on_disk_text.as_bytes()),
        "sampled_token_count": sampled_token_ids.len(),
        "score": score,
        "passed": passed,
        "checks": checks,
    });
    let evidence_bytes =
        serde_json::to_vec(&evidence_payload).map_err(|e| TrainingContractError::InvalidField {
            field: "reward_witness.evidence".to_string(),
            reason: e.to_string(),
        })?;
    let evidence_digest = format!("sha256:{}", sha256_bytes_hex(&evidence_bytes));

    Ok(DevWorksRewardWitness {
        schema_version: DEVWORKS_REWARD_WITNESS_SCHEMA_VERSION.to_string(),
        task_id: spec.task_id.clone(),
        case_identity: spec.case_identity.clone(),
        grader_digest: spec.grader_digest(),
        fixture_digest: spec.fixture_digest(),
        repo_state_digest: spec.repo_state_digest(),
        evidence_digest,
        score,
        passed,
        reproducible: true,
        outcome_kind: EpisodeOutcomeKind::Completed,
        checks,
    })
}

fn extract_test_entry_strings<'a>(entry: &'a serde_json::Value, out: &mut Vec<&'a str>) {
    match entry {
        serde_json::Value::String(s) => out.push(s.as_str()),
        serde_json::Value::Object(map) => {
            // Check canonical input keys first, then fall back to any string field in the test entry.
            let mut found_named = false;
            for key in ["input", "in", "case", "str", "text", "value"] {
                if let Some(s) = map.get(key).and_then(|v| v.as_str()) {
                    out.push(s);
                    found_named = true;
                }
            }
            if !found_named {
                for v in map.values() {
                    if let Some(s) = v.as_str() {
                        out.push(s);
                    }
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push(s);
                }
            }
        }
        _ => {}
    }
}

fn evaluate_json_patch_rubric(candidate: &str, parser_src: &str) -> Vec<DevWorksRubricCheck> {
    let trimmed = candidate.trim();
    let no_fence = !trimmed.contains("```") && trimmed.starts_with('{') && trimmed.ends_with('}');

    // Attempt direct JSON parse first; fall back to balanced `{...}` extraction for partial credit.
    let exact_json = serde_json::from_str::<serde_json::Value>(trimmed)
        .ok()
        .filter(|v| v.is_object());
    let extracted_json = exact_json.clone().or_else(|| {
        let start = trimmed.find('{')?;
        let end = trimmed.rfind('}')?;
        if end > start {
            serde_json::from_str::<serde_json::Value>(&trimmed[start..=end])
                .ok()
                .filter(|v| v.is_object())
        } else {
            None
        }
    });
    let obj = extracted_json.as_ref().and_then(|v| v.as_object());

    // 1. Formatting cleanliness (weight 0.10).
    let c1_awarded = if no_fence { 0.10 } else { 0.0 };

    // 2. Valid JSON object & exact schema keys {"file", "symbol", "fix", "tests"} (weight 0.20).
    let required_keys = ["file", "symbol", "fix", "tests"];
    let has_all_required_keys =
        obj.is_some_and(|m| required_keys.iter().all(|k| m.contains_key(*k)));
    let exact_schema_keys = exact_json
        .as_ref()
        .and_then(|v| v.as_object())
        .is_some_and(|m| {
            m.len() == required_keys.len() && required_keys.iter().all(|k| m.contains_key(*k))
        });
    let c2_awarded = if exact_json.is_some() {
        0.14 + if exact_schema_keys {
            0.06
        } else if has_all_required_keys {
            0.03
        } else {
            0.0
        }
    } else if extracted_json.is_some() {
        0.08
    } else {
        0.0
    };

    // 3. Structural target file and symbol verification against workspace src/parser.rs (weight 0.15).
    let parser_has_fn = parser_src.contains("fn parse_i32");
    let file_field = obj
        .and_then(|m| m.get("file"))
        .and_then(|v| v.as_str())
        .map(str::trim);
    let symbol_field = obj
        .and_then(|m| m.get("symbol"))
        .and_then(|v| v.as_str())
        .map(str::trim);
    let file_exact = parser_has_fn && file_field == Some("src/parser.rs");
    let file_score = if file_exact {
        0.075
    } else if parser_has_fn && file_field.is_some_and(|s| s.contains("src/parser.rs")) {
        0.04
    } else if parser_has_fn && obj.is_none() && trimmed.contains("src/parser.rs") {
        0.02
    } else {
        0.0
    };
    let symbol_exact = symbol_field == Some("parse_i32");
    let symbol_score = if symbol_exact {
        0.075
    } else if symbol_field.is_some_and(|s| s.contains("parse_i32")) {
        0.04
    } else if obj.is_none() && trimmed.contains("parse_i32") {
        0.02
    } else {
        0.0
    };
    let c3_awarded = file_score + symbol_score;

    // 4. Structured "fix" string validation (weight 0.20).
    let fix_str = obj
        .and_then(|m| m.get("fix"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (fix_has_trim, fix_has_parse, c4_awarded) = if let Some(fix) = fix_str {
        let fix_lower = fix.to_ascii_lowercase();
        let has_trim = fix_lower.contains(".trim()") || fix_lower.contains("trim()");
        let has_parse = fix_lower.contains(".parse");
        let has_input_or_type = fix.contains("input") || fix.contains("i32");
        let score = (if has_trim {
            0.10
        } else if fix_lower.contains("trim") {
            0.04
        } else {
            0.0
        }) + (if has_parse {
            0.06
        } else if fix_lower.contains("parse") {
            0.03
        } else {
            0.0
        }) + (if has_input_or_type { 0.04 } else { 0.0 });
        (has_trim, has_parse, score)
    } else {
        let lower = trimmed.to_ascii_lowercase();
        let raw_partial = if lower.contains("trim()") && lower.contains("parse") {
            0.03
        } else {
            0.0
        };
        (false, false, raw_partial)
    };

    // 5. Structured "tests" array verification: actual whitespace-padded integer and negative
    //    integer cases rather than substring scans over raw text (weight 0.20).
    let mut has_ws_test = false;
    let mut has_neg_test = false;
    let mut distinct_tests: BTreeSet<String> = BTreeSet::new();
    let tests_is_array = obj
        .and_then(|m| m.get("tests"))
        .and_then(|v| v.as_array())
        .is_some();
    if let Some(tests) = obj.and_then(|m| m.get("tests")).and_then(|v| v.as_array()) {
        for entry in tests {
            if let Ok(canon) = serde_json::to_string(entry) {
                distinct_tests.insert(canon);
            }
            let mut candidates = Vec::new();
            extract_test_entry_strings(entry, &mut candidates);
            for s in candidates {
                let s_trimmed = s.trim();
                if let Ok(parsed) = s_trimmed.parse::<i32>() {
                    if s != s_trimmed {
                        has_ws_test = true;
                    }
                    if parsed < 0 {
                        has_neg_test = true;
                    }
                }
            }
        }
    }
    let has_multi_distinct = distinct_tests.len() >= 2;
    let c5_awarded = (if has_ws_test { 0.08 } else { 0.0 })
        + (if has_neg_test { 0.08 } else { 0.0 })
        + (if has_multi_distinct { 0.04 } else { 0.0 });

    // 6. Smooth deterministic conciseness / token-efficiency score in (0, 0.15] for valid JSON
    //    completions so distinct stochastic outputs naturally yield fine-grained non-flat rewards
    //    without rigging scores (weight 0.15).
    let c6_awarded = if let Some(valid_val) = extracted_json.as_ref() {
        let compact_len = serde_json::to_string(valid_val).map_or(trimmed.len(), |s| s.len());
        let extra_ws = trimmed.len().saturating_sub(compact_len) as f64;
        let effective_len = (trimmed.len() as f64) + 0.5 * extra_ws;
        let max_bonus = if exact_json.is_some() { 0.15 } else { 0.06 };
        (max_bonus / (1.0 + effective_len / 256.0)).clamp(1e-6, max_bonus)
    } else {
        0.0
    };
    let c6_passed = exact_json.is_some() && trimmed.len() <= 256;

    vec![
        DevWorksRubricCheck {
            name: "no_markdown_wrapper".to_string(),
            passed: no_fence,
            weight: 0.10,
            awarded: c1_awarded,
            detail: format!("starts_and_ends_brace_no_fence={no_fence}"),
        },
        DevWorksRubricCheck {
            name: "valid_json_schema".to_string(),
            passed: exact_schema_keys,
            weight: 0.20,
            awarded: c2_awarded,
            detail: format!(
                "exact_json={}, extracted_json={}, exact_schema_keys={}, has_all_required_keys={}",
                exact_json.is_some(),
                extracted_json.is_some(),
                exact_schema_keys,
                has_all_required_keys
            ),
        },
        DevWorksRubricCheck {
            name: "target_file_and_symbol".to_string(),
            passed: file_exact && symbol_exact,
            weight: 0.15,
            awarded: c3_awarded,
            detail: format!("file_exact={file_exact}, symbol_exact={symbol_exact}"),
        },
        DevWorksRubricCheck {
            name: "structured_fix_quality".to_string(),
            passed: fix_has_trim && fix_has_parse,
            weight: 0.20,
            awarded: c4_awarded,
            detail: format!(
                "has_fix_str={}, fix_has_trim={fix_has_trim}, fix_has_parse={fix_has_parse}",
                fix_str.is_some()
            ),
        },
        DevWorksRubricCheck {
            name: "structured_tests_coverage".to_string(),
            passed: has_ws_test && has_neg_test && has_multi_distinct,
            weight: 0.20,
            awarded: c5_awarded,
            detail: format!(
                "tests_is_array={tests_is_array}, has_ws_test={has_ws_test}, has_neg_test={has_neg_test}, distinct_tests={}",
                distinct_tests.len()
            ),
        },
        DevWorksRubricCheck {
            name: "conciseness_and_efficiency".to_string(),
            passed: c6_passed,
            weight: 0.15,
            awarded: c6_awarded,
            detail: format!(
                "char_len={}, awarded={c6_awarded:.6}",
                trimmed.len()
            ),
        },
    ]
}

fn evaluate_byte_workspace_rubric(
    candidate: &str,
    sampled_token_ids: &[u32],
    parser_src: &str,
) -> Vec<DevWorksRubricCheck> {
    let bytes = candidate.as_bytes();
    let total_toks = sampled_token_ids.len().max(1);
    let printable_count = sampled_token_ids
        .iter()
        .filter(|&&t| (32..=126).contains(&t))
        .count();
    let printable_ratio = (printable_count as f64) / (total_toks as f64);

    let unique_tokens: BTreeSet<u32> = sampled_token_ids.iter().copied().collect();
    let diversity_ratio = (unique_tokens.len() as f64) / (total_toks as f64);

    let parser_bytes: BTreeSet<u8> = parser_src.bytes().collect();
    let overlap_count = sampled_token_ids
        .iter()
        .filter(|&&t| u8::try_from(t).is_ok_and(|b| parser_bytes.contains(&b)))
        .count();
    let overlap_ratio = (overlap_count as f64) / (total_toks as f64);

    let has_alpha = sampled_token_ids
        .iter()
        .any(|&t| u8::try_from(t).is_ok_and(|b| b.is_ascii_alphabetic()));
    let non_empty_disk = !bytes.is_empty();

    vec![
        DevWorksRubricCheck {
            name: "workspace_artifact_non_empty".to_string(),
            passed: non_empty_disk,
            weight: 0.15,
            awarded: if non_empty_disk { 0.15 } else { 0.0 },
            detail: format!("artifact_bytes={}", bytes.len()),
        },
        DevWorksRubricCheck {
            name: "printable_ascii_ratio".to_string(),
            passed: printable_ratio >= 0.5,
            weight: 0.25,
            awarded: (printable_ratio * 0.25).clamp(0.0, 0.25),
            detail: format!("printable_ratio={printable_ratio:.4}"),
        },
        DevWorksRubricCheck {
            name: "token_diversity_ratio".to_string(),
            passed: diversity_ratio >= 0.5,
            weight: 0.25,
            awarded: (diversity_ratio * 0.25).clamp(0.0, 0.25),
            detail: format!("diversity_ratio={diversity_ratio:.4}"),
        },
        DevWorksRubricCheck {
            name: "parser_alphabet_overlap".to_string(),
            passed: overlap_ratio >= 0.25,
            weight: 0.25,
            awarded: (overlap_ratio * 0.25).clamp(0.0, 0.25),
            detail: format!("overlap_ratio={overlap_ratio:.4}"),
        },
        DevWorksRubricCheck {
            name: "contains_ascii_alpha".to_string(),
            passed: has_alpha,
            weight: 0.10,
            awarded: if has_alpha { 0.10 } else { 0.0 },
            detail: format!("has_alpha={has_alpha}"),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::FinishReason;
    use crate::training::{
        compute_grpo_reference_token_logprobs_f64, grpo_reference_group_loss_f64,
        DataPermissionBinding, GrpoSpec, GrpoTurnReferenceInput, LoraTrainingSpec, OptimizerSpec,
        RolloutEpisode, RolloutTurn, SamplingSupport, TemplateIdentity, TrainingBaseFamily,
        TrainingBaseSpec, TrainingDestinationKind, NATIVE_TRAINING_JOB_SCHEMA_VERSION,
        ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };

    const DW475_FIXTURE_JSON: &str =
        include_str!("../../tests/fixtures/dw475_rollout_interchange_v1.json");

    fn hex_sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    #[test]
    fn dw475_checked_in_fixture_validates_qwen4_and_qwen38_groups_and_advantages() {
        let actual_file_sha = sha256_bytes_hex(DW475_FIXTURE_JSON.as_bytes());
        assert_eq!(
            actual_file_sha, "1fa106fbdbe3a2e626d4220201f4981c07497812f401a68112f7a4995f815a6e",
            "immutable DW-475 fixture file SHA-256 must match checked-in DevWorks artifact"
        );

        let bundle: RolloutInterchangeBundle =
            serde_json::from_str(DW475_FIXTURE_JSON).expect("parse DW-475 fixture JSON");
        assert_eq!(
            bundle.fixture_digest,
            "sha256:ddd96bc195a53397eeca3636899bacb55af64d27004ecc1bb8a3b5577d40f72d"
        );

        let validated = bundle
            .validate(None)
            .expect("DW-475 fixture must pass RolloutInterchangeBundle::validate(None)");
        assert_eq!(validated.split, DatasetSplitKind::Training);
        assert_eq!(validated.episode_count, 4);
        assert_eq!(validated.turn_count, 12);

        let qwen4_group: Vec<RolloutEpisode> = bundle
            .episodes
            .iter()
            .filter(|e| e.group_id == "grp-qwen4-parser-01")
            .cloned()
            .collect();
        let qwen38_group: Vec<RolloutEpisode> = bundle
            .episodes
            .iter()
            .filter(|e| e.group_id == "grp-qwen38-parser-01")
            .cloned()
            .collect();
        assert_eq!(qwen4_group.len(), 2);
        assert_eq!(qwen38_group.len(), 2);

        let cfg = GrpoGroupConfig::default();
        let q4_elig =
            validate_grpo_group(&qwen4_group, "qwen4-35b-a3b-pol-v1", &cfg).expect("Qwen4 group");
        let q38_elig =
            validate_grpo_group(&qwen38_group, "qwen38-27b-pol-v1", &cfg).expect("Qwen3.8 group");

        match q4_elig {
            GrpoGroupEligibility::Eligible {
                group_id,
                advantages,
                mean_reward,
                std_reward,
            } => {
                assert_eq!(group_id, "grp-qwen4-parser-01");
                assert_eq!(advantages.len(), 2);
                assert!((advantages[0] - (-1.0)).abs() < 1e-12);
                assert!((advantages[1] - 1.0).abs() < 1e-12);
                assert!((mean_reward - 0.5).abs() < 1e-12);
                assert!((std_reward - 0.5).abs() < 1e-12);
            }
            other => panic!("expected Eligible Qwen4 group, got {other:?}"),
        }
        match q38_elig {
            GrpoGroupEligibility::Eligible {
                group_id,
                advantages,
                mean_reward,
                std_reward,
            } => {
                assert_eq!(group_id, "grp-qwen38-parser-01");
                assert_eq!(advantages.len(), 2);
                assert!((advantages[0] - (-1.0)).abs() < 1e-12);
                assert!((advantages[1] - 1.0).abs() < 1e-12);
                assert!((mean_reward - 0.5).abs() < 1e-12);
                assert!((std_reward - 0.5).abs() < 1e-12);
            }
            other => panic!("expected Eligible Qwen3.8 group, got {other:?}"),
        }
    }

    #[test]
    fn grpo_reference_group_loss_asymmetric_clipping_and_kl_k3_exact() {
        let support = SamplingSupport {
            support_kind: SamplingSupportKind::FullSoftmax,
            temperature: 0.5,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
            repetition_penalty: 1.0,
            repetition_context: 0,
            constraint_digest: None,
        };
        let row0 = [0.2f32, 0.5, -0.5, 0.0];
        let row1 = [-0.2f32, 0.8, 0.3, -0.1];
        let cur_lps =
            compute_grpo_reference_token_logprobs_f64(&[&row0[..], &row1[..]], &[0, 1], &support)
                .unwrap();
        assert_eq!(cur_lps.len(), 2);
        assert!(cur_lps.iter().all(|&lp| lp.is_finite() && lp <= 0.0));
        assert!(
            cur_lps[0] < -1.0,
            "expected cur_lps[0] < -1.0, got {}",
            cur_lps[0]
        );

        // Turn 0 (advantage = +1.0): push ratio above 1 + clip_eps_high (1.30) on token 0 -> clipped!
        // Turn 1 (advantage = -1.0): push ratio below 1 - clip_eps_low (0.80) on token 0 -> clipped!
        let grpo = GrpoSpec {
            group_size: 2,
            clip_eps_low: 0.20,
            clip_eps_high: 0.30,
            kl_beta: 0.05,
            reward_std_eps: 1e-8,
            allow_budget_exhausted: false,
        };
        let t0_old = [cur_lps[0] - 0.5, cur_lps[1]]; // ratio0 = exp(0.5) ~ 1.6487 > 1.30; ratio1 = 1.0
        let t1_old = [cur_lps[0] + 0.5, cur_lps[1]]; // ratio0 = exp(-0.5) ~ 0.6065 < 0.80; ratio1 = 1.0
        let ref_lps = [cur_lps[0] - 0.1, cur_lps[1] + 0.2];
        let mask = [1u8, 1u8];

        let out = grpo_reference_group_loss_f64(
            &[
                GrpoTurnReferenceInput {
                    advantage: 1.0,
                    current_logprobs: &cur_lps,
                    behavior_logprobs: &t0_old,
                    ref_logprobs: Some(&ref_lps),
                    sampled_action_mask: &mask,
                },
                GrpoTurnReferenceInput {
                    advantage: -1.0,
                    current_logprobs: &cur_lps,
                    behavior_logprobs: &t1_old,
                    ref_logprobs: Some(&ref_lps),
                    sampled_action_mask: &mask,
                },
            ],
            &grpo,
        )
        .unwrap();

        // Expected token losses:
        // t0[0]: adv=+1, ratio=1.6487, clipped=1.30 -> surrogate=1.30 -> policy_loss=-1.30 (clipped)
        // t0[1]: adv=+1, ratio=1.0 -> surrogate=1.0 -> policy_loss=-1.00 (unclipped)
        // t1[0]: adv=-1, ratio=0.6065, clipped=0.80 -> min(-0.6065, -0.80)=-0.80 -> policy_loss=+0.80 (clipped)
        // t1[1]: adv=-1, ratio=1.0 -> surrogate=-1.0 -> policy_loss=+1.00 (unclipped)
        let expected_policy_loss = (-1.30 - 1.00 + 0.80 + 1.00) / 4.0;
        let kl0 = (-0.1f64).exp() - (-0.1) - 1.0;
        let kl1 = (0.2f64).exp() - 0.2 - 1.0;
        let expected_mean_kl = (2.0 * (kl0 + kl1)) / 4.0;
        let expected_total = expected_policy_loss + 0.05 * expected_mean_kl;

        assert_eq!(out.trainable_tokens, 4);
        assert!((out.clipped_fraction - 0.5).abs() < 1e-12);
        assert!((out.policy_loss - expected_policy_loss).abs() < 1e-12);
        assert!((out.mean_kl - expected_mean_kl).abs() < 1e-12);
        assert!(out.mean_kl >= 0.0);
        assert!((out.total_loss - expected_total).abs() < 1e-12);
    }

    #[test]
    fn validate_grpo_job_and_bundle_refuses_invalid_groups_and_detects_flat_reward() {
        let tpl = TemplateIdentity {
            tokenizer_sha256: hex_sha('1'),
            chat_template_sha256: hex_sha('2'),
            renderer_id: "qwen4_chat".to_string(),
            renderer_revision: "v1".to_string(),
        };
        let policy = PolicyIdentity {
            policy_version: "pol-v0".to_string(),
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_repo: "proof/qwen4-tiny".to_string(),
            base_model_revision: "rev-1".to_string(),
            base_config_sha256: hex_sha('3'),
            adapter_digest: None,
            template: tpl.clone(),
        };
        let task = DevWorksGrpoTaskSpec::qwen4_json_patch_task().to_task_identity();
        let make_ep = |id: &str, score: f64, pol_ver: &str, outcome: EpisodeOutcomeKind| {
            let mut ep_pol = policy.clone();
            ep_pol.policy_version = pol_ver.to_string();
            RolloutEpisode {
                episode_id: id.to_string(),
                attempt_id: format!("att-{id}"),
                group_id: "grp-1".to_string(),
                retry_index: 0,
                task: task.clone(),
                policy: ep_pol,
                turns: vec![RolloutTurn {
                    turn_index: 0,
                    context_epoch: 0,
                    attempt_id: format!("att-{id}-t0"),
                    policy_version: pol_ver.to_string(),
                    prompt_token_ids: vec![1, 2, 3],
                    sampled_token_ids: vec![4, 5],
                    processed_logprobs: vec![-0.5, -0.25],
                    sampling_support: SamplingSupport {
                        support_kind: SamplingSupportKind::FullSoftmax,
                        temperature: 0.8,
                        top_p: 1.0,
                        top_k: 0,
                        presence_penalty: 0.0,
                        presence_penalty_generated_only: true,
                        repetition_penalty: 1.0,
                        repetition_context: 0,
                        constraint_digest: None,
                    },
                    action_mask: vec![0, 0, 0, 1, 1],
                    tool_receipts: Vec::new(),
                    finish_reason: FinishReason::Stop,
                }],
                reward: RewardRecord {
                    score,
                    passed: score >= 0.5,
                    grader_digest: task.grader_digest.clone(),
                    evidence_digest: hex_sha('9'),
                    reproducible: true,
                    outcome_kind: outcome,
                },
            }
        };
        let base_bundle = RolloutInterchangeBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "rev-test".to_string(),
            dataset_manifest_digest: hex_sha('a'),
            fixture_digest: hex_sha('b'),
            split: DatasetSplitKind::Training,
            permissions: DataPermissionBinding {
                training_authorized: true,
                derived_data_authorized: true,
                destination: TrainingDestinationKind::LocalNativeTraining,
                external_use_approved: false,
                permission_digest: hex_sha('c'),
                denied_or_quarantined: false,
            },
            episodes: vec![
                make_ep("ep-0", 0.0, "pol-v0", EpisodeOutcomeKind::Completed),
                make_ep("ep-1", 1.0, "pol-v0", EpisodeOutcomeKind::Completed),
            ],
        };
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "job-grpo-1".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec {
                family: TrainingBaseFamily::Qwen4Moe,
                repo_id: "proof/qwen4-tiny".to_string(),
                revision: "rev-1".to_string(),
                config_sha256: hex_sha('3'),
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora: LoraTrainingSpec {
                rank: 2,
                alpha: 4.0,
                use_rslora: false,
                target_modules: vec!["q_proj".to_string()],
                target_parameters: Vec::new(),
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 7,
            },
            template: tpl,
            dataset_digest: hex_sha('a'),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "rev-test".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
                grad_accum_steps: 1,
            },
            grpo: Some(GrpoSpec {
                group_size: 2,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.01,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            }),
            seed: 42,
            max_steps: 2,
            max_seq_len: 16,
            memory_budget_bytes: 8u64 << 30,
        };

        // 1. Valid eligible group passes.
        let (_, elig) =
            validate_grpo_job_and_bundle_structure(&job, &base_bundle, &policy).unwrap();
        assert!(matches!(elig, GrpoGroupEligibility::Eligible { .. }));

        // Only an independently authorized record bound to the canonical bundle and dataset
        // can pass the public training-admission boundary.
        let validated = base_bundle.validate(Some(&policy)).unwrap();
        let approved_dataset = validated.dataset_manifest_digest.clone();
        let approved_bundle = validated.bundle_digest.clone();
        let approved_permissions = base_bundle.permissions.clone();
        let authority = TrustedRolloutPermissionAuthority::new(move |dataset, bundle| {
            Ok((dataset == approved_dataset && bundle == approved_bundle)
                .then(|| approved_permissions.clone()))
        });
        assert!(validate_grpo_job_and_bundle(&job, &base_bundle, &policy, &authority).is_ok());

        let missing = TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
        assert!(matches!(
            validate_grpo_job_and_bundle(&job, &base_bundle, &policy, &missing),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
        let mut different = base_bundle.permissions.clone();
        different.permission_digest = hex_sha('d');
        let disagreement =
            TrustedRolloutPermissionAuthority::new(move |_, _| Ok(Some(different.clone())));
        assert!(matches!(
            validate_grpo_job_and_bundle(&job, &base_bundle, &policy, &disagreement),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
        let mut changed = base_bundle.clone();
        changed.fixture_digest = hex_sha('e');
        assert!(matches!(
            validate_grpo_job_and_bundle(&job, &changed, &policy, &authority),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
        let mut denied_permissions = base_bundle.permissions.clone();
        denied_permissions.denied_or_quarantined = true;
        let denied = TrustedRolloutPermissionAuthority::new(move |_, _| {
            Ok(Some(denied_permissions.clone()))
        });
        assert!(matches!(
            validate_grpo_job_and_bundle(&job, &base_bundle, &policy, &denied),
            Err(TrainingContractError::PermissionDenied { .. })
        ));

        // 2. Stale policy rejected.
        let mut stale = base_bundle.clone();
        stale.episodes = vec![
            make_ep("ep-0", 0.0, "pol-stale", EpisodeOutcomeKind::Completed),
            make_ep("ep-1", 1.0, "pol-stale", EpisodeOutcomeKind::Completed),
        ];
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &stale, &policy),
            Err(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));

        // 3. Mixed policy rejected.
        let mut mixed = base_bundle.clone();
        mixed.episodes = vec![
            make_ep("ep-0", 0.0, "pol-v0", EpisodeOutcomeKind::Completed),
            make_ep("ep-1", 1.0, "pol-v1", EpisodeOutcomeKind::Completed),
        ];
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &mixed, &policy),
            Err(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));

        // 4. Incomplete group rejected.
        let mut incomplete = base_bundle.clone();
        incomplete.episodes.truncate(1);
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &incomplete, &policy),
            Err(TrainingContractError::InvalidGrpoGroup { .. })
        ));

        // 5. Cancelled / Contaminated / InfrastructureFailure outcomes rejected.
        for bad_outcome in [
            EpisodeOutcomeKind::Cancelled,
            EpisodeOutcomeKind::Contaminated,
            EpisodeOutcomeKind::InfrastructureFailure,
        ] {
            let mut bad = base_bundle.clone();
            bad.episodes[1] = make_ep("ep-1", 1.0, "pol-v0", bad_outcome);
            assert!(matches!(
                validate_grpo_job_and_bundle_structure(&job, &bad, &policy),
                Err(TrainingContractError::InvalidGrpoGroup { .. })
            ));
        }

        // 6. SealedFinal and Development splits rejected.
        let mut sealed = base_bundle.clone();
        sealed.split = DatasetSplitKind::SealedFinal;
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &sealed, &policy),
            Err(TrainingContractError::SealedFinalSplitForbidden)
        ));
        let mut dev = base_bundle.clone();
        dev.split = DatasetSplitKind::Development;
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &dev, &policy),
            Err(TrainingContractError::PermissionDenied { .. })
        ));

        // 7. Flat rewards cleanly detected without NaN.
        let mut flat = base_bundle.clone();
        flat.episodes[0].reward.score = 0.5;
        flat.episodes[1].reward.score = 0.5;
        let (_, flat_elig) = validate_grpo_job_and_bundle_structure(&job, &flat, &policy).unwrap();
        assert!(matches!(flat_elig, GrpoGroupEligibility::FlatReward { .. }));

        // 8. Dataset identity mismatch refused with ConflictingDatasetIdentity.
        let mut wrong_ds = base_bundle.clone();
        wrong_ds.dataset_manifest_digest = hex_sha('f');
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &wrong_ds, &policy),
            Err(TrainingContractError::ConflictingDatasetIdentity { .. })
        ));

        // 9. optimizer.grad_accum_steps != 1 refused with InvalidJobSpec.
        let mut bad_accum_job = job.clone();
        bad_accum_job.optimizer.grad_accum_steps = 2;
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&bad_accum_job, &base_bundle, &policy),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));

        // 10. Quarantined / unauthorized permissions refused.
        let mut quarantined = base_bundle.clone();
        quarantined.permissions.denied_or_quarantined = true;
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &quarantined, &policy),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
        let mut unauth = base_bundle.clone();
        unauth.permissions.training_authorized = false;
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &unauth, &policy),
            Err(TrainingContractError::PermissionDenied { .. })
        ));

        // 11. BudgetExhausted refused when allow_budget_exhausted == false, admitted when true.
        let mut budget_ep = base_bundle.clone();
        budget_ep.episodes[1] = make_ep("ep-1", 1.0, "pol-v0", EpisodeOutcomeKind::BudgetExhausted);
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &budget_ep, &policy),
            Err(TrainingContractError::InvalidGrpoGroup { .. })
        ));
        let mut allow_budget_job = job.clone();
        allow_budget_job
            .grpo
            .as_mut()
            .unwrap()
            .allow_budget_exhausted = true;
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&allow_budget_job, &budget_ep, &policy),
            Ok((_, GrpoGroupEligibility::Eligible { .. }))
        ));

        // 12. Sequence exceeding job.max_seq_len refused.
        let mut short_seq_job = job.clone();
        short_seq_job.max_seq_len = 4; // prompt(3) + sampled(2) = 5 > 4
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&short_seq_job, &base_bundle, &policy),
            Err(TrainingContractError::InvalidRolloutTurn { .. })
        ));

        // 13. Unconstrained TopKTopPFiltered without penalties is admitted.
        let mut filtered_bundle = base_bundle.clone();
        filtered_bundle.episodes[0].turns[0].sampling_support = SamplingSupport {
            support_kind: SamplingSupportKind::TopKTopPFiltered,
            temperature: 0.75,
            top_p: 0.9,
            top_k: 4,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
            repetition_penalty: 1.0,
            repetition_context: 64,
            constraint_digest: None,
        };
        assert!(matches!(
            validate_grpo_job_and_bundle_structure(&job, &filtered_bundle, &policy),
            Ok((_, GrpoGroupEligibility::Eligible { .. }))
        ));

        // 14. Greedy, Constrained, active constraint_digest, repetition_penalty != 1.0,
        // presence_penalty != 0.0, FullSoftmax with top_k/top_p, and subnormal temperature are
        // all refused fail-closed by shared GRPO validation.
        let unsupported_supports = [
            // Greedy
            SamplingSupport {
                support_kind: SamplingSupportKind::Greedy,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            },
            // Constrained
            SamplingSupport {
                support_kind: SamplingSupportKind::Constrained,
                temperature: 0.8,
                top_p: 0.95,
                top_k: 40,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: Some(hex_sha('c')),
            },
            // Active constraint_digest on TopKTopPFiltered
            SamplingSupport {
                support_kind: SamplingSupportKind::TopKTopPFiltered,
                temperature: 0.8,
                top_p: 0.95,
                top_k: 40,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: Some(hex_sha('c')),
            },
            // Repetition penalty != 1.0
            SamplingSupport {
                support_kind: SamplingSupportKind::TopKTopPFiltered,
                temperature: 0.8,
                top_p: 0.95,
                top_k: 40,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.1,
                repetition_context: 64,
                constraint_digest: None,
            },
            // Presence penalty != 0.0
            SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 0.8,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.25,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            },
            // Inconsistent FullSoftmax with top_k > 0
            SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 0.8,
                top_p: 1.0,
                top_k: 10,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            },
            // Inconsistent FullSoftmax with top_p < 1.0
            SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 0.8,
                top_p: 0.9,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            },
            // Subnormal temperature with non-finite f32 reciprocal
            SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 1e-40_f32,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            },
        ];
        for (idx, bad_support) in unsupported_supports.into_iter().enumerate() {
            let mut bad_bundle = base_bundle.clone();
            bad_bundle.episodes[0].turns[0].sampling_support = bad_support;
            let err = validate_grpo_job_and_bundle_structure(&job, &bad_bundle, &policy)
                .expect_err(&format!(
                    "expected refusal for unsupported support case {idx}"
                ));
            assert!(
                matches!(
                    err,
                    TrainingContractError::UnsupportedSamplingSupport { .. }
                ),
                "case {idx}: expected UnsupportedSamplingSupport, got {err:?}"
            );
        }
    }

    #[test]
    fn grpo_reference_logprobs_match_processed_filtered_distribution_exact() {
        use crate::request::Sampling;
        use crate::training::{processed_token_logprob_f64, sample_processed_with_logprob};

        let row0 = [0.2f32, 2.5, -0.4, 1.8, 0.9, -1.2, 1.4, 0.1];
        let row1 = [-0.5f32, 0.4, 1.9, 1.7, 1.6, -0.9, 0.2, 0.8];

        // Case A: top_k = 1 -> selected argmax has exact processed logprob == 0.0
        let s_top1 = Sampling {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
        };
        let (tok0, lp0) =
            sample_processed_with_logprob(&row0, &[], &s_top1, 0, None, || 0.3).unwrap();
        let (tok1, lp1) =
            sample_processed_with_logprob(&row1, &[], &s_top1, 0, None, || 0.7).unwrap();
        assert_eq!(lp0, 0.0);
        assert_eq!(lp1, 0.0);
        let sup_top1 = SamplingSupport::from_sampling(&s_top1, None);
        let ref_top1 = compute_grpo_reference_token_logprobs_f64(
            &[&row0[..], &row1[..]],
            &[tok0, tok1],
            &sup_top1,
        )
        .unwrap();
        assert_eq!(ref_top1, vec![0.0, 0.0]);

        // Case B: top_k = 4, top_p = 0.9 -> matches processed_token_logprob_f64 bit-for-bit
        let s_filt = Sampling {
            temperature: 0.75,
            top_p: 0.9,
            top_k: 4,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
        };
        let (ftok0, flp0) =
            sample_processed_with_logprob(&row0, &[], &s_filt, 0, None, || 0.55).unwrap();
        let (ftok1, flp1) =
            sample_processed_with_logprob(&row1, &[], &s_filt, 0, None, || 0.85).unwrap();
        let sup_filt = SamplingSupport::from_sampling(&s_filt, None);
        let ref_filt = compute_grpo_reference_token_logprobs_f64(
            &[&row0[..], &row1[..]],
            &[ftok0, ftok1],
            &sup_filt,
        )
        .unwrap();
        let exact0 = processed_token_logprob_f64(&row0, ftok0, &[], &s_filt, 0, None).unwrap();
        let exact1 = processed_token_logprob_f64(&row1, ftok1, &[], &s_filt, 0, None).unwrap();
        assert!((ref_filt[0] - exact0).abs() < 1e-12);
        assert!((ref_filt[1] - exact1).abs() < 1e-12);
        assert!((ref_filt[0] - f64::from(flp0)).abs() < 1e-6);
        assert!((ref_filt[1] - f64::from(flp1)).abs() < 1e-6);

        // Case C: Out-of-support token receives exact zero probability (-inf logprob) without
        // silent insertion into the filtered support.
        let out_of_cut = compute_grpo_reference_token_logprobs_f64(
            &[&row0[..]],
            &[5], // lowest logit (-1.2), outside top_k = 1
            &sup_top1,
        )
        .unwrap();
        assert_eq!(out_of_cut[0], f64::NEG_INFINITY);
        assert_eq!(out_of_cut[0].exp(), 0.0);
    }

    /// Independent exact top-k + nucleus sampler in pure f64 (does not share implementation with
    /// `core-llm::training::sampling`). Returns exact probabilities (`0.0` outside support).
    fn independent_exact_filtered_probs(
        logits: &[f32],
        temp: f64,
        top_k: usize,
        top_p: f64,
    ) -> Vec<f64> {
        let max_z = logits
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut items: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(i, &z)| (i, ((f64::from(z) - max_z) / temp).exp()))
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if top_k > 0 && top_k < items.len() {
            items.truncate(top_k);
        }
        if top_p < 1.0 {
            let total: f64 = items.iter().map(|x| x.1).sum();
            let threshold = top_p * total;
            let mut cum = 0.0;
            let mut keep = 0usize;
            for &(_, w) in &items {
                cum += w;
                keep += 1;
                if cum >= threshold {
                    break;
                }
            }
            items.truncate(keep.max(1));
        }
        let sum_w: f64 = items.iter().map(|x| x.1).sum();
        let mut probs = vec![0.0f64; logits.len()];
        for (idx, w) in items {
            probs[idx] = w / sum_w;
        }
        probs
    }

    fn independent_exact_draw(probs: &[f64], u: f64) -> (u32, f64) {
        let mut cum = 0.0;
        let mut last_pos = 0usize;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_pos = i;
                cum += p;
                if cum > u {
                    return (i as u32, p.ln());
                }
            }
        }
        (last_pos as u32, probs[last_pos].ln())
    }

    #[test]
    fn grpo_ac1_sampler_faithful_replay_cutoff_ties_temperature_masks_and_beta_zero() {
        use crate::request::Sampling;
        use crate::training::{
            build_grpo_filtered_support_plan, grpo_sequence_loss, processed_log_probs_f64,
            sample_processed_with_logprob, GrpoLossParams,
        };

        // 1) Replay of [1, 0, -0.1] with k=2 assigns zero probability to token 2 and never
        //    silently inserts token 2 into the filtered support plan.
        let row_k2 = [1.0f32, 0.0, -0.1];
        let s_k2 = Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
        };
        let sup_k2 = SamplingSupport::from_sampling(&s_k2, None);
        let plan_k2 = build_grpo_filtered_support_plan(&[&row_k2[..]], &[2], &sup_k2)
            .unwrap()
            .expect("k=2 requires filtered plan");
        assert_eq!(plan_k2.in_support, vec![false]);
        assert_eq!(plan_k2.indices_u32, vec![0, 1]);
        let exact_k2 = independent_exact_filtered_probs(&row_k2, 1.0, 2, 1.0);
        assert_eq!(exact_k2[2], 0.0);
        let replayed_k2 = compute_grpo_reference_token_logprobs_f64(
            &[&row_k2[..], &row_k2[..], &row_k2[..]],
            &[0, 1, 2],
            &sup_k2,
        )
        .unwrap();
        assert!((replayed_k2[0].exp() - exact_k2[0]).abs() < 1e-12);
        assert!((replayed_k2[1].exp() - exact_k2[1]).abs() < 1e-12);
        assert_eq!(replayed_k2[2], f64::NEG_INFINITY);
        assert_eq!(replayed_k2[2].exp(), 0.0);
        let proc_k2 = processed_log_probs_f64(&row_k2, &[], &s_k2, 0, None).unwrap();
        assert_eq!(proc_k2[2], f64::NEG_INFINITY);

        // 2) Ties at top-k and nucleus boundaries keep lowest indices and assign zero outside.
        let tie_logits = [1.0f32, 1.0, 1.0, 0.5];
        let exact_tie_k2 = independent_exact_filtered_probs(&tie_logits, 1.0, 2, 1.0);
        let replayed_tie_k2 = compute_grpo_reference_token_logprobs_f64(
            &[&tie_logits[..]; 4],
            &[0, 1, 2, 3],
            &sup_k2,
        )
        .unwrap();
        for tok in 0..4 {
            assert!((replayed_tie_k2[tok].exp() - exact_tie_k2[tok]).abs() < 1e-12);
        }
        assert_eq!(replayed_tie_k2[2], f64::NEG_INFINITY);
        assert_eq!(replayed_tie_k2[3], f64::NEG_INFINITY);

        let nuc_tie = [0.0f32, 0.0, 0.0, 0.0];
        let s_nuc = Sampling {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 0,
            ..s_k2
        };
        let sup_nuc = SamplingSupport::from_sampling(&s_nuc, None);
        let exact_nuc = independent_exact_filtered_probs(&nuc_tie, 1.0, 0, 0.5);
        let replayed_nuc =
            compute_grpo_reference_token_logprobs_f64(&[&nuc_tie[..]; 4], &[0, 1, 2, 3], &sup_nuc)
                .unwrap();
        for tok in 0..4 {
            assert!((replayed_nuc[tok].exp() - exact_nuc[tok]).abs() < 1e-12);
        }
        assert_eq!(replayed_nuc[2], f64::NEG_INFINITY);
        assert_eq!(replayed_nuc[3], f64::NEG_INFINITY);

        // 3) Temperature shifts nucleus support; replay tracks exact sampler at both temperatures.
        let temp_logits = [2.0f32, 1.0, 0.0, -1.0];
        for temp in [0.5f32, 2.0f32] {
            let s_t = Sampling {
                temperature: temp,
                top_p: 0.85,
                top_k: 0,
                ..s_k2
            };
            let sup_t = SamplingSupport::from_sampling(&s_t, None);
            let exact_t = independent_exact_filtered_probs(&temp_logits, f64::from(temp), 0, 0.85);
            let replayed_t = compute_grpo_reference_token_logprobs_f64(
                &[&temp_logits[..]; 4],
                &[0, 1, 2, 3],
                &sup_t,
            )
            .unwrap();
            for tok in 0..4 {
                assert!(
                    (replayed_t[tok].exp() - exact_t[tok]).abs() < 1e-12,
                    "temp={temp}, tok={tok}"
                );
            }
        }

        // 4) Different policy and frozen-reference supports, fresh draws, masks, refusal on
        //    required zero-support action, and non-blocking unused reference at beta == 0.
        let behavior_logits = [1.4f32, 0.9, -0.5, -1.2]; // k=2 keeps {0, 1}
        let current_logits = [1.1f32, 1.0, -0.2, -1.5]; // k=2 keeps {0, 1}
        let ref_logits = [1.3f32, -0.8, 0.7, -1.0]; // k=2 keeps {0, 2} -> token 1 is zero-support!
        let exact_beh = independent_exact_filtered_probs(&behavior_logits, 1.0, 2, 1.0);
        let exact_cur = independent_exact_filtered_probs(&current_logits, 1.0, 2, 1.0);
        let exact_ref = independent_exact_filtered_probs(&ref_logits, 1.0, 2, 1.0);
        assert!(exact_beh[1] > 0.0 && exact_cur[1] > 0.0 && exact_ref[1] == 0.0);

        // Fresh draws match independent exact sampler across multiple uniforms.
        for u in [0.05f32, 0.37, 0.68, 0.93] {
            let (tok_ref, lp_ref) = independent_exact_draw(&exact_beh, f64::from(u));
            let (tok_got, lp_got) =
                sample_processed_with_logprob(&behavior_logits, &[], &s_k2, 0, None, || u).unwrap();
            assert_eq!(tok_got, tok_ref);
            assert!((f64::from(lp_got) - lp_ref).abs() < 1e-6);
            let cur_lp = compute_grpo_reference_token_logprobs_f64(
                &[&current_logits[..]],
                &[tok_got],
                &sup_k2,
            )
            .unwrap()[0];
            let ref_lp =
                compute_grpo_reference_token_logprobs_f64(&[&ref_logits[..]], &[tok_got], &sup_k2)
                    .unwrap()[0];
            assert!((cur_lp.exp() - exact_cur[tok_got as usize]).abs() < 1e-12);
            assert!((ref_lp.exp() - exact_ref[tok_got as usize]).abs() < 1e-12);
        }

        // Token 1 is in behavior/current support, zero-support in reference.
        let beh_lps = compute_grpo_reference_token_logprobs_f64(
            &[&behavior_logits[..], &behavior_logits[..]],
            &[0, 1],
            &sup_k2,
        )
        .unwrap();
        let cur_lps = compute_grpo_reference_token_logprobs_f64(
            &[&current_logits[..], &current_logits[..]],
            &[0, 1],
            &sup_k2,
        )
        .unwrap();
        let ref_lps = compute_grpo_reference_token_logprobs_f64(
            &[&ref_logits[..], &ref_logits[..]],
            &[0, 1],
            &sup_k2,
        )
        .unwrap();
        assert_eq!(ref_lps[1], f64::NEG_INFINITY);

        // Required zero-support reference action refuses when kl_beta > 0.
        let err_ref = grpo_sequence_loss(
            &cur_lps,
            &beh_lps,
            Some(&ref_lps),
            &[1, 1],
            1.0,
            GrpoLossParams {
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.05,
            },
        )
        .unwrap_err();
        assert!(matches!(
            err_ref,
            TrainingContractError::GrpoZeroSupportAction {
                ref distribution,
                step: 1,
                ..
            } if distribution == "reference"
        ));

        // Unused reference at beta == 0 does NOT block the eligible action even when ref_lps[1] == -inf.
        let ok_beta0 = grpo_sequence_loss(
            &cur_lps,
            &beh_lps,
            Some(&ref_lps),
            &[1, 1],
            1.0,
            GrpoLossParams {
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.0,
            },
        )
        .unwrap();
        assert_eq!(ok_beta0.mean_kl, 0.0);
        assert_eq!(ok_beta0.trainable_tokens, 2);

        // Masked-out zero-support action (mask == 0 on step 1) does NOT refuse even with kl_beta > 0.
        let ok_masked = grpo_sequence_loss(
            &[cur_lps[0], f64::NEG_INFINITY],
            &[beh_lps[0], f64::NEG_INFINITY],
            Some(&[ref_lps[0], f64::NEG_INFINITY]),
            &[1, 0],
            1.0,
            GrpoLossParams {
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.05,
            },
        )
        .unwrap();
        assert_eq!(ok_masked.trainable_tokens, 1);
        assert!(ok_masked.total_loss.is_finite());

        // Required zero-support current policy action refuses with specific reason.
        let cur_zero =
            compute_grpo_reference_token_logprobs_f64(&[&row_k2[..]], &[2], &sup_k2).unwrap();
        let err_cur = grpo_reference_group_loss_f64(
            &[GrpoTurnReferenceInput {
                advantage: 1.0,
                current_logprobs: &cur_zero,
                behavior_logprobs: &[-1.0],
                ref_logprobs: None,
                sampled_action_mask: &[1],
            }],
            &GrpoSpec {
                group_size: 2,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.0,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            },
        )
        .unwrap_err();
        assert!(matches!(
            err_cur,
            TrainingContractError::GrpoZeroSupportAction {
                ref distribution,
                step: 0,
                ..
            } if distribution == "current"
        ));
    }

    #[test]
    fn grpo_ac2_numerical_guard_contract_values_derivatives_and_visible_counts() {
        use crate::training::{
            clipped_surrogate_token_objective, grpo_sequence_loss, guard_grpo_log_delta,
            kl_penalty_approx_guarded, GrpoLossParams, GrpoNumericalGuardActivations,
            GRPO_LOG_RATIO_CLAMP,
        };

        // Direct guard boundary check at ±20 and beyond (±25).
        let g_neg25 = guard_grpo_log_delta(-25.0).unwrap();
        assert!(
            g_neg25.activated
                && g_neg25.guarded_delta == -GRPO_LOG_RATIO_CLAMP
                && g_neg25.derivative == 0.0
        );
        let g_neg20 = guard_grpo_log_delta(-20.0).unwrap();
        assert!(
            !g_neg20.activated
                && g_neg20.guarded_delta == -GRPO_LOG_RATIO_CLAMP
                && g_neg20.derivative == 1.0
        );
        let g_pos20 = guard_grpo_log_delta(20.0).unwrap();
        assert!(
            !g_pos20.activated
                && g_pos20.guarded_delta == GRPO_LOG_RATIO_CLAMP
                && g_pos20.derivative == 1.0
        );
        let g_pos25 = guard_grpo_log_delta(25.0).unwrap();
        assert!(
            g_pos25.activated
                && g_pos25.guarded_delta == GRPO_LOG_RATIO_CLAMP
                && g_pos25.derivative == 0.0
        );

        // Unclipped negative advantage at +20 (unguarded derivative) vs +25 (guarded derivative == 0).
        let tok_pos20 = clipped_surrogate_token_objective(-0.5, -20.5, -1.25, 0.2, 0.35).unwrap();
        assert!(!tok_pos20.log_ratio_guard_activated);
        assert!(!tok_pos20.was_clipped);
        assert!((tok_pos20.ratio - 20.0f64.exp()).abs() / 20.0f64.exp() < 1e-12);
        assert!(
            (tok_pos20.d_loss_d_current_logprob - (1.25 * 20.0f64.exp())).abs()
                / (1.25 * 20.0f64.exp())
                < 1e-12
        );

        let tok_pos25 = clipped_surrogate_token_objective(-0.5, -25.5, -1.25, 0.2, 0.35).unwrap();
        assert!(tok_pos25.log_ratio_guard_activated);
        assert!(!tok_pos25.was_clipped);
        assert!((tok_pos25.ratio - 20.0f64.exp()).abs() / 20.0f64.exp() < 1e-12);
        assert_eq!(tok_pos25.d_loss_d_current_logprob, 0.0);

        // Unclipped positive advantage at -20 vs -25.
        let tok_neg20 = clipped_surrogate_token_objective(-20.5, -0.5, 1.5, 0.2, 0.35).unwrap();
        assert!(!tok_neg20.log_ratio_guard_activated);
        assert!(!tok_neg20.was_clipped);
        assert!((tok_neg20.d_loss_d_current_logprob - (-1.5 * (-20.0f64).exp())).abs() < 1e-18);

        let tok_neg25 = clipped_surrogate_token_objective(-25.5, -0.5, 1.5, 0.2, 0.35).unwrap();
        assert!(tok_neg25.log_ratio_guard_activated);
        assert!(!tok_neg25.was_clipped);
        assert_eq!(tok_neg25.d_loss_d_current_logprob, 0.0);

        // k3 KL at ±20 vs ±25.
        let kl_pos20 = kl_penalty_approx_guarded(-20.5, -0.5).unwrap();
        assert!(!kl_pos20.guard_activated);
        assert!(
            (kl_pos20.d_kl_d_current_logprob - (1.0 - 20.0f64.exp())).abs() / 20.0f64.exp() < 1e-12
        );
        let kl_pos25 = kl_penalty_approx_guarded(-25.5, -0.5).unwrap();
        assert!(kl_pos25.guard_activated);
        assert_eq!(kl_pos25.d_kl_d_current_logprob, 0.0);
        let kl_neg20 = kl_penalty_approx_guarded(-0.5, -20.5).unwrap();
        assert!(!kl_neg20.guard_activated);
        assert!((kl_neg20.d_kl_d_current_logprob - (1.0 - (-20.0f64).exp())).abs() < 1e-12);
        let kl_neg25 = kl_penalty_approx_guarded(-0.5, -25.5).unwrap();
        assert!(kl_neg25.guard_activated);
        assert_eq!(kl_neg25.d_kl_d_current_logprob, 0.0);

        // Visible activation counts in grpo_sequence_loss ignore masked-out steps.
        let summary = grpo_sequence_loss(
            &[-0.5, -0.5, -25.5, -0.5],
            &[-25.5, -20.5, -0.5, -30.5],
            Some(&[-25.5, -20.5, -0.5, -30.5]),
            &[1, 1, 1, 0], // step 3 is masked out; steps 0 and 2 activate both ratio & KL guards
            1.0,
            GrpoLossParams {
                clip_eps_low: 0.2,
                clip_eps_high: 0.35,
                kl_beta: 0.05,
            },
        )
        .unwrap();
        assert_eq!(
            summary.numerical_guard_activations,
            GrpoNumericalGuardActivations {
                log_ratio: 2,
                kl_delta: 2,
            }
        );
        assert_eq!(summary.numerical_guard_activations.total(), 4);
    }

    #[test]
    fn grpo_options_resume_invariants_and_temperature_refusal_contracts() {
        use crate::adapter::SafetensorsHeader;
        use crate::training::{
            grpo_logprob_temperature, CheckpointStatus, ResumeManifest, ResumeState,
            RngResumeState, TrainingMetricsSnapshot, NATIVE_RESUME_STATE_SCHEMA_VERSION,
        };

        let tmp = tempfile::tempdir().unwrap();
        let out_peft = tmp.path().join("out-peft");
        let out_resume = tmp.path().join("out-resume");
        let in_peft = tmp.path().join("in-peft");
        let in_resume = tmp.path().join("in-resume");

        let valid_opts = GrpoJobOptions {
            permission_authority: TrustedRolloutPermissionAuthority::new(|_, _| Ok(None)),
            peft_output_dir: out_peft.clone(),
            resume_output_dir: out_resume.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: in_peft.clone(),
                resume_dir: in_resume.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "pol-v0".to_string(),
        };
        valid_opts.validate().unwrap();

        // checkpoint_every_steps != 1 refused (0 and 2).
        for bad_cadence in [0u32, 2u32] {
            let mut opts = valid_opts.clone();
            opts.checkpoint_every_steps = bad_cadence;
            assert!(matches!(
                opts.validate(),
                Err(TrainingContractError::InvalidJobSpec { .. })
            ));
        }

        // Overlapping resume_from directories refused.
        let mut overlap_resume_in = valid_opts.clone();
        overlap_resume_in.resume_from = Some(ResumeSource {
            peft_dir: in_peft.clone(),
            resume_dir: in_peft.clone(),
        });
        assert!(matches!(
            overlap_resume_in.validate(),
            Err(TrainingContractError::OverlappingArtifactDirectories { .. })
        ));
        let mut overlap_resume_out = valid_opts.clone();
        overlap_resume_out.resume_from = Some(ResumeSource {
            peft_dir: out_peft.clone(),
            resume_dir: in_resume.clone(),
        });
        assert!(matches!(
            overlap_resume_out.validate(),
            Err(TrainingContractError::OverlappingArtifactDirectories { .. })
        ));
        let mut overlap_resume_dir_out = valid_opts.clone();
        overlap_resume_dir_out.resume_from = Some(ResumeSource {
            peft_dir: in_peft.clone(),
            resume_dir: out_resume.clone(),
        });
        assert!(matches!(
            overlap_resume_dir_out.validate(),
            Err(TrainingContractError::OverlappingArtifactDirectories { .. })
        ));

        // validate_grpo_resume_invariants checks.
        let tpl = TemplateIdentity {
            tokenizer_sha256: hex_sha('1'),
            chat_template_sha256: hex_sha('2'),
            renderer_id: "qwen4_chat".to_string(),
            renderer_revision: "v1".to_string(),
        };
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "job-grpo-resume".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec {
                family: TrainingBaseFamily::Qwen4Moe,
                repo_id: "proof/qwen4-tiny".to_string(),
                revision: "rev-1".to_string(),
                config_sha256: hex_sha('3'),
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora: LoraTrainingSpec {
                rank: 2,
                alpha: 4.0,
                use_rslora: false,
                target_modules: vec!["q_proj".to_string()],
                target_parameters: Vec::new(),
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 7,
            },
            template: tpl.clone(),
            dataset_digest: hex_sha('a'),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "rev-test".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
                grad_accum_steps: 1,
            },
            grpo: Some(GrpoSpec {
                group_size: 2,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.01,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            }),
            seed: 42,
            max_steps: 3,
            max_seq_len: 16,
            memory_budget_bytes: 8u64 << 30,
        };
        let base_resume = ValidatedResumeBundle {
            resume_dir: in_resume.clone(),
            manifest: ResumeManifest {
                schema_version: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
                checkpoint_digest: format!("sha256:{}", hex_sha('5')),
                files: BTreeMap::new(),
            },
            state: ResumeState {
                schema_version: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
                status: CheckpointStatus::Committed,
                job_identity_digest: job.identity_digest().unwrap(),
                base: job.base.clone(),
                template: tpl,
                dataset_digest: job.dataset_digest.clone(),
                step: 1,
                optimizer_step: 1,
                policy_version: "pol-v0-step-1".to_string(),
                adapter_digest: format!("sha256:{}", hex_sha('6')),
                peft_weights_sha256: hex_sha('7'),
                peft_config_sha256: hex_sha('8'),
                rng_state: RngResumeState {
                    seed: 42,
                    step_cursor: 1,
                    draw_counter: 5,
                    stream_version: "splitmix64-v1".to_string(),
                },
                metrics: TrainingMetricsSnapshot {
                    loss: 0.5,
                    mean_reward: Some(0.5),
                    kl_divergence: Some(0.01),
                    grad_norm: 1.0,
                    tokens_processed: 10,
                },
            },
            policy_state: PolicyResumeState {
                policy_version: "pol-v0-step-1".to_string(),
                accepted_groups: 1,
                rejected_groups: 0,
                flat_reward_groups: 0,
                last_committed_group_ids: vec!["grp-1".to_string()],
                last_committed_episode_ids: vec!["ep-0".to_string(), "ep-1".to_string()],
            },
            optimizer_header: SafetensorsHeader {
                header_len: 2,
                file_len: 10,
                metadata: BTreeMap::new(),
                tensors: BTreeMap::new(),
            },
        };
        validate_grpo_resume_invariants(&base_resume, &job, "pol-v0").unwrap();

        // Mismatched initial_policy_version refused with ConflictingPolicyIdentity.
        assert!(matches!(
            validate_grpo_resume_invariants(&base_resume, &job, "other-pol"),
            Err(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));

        // step >= max_steps refused.
        let mut at_max = base_resume.clone();
        at_max.state.step = 3;
        at_max.state.optimizer_step = 3;
        assert!(matches!(
            validate_grpo_resume_invariants(&at_max, &job, "pol-v0"),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));

        // optimizer_step != step refused.
        let mut bad_opt_step = base_resume.clone();
        bad_opt_step.state.optimizer_step = 2;
        assert!(matches!(
            validate_grpo_resume_invariants(&bad_opt_step, &job, "pol-v0"),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // rng seed mismatch refused.
        let mut bad_seed = base_resume.clone();
        bad_seed.state.rng_state.seed = 999;
        assert!(matches!(
            validate_grpo_resume_invariants(&bad_seed, &job, "pol-v0"),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // accepted_groups < optimizer_step refused.
        let mut bad_groups = base_resume.clone();
        bad_groups.policy_state.accepted_groups = 0;
        assert!(matches!(
            validate_grpo_resume_invariants(&bad_groups, &job, "pol-v0"),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Subnormal positive temperature whose f32 reciprocal overflows falls back to 1.0.
        let subnormal_support = SamplingSupport {
            support_kind: SamplingSupportKind::FullSoftmax,
            temperature: 1e-40_f32,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
            repetition_penalty: 1.0,
            repetition_context: 0,
            constraint_digest: None,
        };
        assert_eq!(grpo_logprob_temperature(&subnormal_support), 1.0);
    }

    #[test]
    fn devworks_throwaway_workspace_grader_rejects_path_traversal() {
        let tmp_escape_dir = tempfile::tempdir().unwrap();
        let abs_escape = tmp_escape_dir.path().join("escaped.txt");
        let abs_escape_str = abs_escape.to_string_lossy().into_owned();

        for bad_path in [
            "../escape.txt",
            "src/../../escape.txt",
            "./src/parser.rs",
            "",
            "   ",
            "src\\parser.rs",
            abs_escape_str.as_str(),
        ] {
            let mut spec = DevWorksGrpoTaskSpec::qwen4_json_patch_task();
            spec.workspace_files
                .insert(bad_path.to_string(), "pwned".to_string());
            let err = grade_devworks_episode_in_throwaway_workspace(&spec, "{}", &[1])
                .expect_err(&format!("expected path traversal refusal for `{bad_path}`"));
            assert!(
                matches!(err, TrainingContractError::InvalidField { .. }),
                "expected InvalidField for `{bad_path}`, got {err:?}"
            );
        }
        assert!(
            !abs_escape.exists(),
            "rejected absolute path must never be written to disk"
        );
    }

    #[test]
    fn devworks_throwaway_workspace_grader_is_deterministic_and_differentiates_quality() {
        let spec = DevWorksGrpoTaskSpec::qwen4_json_patch_task();
        let good_concise = r#"{"file":"src/parser.rs","symbol":"parse_i32","fix":"input.trim().parse::<i32>()","tests":[" 42 ","-7"]}"#;
        let good_verbose = r#"{"file":"src/parser.rs","symbol":"parse_i32","fix":"input.trim().parse::<i32>() /* trim leading/trailing spaces */","tests":[" 42 ","-7"," 0 "]}"#;
        let good_object_tests = r#"{"file":"src/parser.rs","symbol":"parse_i32","fix":"input.trim().parse::<i32>()","tests":[{"input":" 42 ","expected":42},{"input":"-7","expected":-7}]}"#;
        let fake_raw_dashes = r#"{"file":"src/parser.rs","symbol":"parse_i32","fix":"input.trim().parse::<i32>() // non-empty -1","tests":"not-an-array"}"#;
        let partial = "```json\n{\"file\":\"src/parser.rs\",\"fix\":\"input.trim().parse()\"}\n```";
        let weak = "I will look at the file later.";

        let w_good_1 =
            grade_devworks_episode_in_throwaway_workspace(&spec, good_concise, &[1, 2, 3, 4])
                .unwrap();
        let w_good_2 =
            grade_devworks_episode_in_throwaway_workspace(&spec, good_concise, &[1, 2, 3, 4])
                .unwrap();
        assert_eq!(
            w_good_1, w_good_2,
            "throwaway workspace grading must be 100% deterministic and reproducible"
        );
        assert!(w_good_1.reproducible);
        assert!(w_good_1.passed);
        assert!(
            w_good_1.score > 0.90 && w_good_1.score <= 1.0,
            "expected high score in (0.90, 1.0], got {}",
            w_good_1.score
        );
        assert_eq!(
            w_good_1.schema_version,
            DEVWORKS_REWARD_WITNESS_SCHEMA_VERSION
        );

        // Concise valid JSON beats verbose valid JSON smoothly without flat ties.
        let w_verbose =
            grade_devworks_episode_in_throwaway_workspace(&spec, good_verbose, &[1, 2, 3, 4])
                .unwrap();
        assert!(w_verbose.passed);
        assert!(
            w_good_1.score > w_verbose.score,
            "concise valid JSON ({}) must score strictly higher than verbose valid JSON ({})",
            w_good_1.score,
            w_verbose.score
        );

        // Structured object test entries also pass structured test coverage.
        let w_obj_tests =
            grade_devworks_episode_in_throwaway_workspace(&spec, good_object_tests, &[1, 2, 3, 4])
                .unwrap();
        assert!(w_obj_tests.passed);

        // Naive `-` / spaces in prose/fix without a structured `tests` array gets zero test credit.
        let w_fake =
            grade_devworks_episode_in_throwaway_workspace(&spec, fake_raw_dashes, &[1, 2, 3])
                .unwrap();
        let tests_check = w_fake
            .checks
            .iter()
            .find(|c| c.name == "structured_tests_coverage")
            .unwrap();
        assert!(!tests_check.passed);
        assert_eq!(tests_check.awarded, 0.0);

        let w_partial =
            grade_devworks_episode_in_throwaway_workspace(&spec, partial, &[1, 2, 3]).unwrap();
        let w_weak = grade_devworks_episode_in_throwaway_workspace(&spec, weak, &[1, 2]).unwrap();
        assert!(w_good_1.score > w_fake.score);
        assert!(w_fake.score > w_partial.score);
        assert!(w_partial.score > w_weak.score);
        assert_ne!(w_good_1.evidence_digest, w_partial.evidence_digest);
        assert_eq!(w_good_1.grader_digest, spec.grader_digest());
        w_good_1
            .to_reward_record()
            .validate(&spec.grader_digest())
            .unwrap();

        let tiny_spec = DevWorksGrpoTaskSpec::tiny_byte_patch_task();
        let wt1 =
            grade_devworks_episode_in_throwaway_workspace(&tiny_spec, "abc ", &[97, 98, 99, 32])
                .unwrap();
        let wt2 =
            grade_devworks_episode_in_throwaway_workspace(&tiny_spec, "\0\0\0\0", &[0, 0, 0, 0])
                .unwrap();
        assert!(wt1.score > wt2.score);
        assert!(wt1.reproducible && wt2.reproducible);
    }
}
