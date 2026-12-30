//! GRPO group eligibility validation, flat-reward no-update detection, and pure deterministic
//! advantage / clipped surrogate / KL math shared by MLX and Candle trainers.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::output::FinishReason;

use super::interchange::{
    EpisodeOutcomeKind, RolloutEpisode, SamplingSupport, SamplingSupportKind,
};
use super::job::GrpoSpec;
use super::sampling::build_grpo_filtered_support_plan;
use super::{normalize_sha256_hex, require_non_empty, TrainingContractError};

/// Symmetric clamp applied to `log_p_new - log_p_old` and `log_p_ref - log_p_new` inside
/// scalar, MLX, and Candle GRPO objectives so `exp(...)` never overflows `f32` (`exp(20) ~ 4.85e8`
/// is orders of magnitude outside any valid PPO/GRPO clip bound).
pub const GRPO_LOG_RATIO_CLAMP: f64 = 20.0;

/// Single canonical numerical guard result for a GRPO log-probability difference
/// (`cur - old` or `ref - cur`).
///
/// Defined once here and matched in both value and derivative by scalar, MLX, and Candle GRPO
/// objectives:
/// - `|delta| <= GRPO_LOG_RATIO_CLAMP`: `guarded_delta = delta`, `activated = false`,
///   `derivative = 1.0`.
/// - `delta > GRPO_LOG_RATIO_CLAMP`: `guarded_delta = +GRPO_LOG_RATIO_CLAMP`,
///   `activated = true`, `derivative = 0.0`.
/// - `delta < -GRPO_LOG_RATIO_CLAMP`: `guarded_delta = -GRPO_LOG_RATIO_CLAMP`,
///   `activated = true`, `derivative = 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrpoLogDeltaGuard {
    pub guarded_delta: f64,
    pub activated: bool,
    pub derivative: f64,
}

/// Apply the single canonical `±GRPO_LOG_RATIO_CLAMP` numerical guard to a finite log-probability
/// difference.
pub fn guard_grpo_log_delta(delta: f64) -> Result<GrpoLogDeltaGuard, TrainingContractError> {
    if !delta.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "grpo_log_delta".to_string(),
            reason: format!("log-probability difference must be finite, got {delta}"),
        });
    }
    if delta > GRPO_LOG_RATIO_CLAMP {
        Ok(GrpoLogDeltaGuard {
            guarded_delta: GRPO_LOG_RATIO_CLAMP,
            activated: true,
            derivative: 0.0,
        })
    } else if delta < -GRPO_LOG_RATIO_CLAMP {
        Ok(GrpoLogDeltaGuard {
            guarded_delta: -GRPO_LOG_RATIO_CLAMP,
            activated: true,
            derivative: 0.0,
        })
    } else {
        Ok(GrpoLogDeltaGuard {
            guarded_delta: delta,
            activated: false,
            derivative: 1.0,
        })
    }
}

/// Visible counts of active masked tokens where the canonical `±GRPO_LOG_RATIO_CLAMP` numerical
/// guard activated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrpoNumericalGuardActivations {
    /// Active tokens where `|log_p_cur - log_p_old| > GRPO_LOG_RATIO_CLAMP`.
    pub log_ratio: usize,
    /// Active tokens where `kl_beta > 0` and `|log_p_ref - log_p_cur| > GRPO_LOG_RATIO_CLAMP`.
    pub kl_delta: usize,
}

impl GrpoNumericalGuardActivations {
    /// Total guard activations across both importance ratios and k3 KL deltas.
    #[inline]
    pub const fn total(&self) -> usize {
        self.log_ratio.saturating_add(self.kl_delta)
    }

    /// Component-wise saturating addition for accumulating across chunks/turns.
    #[inline]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            log_ratio: self.log_ratio.saturating_add(other.log_ratio),
            kl_delta: self.kl_delta.saturating_add(other.kl_delta),
        }
    }
}

/// Validation knobs for admitting one GRPO rollout group.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoGroupConfig {
    /// Minimum number of episodes required in one GRPO group (must be >= 2).
    pub min_group_size: usize,
    /// Whether `EpisodeOutcomeKind::BudgetExhausted` is accepted as a valid model outcome.
    /// `Cancelled`, `InfrastructureFailure`, and `Contaminated` are ALWAYS refused.
    pub allow_budget_exhausted: bool,
    /// Reward standard deviation threshold at or below which a group is classified as
    /// [`GrpoGroupEligibility::FlatReward`] (clean no-update without division by zero / NaN).
    pub reward_std_eps: f64,
}

impl Default for GrpoGroupConfig {
    fn default() -> Self {
        Self {
            min_group_size: 2,
            allow_budget_exhausted: false,
            reward_std_eps: 1e-8,
        }
    }
}

/// Outcome of validating one GRPO rollout group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GrpoGroupEligibility {
    /// Reward varies across the group; normalized advantages are finite and ready for update.
    Eligible {
        group_id: String,
        advantages: Vec<f64>,
        mean_reward: f64,
        std_reward: f64,
    },
    /// Every episode in the group received effectively the same reward (variance <= eps).
    /// Trainers must skip the parameter update cleanly without NaN or divide-by-zero.
    FlatReward { group_id: String, mean_reward: f64 },
}

/// Validate a slice of [`RolloutEpisode`]s forming one GRPO group.
///
/// Enforces:
/// - `episodes.len() >= config.min_group_size` (with `min_group_size >= 2`).
/// - Every episode passes full trajectory/mask/logprob/reward validation.
/// - Every episode has `Completed` outcome (or `BudgetExhausted` only when explicitly enabled);
///   `Cancelled`, `InfrastructureFailure`, and `Contaminated` are ALWAYS refused.
/// - Every episode has `reward.reproducible == true` and finite `reward.score`.
/// - Every episode belongs to the exact same `group_id`, exact same task (`task_id`,
///   `case_identity`, `grader_digest`, and canonical task identity), and exact same policy
///   matching `expected_policy_version`.
/// - Detects zero/near-zero reward variance as [`GrpoGroupEligibility::FlatReward`].
pub fn validate_grpo_group(
    episodes: &[RolloutEpisode],
    expected_policy_version: &str,
    config: &GrpoGroupConfig,
) -> Result<GrpoGroupEligibility, TrainingContractError> {
    let expected_pv = require_non_empty("expected_policy_version", expected_policy_version)?;
    if config.min_group_size < 2 {
        return Err(TrainingContractError::InvalidField {
            field: "grpo_group_config.min_group_size".to_string(),
            reason: format!("min_group_size ({}) must be >= 2", config.min_group_size),
        });
    }
    if !config.reward_std_eps.is_finite() || config.reward_std_eps <= 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "grpo_group_config.reward_std_eps".to_string(),
            reason: format!(
                "reward_std_eps ({}) must be finite and > 0",
                config.reward_std_eps
            ),
        });
    }
    let group_id = episodes
        .first()
        .map(|e| e.group_id.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "<empty>".to_string());
    if episodes.len() < config.min_group_size {
        return Err(TrainingContractError::InvalidGrpoGroup {
            group_id,
            reason: format!(
                "group has {} episode(s), below minimum group size {}",
                episodes.len(),
                config.min_group_size
            ),
        });
    }

    let first = &episodes[0];
    first.validate()?;
    let first_task_canonical = first.task.canonical()?;
    let first_grader = normalize_sha256_hex("task.grader_digest", &first.task.grader_digest)?;

    let mut seen_episode_ids = BTreeSet::new();
    let mut rewards = Vec::with_capacity(episodes.len());

    for (idx, ep) in episodes.iter().enumerate() {
        ep.validate()?;
        if !seen_episode_ids.insert(ep.episode_id.trim().to_string()) {
            return Err(TrainingContractError::InvalidGrpoGroup {
                group_id: group_id.clone(),
                reason: format!("duplicate episode_id `{}` in group", ep.episode_id),
            });
        }
        if ep.group_id.trim() != group_id {
            return Err(TrainingContractError::InvalidGrpoGroup {
                group_id: group_id.clone(),
                reason: format!(
                    "episode[{}] (`{}`) has mismatched group_id `{}`",
                    idx, ep.episode_id, ep.group_id
                ),
            });
        }

        // Outcome admission check.
        match ep.reward.outcome_kind {
            EpisodeOutcomeKind::Completed => {}
            EpisodeOutcomeKind::BudgetExhausted if config.allow_budget_exhausted => {}
            EpisodeOutcomeKind::BudgetExhausted => {
                return Err(TrainingContractError::InvalidGrpoGroup {
                    group_id: group_id.clone(),
                    reason: format!(
                        "episode `{}` has outcome_kind `budget_exhausted`, which is disabled for this job",
                        ep.episode_id
                    ),
                });
            }
            bad @ (EpisodeOutcomeKind::Cancelled
            | EpisodeOutcomeKind::InfrastructureFailure
            | EpisodeOutcomeKind::Contaminated) => {
                return Err(TrainingContractError::InvalidGrpoGroup {
                    group_id: group_id.clone(),
                    reason: format!(
                        "episode `{}` has forbidden outcome_kind `{bad:?}`",
                        ep.episode_id
                    ),
                });
            }
        }

        if !ep.reward.reproducible {
            return Err(TrainingContractError::InvalidGrpoGroup {
                group_id: group_id.clone(),
                reason: format!(
                    "episode `{}` reward is not reproducible (reproducible=false)",
                    ep.episode_id
                ),
            });
        }
        if !ep.reward.score.is_finite() {
            return Err(TrainingContractError::InvalidGrpoGroup {
                group_id: group_id.clone(),
                reason: format!(
                    "episode `{}` reward score `{}` is not finite",
                    ep.episode_id, ep.reward.score
                ),
            });
        }
        for turn in &ep.turns {
            if turn.finish_reason == FinishReason::Cancelled {
                return Err(TrainingContractError::InvalidGrpoGroup {
                    group_id: group_id.clone(),
                    reason: format!(
                        "episode `{}` turn {} has finish_reason `cancelled`",
                        ep.episode_id, turn.turn_index
                    ),
                });
            }
            validate_grpo_sampling_support(&turn.sampling_support, turn.turn_index)?;
        }

        // Exact task consistency across the group.
        let ep_grader = normalize_sha256_hex("task.grader_digest", &ep.task.grader_digest)?;
        if ep.task.task_id.trim() != first.task.task_id.trim()
            || ep.task.case_identity.trim() != first.task.case_identity.trim()
            || ep_grader != first_grader
            || ep.task.canonical()? != first_task_canonical
        {
            return Err(TrainingContractError::InvalidGrpoGroup {
                group_id: group_id.clone(),
                reason: format!(
                    "mixed tasks in group: episode `{}` task ({}/{}/{}) differs from group task ({}/{}/{})",
                    ep.episode_id,
                    ep.task.task_id,
                    ep.task.case_identity,
                    ep_grader,
                    first.task.task_id,
                    first.task.case_identity,
                    first_grader
                ),
            });
        }

        // Exact policy consistency across the group AND against expected behavior policy version.
        if ep.policy.policy_version.trim() != expected_pv {
            return Err(TrainingContractError::ConflictingPolicyIdentity {
                expected: expected_pv.to_string(),
                found: ep.policy.policy_version.trim().to_string(),
            });
        }
        ep.policy.check_compatible(&first.policy)?;

        rewards.push(ep.reward.score);
    }

    match compute_group_stats(&rewards, config.reward_std_eps)? {
        GroupStats::Eligible {
            advantages,
            mean_reward,
            std_reward,
        } => Ok(GrpoGroupEligibility::Eligible {
            group_id,
            advantages,
            mean_reward,
            std_reward,
        }),
        GroupStats::Flat { mean_reward } => Ok(GrpoGroupEligibility::FlatReward {
            group_id,
            mean_reward,
        }),
    }
}

enum GroupStats {
    Eligible {
        advantages: Vec<f64>,
        mean_reward: f64,
        std_reward: f64,
    },
    Flat {
        mean_reward: f64,
    },
}

/// Overflow-safe rescaled group mean, standard deviation, and normalized advantages.
/// Never silently classifies non-finite overflow as flat reward.
fn compute_group_stats(rewards: &[f64], std_eps: f64) -> Result<GroupStats, TrainingContractError> {
    if rewards.len() < 2 {
        return Err(TrainingContractError::InvalidField {
            field: "rewards".to_string(),
            reason: format!(
                "GRPO advantage normalization requires at least 2 rewards, got {}",
                rewards.len()
            ),
        });
    }
    if !std_eps.is_finite() || std_eps <= 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "std_eps".to_string(),
            reason: format!("std_eps ({std_eps}) must be finite and > 0"),
        });
    }
    for (idx, &r) in rewards.iter().enumerate() {
        if !r.is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: format!("rewards[{idx}]"),
                reason: format!("reward `{r}` must be finite"),
            });
        }
    }

    let scale = rewards.iter().map(|r| r.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(GroupStats::Flat { mean_reward: 0.0 });
    }

    let n = rewards.len() as f64;
    let scaled: Vec<f64> = rewards.iter().map(|&r| r / scale).collect();
    let scaled_mean = scaled.iter().sum::<f64>() / n;
    let mean_reward = scaled_mean * scale;
    if !mean_reward.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "mean_reward".to_string(),
            reason: format!("group mean reward overflowed to `{mean_reward}`"),
        });
    }

    let scaled_var = scaled
        .iter()
        .map(|&s| {
            let d = s - scaled_mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let scaled_std = scaled_var.sqrt();
    let std_reward = scaled_std * scale;
    if !scaled_std.is_finite() || !std_reward.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "std_reward".to_string(),
            reason: format!("group reward std overflowed to `{std_reward}`"),
        });
    }
    if std_reward <= std_eps {
        return Ok(GroupStats::Flat { mean_reward });
    }

    let mut advantages = Vec::with_capacity(rewards.len());
    for (idx, &s) in scaled.iter().enumerate() {
        let adv = (s - scaled_mean) / scaled_std;
        if !adv.is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: format!("advantages[{idx}]"),
                reason: format!("normalized advantage overflowed to `{adv}`"),
            });
        }
        advantages.push(adv);
    }
    Ok(GroupStats::Eligible {
        advantages,
        mean_reward,
        std_reward,
    })
}

/// Compute group-normalized GRPO advantages `(r_i - mean) / std`.
///
/// Returns:
/// - `Ok(Some((advantages, mean, std)))` when `std > std_eps`.
/// - `Ok(None)` when reward variance is zero or `std <= std_eps` (flat reward -> skip update).
pub fn compute_group_advantages(
    rewards: &[f64],
    std_eps: f64,
) -> Result<Option<(Vec<f64>, f64, f64)>, TrainingContractError> {
    match compute_group_stats(rewards, std_eps)? {
        GroupStats::Eligible {
            advantages,
            mean_reward,
            std_reward,
        } => Ok(Some((advantages, mean_reward, std_reward))),
        GroupStats::Flat { .. } => Ok(None),
    }
}

/// Guarded importance sampling ratio `exp(guard_grpo_log_delta(current_logprob - behavior_logprob))`
/// with finiteness and log-probability domain guards.
pub fn importance_ratio(
    current_logprob: f64,
    behavior_logprob: f64,
) -> Result<f64, TrainingContractError> {
    if !current_logprob.is_finite() || current_logprob > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "current_logprob".to_string(),
            reason: format!("must be finite and <= 0.0, got {current_logprob}"),
        });
    }
    if !behavior_logprob.is_finite() || behavior_logprob > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "behavior_logprob".to_string(),
            reason: format!("must be finite and <= 0.0, got {behavior_logprob}"),
        });
    }
    let guard = guard_grpo_log_delta(current_logprob - behavior_logprob)?;
    let ratio = guard.guarded_delta.exp();
    if !ratio.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "importance_ratio".to_string(),
            reason: format!(
                "exp({current_logprob} - {behavior_logprob}) overflowed to non-finite value"
            ),
        });
    }
    Ok(ratio)
}

/// Per-token clipped GRPO/PPO surrogate objective terms under the canonical guarded contract.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoTokenObjective {
    pub ratio: f64,
    pub clipped_ratio: f64,
    pub surrogate: f64,
    pub loss: f64,
    pub was_clipped: bool,
    pub log_ratio_guard_activated: bool,
    pub d_loss_d_current_logprob: f64,
}

/// Compute the per-token PPO/GRPO clipped surrogate objective with asymmetric clip bounds
/// `[1 - clip_eps_low, 1 + clip_eps_high]` under the canonical [`guard_grpo_log_delta`] contract.
pub fn clipped_surrogate_token_objective(
    current_logprob: f64,
    behavior_logprob: f64,
    advantage: f64,
    clip_eps_low: f64,
    clip_eps_high: f64,
) -> Result<GrpoTokenObjective, TrainingContractError> {
    if !current_logprob.is_finite() || current_logprob > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "current_logprob".to_string(),
            reason: format!("must be finite and <= 0.0, got {current_logprob}"),
        });
    }
    if !behavior_logprob.is_finite() || behavior_logprob > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "behavior_logprob".to_string(),
            reason: format!("must be finite and <= 0.0, got {behavior_logprob}"),
        });
    }
    if !advantage.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "advantage".to_string(),
            reason: format!("must be finite, got {advantage}"),
        });
    }
    if !clip_eps_low.is_finite() || clip_eps_low <= 0.0 || clip_eps_low >= 1.0 {
        return Err(TrainingContractError::InvalidField {
            field: "clip_eps_low".to_string(),
            reason: format!("must be finite and in (0, 1), got {clip_eps_low}"),
        });
    }
    if !clip_eps_high.is_finite() || clip_eps_high <= 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "clip_eps_high".to_string(),
            reason: format!("must be finite and > 0, got {clip_eps_high}"),
        });
    }
    let guard = guard_grpo_log_delta(current_logprob - behavior_logprob)?;
    let ratio = guard.guarded_delta.exp();
    let lo = 1.0 - clip_eps_low;
    let hi = 1.0 + clip_eps_high;
    let clipped_ratio = ratio.clamp(lo, hi);
    let was_clipped = (advantage > 0.0 && ratio > hi) || (advantage < 0.0 && ratio < lo);
    let unclipped = ratio * advantage;
    let clipped = clipped_ratio * advantage;
    if !unclipped.is_finite() || !clipped.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "surrogate".to_string(),
            reason: format!(
                "surrogate term overflowed (ratio={ratio}, clipped_ratio={clipped_ratio}, advantage={advantage})"
            ),
        });
    }
    let surrogate = if was_clipped { clipped } else { unclipped };
    let loss = -surrogate;
    let d_loss_d_current_logprob = if was_clipped {
        0.0
    } else {
        -advantage * ratio * guard.derivative
    };
    if !surrogate.is_finite() || !loss.is_finite() || !d_loss_d_current_logprob.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "loss".to_string(),
            reason: format!("token surrogate/loss is non-finite ({surrogate}/{loss})"),
        });
    }
    Ok(GrpoTokenObjective {
        ratio,
        clipped_ratio,
        surrogate,
        loss,
        was_clipped,
        log_ratio_guard_activated: guard.activated,
        d_loss_d_current_logprob,
    })
}

/// Guarded Schulman k3 KL evaluation with visible activation flag and exact analytical derivative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrpoKlEvaluation {
    pub kl: f64,
    pub guard_activated: bool,
    pub d_kl_d_current_logprob: f64,
}

/// Guarded non-negative Schulman k3 KL penalty approximation `exp(g) - g - 1` where
/// `g = guard_grpo_log_delta(ref_logprob - current_logprob)`.
pub fn kl_penalty_approx_guarded(
    current_logprob: f64,
    ref_logprob: f64,
) -> Result<GrpoKlEvaluation, TrainingContractError> {
    if !current_logprob.is_finite() || current_logprob > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "current_logprob".to_string(),
            reason: format!("must be finite and <= 0.0, got {current_logprob}"),
        });
    }
    if !ref_logprob.is_finite() || ref_logprob > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "ref_logprob".to_string(),
            reason: format!("must be finite and <= 0.0, got {ref_logprob}"),
        });
    }
    let guard = guard_grpo_log_delta(ref_logprob - current_logprob)?;
    let exp_delta = guard.guarded_delta.exp();
    let kl = exp_delta - guard.guarded_delta - 1.0;
    let d_kl_d_current_logprob = (1.0 - exp_delta) * guard.derivative;
    if !kl.is_finite() || !d_kl_d_current_logprob.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "kl_penalty_approx".to_string(),
            reason: "KL estimator overflowed to non-finite value".to_string(),
        });
    }
    // Guard against tiny negative rounding noise near delta == 0.
    Ok(GrpoKlEvaluation {
        kl: kl.max(0.0),
        guard_activated: guard.activated,
        d_kl_d_current_logprob,
    })
}

/// Unbiased non-negative Schulman k3 KL penalty approximation `exp(ref - cur) - (ref - cur) - 1`
/// under the canonical [`guard_grpo_log_delta`] contract.
pub fn kl_penalty_approx(
    current_logprob: f64,
    ref_logprob: f64,
) -> Result<f64, TrainingContractError> {
    Ok(kl_penalty_approx_guarded(current_logprob, ref_logprob)?.kl)
}

/// Hyperparameters for [`grpo_sequence_loss`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoLossParams {
    pub clip_eps_low: f64,
    pub clip_eps_high: f64,
    pub kl_beta: f64,
}

/// Aggregated GRPO objective summary over one masked sampled token sequence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoSequenceLossSummary {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub mean_kl: f64,
    pub clipped_fraction: f64,
    pub trainable_tokens: usize,
    #[serde(default)]
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// Compute mean masked GRPO loss over sampled tokens, optionally adding `kl_beta * k3_kl`.
/// `sampled_action_mask` aligns 1-to-1 with `current_logprobs` and `behavior_logprobs`.
///
/// - Required (`mask == 1`) zero-support actions (`-inf` log-probability) are refused with
///   [`TrainingContractError::GrpoZeroSupportAction`].
/// - Masked-out (`mask == 0`) actions are ignored even if their log-probability is `-inf`.
/// - When `params.kl_beta == 0.0`, `ref_logprobs` is unused and never blocks an eligible action.
pub fn grpo_sequence_loss(
    current_logprobs: &[f64],
    behavior_logprobs: &[f64],
    ref_logprobs: Option<&[f64]>,
    sampled_action_mask: &[u8],
    advantage: f64,
    params: GrpoLossParams,
) -> Result<GrpoSequenceLossSummary, TrainingContractError> {
    let len = current_logprobs.len();
    if len == 0 || behavior_logprobs.len() != len || sampled_action_mask.len() != len {
        return Err(TrainingContractError::InvalidField {
            field: "grpo_sequence_loss".to_string(),
            reason: format!(
                "non-empty matching slice lengths required (current={len}, behavior={}, mask={})",
                behavior_logprobs.len(),
                sampled_action_mask.len()
            ),
        });
    }
    if let Some(refs) = ref_logprobs {
        if refs.len() != len {
            return Err(TrainingContractError::InvalidField {
                field: "ref_logprobs".to_string(),
                reason: format!("length {} != {len}", refs.len()),
            });
        }
    }
    if !params.kl_beta.is_finite() || params.kl_beta < 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "kl_beta".to_string(),
            reason: format!("must be finite and >= 0, got {}", params.kl_beta),
        });
    }
    if params.kl_beta > 0.0 && ref_logprobs.is_none() {
        return Err(TrainingContractError::InvalidField {
            field: "ref_logprobs".to_string(),
            reason: "ref_logprobs is required when kl_beta > 0".to_string(),
        });
    }

    let mut policy_loss_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut clipped_count = 0usize;
    let mut trainable_tokens = 0usize;
    let mut guard_activations = GrpoNumericalGuardActivations::default();

    for i in 0..len {
        match sampled_action_mask[i] {
            0 => continue,
            1 => {}
            other => {
                return Err(TrainingContractError::InvalidField {
                    field: format!("sampled_action_mask[{i}]"),
                    reason: format!("expected 0 or 1, got {other}"),
                });
            }
        }
        let cur_lp = current_logprobs[i];
        let old_lp = behavior_logprobs[i];
        if cur_lp == f64::NEG_INFINITY {
            return Err(TrainingContractError::GrpoZeroSupportAction {
                distribution: "current".to_string(),
                step: i,
                token_id: None,
                reason: "required action has zero probability (-inf logprob) under current policy"
                    .to_string(),
            });
        }
        if old_lp == f64::NEG_INFINITY {
            return Err(TrainingContractError::GrpoZeroSupportAction {
                distribution: "behavior".to_string(),
                step: i,
                token_id: None,
                reason: "required action has zero probability (-inf logprob) under behavior policy"
                    .to_string(),
            });
        }
        let tok = clipped_surrogate_token_objective(
            cur_lp,
            old_lp,
            advantage,
            params.clip_eps_low,
            params.clip_eps_high,
        )?;
        policy_loss_sum += tok.loss;
        if !policy_loss_sum.is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: "policy_loss".to_string(),
                reason: "accumulated policy loss overflowed to non-finite value".to_string(),
            });
        }
        if tok.was_clipped {
            clipped_count += 1;
        }
        if tok.log_ratio_guard_activated {
            guard_activations.log_ratio = guard_activations.log_ratio.saturating_add(1);
        }
        if params.kl_beta > 0.0 {
            let ref_lp = ref_logprobs.expect("checked above")[i];
            if ref_lp == f64::NEG_INFINITY {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "reference".to_string(),
                    step: i,
                    token_id: None,
                    reason:
                        "required action has zero probability (-inf logprob) under frozen reference policy with kl_beta > 0"
                            .to_string(),
                });
            }
            let kl_eval = kl_penalty_approx_guarded(cur_lp, ref_lp)?;
            kl_sum += kl_eval.kl;
            if kl_eval.guard_activated {
                guard_activations.kl_delta = guard_activations.kl_delta.saturating_add(1);
            }
            if !kl_sum.is_finite() {
                return Err(TrainingContractError::InvalidField {
                    field: "mean_kl".to_string(),
                    reason: "accumulated KL penalty overflowed to non-finite value".to_string(),
                });
            }
        }
        trainable_tokens += 1;
    }

    if trainable_tokens == 0 {
        return Err(TrainingContractError::InvalidField {
            field: "sampled_action_mask".to_string(),
            reason: "sequence has zero trainable tokens".to_string(),
        });
    }

    let denom = trainable_tokens as f64;
    let policy_loss = policy_loss_sum / denom;
    let mean_kl = kl_sum / denom;
    let total_loss = policy_loss + params.kl_beta * mean_kl;
    if !policy_loss.is_finite() || !mean_kl.is_finite() || !total_loss.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "total_loss".to_string(),
            reason: format!(
                "sequence loss overflowed to non-finite value (policy_loss={policy_loss}, mean_kl={mean_kl}, total_loss={total_loss})"
            ),
        });
    }
    Ok(GrpoSequenceLossSummary {
        total_loss,
        policy_loss,
        mean_kl,
        clipped_fraction: (clipped_count as f64) / denom,
        trainable_tokens,
        numerical_guard_activations: guard_activations,
    })
}

/// Whether `support` applies top-k or top-p truncation to the softmax support.
#[inline]
pub fn grpo_support_requires_filtering(support: &SamplingSupport) -> bool {
    support.support_kind == SamplingSupportKind::TopKTopPFiltered
        && (support.top_k > 0 || support.top_p < 1.0)
}

/// Fail-closed validation that a rollout turn's [`SamplingSupport`] can be reproduced
/// differentiably and exactly by native GRPO trainers (`FullSoftmax` or `TopKTopPFiltered` with a
/// finite positive temperature whose `f32` reciprocal is finite and non-zero, no active constraint
/// mask, and no repetition or presence penalties).
pub fn validate_grpo_sampling_support(
    support: &SamplingSupport,
    turn_index: u32,
) -> Result<(), TrainingContractError> {
    support.validate(turn_index)?;
    match support.support_kind {
        SamplingSupportKind::FullSoftmax => {
            if support.top_k > 0 || support.top_p < 1.0 {
                return Err(TrainingContractError::UnsupportedSamplingSupport {
                    turn_index,
                    reason: format!(
                        "full_softmax sampling_support must not specify top_k ({}) or top_p ({}) filtering",
                        support.top_k, support.top_p
                    ),
                });
            }
        }
        SamplingSupportKind::TopKTopPFiltered => {}
        SamplingSupportKind::Greedy => {
            return Err(TrainingContractError::UnsupportedSamplingSupport {
                turn_index,
                reason: "greedy sampling_support is unsupported for GRPO training (degenerate point-mass distribution)".to_string(),
            });
        }
        SamplingSupportKind::Constrained => {
            return Err(TrainingContractError::UnsupportedSamplingSupport {
                turn_index,
                reason: "constrained sampling_support is unsupported for GRPO training (per-step constraint masks are unavailable during training)".to_string(),
            });
        }
    }
    if support.constraint_digest.is_some() {
        return Err(TrainingContractError::UnsupportedSamplingSupport {
            turn_index,
            reason:
                "constraint_digest is active; constrained sampling is unsupported for GRPO training"
                    .to_string(),
        });
    }
    let inv_t = 1.0_f32 / support.temperature;
    if !support.temperature.is_finite()
        || support.temperature <= 0.0
        || !inv_t.is_finite()
        || inv_t == 0.0
    {
        return Err(TrainingContractError::UnsupportedSamplingSupport {
            turn_index,
            reason: format!(
                "sampling_support.temperature ({}) must be finite, > 0, and have a finite non-zero f32 reciprocal for GRPO training",
                support.temperature
            ),
        });
    }
    if support.repetition_penalty != 1.0 {
        return Err(TrainingContractError::UnsupportedSamplingSupport {
            turn_index,
            reason: format!(
                "repetition_penalty ({}) != 1.0 is unsupported for GRPO training",
                support.repetition_penalty
            ),
        });
    }
    if support.presence_penalty != 0.0 {
        return Err(TrainingContractError::UnsupportedSamplingSupport {
            turn_index,
            reason: format!(
                "presence_penalty ({}) != 0.0 is unsupported for GRPO training",
                support.presence_penalty
            ),
        });
    }
    Ok(())
}

/// Effective temperature divisor used when computing differentiable policy log-probabilities
/// `log_softmax(logits / T)[token_id]` for a rollout turn.
///
/// Positive finite sampling temperatures whose `f32` reciprocal is finite divide logits by `T`
/// directly (matching the serving temperature scale). Greedy / zero-temperature / subnormal
/// supports whose reciprocal would overflow `f32` fall back to `1.0` so log-softmax never
/// produces `Inf`/`NaN`.
#[inline]
pub fn grpo_logprob_temperature(support: &SamplingSupport) -> f64 {
    if support.temperature.is_finite()
        && support.temperature > 0.0
        && (1.0_f32 / support.temperature).is_finite()
    {
        f64::from(support.temperature)
    } else {
        1.0
    }
}

/// Compute exact `f64` reference token log-probabilities under the GRPO-admitted processed
/// sampling distribution (`FullSoftmax` or `TopKTopPFiltered` without constraints or penalties)
/// for every sampled step of one rollout turn.
///
/// This is the exact mathematical definition implemented in differentiable tensor ops by both
/// `mlx-llm` and `candle-llm` GRPO trainers, matching `processed_token_logprob_f64` bit-for-bit
/// whenever `sampled_ids[step]` lies in the current processed support.
pub fn compute_grpo_reference_token_logprobs_f64(
    logits_rows: &[&[f32]],
    sampled_ids: &[u32],
    sampling_support: &SamplingSupport,
) -> Result<Vec<f64>, TrainingContractError> {
    validate_grpo_sampling_support(sampling_support, 0)?;
    if logits_rows.is_empty() || logits_rows.len() != sampled_ids.len() {
        return Err(TrainingContractError::InvalidField {
            field: "grpo_reference_token_logprobs".to_string(),
            reason: format!(
                "non-empty matching lengths required (logits_rows={}, sampled_ids={})",
                logits_rows.len(),
                sampled_ids.len()
            ),
        });
    }
    let temp = grpo_logprob_temperature(sampling_support);
    let plan = build_grpo_filtered_support_plan(logits_rows, sampled_ids, sampling_support)?;
    let mut out = Vec::with_capacity(logits_rows.len());
    for (step, (&row, &tok)) in logits_rows.iter().zip(sampled_ids.iter()).enumerate() {
        if row.is_empty() {
            return Err(TrainingContractError::InvalidField {
                field: format!("logits_rows[{step}]"),
                reason: "logits row must not be empty".to_string(),
            });
        }
        let tok_idx = tok as usize;
        if tok_idx >= row.len() {
            return Err(TrainingContractError::InvalidField {
                field: format!("sampled_ids[{step}]"),
                reason: format!("token id {tok} out of range for vocab size {}", row.len()),
            });
        }
        let lp = match &plan {
            None => {
                let mut max_scaled = f64::NEG_INFINITY;
                for (v_idx, &z) in row.iter().enumerate() {
                    if !z.is_finite() {
                        return Err(TrainingContractError::InvalidField {
                            field: format!("logits_rows[{step}][{v_idx}]"),
                            reason: format!("non-finite logit `{z}`"),
                        });
                    }
                    let s = f64::from(z) / temp;
                    if s > max_scaled {
                        max_scaled = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &z in row {
                    sum_exp += ((f64::from(z) / temp) - max_scaled).exp();
                }
                if !sum_exp.is_finite() || sum_exp <= 0.0 {
                    return Err(TrainingContractError::InvalidField {
                        field: format!("logits_rows[{step}]"),
                        reason: format!("invalid softmax normalizer `{sum_exp}`"),
                    });
                }
                let target_scaled = f64::from(row[tok_idx]) / temp;
                (target_scaled - max_scaled - sum_exp.ln()).min(0.0)
            }
            Some(p) => {
                if !p.in_support[step] {
                    f64::NEG_INFINITY
                } else {
                    let k = p.max_support_len;
                    let base = step * k;
                    let mut max_scaled = f64::NEG_INFINITY;
                    for j in 0..k {
                        if p.valid_mask[base + j] == 0.0 {
                            continue;
                        }
                        let v_idx = p.indices_u32[base + j] as usize;
                        let s = f64::from(row[v_idx]) / temp;
                        if s > max_scaled {
                            max_scaled = s;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for j in 0..k {
                        if p.valid_mask[base + j] == 0.0 {
                            continue;
                        }
                        let v_idx = p.indices_u32[base + j] as usize;
                        sum_exp += ((f64::from(row[v_idx]) / temp) - max_scaled).exp();
                    }
                    if !sum_exp.is_finite() || sum_exp <= 0.0 {
                        return Err(TrainingContractError::InvalidField {
                            field: format!("logits_rows[{step}]"),
                            reason: format!("invalid filtered softmax normalizer `{sum_exp}`"),
                        });
                    }
                    let target_scaled = f64::from(row[tok_idx]) / temp;
                    (target_scaled - max_scaled - sum_exp.ln()).min(0.0)
                }
            }
        };
        let lp = if lp == 0.0 { 0.0 } else { lp };
        if lp.is_nan() || lp == f64::INFINITY || lp > 0.0 {
            return Err(TrainingContractError::InvalidField {
                field: format!("log_prob[{step}]"),
                reason: format!("invalid log-probability `{lp}`"),
            });
        }
        out.push(lp);
    }
    Ok(out)
}

/// One rollout turn's inputs to [`grpo_reference_group_loss_f64`].
#[derive(Clone, Copy, Debug)]
pub struct GrpoTurnReferenceInput<'a> {
    pub advantage: f64,
    pub current_logprobs: &'a [f64],
    pub behavior_logprobs: &'a [f64],
    pub ref_logprobs: Option<&'a [f64]>,
    pub sampled_action_mask: &'a [u8],
}

/// Exact `f64` group-level GRPO loss breakdown normalized across all active sampled tokens in a
/// multi-episode, multi-turn group.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoReferenceLossBreakdown {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub mean_kl: f64,
    pub clipped_fraction: f64,
    pub trainable_tokens: usize,
    #[serde(default)]
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// Exact deterministic `f64` group-level GRPO clipped surrogate + optional Schulman k3 KL loss
/// averaged over all active sampled tokens across all turns of a validated group.
///
/// - Required (`mask == 1`) zero-support actions (`-inf` log-probability) are refused with
///   [`TrainingContractError::GrpoZeroSupportAction`].
/// - Masked-out (`mask == 0`) actions are ignored even if their log-probability is `-inf`.
/// - When `grpo.kl_beta == 0.0`, `ref_logprobs` is unused and never blocks an eligible action.
pub fn grpo_reference_group_loss_f64(
    turns: &[GrpoTurnReferenceInput<'_>],
    grpo: &GrpoSpec,
) -> Result<GrpoReferenceLossBreakdown, TrainingContractError> {
    grpo.validate()?;
    if turns.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: "turns".to_string(),
            reason: "GRPO group loss requires at least one turn".to_string(),
        });
    }

    let mut policy_loss_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut clipped_count = 0usize;
    let mut total_trainable = 0usize;
    let mut guard_activations = GrpoNumericalGuardActivations::default();

    for (turn_idx, turn) in turns.iter().enumerate() {
        let len = turn.current_logprobs.len();
        if len == 0 || turn.behavior_logprobs.len() != len || turn.sampled_action_mask.len() != len
        {
            return Err(TrainingContractError::InvalidField {
                field: format!("turns[{turn_idx}]"),
                reason: format!(
                    "non-empty matching slice lengths required (current={len}, behavior={}, mask={})",
                    turn.behavior_logprobs.len(),
                    turn.sampled_action_mask.len()
                ),
            });
        }
        if let Some(refs) = turn.ref_logprobs {
            if refs.len() != len {
                return Err(TrainingContractError::InvalidField {
                    field: format!("turns[{turn_idx}].ref_logprobs"),
                    reason: format!("length {} != {len}", refs.len()),
                });
            }
        } else if grpo.kl_beta > 0.0 {
            return Err(TrainingContractError::InvalidField {
                field: format!("turns[{turn_idx}].ref_logprobs"),
                reason: "ref_logprobs is required when grpo.kl_beta > 0".to_string(),
            });
        }

        for i in 0..len {
            match turn.sampled_action_mask[i] {
                0 => continue,
                1 => {}
                other => {
                    return Err(TrainingContractError::InvalidField {
                        field: format!("turns[{turn_idx}].sampled_action_mask[{i}]"),
                        reason: format!("expected 0 or 1, got {other}"),
                    });
                }
            }
            let cur_lp = turn.current_logprobs[i];
            let old_lp = turn.behavior_logprobs[i];
            if cur_lp == f64::NEG_INFINITY {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "current".to_string(),
                    step: i,
                    token_id: None,
                    reason: format!(
                        "turns[{turn_idx}] required action has zero probability (-inf logprob) under current policy"
                    ),
                });
            }
            if old_lp == f64::NEG_INFINITY {
                return Err(TrainingContractError::GrpoZeroSupportAction {
                    distribution: "behavior".to_string(),
                    step: i,
                    token_id: None,
                    reason: format!(
                        "turns[{turn_idx}] required action has zero probability (-inf logprob) under behavior policy"
                    ),
                });
            }
            let tok = clipped_surrogate_token_objective(
                cur_lp,
                old_lp,
                turn.advantage,
                grpo.clip_eps_low,
                grpo.clip_eps_high,
            )?;
            policy_loss_sum += tok.loss;
            if tok.was_clipped {
                clipped_count += 1;
            }
            if tok.log_ratio_guard_activated {
                guard_activations.log_ratio = guard_activations.log_ratio.saturating_add(1);
            }
            if grpo.kl_beta > 0.0 {
                let ref_lp = turn.ref_logprobs.expect("checked above")[i];
                if ref_lp == f64::NEG_INFINITY {
                    return Err(TrainingContractError::GrpoZeroSupportAction {
                        distribution: "reference".to_string(),
                        step: i,
                        token_id: None,
                        reason: format!(
                            "turns[{turn_idx}] required action has zero probability (-inf logprob) under frozen reference policy with kl_beta > 0"
                        ),
                    });
                }
                let kl_eval = kl_penalty_approx_guarded(cur_lp, ref_lp)?;
                kl_sum += kl_eval.kl;
                if kl_eval.guard_activated {
                    guard_activations.kl_delta = guard_activations.kl_delta.saturating_add(1);
                }
            }
            total_trainable += 1;
        }
    }

    if total_trainable == 0 {
        return Err(TrainingContractError::InvalidField {
            field: "turns".to_string(),
            reason: "GRPO group contains zero trainable tokens".to_string(),
        });
    }

    let denom = total_trainable as f64;
    let policy_loss = policy_loss_sum / denom;
    let mean_kl = kl_sum / denom;
    let total_loss = policy_loss + grpo.kl_beta * mean_kl;
    if !policy_loss.is_finite() || !mean_kl.is_finite() || !total_loss.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "total_loss".to_string(),
            reason: format!(
                "group GRPO loss overflowed to non-finite value (policy={policy_loss}, kl={mean_kl}, total={total_loss})"
            ),
        });
    }
    Ok(GrpoReferenceLossBreakdown {
        total_loss,
        policy_loss,
        mean_kl,
        clipped_fraction: (clipped_count as f64) / denom,
        trainable_tokens: total_trainable,
        numerical_guard_activations: guard_activations,
    })
}
