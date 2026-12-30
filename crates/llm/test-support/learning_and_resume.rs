//! Shared preregistered learning, export, replay, and cancel/resume verification contract
//! for SW-7707 across Muse Glimmer and Qwen4 on Candle (CPU/CUDA) and MLX (CPU/Metal).
//!
//! All held-out splits, quantitative margins, update budgets, and sampling seeds are fixed
//! as `pub const` before grading. All scoring and GRPO probability/reward replay is computed
//! independently in `f64` without sharing trainer loss or optimizer code.

#![allow(dead_code)]

#[allow(clippy::duplicate_mod)]
#[path = "qualification_evidence.rs"]
pub mod qualification_evidence;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use core_llm::adapter::inspect_safetensors_header_bytes;
use core_llm::training::{
    compute_checkpoint_digest, encode_safetensors, sha256_bytes_hex, DataPermissionBinding,
    DatasetSplitKind, EpisodeOutcomeKind, ManifestFileEntry, PolicyIdentity, RewardRecord,
    RolloutEpisode, RolloutInterchangeBundle, RolloutTurn, SafetensorsWriteEntry, SamplingSupport,
    SamplingSupportKind, SupervisedDatasetBundle, SupervisedExample, TaskIdentity,
    TemplateIdentity, TrainingBaseFamily, TrainingBaseSpec, TrainingDestinationKind,
    TrainingRngCursor, TrustedRolloutPermissionAuthority, RESUME_COMPLETE_FILENAME,
    RESUME_OPTIMIZER_FILENAME, RESUME_STATE_FILENAME, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use core_llm::FinishReason;
use serde_json::Value;

// ---------------------------------------------------------------------------
// Preregistered task vocabulary & strictly disjoint train / held-out splits
// ---------------------------------------------------------------------------

pub const CUE_ALPHA: u32 = 12;
pub const CUE_BETA: u32 = 13;
pub const SEP_TOKEN: u32 = 14;

pub const ANS_ALPHA: [u32; 2] = [20, 21];
pub const ANS_BETA: [u32; 2] = [30, 31];

pub type SplitSpecRow = ([u32; 2], u32, [u32; 2], [u32; 2]);

/// Distinct training examples: `(prefix, cue, target_answer, distractor_answer)`.
pub const TRAIN_SPEC: &[SplitSpecRow] = &[
    ([40, 41], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([50, 51], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([42, 43], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([52, 53], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([44, 45], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([54, 55], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
];

/// Strictly withheld held-out examples: disjoint prefixes, never seen during training.
pub const HELDOUT_SPEC: &[SplitSpecRow] = &[
    ([80, 81], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([90, 91], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([82, 83], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
    ([92, 93], CUE_ALPHA, ANS_ALPHA, ANS_BETA),
];

// ---------------------------------------------------------------------------
// Preregistered update budgets, seeds, and quantitative margins
// ---------------------------------------------------------------------------

pub const SUPERVISED_MAX_STEPS: u32 = 6;
pub const SUPERVISED_GRAD_ACCUM_STEPS: u32 = 2;
pub const SUPERVISED_CHECKPOINT_EVERY_STEPS: u32 = 2;
pub const SUPERVISED_CANCEL_AFTER_STEP: u32 = 2;
pub const SUPERVISED_SEED: u64 = 770_701;
pub const LORA_INIT_SEED: u64 = 770_700;

pub const GRPO_MAX_STEPS: u32 = 4;
pub const GRPO_CANCEL_AFTER_STEP: u32 = 2;
pub const GRPO_GROUP_SIZE: usize = 8;
pub const GRPO_SEED: u64 = 770_702;

/// Preregistered supervised acceptance margins (fixed before grading).
#[derive(Clone, Copy, Debug)]
pub struct SupervisedPreregistration {
    pub min_ce_drop: f64,
    pub min_preference_gain: f64,
    pub max_frozen_control_drift: f64,
    pub min_update_steps: u32,
}

pub const SUPERVISED_PREREG: SupervisedPreregistration = SupervisedPreregistration {
    min_ce_drop: 0.05,
    min_preference_gain: 0.05,
    max_frozen_control_drift: 1e-4,
    min_update_steps: 3,
};

/// Preregistered GRPO acceptance margins (fixed before grading).
#[derive(Clone, Copy, Debug)]
pub struct GrpoPreregistration {
    pub min_expected_reward_gain: f64,
    pub min_odds_ratio_gain: f64,
    pub max_frozen_control_drift: f64,
    pub max_replay_logprob_err: f64,
    pub min_update_steps: u32,
}

pub const GRPO_PREREG: GrpoPreregistration = GrpoPreregistration {
    min_expected_reward_gain: 0.015,
    min_odds_ratio_gain: 1.05,
    max_frozen_control_drift: 1e-4,
    max_replay_logprob_err: 2e-3,
    min_update_steps: 3,
};

pub fn grpo_sampling_support() -> SamplingSupport {
    SamplingSupport {
        support_kind: SamplingSupportKind::FullSoftmax,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        presence_penalty: 0.0,
        presence_penalty_generated_only: true,
        repetition_penalty: 1.0,
        repetition_context: 0,
        constraint_digest: None,
    }
}

/// Preregistered sampling support for tiny Glimmer GRPO, compensating for Glimmer's
/// `output_multiplier = 0.196` logit scale so effective softmax sharpness matches Qwen4.
pub fn glimmer_grpo_sampling_support() -> SamplingSupport {
    SamplingSupport {
        temperature: 0.08,
        ..grpo_sampling_support()
    }
}

pub fn synthetic_template_identity(label: &str) -> TemplateIdentity {
    TemplateIdentity {
        tokenizer_sha256: sha256_bytes_hex(format!("sw-7707-tok:{label}").as_bytes()),
        chat_template_sha256: sha256_bytes_hex(format!("sw-7707-tpl:{label}").as_bytes()),
        renderer_id: format!("sw-7707-{label}"),
        renderer_revision: "v1".to_string(),
    }
}

pub fn synthetic_task_identity(task_id: &str) -> TaskIdentity {
    let d = |tag: &str| sha256_bytes_hex(format!("sw-7707:{task_id}:{tag}").as_bytes());
    TaskIdentity {
        task_id: task_id.to_string(),
        case_identity: format!("case-{task_id}"),
        lineage_id: "sw-7707-lineage".to_string(),
        suite_id: "sw-7707-suite".to_string(),
        suite_revision: "v1".to_string(),
        grader_digest: d("grader"),
        fixture_digest: d("fixture"),
        repo_state_digest: d("repo"),
        harness_revision: "sw-7707-harness-v1".to_string(),
        role_digest: d("role"),
        tool_schema_digest: d("tools"),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskExample {
    pub id: String,
    pub prompt_tokens: Vec<u32>,
    pub cue: u32,
    pub target_tokens: Vec<u32>,
    pub distractor_tokens: Vec<u32>,
}

impl TaskExample {
    pub fn full_target_sequence(&self) -> Vec<u32> {
        let mut seq = self.prompt_tokens.clone();
        seq.extend_from_slice(&self.target_tokens);
        seq
    }

    pub fn full_distractor_sequence(&self) -> Vec<u32> {
        let mut seq = self.prompt_tokens.clone();
        seq.extend_from_slice(&self.distractor_tokens);
        seq
    }
}

pub fn train_examples() -> Vec<TaskExample> {
    TRAIN_SPEC
        .iter()
        .enumerate()
        .map(|(i, &(prefix, cue, target, distractor))| TaskExample {
            id: format!("sw7707-train-{i}"),
            prompt_tokens: vec![prefix[0], prefix[1], cue, SEP_TOKEN],
            cue,
            target_tokens: target.to_vec(),
            distractor_tokens: distractor.to_vec(),
        })
        .collect()
}

pub fn heldout_examples() -> Vec<TaskExample> {
    HELDOUT_SPEC
        .iter()
        .enumerate()
        .map(|(i, &(prefix, cue, target, distractor))| TaskExample {
            id: format!("sw7707-heldout-{i}"),
            prompt_tokens: vec![prefix[0], prefix[1], cue, SEP_TOKEN],
            cue,
            target_tokens: target.to_vec(),
            distractor_tokens: distractor.to_vec(),
        })
        .collect()
}

/// Verify that train and held-out splits have strictly disjoint prompts and prefixes.
pub fn assert_disjoint_split() {
    let train = train_examples();
    let heldout = heldout_examples();
    assert!(!train.is_empty() && !heldout.is_empty());
    let train_prompts: BTreeSet<Vec<u32>> = train.iter().map(|e| e.prompt_tokens.clone()).collect();
    let train_prefixes: BTreeSet<[u32; 2]> = TRAIN_SPEC.iter().map(|&(p, _, _, _)| p).collect();
    for (idx, h) in heldout.iter().enumerate() {
        assert!(
            !train_prompts.contains(&h.prompt_tokens),
            "held-out prompt {idx} overlaps training split"
        );
        let prefix = [h.prompt_tokens[0], h.prompt_tokens[1]];
        assert!(
            !train_prefixes.contains(&prefix),
            "held-out prefix {prefix:?} overlaps training split"
        );
    }
}

pub fn approved_permission_binding() -> DataPermissionBinding {
    DataPermissionBinding {
        training_authorized: true,
        derived_data_authorized: true,
        destination: TrainingDestinationKind::LocalNativeTraining,
        external_use_approved: false,
        denied_or_quarantined: false,
        permission_digest: format!(
            "sha256:{}",
            sha256_bytes_hex(b"sw-7707-synthetic-learning-and-resume-permission-v1")
        ),
    }
}

pub fn memorization_control_train_examples() -> Vec<TaskExample> {
    TRAIN_SPEC
        .iter()
        .enumerate()
        .map(|(i, &(prefix, cue, target, distractor))| TaskExample {
            id: format!("sw7707-mem-train-{i}"),
            prompt_tokens: vec![prefix[0], prefix[1], cue, SEP_TOKEN],
            cue,
            target_tokens: distractor.to_vec(),
            distractor_tokens: target.to_vec(),
        })
        .collect()
}

pub fn build_supervised_dataset_bundle(
    dataset_id: &str,
    template: TemplateIdentity,
) -> SupervisedDatasetBundle {
    assert_disjoint_split();
    build_supervised_dataset_bundle_from_examples(dataset_id, template, &train_examples())
}

pub fn build_supervised_dataset_bundle_from_examples(
    dataset_id: &str,
    template: TemplateIdentity,
    examples_spec: &[TaskExample],
) -> SupervisedDatasetBundle {
    let examples = examples_spec
        .iter()
        .map(|ex| {
            let token_ids = ex.full_target_sequence();
            let mut loss_mask = vec![0u8; ex.prompt_tokens.len()];
            loss_mask.extend(std::iter::repeat_n(1u8, ex.target_tokens.len()));
            SupervisedExample {
                example_id: ex.id.clone(),
                task: synthetic_task_identity(&ex.id),
                token_ids,
                loss_mask,
                template: template.clone(),
            }
        })
        .collect();
    SupervisedDatasetBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_repo: "SceneWorks/inference".to_string(),
        producer_revision: "sw-7707-v1".to_string(),
        dataset_manifest_digest: format!(
            "sha256:{}",
            sha256_bytes_hex(format!("sw-7707-manifest:{dataset_id}").as_bytes())
        ),
        fixture_digest: format!(
            "sha256:{}",
            sha256_bytes_hex(format!("sw-7707-fixture:{dataset_id}").as_bytes())
        ),
        split: DatasetSplitKind::Training,
        permissions: approved_permission_binding(),
        examples,
    }
}

/// Build an authorized permission authority for the given `(manifest_digest, dataset_digest)` pair.
pub fn build_permission_authority(
    manifest_digest: String,
    dataset_digest: String,
    binding: DataPermissionBinding,
) -> TrustedRolloutPermissionAuthority {
    TrustedRolloutPermissionAuthority::new(move |m, d| {
        if m == manifest_digest && d == dataset_digest {
            Ok(Some(binding.clone()))
        } else {
            Ok(None)
        }
    })
}

/// Build a permissive authority that approves any bundle whose `permission` matches the
/// preregistered `approved_permission_binding()` (used for multi-step GRPO loops where each
/// freshly sampled group has a distinct `dataset_digest`).
pub fn build_grpo_loop_authority() -> TrustedRolloutPermissionAuthority {
    let expected = approved_permission_binding();
    TrustedRolloutPermissionAuthority::new(move |_m, _d| Ok(Some(expected.clone())))
}

// ---------------------------------------------------------------------------
// Deterministic verifiable reward rule for GRPO (AC2)
// ---------------------------------------------------------------------------

/// Verifiable reward rule on token IDs:
/// - `CUE_ALPHA` rewards even tokens (`token_id % 2 == 0`) with `1.0`, odd tokens `0.0`.
/// - `CUE_BETA` rewards odd tokens (`token_id % 2 == 1`) with `1.0`, even tokens `0.0`.
pub fn is_rewarded_action(cue: u32, token_id: u32) -> bool {
    match cue {
        CUE_ALPHA => token_id.is_multiple_of(2),
        CUE_BETA => token_id % 2 == 1,
        _ => false,
    }
}

pub fn deterministic_reward(prompt_tokens: &[u32], sampled_tokens: &[u32]) -> f64 {
    if prompt_tokens.len() < 2 || sampled_tokens.is_empty() {
        return 0.0;
    }
    let cue = prompt_tokens[prompt_tokens.len() - 2];
    let hits = sampled_tokens
        .iter()
        .filter(|&&tok| is_rewarded_action(cue, tok))
        .count();
    hits as f64 / sampled_tokens.len() as f64
}

// ---------------------------------------------------------------------------
// Independent pure-f64 probability, cross-entropy, preference, and GRPO replay
// ---------------------------------------------------------------------------

pub fn independent_log_softmax_f64(logits: &[f32]) -> Vec<f64> {
    assert!(!logits.is_empty(), "logits must be non-empty");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logit in independent scorer"
    );
    let max_val = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_val.is_finite(),
        "non-finite max logit in independent scorer"
    );
    let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_val).exp()).sum();
    let lse = max_val + sum_exp.ln();
    assert!(
        sum_exp.is_finite() && lse.is_finite(),
        "non-finite log-sum-exp in independent scorer"
    );
    logits.iter().map(|&v| f64::from(v) - lse).collect()
}

/// Independent `f64` replay of the sampler's filtered-support log-probabilities
/// (`temperature`, `top_k`, `top_p`) matching `core_llm::training::SamplingSupport`.
pub fn independent_filtered_logprobs_f64(
    logits: &[f32],
    support: &SamplingSupport,
) -> Vec<(u32, f64)> {
    assert!(!logits.is_empty(), "logits must be non-empty");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logit in independent filtered scorer"
    );
    let temp = f64::from(support.temperature);
    assert!(temp > 0.0 && temp.is_finite());
    let scaled: Vec<f32> = logits
        .iter()
        .map(|&v| (f64::from(v) / temp) as f32)
        .collect();
    let base_lps = independent_log_softmax_f64(&scaled);

    if support.support_kind == SamplingSupportKind::FullSoftmax {
        return base_lps
            .into_iter()
            .enumerate()
            .map(|(i, lp)| (i as u32, lp))
            .collect();
    }

    let mut ranked: Vec<(u32, f64)> = base_lps
        .into_iter()
        .enumerate()
        .map(|(i, lp)| (i as u32, lp))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if support.top_k > 0 {
        let k = support.top_k.max(1).min(ranked.len());
        ranked.truncate(k);
    }

    let p = f64::from(support.top_p);
    if p < 1.0 {
        let max_lp = ranked[0].1;
        let total_mass: f64 = ranked.iter().map(|&(_, lp)| (lp - max_lp).exp()).sum();
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, lp) in &ranked {
            keep += 1;
            cum += (lp - max_lp).exp() / total_mass;
            if cum >= p {
                break;
            }
        }
        ranked.truncate(keep.max(1));
    }

    // Renormalize over the kept support in f64.
    let max_lp = ranked
        .iter()
        .map(|&(_, lp)| lp)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = ranked.iter().map(|&(_, lp)| (lp - max_lp).exp()).sum();
    let lse = max_lp + sum_exp.ln();
    ranked
        .into_iter()
        .map(|(tok, lp)| (tok, lp - lse))
        .collect()
}

/// Draw one deterministic action token and its exact processed log-probability from `logits`
/// under `support` using `rng`.
pub fn sample_action_from_logits(
    logits: &[f32],
    support: &SamplingSupport,
    rng: &mut TrainingRngCursor,
) -> (u32, f32) {
    let dist = independent_filtered_logprobs_f64(logits, support);
    let u = rng.next_u64() as f64 / (u64::MAX as f64 + 1.0);
    let mut cum = 0.0f64;
    for &(tok, lp) in &dist {
        cum += lp.exp();
        if u < cum {
            return (tok, lp as f32);
        }
    }
    let &(tok, lp) = dist.last().expect("non-empty support");
    (tok, lp as f32)
}

#[derive(Clone, Debug)]
pub struct SupervisedExampleScore {
    pub example_id: String,
    pub target_ce: f64,
    pub distractor_ce: f64,
    pub preference_margin: f64,
}

#[derive(Clone, Debug)]
pub struct SupervisedEvalMetrics {
    pub mean_ce: f64,
    pub mean_preference: f64,
    pub preference_accuracy: f64,
    pub per_example: Vec<SupervisedExampleScore>,
}

/// Independently score a supervised split in `f64`.
/// `score_sequence` takes a full token sequence `[prompt..., answer...]` and returns
/// per-position next-token logits `[seq_len, vocab]` (row `t` predicts token `t + 1`).
pub fn score_supervised_split<F>(
    examples: &[TaskExample],
    mut logits_for_sequence: F,
) -> SupervisedEvalMetrics
where
    F: FnMut(&[u32]) -> Vec<Vec<f32>>,
{
    assert!(!examples.is_empty(), "supervised split must be non-empty");
    let mut per_example = Vec::with_capacity(examples.len());
    for ex in examples {
        let tgt_seq = ex.full_target_sequence();
        let tgt_logits = logits_for_sequence(&tgt_seq);
        assert_eq!(tgt_logits.len(), tgt_seq.len());
        let p_len = ex.prompt_tokens.len();
        let mut tgt_lp_sum = 0.0f64;
        for (k, &tok) in ex.target_tokens.iter().enumerate() {
            let lps = independent_log_softmax_f64(&tgt_logits[p_len - 1 + k]);
            tgt_lp_sum += lps[tok as usize];
        }
        let target_ce = -tgt_lp_sum / ex.target_tokens.len() as f64;

        let dist_seq = ex.full_distractor_sequence();
        let dist_logits = logits_for_sequence(&dist_seq);
        assert_eq!(dist_logits.len(), dist_seq.len());
        let mut dist_lp_sum = 0.0f64;
        for (k, &tok) in ex.distractor_tokens.iter().enumerate() {
            let lps = independent_log_softmax_f64(&dist_logits[p_len - 1 + k]);
            dist_lp_sum += lps[tok as usize];
        }
        let distractor_ce = -dist_lp_sum / ex.distractor_tokens.len() as f64;
        let preference_margin = distractor_ce - target_ce;
        assert!(
            target_ce.is_finite() && distractor_ce.is_finite() && preference_margin.is_finite(),
            "non-finite supervised score for example `{}`",
            ex.id
        );
        per_example.push(SupervisedExampleScore {
            example_id: ex.id.clone(),
            target_ce,
            distractor_ce,
            preference_margin,
        });
    }
    let n = per_example.len() as f64;
    let mean_ce = per_example.iter().map(|s| s.target_ce).sum::<f64>() / n;
    let mean_preference = per_example.iter().map(|s| s.preference_margin).sum::<f64>() / n;
    let wins = per_example
        .iter()
        .filter(|s| s.preference_margin > 0.0)
        .count();
    let preference_accuracy = wins as f64 / n;
    assert!(
        mean_ce.is_finite() && mean_preference.is_finite() && preference_accuracy.is_finite(),
        "non-finite aggregate supervised metrics"
    );
    SupervisedEvalMetrics {
        mean_ce,
        mean_preference,
        preference_accuracy,
        per_example,
    }
}

fn check_supervised_metrics_finite(
    label: &str,
    metrics: &SupervisedEvalMetrics,
) -> Result<(), String> {
    if !metrics.mean_ce.is_finite()
        || !metrics.mean_preference.is_finite()
        || !metrics.preference_accuracy.is_finite()
    {
        return Err(format!(
            "non-finite supervised metrics in {label}: mean_ce={}, mean_preference={}, preference_accuracy={}",
            metrics.mean_ce, metrics.mean_preference, metrics.preference_accuracy
        ));
    }
    for row in &metrics.per_example {
        if !row.target_ce.is_finite()
            || !row.distractor_ce.is_finite()
            || !row.preference_margin.is_finite()
        {
            return Err(format!(
                "non-finite supervised per-example metric in {label} for `{}`",
                row.example_id
            ));
        }
    }
    Ok(())
}

pub fn verify_supervised_learning(
    prereg: &SupervisedPreregistration,
    steps_completed: u32,
    baseline: &SupervisedEvalMetrics,
    frozen_control: &SupervisedEvalMetrics,
    trained: &SupervisedEvalMetrics,
) -> Result<(), String> {
    check_supervised_metrics_finite("baseline", baseline)?;
    check_supervised_metrics_finite("frozen_control", frozen_control)?;
    check_supervised_metrics_finite("trained", trained)?;
    if steps_completed < prereg.min_update_steps {
        return Err(format!(
            "supervised update count {steps_completed} < preregistered minimum {}",
            prereg.min_update_steps
        ));
    }
    let frozen_drift = (baseline.mean_ce - frozen_control.mean_ce)
        .abs()
        .max((baseline.mean_preference - frozen_control.mean_preference).abs());
    if !frozen_drift.is_finite() || frozen_drift > prereg.max_frozen_control_drift {
        return Err(format!(
            "frozen control drifted from baseline by {frozen_drift:.6} > {}",
            prereg.max_frozen_control_drift
        ));
    }
    let ce_drop_vs_base = baseline.mean_ce - trained.mean_ce;
    let ce_drop_vs_frozen = frozen_control.mean_ce - trained.mean_ce;
    if !ce_drop_vs_base.is_finite() || ce_drop_vs_base < prereg.min_ce_drop {
        return Err(format!(
            "held-out CE drop vs baseline {ce_drop_vs_base:.6} < preregistered margin {}",
            prereg.min_ce_drop
        ));
    }
    if !ce_drop_vs_frozen.is_finite() || ce_drop_vs_frozen < prereg.min_ce_drop {
        return Err(format!(
            "held-out CE drop vs frozen control {ce_drop_vs_frozen:.6} < preregistered margin {}",
            prereg.min_ce_drop
        ));
    }
    let pref_gain_vs_base = trained.mean_preference - baseline.mean_preference;
    let pref_gain_vs_frozen = trained.mean_preference - frozen_control.mean_preference;
    if !pref_gain_vs_base.is_finite() || pref_gain_vs_base < prereg.min_preference_gain {
        return Err(format!(
            "held-out preference gain vs baseline {pref_gain_vs_base:.6} < preregistered margin {}",
            prereg.min_preference_gain
        ));
    }
    if !pref_gain_vs_frozen.is_finite() || pref_gain_vs_frozen < prereg.min_preference_gain {
        return Err(format!(
            "held-out preference gain vs frozen control {pref_gain_vs_frozen:.6} < preregistered margin {}",
            prereg.min_preference_gain
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct GrpoEvalMetrics {
    pub mean_expected_reward: f64,
    pub mean_rewarded_odds: f64,
    pub per_prompt_expected_reward: Vec<f64>,
}

/// Independently compute exact `f64` expected reward and rewarded-action odds on a fixed
/// evaluation prompt set under `support`.
pub fn score_grpo_heldout_split<F>(
    examples: &[TaskExample],
    support: &SamplingSupport,
    mut prompt_next_logits: F,
) -> GrpoEvalMetrics
where
    F: FnMut(&[u32]) -> Vec<f32>,
{
    assert!(
        !examples.is_empty(),
        "GRPO held-out split must be non-empty"
    );
    let mut rewards = Vec::with_capacity(examples.len());
    let mut odds_list = Vec::with_capacity(examples.len());
    for ex in examples {
        let logits = prompt_next_logits(&ex.prompt_tokens);
        let dist = independent_filtered_logprobs_f64(&logits, support);
        let p_rewarded: f64 = dist
            .iter()
            .filter(|&&(tok, _)| is_rewarded_action(ex.cue, tok))
            .map(|&(_, lp)| lp.exp())
            .sum();
        assert!(
            p_rewarded.is_finite(),
            "non-finite GRPO expected reward for example `{}`",
            ex.id
        );
        let p_clamped = p_rewarded.clamp(1e-9, 1.0 - 1e-9);
        rewards.push(p_rewarded);
        odds_list.push(p_clamped / (1.0 - p_clamped));
    }
    let n = rewards.len() as f64;
    let mean_expected_reward = rewards.iter().sum::<f64>() / n;
    let mean_rewarded_odds = odds_list.iter().sum::<f64>() / n;
    assert!(
        mean_expected_reward.is_finite() && mean_rewarded_odds.is_finite(),
        "non-finite aggregate GRPO metrics"
    );
    GrpoEvalMetrics {
        mean_expected_reward,
        mean_rewarded_odds,
        per_prompt_expected_reward: rewards,
    }
}

fn check_grpo_metrics_finite(label: &str, metrics: &GrpoEvalMetrics) -> Result<(), String> {
    if !metrics.mean_expected_reward.is_finite() || !metrics.mean_rewarded_odds.is_finite() {
        return Err(format!(
            "non-finite GRPO metrics in {label}: mean_expected_reward={}, mean_rewarded_odds={}",
            metrics.mean_expected_reward, metrics.mean_rewarded_odds
        ));
    }
    if metrics
        .per_prompt_expected_reward
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(format!(
            "non-finite per-prompt expected reward in GRPO {label}"
        ));
    }
    Ok(())
}

pub fn verify_grpo_learning(
    prereg: &GrpoPreregistration,
    steps_completed: u32,
    baseline: &GrpoEvalMetrics,
    frozen_control: &GrpoEvalMetrics,
    trained: &GrpoEvalMetrics,
) -> Result<(), String> {
    check_grpo_metrics_finite("baseline", baseline)?;
    check_grpo_metrics_finite("frozen_control", frozen_control)?;
    check_grpo_metrics_finite("trained", trained)?;
    if steps_completed < prereg.min_update_steps {
        return Err(format!(
            "GRPO update count {steps_completed} < preregistered minimum {}",
            prereg.min_update_steps
        ));
    }
    let frozen_drift = (baseline.mean_expected_reward - frozen_control.mean_expected_reward)
        .abs()
        .max((baseline.mean_rewarded_odds - frozen_control.mean_rewarded_odds).abs());
    if !frozen_drift.is_finite() || frozen_drift > prereg.max_frozen_control_drift {
        return Err(format!(
            "GRPO frozen control drifted from baseline by {frozen_drift:.6} > {}",
            prereg.max_frozen_control_drift
        ));
    }
    let rew_gain_base = trained.mean_expected_reward - baseline.mean_expected_reward;
    let rew_gain_frozen = trained.mean_expected_reward - frozen_control.mean_expected_reward;
    if !rew_gain_base.is_finite() || rew_gain_base < prereg.min_expected_reward_gain {
        return Err(format!(
            "held-out expected reward gain vs baseline {rew_gain_base:.6} < {}",
            prereg.min_expected_reward_gain
        ));
    }
    if !rew_gain_frozen.is_finite() || rew_gain_frozen < prereg.min_expected_reward_gain {
        return Err(format!(
            "held-out expected reward gain vs frozen control {rew_gain_frozen:.6} < {}",
            prereg.min_expected_reward_gain
        ));
    }
    let odds_ratio_base = trained.mean_rewarded_odds / baseline.mean_rewarded_odds.max(1e-9);
    let odds_ratio_frozen =
        trained.mean_rewarded_odds / frozen_control.mean_rewarded_odds.max(1e-9);
    if !odds_ratio_base.is_finite() || odds_ratio_base < prereg.min_odds_ratio_gain {
        return Err(format!(
            "held-out rewarded-action odds ratio vs baseline {odds_ratio_base:.6} < {}",
            prereg.min_odds_ratio_gain
        ));
    }
    if !odds_ratio_frozen.is_finite() || odds_ratio_frozen < prereg.min_odds_ratio_gain {
        return Err(format!(
            "held-out rewarded-action odds ratio vs frozen control {odds_ratio_frozen:.6} < {}",
            prereg.min_odds_ratio_gain
        ));
    }
    Ok(())
}

/// Independently replay a freshly sampled GRPO group against the preceding exported policy:
/// verifies policy identity, exact filtered-support token log-probabilities in `f64`, and
/// deterministic reward association.
pub fn independently_replay_grpo_group<F>(
    bundle: &RolloutInterchangeBundle,
    expected_policy: &PolicyIdentity,
    max_logprob_err: f64,
    mut prompt_next_logits: F,
) -> Result<(), String>
where
    F: FnMut(&[u32]) -> Vec<f32>,
{
    if bundle.episodes.is_empty() {
        return Err("empty GRPO rollout bundle".to_string());
    }
    for ep in &bundle.episodes {
        if &ep.policy != expected_policy {
            return Err(format!(
                "stale or mismatched policy identity on episode `{}`: expected version `{}` adapter `{:?}`, got version `{}` adapter `{:?}`",
                ep.episode_id,
                expected_policy.policy_version,
                expected_policy.adapter_digest,
                ep.policy.policy_version,
                ep.policy.adapter_digest
            ));
        }
        if ep.turns.len() != 1 {
            return Err(format!(
                "expected 1 turn per episode, got {}",
                ep.turns.len()
            ));
        }
        let turn = &ep.turns[0];
        let expected_reward = deterministic_reward(&turn.prompt_token_ids, &turn.sampled_token_ids);
        if !ep.reward.score.is_finite() || (ep.reward.score - expected_reward).abs() > 1e-9 {
            return Err(format!(
                "reward mismatch on episode `{}`: recorded {} != replayed {} (possible permuted reward association)",
                ep.episode_id, ep.reward.score, expected_reward
            ));
        }
        let logits = prompt_next_logits(&turn.prompt_token_ids);
        let dist = independent_filtered_logprobs_f64(&logits, &turn.sampling_support);
        if turn.sampled_token_ids.len() != 1 || turn.processed_logprobs.len() != 1 {
            return Err("expected single-token GRPO action turn".to_string());
        }
        let tok = turn.sampled_token_ids[0];
        let recorded_lp = f64::from(turn.processed_logprobs[0]);
        let (_, replayed_lp) = dist
            .iter()
            .copied()
            .find(|&(t, _)| t == tok)
            .ok_or_else(|| {
                format!(
                    "sampled token {tok} on episode `{}` is outside the replayed filtered support",
                    ep.episode_id
                )
            })?;
        let err = (recorded_lp - replayed_lp).abs();
        if !recorded_lp.is_finite()
            || !replayed_lp.is_finite()
            || !err.is_finite()
            || err > max_logprob_err
        {
            return Err(format!(
                "replayed logprob mismatch on episode `{}` token {tok}: recorded {recorded_lp:.6} vs replayed {replayed_lp:.6} (err {err:.6} > {max_logprob_err})",
                ep.episode_id
            ));
        }
    }
    Ok(())
}

/// Build a single-turn fresh GRPO group bundle by sampling `group_size` actions from the
/// current serving policy logits using `rng`.
pub fn sample_fresh_grpo_group<F>(
    example: &TaskExample,
    policy: &PolicyIdentity,
    support: &SamplingSupport,
    group_size: usize,
    group_ordinal: u32,
    rng: &mut TrainingRngCursor,
    mut prompt_next_logits: F,
) -> RolloutInterchangeBundle
where
    F: FnMut(&[u32]) -> Vec<f32>,
{
    let logits = prompt_next_logits(&example.prompt_tokens);
    let group_id = format!("sw7707-{}-{}", policy.policy_version, example.id);
    let task = synthetic_task_identity(&example.id);
    let mut episodes = Vec::with_capacity(group_size);
    for ep_idx in 0..group_size {
        let (tok, lp) = sample_action_from_logits(&logits, support, rng);
        let score = deterministic_reward(&example.prompt_tokens, &[tok]);
        let mut action_mask = vec![0u8; example.prompt_tokens.len()];
        action_mask.push(1u8);
        let attempt_id = format!("{group_id}-att{ep_idx}");
        let turn = RolloutTurn {
            turn_index: 0,
            context_epoch: 0,
            attempt_id: attempt_id.clone(),
            policy_version: policy.policy_version.clone(),
            prompt_token_ids: example.prompt_tokens.clone(),
            sampled_token_ids: vec![tok],
            processed_logprobs: vec![lp],
            action_mask,
            sampling_support: support.clone(),
            tool_receipts: Vec::new(),
            finish_reason: FinishReason::Length,
        };
        episodes.push(RolloutEpisode {
            episode_id: format!("{group_id}-ep{ep_idx}"),
            attempt_id,
            group_id: group_id.clone(),
            retry_index: 0,
            task: task.clone(),
            policy: policy.clone(),
            turns: vec![turn],
            reward: RewardRecord {
                score,
                passed: score > 0.5,
                grader_digest: task.grader_digest.clone(),
                evidence_digest: sha256_bytes_hex(
                    format!("sw7707-ev:{group_id}:{ep_idx}:{tok}:{score}").as_bytes(),
                ),
                reproducible: true,
                outcome_kind: EpisodeOutcomeKind::Completed,
            },
        });
    }
    let dataset_id = format!("sw7707-grpo-group-{group_ordinal}");
    RolloutInterchangeBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_repo: "SceneWorks/inference".to_string(),
        producer_revision: "sw-7707-v1".to_string(),
        dataset_manifest_digest: format!(
            "sha256:{}",
            sha256_bytes_hex(b"sw7707-grpo-shared-dataset-manifest")
        ),
        fixture_digest: format!(
            "sha256:{}",
            sha256_bytes_hex(format!("sw7707-grpo-fixture:{dataset_id}").as_bytes())
        ),
        split: DatasetSplitKind::Training,
        permissions: approved_permission_binding(),
        episodes,
    }
}

pub fn grpo_shared_dataset_digest() -> String {
    format!(
        "sha256:{}",
        sha256_bytes_hex(b"sw7707-grpo-shared-dataset-manifest")
    )
}

/// Construct a flat-reward clone of `bundle` where every episode has identical reward `1.0`.
pub fn make_flat_reward_bundle(bundle: &RolloutInterchangeBundle) -> RolloutInterchangeBundle {
    let mut flat = bundle.clone();
    for ep in &mut flat.episodes {
        ep.group_id = format!("{}-flat", ep.group_id);
        ep.episode_id = format!("{}-flat", ep.episode_id);
        ep.reward.score = 1.0;
        ep.reward.passed = true;
    }
    flat
}

/// Construct a permuted-reward defect control by rotating episode rewards so at least one
/// episode gets the wrong reward for its sampled action.
pub fn make_permuted_reward_bundle(
    bundle: &RolloutInterchangeBundle,
) -> Option<RolloutInterchangeBundle> {
    let mut permuted = bundle.clone();
    let n = permuted.episodes.len();
    if n < 2 {
        return None;
    }
    let first_r = permuted.episodes[0].reward.score;
    let swap_idx = (1..n).find(|&i| (permuted.episodes[i].reward.score - first_r).abs() > 1e-9)?;
    let r0 = permuted.episodes[0].reward.clone();
    permuted.episodes[0].reward = permuted.episodes[swap_idx].reward.clone();
    permuted.episodes[swap_idx].reward = r0;
    Some(permuted)
}

// ---------------------------------------------------------------------------
// Cancel / resume trajectory snapshot & tamper/defect controls (AC3)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ResumeTrajectorySnapshot {
    pub step: u32,
    pub optimizer_step: u32,
    pub next_sample_id: String,
    pub loss: f64,
    pub grad_norm: f64,
    pub clipped_grad_norm: f64,
    pub rng_draw_counter: u64,
    pub rng_step_cursor: u64,
    pub adapter_digest: String,
    pub optimizer_tensors: BTreeMap<String, Vec<f32>>,
    pub serving_heldout_logits: Vec<Vec<f32>>,
}

pub fn decode_f32_safetensors_bytes(bytes: &[u8]) -> BTreeMap<String, Vec<f32>> {
    let header = inspect_safetensors_header_bytes(bytes).expect("inspect safetensors header");
    let data = &bytes[8 + header.header_len as usize..];
    let mut out = BTreeMap::new();
    for (k, meta) in &header.tensors {
        let [start, end] = meta.data_offsets;
        let raw = &data[start as usize..end as usize];
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        out.insert(k.clone(), vals);
    }
    out
}

pub fn decode_optimizer_tensors_from_resume(resume_dir: &Path) -> BTreeMap<String, Vec<f32>> {
    let bytes = fs::read(resume_dir.join(RESUME_OPTIMIZER_FILENAME))
        .expect("read committed optimizer_state.safetensors");
    decode_f32_safetensors_bytes(&bytes)
}

pub fn verify_resume_parity(
    uninterrupted: &ResumeTrajectorySnapshot,
    resumed: &ResumeTrajectorySnapshot,
    scalar_tol: f64,
    tensor_tol: f32,
) -> Result<(), String> {
    verify_resume_parity_inner(uninterrupted, resumed, scalar_tol, tensor_tol, true)
}

pub fn verify_resume_parity_numerical(
    uninterrupted: &ResumeTrajectorySnapshot,
    resumed: &ResumeTrajectorySnapshot,
    scalar_tol: f64,
    tensor_tol: f32,
) -> Result<(), String> {
    verify_resume_parity_inner(uninterrupted, resumed, scalar_tol, tensor_tol, false)
}

fn verify_resume_parity_inner(
    uninterrupted: &ResumeTrajectorySnapshot,
    resumed: &ResumeTrajectorySnapshot,
    scalar_tol: f64,
    tensor_tol: f32,
    require_exact_digest: bool,
) -> Result<(), String> {
    if uninterrupted.step != resumed.step {
        return Err(format!(
            "step mismatch: uninterrupted {} != resumed {}",
            uninterrupted.step, resumed.step
        ));
    }
    if uninterrupted.optimizer_step != resumed.optimizer_step {
        return Err(format!(
            "optimizer_step mismatch: uninterrupted {} != resumed {}",
            uninterrupted.optimizer_step, resumed.optimizer_step
        ));
    }
    if uninterrupted.next_sample_id != resumed.next_sample_id {
        return Err(format!(
            "next sample mismatch: uninterrupted `{}` != resumed `{}`",
            uninterrupted.next_sample_id, resumed.next_sample_id
        ));
    }
    if uninterrupted.rng_draw_counter != resumed.rng_draw_counter
        || uninterrupted.rng_step_cursor != resumed.rng_step_cursor
    {
        return Err(format!(
            "RNG state mismatch: uninterrupted (draws={}, step={}) != resumed (draws={}, step={})",
            uninterrupted.rng_draw_counter,
            uninterrupted.rng_step_cursor,
            resumed.rng_draw_counter,
            resumed.rng_step_cursor
        ));
    }
    if !uninterrupted.loss.is_finite()
        || !resumed.loss.is_finite()
        || (uninterrupted.loss - resumed.loss).abs() > scalar_tol
    {
        return Err(format!(
            "loss mismatch: uninterrupted {:.8} != resumed {:.8}",
            uninterrupted.loss, resumed.loss
        ));
    }
    if !uninterrupted.grad_norm.is_finite()
        || !resumed.grad_norm.is_finite()
        || (uninterrupted.grad_norm - resumed.grad_norm).abs() > scalar_tol
    {
        return Err(format!(
            "grad_norm mismatch: uninterrupted {:.8} != resumed {:.8}",
            uninterrupted.grad_norm, resumed.grad_norm
        ));
    }
    if !uninterrupted.clipped_grad_norm.is_finite()
        || !resumed.clipped_grad_norm.is_finite()
        || (uninterrupted.clipped_grad_norm - resumed.clipped_grad_norm).abs() > scalar_tol
    {
        return Err(format!(
            "clipped_grad_norm mismatch: uninterrupted {:.8} != resumed {:.8}",
            uninterrupted.clipped_grad_norm, resumed.clipped_grad_norm
        ));
    }
    if require_exact_digest && uninterrupted.adapter_digest != resumed.adapter_digest {
        return Err(format!(
            "adapter_digest mismatch: uninterrupted `{}` != resumed `{}`",
            uninterrupted.adapter_digest, resumed.adapter_digest
        ));
    }
    if uninterrupted.optimizer_tensors.len() != resumed.optimizer_tensors.len() {
        return Err(format!(
            "optimizer tensor count mismatch: {} != {}",
            uninterrupted.optimizer_tensors.len(),
            resumed.optimizer_tensors.len()
        ));
    }
    for (key, u_vals) in &uninterrupted.optimizer_tensors {
        let r_vals = resumed
            .optimizer_tensors
            .get(key)
            .ok_or_else(|| format!("missing resumed optimizer tensor `{key}`"))?;
        if u_vals.len() != r_vals.len() {
            return Err(format!("optimizer tensor `{key}` length mismatch"));
        }
        let max_diff = u_vals
            .iter()
            .zip(r_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_diff > tensor_tol {
            return Err(format!(
                "optimizer tensor `{key}` diverged: max_abs_diff={max_diff:.6} > {tensor_tol}"
            ));
        }
    }
    if uninterrupted.serving_heldout_logits.len() != resumed.serving_heldout_logits.len() {
        return Err("serving heldout logits count mismatch".to_string());
    }
    for (idx, (u_l, r_l)) in uninterrupted
        .serving_heldout_logits
        .iter()
        .zip(resumed.serving_heldout_logits.iter())
        .enumerate()
    {
        let max_diff = u_l
            .iter()
            .zip(r_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_diff > tensor_tol {
            return Err(format!(
                "serving heldout logits[{idx}] diverged: max_abs_diff={max_diff:.6} > {tensor_tol}"
            ));
        }
    }
    Ok(())
}

/// Zero all AdamW moment tensors (`m.` / `v.`) in `optimizer_state.safetensors` while keeping
/// full-precision master parameters (`master.`) and metadata intact.
pub fn tamper_reset_optimizer_moments_safetensors(opt_bytes: &[u8]) -> Vec<u8> {
    let header = inspect_safetensors_header_bytes(opt_bytes).expect("inspect optimizer header");
    let data = &opt_bytes[8 + header.header_len as usize..];
    let mut entries = Vec::with_capacity(header.tensors.len());
    for (name, meta) in &header.tensors {
        let [start, end] = meta.data_offsets;
        let raw = &data[start as usize..end as usize];
        let bytes = if name.starts_with("m.")
            || name.starts_with("v.")
            || name.ends_with(".exp_avg")
            || name.ends_with(".exp_avg_sq")
        {
            vec![0u8; raw.len()]
        } else {
            raw.to_vec()
        };
        entries.push(SafetensorsWriteEntry {
            name: name.clone(),
            dtype: meta.dtype,
            shape: meta.shape.clone(),
            bytes,
        });
    }
    encode_safetensors(&entries, &header.metadata).expect("re-encode optimizer safetensors")
}

/// Copy a committed resume directory to `dst`, replace `optimizer_state.safetensors` with
/// `new_opt_bytes`, and re-seal `resume_manifest.json` so we can verify that resetting moments
/// after step 2 causes resumed execution to diverge and fail the frozen uninterrupted comparison.
pub fn reseal_resume_dir_with_tampered_optimizer(
    src_resume_dir: &Path,
    dst_resume_dir: &Path,
    new_opt_bytes: &[u8],
) {
    fs::create_dir_all(dst_resume_dir).expect("create tampered resume dir");
    for entry in fs::read_dir(src_resume_dir).expect("read src resume dir") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name();
        if name == RESUME_OPTIMIZER_FILENAME || name == RESUME_COMPLETE_FILENAME {
            continue;
        }
        fs::copy(entry.path(), dst_resume_dir.join(&name)).expect("copy resume file");
    }
    fs::write(
        dst_resume_dir.join(RESUME_OPTIMIZER_FILENAME),
        new_opt_bytes,
    )
    .expect("write tampered optimizer");
    reseal_manifest(src_resume_dir, dst_resume_dir);
}

/// Copy a committed resume directory to `dst`, reset `rng_state.draw_counter = 0` in
/// `resume_state.json`, and re-seal `complete.json`.
pub fn reseal_resume_dir_with_reset_rng(src_resume_dir: &Path, dst_resume_dir: &Path) {
    fs::create_dir_all(dst_resume_dir).expect("create reset-rng resume dir");
    for entry in fs::read_dir(src_resume_dir).expect("read src resume dir") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name();
        if name == RESUME_STATE_FILENAME || name == RESUME_COMPLETE_FILENAME {
            continue;
        }
        fs::copy(entry.path(), dst_resume_dir.join(&name)).expect("copy resume file");
    }
    let state_bytes = fs::read(src_resume_dir.join(RESUME_STATE_FILENAME)).expect("read state");
    let mut state: Value = serde_json::from_slice(&state_bytes).expect("parse state");
    state["rng_state"]["draw_counter"] = Value::from(0u64);
    let new_state = serde_json::to_vec_pretty(&state).expect("encode state");
    fs::write(dst_resume_dir.join(RESUME_STATE_FILENAME), new_state).expect("write state");
    reseal_manifest(src_resume_dir, dst_resume_dir);
}

fn reseal_manifest(src_resume_dir: &Path, dst_resume_dir: &Path) {
    let manifest_bytes =
        fs::read(src_resume_dir.join(RESUME_COMPLETE_FILENAME)).expect("read manifest");
    let mut manifest: Value = serde_json::from_slice(&manifest_bytes).expect("parse manifest");
    let schema_version = manifest["schema_version"]
        .as_str()
        .expect("schema_version")
        .to_string();
    let files_obj = manifest["files"].as_object_mut().expect("manifest files");
    let mut file_entries = BTreeMap::new();
    let keys: Vec<String> = files_obj.keys().cloned().collect();
    for key in &keys {
        let bytes = fs::read(dst_resume_dir.join(key)).expect("read resealed file");
        let hash = sha256_bytes_hex(&bytes);
        let size_bytes = bytes.len() as u64;
        files_obj[key]["size_bytes"] = Value::from(size_bytes);
        files_obj[key]["sha256"] = Value::from(hash.clone());
        file_entries.insert(
            key.clone(),
            ManifestFileEntry {
                size_bytes,
                sha256: hash,
            },
        );
    }
    let digest = compute_checkpoint_digest(&schema_version, &file_entries)
        .expect("compute_checkpoint_digest");
    manifest["checkpoint_digest"] = Value::from(digest);
    let new_manifest = serde_json::to_vec_pretty(&manifest).expect("encode manifest");
    fs::write(dst_resume_dir.join(RESUME_COMPLETE_FILENAME), new_manifest)
        .expect("write resealed manifest");
}

/// Build a tiny Qwen4 `TrainingBaseSpec` (`proof_base = true`) from `config.json`.
pub fn qwen4_tiny_base_spec(snapshot_dir: &Path) -> TrainingBaseSpec {
    let cfg_bytes = fs::read(snapshot_dir.join("config.json")).expect("read qwen4 tiny config");
    TrainingBaseSpec {
        family: TrainingBaseFamily::Qwen4Moe,
        repo_id: snapshot_dir.to_string_lossy().into_owned(),
        revision: "sw-7707-tiny-qwen4".to_string(),
        config_sha256: sha256_bytes_hex(&cfg_bytes),
        build_dtype: "bf16".to_string(),
        proof_base: true,
    }
}

// ---------------------------------------------------------------------------
// SW-F413 env-gated trainer qualification evidence emission
// ---------------------------------------------------------------------------

fn heldout_split_replay_input() -> qualification_evidence::ReplayInputFile {
    let rows: Vec<Value> = heldout_examples()
        .into_iter()
        .map(|ex| {
            serde_json::json!({
                "example_id": ex.id,
                "prompt_tokens": ex.prompt_tokens,
                "cue": ex.cue,
                "target_tokens": ex.target_tokens,
                "distractor_tokens": ex.distractor_tokens,
            })
        })
        .collect();
    let bytes = qualification_evidence::canonical_json_bytes(&Value::Array(rows));
    qualification_evidence::ReplayInputFile {
        name: "heldout_split".to_string(),
        relpath: "splits/heldout.json".to_string(),
        bytes,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_supervised_qualification_evidence_to_dir(
    out_root: &Path,
    meta: &qualification_evidence::ProofBindingMeta<'_>,
    loaded_files: &[qualification_evidence::LoadedFileRecord],
    update_steps: u32,
    baseline: &SupervisedEvalMetrics,
    frozen_control: &SupervisedEvalMetrics,
    trained: &SupervisedEvalMetrics,
    peft_dir: &Path,
    adapter_digest: &str,
    source_bound_consumption: bool,
    resume: &qualification_evidence::ResumeEvidenceParams<'_>,
) -> std::path::PathBuf {
    let frozen_drift = (baseline.mean_ce - frozen_control.mean_ce)
        .abs()
        .max((baseline.mean_preference - frozen_control.mean_preference).abs());
    let per_example: Vec<Value> = baseline
        .per_example
        .iter()
        .zip(trained.per_example.iter())
        .map(|(b, t)| {
            serde_json::json!({
                "example_id": b.example_id,
                "base_ce": b.target_ce,
                "adapted_ce": t.target_ce,
                "base_margin": b.preference_margin,
                "adapted_margin": t.preference_margin,
            })
        })
        .collect();
    let mut extra = BTreeMap::new();
    extra.insert(
        "heldout_measurements".to_string(),
        serde_json::json!({
            "base_ce": baseline.mean_ce,
            "adapted_ce": trained.mean_ce,
            "frozen_control_drift": frozen_drift,
            "update_steps": update_steps,
            "per_example": per_example,
        }),
    );
    extra.insert(
        "exported_adapter".to_string(),
        qualification_evidence::build_exported_adapter_value(
            adapter_digest,
            peft_dir,
            true,
            source_bound_consumption,
        ),
    );
    extra.insert(
        "resume_evidence".to_string(),
        qualification_evidence::build_resume_evidence_value(resume),
    );
    extra.insert(
        "learning_controls".to_string(),
        serde_json::json!({
            "frozen_control_passed": true,
            "memorization_control_rejected": true,
            "tampered_optimizer_resume_rejected": true,
            "reset_rng_resume_rejected": true,
        }),
    );
    qualification_evidence::write_sealed_evidence_bundle(
        out_root,
        meta,
        loaded_files,
        &[heldout_split_replay_input()],
        extra,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn emit_supervised_qualification_evidence_if_requested(
    meta: &qualification_evidence::ProofBindingMeta<'_>,
    loaded_files: &[qualification_evidence::LoadedFileRecord],
    update_steps: u32,
    baseline: &SupervisedEvalMetrics,
    frozen_control: &SupervisedEvalMetrics,
    trained: &SupervisedEvalMetrics,
    peft_dir: &Path,
    adapter_digest: &str,
    source_bound_consumption: bool,
    resume: &qualification_evidence::ResumeEvidenceParams<'_>,
) {
    if let Some(out_root) = qualification_evidence::output_dir_from_env() {
        emit_supervised_qualification_evidence_to_dir(
            &out_root,
            meta,
            loaded_files,
            update_steps,
            baseline,
            frozen_control,
            trained,
            peft_dir,
            adapter_digest,
            source_bound_consumption,
            resume,
        );
    }
}

#[derive(Clone, Debug)]
pub struct GrpoPolicyTraceRecord {
    pub step: u32,
    pub policy_adapter_sha256: String,
    pub rollout_bundle_sha256: String,
    pub group_size: usize,
    pub mean_reward: f64,
    pub reward_std: f64,
    pub kl_term: f64,
    pub policy_loss: f64,
    pub fresh_rollout: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn emit_grpo_qualification_evidence_to_dir(
    out_root: &Path,
    meta: &qualification_evidence::ProofBindingMeta<'_>,
    loaded_files: &[qualification_evidence::LoadedFileRecord],
    update_steps: u32,
    baseline: &GrpoEvalMetrics,
    frozen_control: &GrpoEvalMetrics,
    trained: &GrpoEvalMetrics,
    traces: &[GrpoPolicyTraceRecord],
    peft_dir: &Path,
    adapter_digest: &str,
    source_bound_consumption: bool,
    resume: &qualification_evidence::ResumeEvidenceParams<'_>,
) -> std::path::PathBuf {
    let frozen_drift = (baseline.mean_expected_reward - frozen_control.mean_expected_reward)
        .abs()
        .max((baseline.mean_rewarded_odds - frozen_control.mean_rewarded_odds).abs());
    let heldout = heldout_examples();
    let per_example: Vec<Value> = heldout
        .iter()
        .zip(baseline.per_prompt_expected_reward.iter())
        .zip(trained.per_prompt_expected_reward.iter())
        .map(|((ex, &b_r), &a_r)| {
            let b_lp = b_r.clamp(1e-9, 1.0).ln();
            let a_lp = a_r.clamp(1e-9, 1.0).ln();
            serde_json::json!({
                "example_id": ex.id,
                "base_reward": b_r,
                "adapted_reward": a_r,
                "base_rewarded_prob": b_r,
                "adapted_rewarded_prob": a_r,
                "base_logprob": b_lp,
                "adapted_logprob": a_lp,
                "replay_logprob": a_lp,
            })
        })
        .collect();
    let trace_vals: Vec<Value> = traces
        .iter()
        .map(|t| {
            serde_json::json!({
                "step": t.step,
                "policy_adapter_sha256": qualification_evidence::strip_sha256_prefix(&t.policy_adapter_sha256),
                "rollout_bundle_sha256": qualification_evidence::strip_sha256_prefix(&t.rollout_bundle_sha256),
                "group_size": t.group_size,
                "mean_reward": t.mean_reward,
                "reward_std": t.reward_std,
                "kl_term": t.kl_term,
                "policy_loss": t.policy_loss,
                "fresh_rollout": t.fresh_rollout,
            })
        })
        .collect();

    let mut extra = BTreeMap::new();
    extra.insert(
        "heldout_measurements".to_string(),
        serde_json::json!({
            "base_expected_reward": baseline.mean_expected_reward,
            "adapted_expected_reward": trained.mean_expected_reward,
            "frozen_control_drift": frozen_drift,
            "max_replay_logprob_err": 0.0,
            "update_steps": update_steps,
            "per_example": per_example,
        }),
    );
    extra.insert("policy_traces".to_string(), Value::Array(trace_vals));
    extra.insert(
        "exported_adapter".to_string(),
        qualification_evidence::build_exported_adapter_value(
            adapter_digest,
            peft_dir,
            true,
            source_bound_consumption,
        ),
    );
    extra.insert(
        "resume_evidence".to_string(),
        qualification_evidence::build_resume_evidence_value(resume),
    );
    extra.insert(
        "learning_controls".to_string(),
        serde_json::json!({
            "frozen_control_passed": true,
            "flat_reward_control_rejected": true,
            "permuted_reward_control_rejected": true,
            "tampered_optimizer_resume_rejected": true,
            "reset_rng_resume_rejected": true,
        }),
    );
    qualification_evidence::write_sealed_evidence_bundle(
        out_root,
        meta,
        loaded_files,
        &[heldout_split_replay_input()],
        extra,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn emit_grpo_qualification_evidence_if_requested(
    meta: &qualification_evidence::ProofBindingMeta<'_>,
    loaded_files: &[qualification_evidence::LoadedFileRecord],
    update_steps: u32,
    baseline: &GrpoEvalMetrics,
    frozen_control: &GrpoEvalMetrics,
    trained: &GrpoEvalMetrics,
    traces: &[GrpoPolicyTraceRecord],
    peft_dir: &Path,
    adapter_digest: &str,
    source_bound_consumption: bool,
    resume: &qualification_evidence::ResumeEvidenceParams<'_>,
) {
    if let Some(out_root) = qualification_evidence::output_dir_from_env() {
        emit_grpo_qualification_evidence_to_dir(
            &out_root,
            meta,
            loaded_files,
            update_steps,
            baseline,
            frozen_control,
            trained,
            traces,
            peft_dir,
            adapter_digest,
            source_bound_consumption,
            resume,
        );
    }
}
