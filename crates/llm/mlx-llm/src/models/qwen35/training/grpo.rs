//! Native MLX GRPO training runner with exact clipped surrogate + optional Schulman k3 KL loss,
//! fail-closed group validation, flat-reward no-update handling, committed policy/optimizer/RNG
//! resume, cooperative cancellation, and separated PEFT 0.22 export (`SW-7299`, `SW-F383` E6).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use core_llm::training::{
    checkpoint_artifact_dirs, next_grpo_policy_version, read_and_validate_resume,
    read_committed_optimizer_bytes, sha256_bytes_hex, validate_grpo_job_and_bundle,
    validate_grpo_job_spec, validate_grpo_resume_invariants, verify_resume_peft_binding,
    write_cancelled_resume_unique, write_committed_resume, CommittedResumeReceipt,
    GrpoGroupEligibility, GrpoGroupStepRecord, GrpoJobOptions, GrpoJobReport, GrpoJobStatus,
    GrpoNumericalGuardActivations, GrpoProvenanceAccumulator, GrpoProvenanceReport,
    GrpoResourceProvenance, NativeTrainingJobSpec, PeftExportConfig, PeftExportReceipt,
    PolicyIdentity, PolicyResumeState, ResumeWriteInput, RngResumeState, RolloutInterchangeBundle,
    TrainingContractError, TrainingMetricsSnapshot, TrainingRngCursor, RESUME_OPTIMIZER_FILENAME,
};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::add;
use mlx_rs::Dtype;
use serde_json::Value;

use crate::error::Error;
use crate::primitives::weights::Weights;

use super::super::{with_compute_dtype, Qwen35Config, Qwen35Model};
use super::supervised::{restore_lora_params_and_optimizer_from_resume, MlxAdamW};
use super::{
    admit_qwen_training_before_load, is_non_decoder_tensor, MlxGrpoTurnInput,
    QwenDifferentiableOptions, QwenLoraParams, QwenTrainingError, QwenTrainingSession,
};

#[derive(Clone, Debug)]
struct LastCommittedGrpoSnapshot {
    step: u32,
    optimizer_step: u32,
    peft_receipt: PeftExportReceipt,
    resume_receipt: CommittedResumeReceipt,
    policy_state: PolicyResumeState,
    rng_state: RngResumeState,
    metrics: TrainingMetricsSnapshot,
    optimizer_state_sha256: String,
}

/// Run a complete native MLX GRPO LoRA job directly from a bf16 base checkpoint directory on disk.
///
/// Enforces pre-load bf16-only and memory-budget admission via [`admit_qwen_training_before_load`]
/// BEFORE loading any model weights, then executes [`run_grpo_job_on_model_with_provider`].
pub fn run_grpo_job_from_snapshot<F>(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    diff_options: QwenDifferentiableOptions,
    available_memory_bytes: u64,
    next_group: F,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    options.validate()?;
    validate_grpo_job_spec(job)?;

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

    run_grpo_job_on_model_with_provider_inner(
        &model,
        job,
        options,
        diff_options,
        true,
        breakdown.total_required_bytes,
        next_group,
    )
}

/// Run a native MLX GRPO LoRA job over a fixed slice of pre-collected rollout groups against an
/// already-loaded [`Qwen35Model`].
pub fn run_grpo_job_on_model(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    groups: &[RolloutInterchangeBundle],
    options: &GrpoJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
) -> Result<GrpoJobReport, QwenTrainingError> {
    if !enforce_bf16_base && !job.base.proof_base {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "enforce_bf16_base=false is only permitted when job.base.proof_base=true"
                .to_string(),
        });
    }
    let mut cursor = 0usize;
    run_grpo_job_on_model_with_provider_inner(
        model,
        job,
        options,
        diff_options,
        enforce_bf16_base,
        0,
        |_policy, _rng, _group_ordinal| {
            if cursor < groups.len() {
                let bundle = groups[cursor].clone();
                cursor += 1;
                Ok(Some(bundle))
            } else {
                Ok(None)
            }
        },
    )
}

/// Run a native MLX GRPO LoRA job against an already-loaded [`Qwen35Model`] using a live
/// closed-loop rollout group provider closure.
pub fn run_grpo_job_on_model_with_provider<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
    memory_estimate_device_bytes: u64,
    next_group: F,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    if !enforce_bf16_base && !job.base.proof_base {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "enforce_bf16_base=false is only permitted when job.base.proof_base=true"
                .to_string(),
        });
    }
    run_grpo_job_on_model_with_provider_inner(
        model,
        job,
        options,
        diff_options,
        enforce_bf16_base,
        memory_estimate_device_bytes,
        next_group,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_grpo_job_on_model_with_provider_and_state_observer<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
    memory_estimate_device_bytes: u64,
    next_group: F,
    on_exit: impl FnMut(&QwenLoraParams, &[u8]) -> Result<(), QwenTrainingError>,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    if !enforce_bf16_base && !job.base.proof_base {
        return Err(QwenTrainingError::NonBf16BaseRefused {
            reason: "enforce_bf16_base=false is only permitted when job.base.proof_base=true"
                .to_string(),
        });
    }
    options.validate()?;
    validate_grpo_job_spec(job)?;
    let session = QwenTrainingSession::new_inner(model, job, diff_options, enforce_bf16_base)?;
    run_session_with_state_observer(
        &session,
        job,
        options,
        memory_estimate_device_bytes,
        false,
        None,
        next_group,
        on_exit,
    )
}

fn run_grpo_job_on_model_with_provider_inner<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    diff_options: QwenDifferentiableOptions,
    enforce_bf16_base: bool,
    memory_estimate_device_bytes: u64,
    next_group: F,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    options.validate()?;
    validate_grpo_job_spec(job)?;
    let session = QwenTrainingSession::new_inner(model, job, diff_options, enforce_bf16_base)?;
    run_session(
        &session,
        job,
        options,
        memory_estimate_device_bytes,
        false,
        None,
        next_group,
    )
}

fn finish_status(
    options: &GrpoJobOptions,
    job: &NativeTrainingJobSpec,
    stopped: bool,
    last_committed: Option<&LastCommittedGrpoSnapshot>,
) -> Result<GrpoJobStatus, QwenTrainingError> {
    // Glimmer also observes a stop raised while publishing the terminal step.
    // Existing Qwen jobs retain their pre-update cancellation boundaries.
    if stopped
        || (job.base.family == super::TrainingBaseFamily::Glimmer && options.cancel.is_cancelled())
    {
        Ok(GrpoJobStatus::Cancelled {
            last_committed_step: last_committed.map_or(0, |snap| snap.step),
            cancelled_resume_dir: record_cancelled_grpo_marker(options, job, last_committed)?,
        })
    } else {
        Ok(GrpoJobStatus::Completed)
    }
}

/// Accumulate each completed history in FP32 before clipping.
pub(super) fn accumulate_turn_grads(
    accum_grads: &mut Option<QwenLoraParams>,
    grads: QwenLoraParams,
) -> Result<(), QwenTrainingError> {
    match accum_grads {
        None => {
            let mut first = HashMap::with_capacity(grads.len());
            for (k, g) in grads {
                first.insert(k, g.as_dtype(Dtype::Float32)?);
            }
            MlxExecPolicy::new()
                .materialize_all(first.values())
                .map_err(Error::from)?;
            *accum_grads = Some(first);
        }
        Some(acc) => {
            for (k, g) in grads {
                let g_f32 = g.as_dtype(Dtype::Float32)?;
                let prev = acc.get(&k).ok_or_else(|| QwenTrainingError::InvalidBatch {
                    reason: format!("missing accumulated gradient key `{k}`"),
                })?;
                acc.insert(k, add(prev, &g_f32)?);
            }
            MlxExecPolicy::new()
                .materialize_all(acc.values())
                .map_err(Error::from)?;
        }
    }
    mlx_rs::memory::clear_cache();
    Ok(())
}

// The ignored native proof can observe the actual paired commit and request
// cancellation before the legacy marker control runs. Ordinary callers pass
// None and no external draw callback runs after a staged commit.
pub(super) type CommitObserver<'a> = &'a mut dyn FnMut(&PolicyIdentity, &TrainingRngCursor);

pub(super) fn run_session<F>(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    memory_estimate_device_bytes: u64,
    stop_after_commit: bool,
    observe_commit: Option<CommitObserver<'_>>,
    next_group: F,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    run_session_inner(
        session,
        job,
        options,
        memory_estimate_device_bytes,
        stop_after_commit,
        observe_commit,
        next_group,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
        None,
    )
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(super) fn run_session_for_audit<F>(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    next_group: F,
    initial_adapter: &std::collections::BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    on_step_grads: &mut dyn FnMut(u32, &std::collections::BTreeMap<String, Vec<f32>>),
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    run_session_inner(
        session,
        job,
        options,
        0,
        false,
        None,
        next_group,
        Some(initial_adapter),
        Some(on_step_grads),
        None,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_session_with_state_observer<F>(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    memory_estimate_device_bytes: u64,
    stop_after_commit: bool,
    observe_commit: Option<CommitObserver<'_>>,
    next_group: F,
    mut on_exit: impl FnMut(&QwenLoraParams, &[u8]) -> Result<(), QwenTrainingError>,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    run_session_inner(
        session,
        job,
        options,
        memory_estimate_device_bytes,
        stop_after_commit,
        observe_commit,
        next_group,
        None,
        None,
        Some(&mut on_exit),
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_session_inner<F>(
    session: &impl super::NativeSession,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    memory_estimate_device_bytes: u64,
    stop_after_commit: bool,
    mut observe_commit: Option<CommitObserver<'_>>,
    mut next_group: F,
    #[cfg(test)] initial_adapter: Option<
        &std::collections::BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    >,
    #[cfg(test)] mut on_step_grads: Option<
        &mut dyn FnMut(u32, &std::collections::BTreeMap<String, Vec<f32>>),
    >,
    on_exit: Option<&mut dyn FnMut(&QwenLoraParams, &[u8]) -> Result<(), QwenTrainingError>>,
) -> Result<GrpoJobReport, QwenTrainingError>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> Result<Option<RolloutInterchangeBundle>, QwenTrainingError>,
{
    let grpo = validate_grpo_job_spec(job)?.clone();
    let job_identity_digest = job.identity_digest()?;
    let frozen_base_digest_before = session.digest()?;

    // Fresh initialization OR strictly validated committed resume.
    let (
        mut params,
        mut optimizer,
        mut rng,
        mut policy_state,
        mut active_adapter_digest,
        mut total_tokens,
        mut last_committed,
    ) = if let Some(src) = &options.resume_from {
        let bundle = read_and_validate_resume(&src.resume_dir, job)?;
        let peft_receipt = verify_resume_peft_binding(&src.peft_dir, &bundle)?;
        validate_grpo_resume_invariants(&bundle, job, &options.initial_policy_version)?;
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
        let adapter_digest = peft_receipt.adapter_digest.clone();
        let committed = LastCommittedGrpoSnapshot {
            step: bundle.state.step,
            optimizer_step: bundle.state.optimizer_step,
            peft_receipt,
            resume_receipt: receipt,
            policy_state: bundle.policy_state.clone(),
            rng_state: bundle.state.rng_state.clone(),
            metrics: bundle.state.metrics.clone(),
            optimizer_state_sha256,
        };
        (
            params,
            optimizer,
            rng,
            bundle.policy_state,
            Some(adapter_digest),
            bundle.state.metrics.tokens_processed,
            Some(committed),
        )
    } else {
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut params = session.targets().init_params(Dtype::Float32)?;
        #[cfg(test)]
        if let Some(init_map) = initial_adapter {
            for (k, arr) in params.iter_mut() {
                let (shape, vals) =
                    init_map
                        .get(k.as_ref())
                        .ok_or_else(|| QwenTrainingError::InvalidBatch {
                            reason: format!("missing audit initial_adapter key `{k}`"),
                        })?;
                let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                *arr = mlx_rs::Array::from_slice(vals, &shape_i32);
            }
            MlxExecPolicy::new()
                .materialize_all(params.values())
                .map_err(Error::from)?;
        }
        let optimizer = MlxAdamW::new(session.targets(), job.optimizer.clone())?;
        let rng = TrainingRngCursor::new(job.seed);
        let policy_state = PolicyResumeState {
            policy_version: options.initial_policy_version.trim().to_string(),
            accepted_groups: 0,
            rejected_groups: 0,
            flat_reward_groups: 0,
            last_committed_group_ids: Vec::new(),
            last_committed_episode_ids: Vec::new(),
        };
        (params, optimizer, rng, policy_state, None, 0u64, None)
    };

    let peft_export_config = PeftExportConfig {
        base_family: job.base.family,
        base_model_name_or_path: job.base.repo_id.clone(),
        base_revision: Some(job.base.revision.clone()),
        lora: job.lora.clone(),
    };

    let mut step_records = Vec::new();
    let mut provenance_acc = GrpoProvenanceAccumulator::default();
    let mut stopped = false;
    let mut groups_processed = 0u64;
    let initial_optimizer_step = optimizer.step_count();

    while optimizer.step_count() < job.max_steps {
        if options.cancel.is_cancelled() {
            stopped = true;
            break;
        }

        let expected_policy = PolicyIdentity {
            policy_version: policy_state.policy_version.clone(),
            base_family: job.base.family,
            base_model_repo: job.base.repo_id.clone(),
            base_model_revision: job.base.revision.clone(),
            base_config_sha256: job.base.config_sha256.clone(),
            adapter_digest: active_adapter_digest.clone(),
            template: job.template.clone(),
        };

        let group_ordinal = (groups_processed as u32).saturating_add(1);
        let Some(bundle) = next_group(&expected_policy, &mut rng, group_ordinal)? else {
            break;
        };

        // Fail-closed validation of permissions, split, dataset identity, exact policy identity,
        // task identity, group completeness, outcome kinds, reproducibility, and eligibility.
        let (validated_bundle, eligibility) = validate_grpo_job_and_bundle(
            job,
            &bundle,
            &expected_policy,
            &options.permission_authority,
        )?;

        let episode_ids: Vec<String> = bundle
            .episodes
            .iter()
            .map(|e| e.episode_id.clone())
            .collect();
        let rewards: Vec<f64> = bundle.episodes.iter().map(|e| e.reward.score).collect();

        match eligibility {
            GrpoGroupEligibility::FlatReward {
                group_id,
                mean_reward,
            } => {
                provenance_acc.record_bundle(&bundle);
                groups_processed = groups_processed.saturating_add(1);
                policy_state.flat_reward_groups = policy_state.flat_reward_groups.saturating_add(1);
                step_records.push(GrpoGroupStepRecord {
                    step: optimizer.step_count(),
                    group_index: group_ordinal,
                    group_id,
                    episode_ids,
                    behavior_policy_version: policy_state.policy_version.clone(),
                    post_step_policy_version: policy_state.policy_version.clone(),
                    skipped_flat_reward: true,
                    rewards,
                    advantages: vec![0.0; bundle.episodes.len()],
                    mean_reward,
                    std_reward: 0.0,
                    total_loss: 0.0,
                    policy_loss: 0.0,
                    mean_kl: 0.0,
                    clipped_fraction: 0.0,
                    grad_norm: 0.0,
                    clipped_grad_norm: 0.0,
                    trainable_tokens: validated_bundle.trainable_token_count as u64,
                    rng_draw_counter: rng.draw_counter(),
                    numerical_guard_activations: GrpoNumericalGuardActivations::default(),
                });
                continue;
            }
            GrpoGroupEligibility::Eligible {
                group_id,
                advantages,
                mean_reward,
                std_reward,
            } => {
                let group_trainable_tokens = validated_bundle.trainable_token_count;
                if group_trainable_tokens == 0 {
                    return Err(QwenTrainingError::EmptyLossMask);
                }
                let group_denom_f64 = group_trainable_tokens as f64;
                let group_denom_f32 = group_trainable_tokens as f32;

                let mut accum_grads: Option<QwenLoraParams> = None;
                let mut total_loss_sum = 0.0f64;
                let mut policy_loss_sum = 0.0f64;
                let mut kl_sum = 0.0f64;
                let mut clipped_tokens = 0usize;
                let mut numerical_guard_activations = GrpoNumericalGuardActivations::default();

                let actions = bundle
                    .episodes
                    .iter()
                    .zip(&advantages)
                    .flat_map(|(episode, &adv)| episode.turns.iter().map(move |turn| (turn, adv)));
                let histories = if job.base.family == super::TrainingBaseFamily::Glimmer {
                    core_llm::training::glimmer_objective::histories(actions).map_err(|reason| {
                        QwenTrainingError::InvalidBatch {
                            reason: reason.into(),
                        }
                    })?
                } else {
                    // Preserve Qwen order and its original per-turn projection VJP.
                    actions.map(|one| vec![one]).collect()
                };
                for history in histories {
                    if options.cancel.is_cancelled() {
                        stopped = true;
                        break;
                    }
                    let arrays = history
                        .iter()
                        .map(|(turn, _)| build_turn_arrays(turn))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut inputs = history
                        .iter()
                        .zip(&arrays)
                        .map(|(&(turn, adv), values)| MlxGrpoTurnInput {
                            input_ids: &values.input_ids,
                            prompt_len: turn.prompt_token_ids.len(),
                            sampled_ids: &values.sampled_ids,
                            behavior_logprobs: &turn.processed_logprobs,
                            ref_logprobs: None,
                            sampled_action_mask: &values.sampled_mask,
                            sampling_support: &turn.sampling_support,
                            advantage: adv as f32,
                            clip_eps_low: grpo.clip_eps_low as f32,
                            clip_eps_high: grpo.clip_eps_high as f32,
                            kl_beta: grpo.kl_beta,
                            group_token_denom: group_denom_f32,
                        })
                        .collect::<Vec<_>>();
                    let Some((outputs, grads)) = super::completed_work(
                        session.grpo_history_value_and_grad(&mut inputs, &params),
                        &options.cancel,
                    )?
                    else {
                        stopped = true;
                        break;
                    };
                    for ((turn, _), turn_out) in history.iter().zip(outputs) {
                        if !turn_out.total_loss_contrib.is_finite() {
                            let episode = bundle
                                .episodes
                                .iter()
                                .find(|e| e.turns.iter().any(|other| std::ptr::eq(other, *turn)))
                                .expect("turn belongs to the validated bundle");
                            return Err(QwenTrainingError::InvalidBatch {
                                reason: format!(
                                    "non-finite GRPO loss ({}) on group `{group_id}` episode `{}` turn {}",
                                    turn_out.total_loss_contrib, episode.episode_id, turn.turn_index
                                ),
                            });
                        }
                        total_loss_sum += turn_out.total_loss_contrib;
                        policy_loss_sum += turn_out.policy_loss_sum;
                        kl_sum += turn_out.kl_sum;
                        clipped_tokens = clipped_tokens.saturating_add(turn_out.clipped_tokens);
                        numerical_guard_activations = numerical_guard_activations
                            .saturating_add(turn_out.numerical_guard_activations);
                    }
                    accumulate_turn_grads(&mut accum_grads, grads)?;
                }

                if stopped || options.cancel.is_cancelled() {
                    drop(accum_grads);
                    mlx_rs::memory::clear_cache();
                    stopped = true;
                    break;
                }

                let grads = accum_grads.ok_or_else(|| QwenTrainingError::InvalidBatch {
                    reason: format!("eligible GRPO group `{group_id}` produced zero gradients"),
                })?;

                if job.base.family == super::TrainingBaseFamily::Glimmer {
                    let step = optimizer.step_count() + 1;
                    let (peft, resume) = if stop_after_commit {
                        (
                            options.peft_output_dir.clone(),
                            options.resume_output_dir.clone(),
                        )
                    } else {
                        checkpoint_artifact_dirs(
                            &options.peft_output_dir,
                            &options.resume_output_dir,
                            step,
                            job.max_steps,
                        )?
                    };
                    core_llm::training::ensure_new_checkpoint_dirs(&peft, &resume)?;
                    if options.cancel.is_cancelled() {
                        stopped = true;
                        break;
                    }
                }
                #[cfg(test)]
                if let Some(hook) = on_step_grads.as_deref_mut() {
                    let mut host_grads = std::collections::BTreeMap::new();
                    for (k, g) in &grads {
                        let gf = crate::primitives::contiguous(&g.as_dtype(Dtype::Float32)?)?;
                        MlxExecPolicy::new().materialize(&gf).map_err(Error::from)?;
                        host_grads.insert(k.to_string(), gf.as_slice::<f32>().to_vec());
                    }
                    hook(optimizer.step_count() + 1, &host_grads);
                }
                // A stop arriving during the update must see the completed PEFT and
                // resume pair. Do not poll between optimizer mutation and publication.
                let opt_out = optimizer.apply_step(session.targets(), &mut params, &grads)?;
                drop(grads);
                mlx_rs::memory::clear_cache();

                provenance_acc.record_bundle(&bundle);
                groups_processed = groups_processed.saturating_add(1);
                let completed_step = opt_out.optimizer_step;
                rng.set_step_cursor(u64::from(completed_step));

                let behavior_pv = policy_state.policy_version.clone();
                let next_pv =
                    next_grpo_policy_version(&options.initial_policy_version, completed_step);
                policy_state.policy_version = next_pv.clone();
                policy_state.accepted_groups = policy_state.accepted_groups.saturating_add(1);
                policy_state.last_committed_group_ids = vec![group_id.clone()];
                policy_state.last_committed_episode_ids = episode_ids.clone();

                let policy_loss = policy_loss_sum / group_denom_f64;
                let mean_kl = (kl_sum / group_denom_f64).max(0.0);
                let clipped_fraction = (clipped_tokens as f64) / group_denom_f64;
                total_tokens = total_tokens.saturating_add(group_trainable_tokens as u64);

                let metrics = TrainingMetricsSnapshot {
                    loss: total_loss_sum,
                    mean_reward: Some(mean_reward),
                    kl_divergence: Some(mean_kl),
                    grad_norm: opt_out.grad_norm,
                    tokens_processed: total_tokens,
                };

                step_records.push(GrpoGroupStepRecord {
                    step: completed_step,
                    group_index: group_ordinal,
                    group_id,
                    episode_ids,
                    behavior_policy_version: behavior_pv,
                    post_step_policy_version: next_pv,
                    skipped_flat_reward: false,
                    rewards,
                    advantages,
                    mean_reward,
                    std_reward,
                    total_loss: total_loss_sum,
                    policy_loss,
                    mean_kl,
                    clipped_fraction,
                    grad_norm: opt_out.grad_norm,
                    clipped_grad_norm: opt_out.clipped_grad_norm,
                    trainable_tokens: group_trainable_tokens as u64,
                    rng_draw_counter: rng.draw_counter(),
                    numerical_guard_activations,
                });

                let should_commit = (options.checkpoint_every_steps > 0
                    && completed_step % options.checkpoint_every_steps == 0)
                    || completed_step == job.max_steps;
                if should_commit {
                    mlx_rs::memory::clear_cache();
                    let (peft_dir, resume_dir) = if stop_after_commit {
                        // Each ordinary Glimmer stage owns its own caller-supplied pair.
                        (
                            options.peft_output_dir.clone(),
                            options.resume_output_dir.clone(),
                        )
                    } else {
                        checkpoint_artifact_dirs(
                            &options.peft_output_dir,
                            &options.resume_output_dir,
                            completed_step,
                            job.max_steps,
                        )?
                    };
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
                        let receipt =
                            session.write_adapter(&peft_dir, &peft_export_config, &payloads)?;
                        payloads.clear();
                        mlx_rs::memory::clear_cache();
                        Some(receipt)
                    };
                    let opt_bytes = optimizer
                        .to_safetensors_bytes_with_master_params(session.targets(), &params)?;
                    let optimizer_state_sha256 = sha256_bytes_hex(&opt_bytes);
                    let committed_rng_state = rng.state();
                    let committed_policy_state = policy_state.clone();
                    let resume_input = ResumeWriteInput {
                        step: completed_step,
                        optimizer_step: completed_step,
                        policy_state: committed_policy_state.clone(),
                        rng_state: committed_rng_state.clone(),
                        metrics: metrics.clone(),
                        optimizer_state_safetensors: opt_bytes,
                    };
                    let (peft_receipt, resume_receipt) = if let Some(peft) = already_written {
                        let resume =
                            write_committed_resume(&resume_dir, job, &peft, &resume_input)?;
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
                    active_adapter_digest = Some(peft_receipt.adapter_digest.clone());
                    last_committed = Some(LastCommittedGrpoSnapshot {
                        step: completed_step,
                        optimizer_step: completed_step,
                        peft_receipt,
                        resume_receipt,
                        policy_state: committed_policy_state,
                        rng_state: committed_rng_state,
                        metrics,
                        optimizer_state_sha256,
                    });
                    if stop_after_commit {
                        if let Some(observe) = observe_commit.as_mut() {
                            let published = PolicyIdentity {
                                policy_version: policy_state.policy_version.clone(),
                                adapter_digest: active_adapter_digest.clone(),
                                ..expected_policy
                            };
                            observe(&published, &rng);
                        }
                        break;
                    }
                }
            }
        }
    }

    let status = if stop_after_commit && observe_commit.is_none() {
        // An ordinary stage's successful pair is the next valid resume even
        // on a late cancel. An earlier stop retains the caller's prior pair;
        // neither case needs an optional extra cancellation marker.
        if last_committed
            .as_ref()
            .is_some_and(|snapshot| snapshot.step > initial_optimizer_step)
        {
            GrpoJobStatus::Completed
        } else if stopped || options.cancel.is_cancelled() {
            GrpoJobStatus::Cancelled {
                last_committed_step: initial_optimizer_step,
                cancelled_resume_dir: None,
            }
        } else {
            GrpoJobStatus::Completed
        }
    } else {
        finish_status(options, job, stopped, last_committed.as_ref())?
    };
    if let Some(observer) = on_exit {
        let opt_bytes =
            optimizer.to_safetensors_bytes_with_master_params(session.targets(), &params)?;
        observer(&params, &opt_bytes)?;
    }
    let frozen_base_digest_after = session.digest()?;
    if frozen_base_digest_after != frozen_base_digest_before {
        return Err(QwenTrainingError::Unsupported {
            reason: format!(
                "frozen base weights mutated during GRPO job: before={frozen_base_digest_before}, after={frozen_base_digest_after}"
            ),
        });
    }

    let peak_memory_bytes = Some(mlx_rs::memory::get_peak_memory() as u64);
    let active_memory_bytes = Some(mlx_rs::memory::get_active_memory() as u64);
    let (peft_receipt, resume_receipt) = match last_committed {
        Some(snap) => (Some(snap.peft_receipt), Some(snap.resume_receipt)),
        None => (None, None),
    };
    let (sampling_prov, reward_prov) = provenance_acc.into_parts();
    let provenance = GrpoProvenanceReport {
        job_identity_digest: job_identity_digest.clone(),
        resource: GrpoResourceProvenance {
            backend: "mlx".to_string(),
            memory_estimate_device_bytes,
            peak_memory_bytes,
            active_memory_bytes,
            cuda_driver_used_bytes: None,
            cuda_pool_high_water_bytes: None,
        },
        sampling: sampling_prov,
        reward: reward_prov,
        frozen_base_digest_before: frozen_base_digest_before.clone(),
        frozen_base_digest_after: frozen_base_digest_after.clone(),
        policy_state: policy_state.clone(),
        peft_receipt: peft_receipt.clone(),
        resume_receipt: resume_receipt.clone(),
    };

    Ok(GrpoJobReport {
        status,
        job_identity_digest,
        steps_completed: optimizer.step_count(),
        optimizer_steps_completed: optimizer.step_count(),
        groups_processed,
        tokens_processed: total_tokens,
        step_records,
        policy_state,
        frozen_base_digest_before,
        frozen_base_digest_after,
        peft_receipt,
        resume_receipt,
        provenance,
    })
}

struct MlxTurnArrays {
    input_ids: Vec<i32>,
    sampled_ids: Vec<i32>,
    sampled_mask: Vec<f32>,
}

fn build_turn_arrays(
    turn: &core_llm::training::RolloutTurn,
) -> Result<MlxTurnArrays, QwenTrainingError> {
    let prompt_len = turn.prompt_token_ids.len();
    let g = turn.sampled_token_ids.len();
    let mut input_ids = Vec::with_capacity(prompt_len + g - 1);
    for &id in &turn.prompt_token_ids {
        input_ids.push(
            i32::try_from(id).map_err(|_| QwenTrainingError::InvalidBatch {
                reason: format!("prompt token id {id} overflows i32"),
            })?,
        );
    }
    let mut sampled_ids = Vec::with_capacity(g);
    for (idx, &id) in turn.sampled_token_ids.iter().enumerate() {
        let id_i32 = i32::try_from(id).map_err(|_| QwenTrainingError::InvalidBatch {
            reason: format!("sampled token id {id} overflows i32"),
        })?;
        sampled_ids.push(id_i32);
        if idx + 1 < g {
            input_ids.push(id_i32);
        }
    }
    let sampled_mask: Vec<f32> = turn.action_mask[prompt_len..]
        .iter()
        .map(|&flag| if flag == 1 { 1.0f32 } else { 0.0f32 })
        .collect();
    Ok(MlxTurnArrays {
        input_ids,
        sampled_ids,
        sampled_mask,
    })
}

fn record_cancelled_grpo_marker(
    options: &GrpoJobOptions,
    job: &NativeTrainingJobSpec,
    last_committed: Option<&LastCommittedGrpoSnapshot>,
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
                     cancelled GRPO marker: expected `{}`, found `{actual_sha}`",
                    snap.optimizer_state_sha256
                ),
            },
        ));
    }
    let mut cancelled_policy = snap.policy_state.clone();
    cancelled_policy.policy_version = format!("{}-cancelled", cancelled_policy.policy_version);
    let input = ResumeWriteInput {
        step: snap.step,
        optimizer_step: snap.optimizer_step,
        policy_state: cancelled_policy,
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
    use super::super::supervised::load_lora_params_from_peft_dir;
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    use core_llm::adapter::{
        LlmAdapterSpec, QwenAdapterGeometry, QwenLoraProjection, SafetensorsDType,
    };
    use core_llm::output::FinishReason;
    use core_llm::request::{LoadSpec, PolicyTraceContext, Sampling, TextLlmRequest, ThinkingMode};
    use core_llm::training::{
        build_action_mask, compute_grpo_reference_token_logprobs_f64,
        grade_devworks_episode_in_throwaway_workspace, grpo_reference_group_loss_f64,
        sha256_file_hex, DataPermissionBinding, DatasetSplitKind, DevWorksGrpoTaskSpec,
        EpisodeOutcomeKind, GrpoSpec, GrpoTurnReferenceInput, LoraTrainingSpec, OptimizerSpec,
        ResumeSource, RewardRecord, RolloutEpisode, RolloutTurn, SamplingSupport,
        SamplingSupportKind, TaskIdentity, TemplateIdentity, TrainingBaseFamily, TrainingBaseSpec,
        TrainingCancelFlag, TrainingDestinationKind, TrainingObjectiveKind,
        NATIVE_TRAINING_JOB_SCHEMA_VERSION, QWEN4_OFFICIAL_BASE_CONFIG_SHA256,
        ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };
    use core_llm::{Message, Speculative, TextLlm};
    use mlx_rs::transforms::fallible_vjp;
    use mlx_rs::Array;

    use crate::models::qwen35::training::{
        mlx_grpo_surrogate_and_kl_loss_tensors, QwenTrainingBatch,
    };
    use crate::primitives::kv_cache::testing::on_cpu;
    use crate::primitives::nn::contiguous;
    use crate::LlamaProvider;

    fn hex_sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_template() -> TemplateIdentity {
        TemplateIdentity {
            tokenizer_sha256: hex_sha('1'),
            chat_template_sha256: hex_sha('2'),
            renderer_id: "qwen4_chat".to_string(),
            renderer_revision: "v1".to_string(),
        }
    }

    fn fixture_permission_authority() -> core_llm::TrustedRolloutPermissionAuthority {
        let fixture_dataset = format!("sha256:{}", hex_sha('a'));
        core_llm::TrustedRolloutPermissionAuthority::new(move |dataset, _bundle| {
            Ok((dataset == fixture_dataset).then(sample_permissions))
        })
    }

    fn approved_bundle_authority(
        bundle: &RolloutInterchangeBundle,
    ) -> core_llm::TrustedRolloutPermissionAuthority {
        let dataset = format!(
            "sha256:{}",
            bundle.dataset_manifest_digest.trim_start_matches("sha256:")
        );
        let digest = bundle.canonical_digest().unwrap();
        core_llm::TrustedRolloutPermissionAuthority::new(move |found_dataset, found_digest| {
            Ok((found_dataset == dataset && found_digest == digest).then(sample_permissions))
        })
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

    fn all_qwen4_lora_spec(rank: u32, alpha: f64) -> LoraTrainingSpec {
        LoraTrainingSpec {
            rank,
            alpha,
            use_rslora: false,
            target_modules: QwenLoraProjection::QWEN4
                .into_iter()
                .filter(|p| !p.is_expert_parameter())
                .map(|p| p.peft_suffix().to_string())
                .collect(),
            target_parameters: QwenLoraProjection::QWEN4
                .into_iter()
                .filter(|p| p.is_expert_parameter())
                .map(|p| p.peft_suffix().to_string())
                .collect(),
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 7299,
        }
    }

    fn all_qwen38_lora_spec(rank: u32, alpha: f64) -> LoraTrainingSpec {
        LoraTrainingSpec {
            rank,
            alpha,
            use_rslora: false,
            target_modules: QwenLoraProjection::ALL
                .into_iter()
                .map(|p| p.peft_suffix().to_string())
                .collect(),
            target_parameters: Vec::new(),
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            init_seed: 7299,
        }
    }

    fn assert_peft_dir_clean(peft_dir: &Path) {
        let mut names = BTreeSet::new();
        for entry in fs::read_dir(peft_dir).unwrap() {
            names.insert(entry.unwrap().file_name().into_string().unwrap());
        }
        let expected: BTreeSet<String> = [
            "adapter_config.json".to_string(),
            "adapter_model.safetensors".to_string(),
        ]
        .into_iter()
        .collect();
        assert_eq!(names, expected, "PEFT dir must contain ONLY adapter files");
    }

    // ---------------------------------------------------------------------------------------------
    // Normal-CI unit tests (ZERO learned model forward/backward/training/generation compute!)
    // ---------------------------------------------------------------------------------------------

    #[test]
    fn glimmer_grpo_stop_during_final_commit_reports_exact_snapshot() {
        use super::super::tests::{glimmer_boundary_commit, verify_glimmer_boundary_marker};
        let dir = tempfile::tempdir().unwrap();
        let mut job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        job.max_steps = 1;
        let options = GrpoJobOptions {
            peft_output_dir: dir.path().join("peft"),
            resume_output_dir: dir.path().join("resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "glimmer-fixture-v1".into(),
            permission_authority: fixture_permission_authority(),
        };
        assert_eq!(
            finish_status(&options, &job, false, None).unwrap(),
            GrpoJobStatus::Completed
        );
        let (peft_receipt, resume_receipt, input) =
            glimmer_boundary_commit(&job, dir.path(), &options.cancel);
        let snapshot = LastCommittedGrpoSnapshot {
            step: input.step,
            optimizer_step: input.optimizer_step,
            peft_receipt,
            resume_receipt,
            policy_state: input.policy_state,
            rng_state: input.rng_state,
            metrics: input.metrics,
            optimizer_state_sha256: sha256_bytes_hex(&input.optimizer_state_safetensors),
        };
        let GrpoJobStatus::Cancelled {
            last_committed_step: 1,
            cancelled_resume_dir: Some(marker),
        } = finish_status(&options, &job, false, Some(&snapshot)).unwrap()
        else {
            panic!("stop must report the just-published snapshot")
        };
        verify_glimmer_boundary_marker(&marker, &job, &snapshot.resume_receipt);
        assert_eq!(
            finish_status(&options, &job, true, None).unwrap(),
            GrpoJobStatus::Cancelled {
                last_committed_step: 0,
                cancelled_resume_dir: None,
            }
        );
    }

    #[test]
    fn mlx_grpo_tensor_loss_and_grad_match_f64_reference_exact() {
        on_cpu(|| {
            // Pure tensor parity test on synthetic logits (no model!).
            // Tests: positive & negative advantages, asymmetric clipping, on-policy ratio == 1.0
            // exact derivative, and Schulman k3 KL penalty gradient against central finite diff.
            let vocab = 6usize;
            let seq_g = 3usize;
            let logits_vec: Vec<f32> = vec![
                0.2, 0.7, -0.4, 0.1, -0.3, 0.5, // tok 0
                -0.1, 0.3, 0.9, -0.5, 0.2, 0.0, // tok 1
                0.6, -0.2, 0.1, 0.4, -0.7, 0.3, // tok 2
            ];
            let sampled_ids_u32 = [0u32, 2, 3];
            let sampled_ids_i32 = [0i32, 2, 3];
            let support = SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 0.8,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            };
            let rows: Vec<&[f32]> = logits_vec.chunks_exact(vocab).collect();
            let cur_lps_f64 =
                compute_grpo_reference_token_logprobs_f64(&rows, &sampled_ids_u32, &support)
                    .unwrap();

            // Token 0: on-policy (ratio == 1.0)
            // Token 1: pushed above 1 + clip_eps_high (1.25) -> clipped for adv > 0
            // Token 2: pushed below 1 - clip_eps_low (0.80) -> clipped for adv < 0
            let old_lps_f64 = [
                cur_lps_f64[0],
                cur_lps_f64[1] - 0.40,
                (cur_lps_f64[2] + 0.40).min(-0.05),
            ];
            let ref_lps_f64 = [
                cur_lps_f64[0] - 0.10,
                cur_lps_f64[1] + 0.08,
                cur_lps_f64[2] - 0.15,
            ];
            let old_lps_f32: Vec<f32> = old_lps_f64.iter().map(|&x| x as f32).collect();
            let ref_lps_f32: Vec<f32> = ref_lps_f64.iter().map(|&x| x as f32).collect();
            let mask_u8 = [1u8, 1u8, 1u8];
            let mask_f32 = [1.0f32, 1.0, 1.0];

            let grpo = GrpoSpec {
                group_size: 2,
                clip_eps_low: 0.20,
                clip_eps_high: 0.25,
                kl_beta: 0.05,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            };

            for &adv in &[1.25f64, -1.25f64] {
                let expected = grpo_reference_group_loss_f64(
                    &[GrpoTurnReferenceInput {
                        advantage: adv,
                        current_logprobs: &cur_lps_f64,
                        behavior_logprobs: &old_lps_f64,
                        ref_logprobs: Some(&ref_lps_f64),
                        sampled_action_mask: &mask_u8,
                    }],
                    &grpo,
                )
                .unwrap();

                let logits_arr = Array::from_slice(&logits_vec, &[1, seq_g as i32, vocab as i32]);
                let tok_arr = Array::from_slice(&sampled_ids_i32, &[1, seq_g as i32]);
                let old_arr = Array::from_slice(&old_lps_f32, &[1, seq_g as i32]);
                let ref_arr = Array::from_slice(&ref_lps_f32, &[1, seq_g as i32]);
                let mask_arr = Array::from_slice(&mask_f32, &[1, seq_g as i32]);

                let (vals, grads) = fallible_vjp(
                    |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                        let out = mlx_grpo_surrogate_and_kl_loss_tensors(
                            &xs[0],
                            &tok_arr,
                            &old_arr,
                            Some(&ref_arr),
                            &mask_arr,
                            &support,
                            None,
                            adv as f32,
                            grpo.clip_eps_low as f32,
                            grpo.clip_eps_high as f32,
                            grpo.kl_beta as f32,
                            seq_g as f32,
                        )
                        .unwrap();
                        Ok(vec![
                            out.total_loss,
                            out.policy_loss_sum,
                            out.kl_sum,
                            out.clipped_count,
                        ])
                    },
                    &[logits_arr],
                    &[
                        Array::from_f32(1.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                    ],
                )
                .unwrap();
                let grad_c = contiguous(&grads[0]).unwrap();
                MlxExecPolicy::new()
                    .materialize_all([&vals[0], &vals[1], &vals[2], &vals[3], &grad_c])
                    .unwrap();

                let got_total = f64::from(vals[0].item::<f32>());
                let got_pol = f64::from(vals[1].item::<f32>()) / (seq_g as f64);
                let got_kl = f64::from(vals[2].item::<f32>()) / (seq_g as f64);
                let got_clip = f64::from(vals[3].item::<f32>()) / (seq_g as f64);

                assert!(
                    (got_total - expected.total_loss).abs() < 1e-5,
                    "adv={adv}: total_loss {got_total} vs {}",
                    expected.total_loss
                );
                assert!(
                    (got_pol - expected.policy_loss).abs() < 1e-5,
                    "adv={adv}: policy_loss {got_pol} vs {}",
                    expected.policy_loss
                );
                assert!(
                    (got_kl - expected.mean_kl).abs() < 1e-5,
                    "adv={adv}: mean_kl {got_kl} vs {}",
                    expected.mean_kl
                );
                assert!(
                    (got_clip - expected.clipped_fraction).abs() < 1e-6,
                    "adv={adv}: clipped_fraction {got_clip} vs {}",
                    expected.clipped_fraction
                );

                // Central finite-difference gradient parity check on every logit coordinate!
                let got_grad = grad_c.as_slice::<f32>();
                let eps = 1e-4f64;
                for idx in 0..logits_vec.len() {
                    let eval_at = |delta: f64| -> f64 {
                        let mut perturbed = logits_vec.clone();
                        perturbed[idx] = (f64::from(perturbed[idx]) + delta) as f32;
                        let p_rows: Vec<&[f32]> = perturbed.chunks_exact(vocab).collect();
                        let lps = compute_grpo_reference_token_logprobs_f64(
                            &p_rows,
                            &sampled_ids_u32,
                            &support,
                        )
                        .unwrap();
                        grpo_reference_group_loss_f64(
                            &[GrpoTurnReferenceInput {
                                advantage: adv,
                                current_logprobs: &lps,
                                behavior_logprobs: &old_lps_f64,
                                ref_logprobs: Some(&ref_lps_f64),
                                sampled_action_mask: &mask_u8,
                            }],
                            &grpo,
                        )
                        .unwrap()
                        .total_loss
                    };
                    let fd = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps);
                    let got = f64::from(got_grad[idx]);
                    assert!(
                        (got - fd).abs() < 2e-3,
                        "adv={adv} idx={idx}: MLX grad {got} vs f64 finite-diff {fd}"
                    );
                }
            }
        });
    }

    #[test]
    fn mlx_grpo_options_and_resume_invariants_refusal_contract() {
        use core_llm::adapter::SafetensorsHeader;
        use core_llm::training::{
            CheckpointStatus, ResumeManifest, ResumeState, ValidatedResumeBundle,
            NATIVE_RESUME_STATE_SCHEMA_VERSION,
        };

        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("a");
        let dir_b = tmp.path().join("b");
        let dir_c = tmp.path().join("c");
        let dir_d = tmp.path().join("d");
        let opts_overlap = GrpoJobOptions {
            permission_authority: fixture_permission_authority(),
            peft_output_dir: dir_a.clone(),
            resume_output_dir: dir_a.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "pol-v0".to_string(),
        };
        assert!(matches!(
            opts_overlap.validate(),
            Err(TrainingContractError::OverlappingArtifactDirectories { .. })
        ));

        let opts_resume_overlap = GrpoJobOptions {
            permission_authority: fixture_permission_authority(),
            peft_output_dir: dir_a.clone(),
            resume_output_dir: dir_b.clone(),
            resume_from: Some(ResumeSource {
                peft_dir: dir_a.clone(),
                resume_dir: dir_c.clone(),
            }),
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "pol-v0".to_string(),
        };
        assert!(matches!(
            opts_resume_overlap.validate(),
            Err(TrainingContractError::OverlappingArtifactDirectories { .. })
        ));

        let opts_bad_cadence = GrpoJobOptions {
            permission_authority: fixture_permission_authority(),
            peft_output_dir: dir_a.clone(),
            resume_output_dir: dir_b.clone(),
            resume_from: None,
            checkpoint_every_steps: 2,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "pol-v0".to_string(),
        };
        assert!(matches!(
            opts_bad_cadence.validate(),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));

        let opts_empty_pol = GrpoJobOptions {
            permission_authority: fixture_permission_authority(),
            peft_output_dir: dir_a,
            resume_output_dir: dir_b,
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "   ".to_string(),
        };
        assert!(matches!(
            opts_empty_pol.validate(),
            Err(TrainingContractError::InvalidField { .. })
        ));

        // Exercise validate_grpo_resume_invariants including initial_policy_version binding.
        let tpl = sample_template();
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "mlx-grpo-resume-contract".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec {
                family: TrainingBaseFamily::Qwen4Moe,
                repo_id: "proof/qwen4-tiny".to_string(),
                revision: "rev-1".to_string(),
                config_sha256: hex_sha('3'),
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora: all_qwen4_lora_spec(2, 4.0),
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
            seed: 7,
            max_steps: 2,
            max_seq_len: 32,
            memory_budget_bytes: 8u64 << 30,
        };
        let resume_bundle = ValidatedResumeBundle {
            resume_dir: dir_d,
            manifest: ResumeManifest {
                schema_version: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
                checkpoint_digest: format!("sha256:{}", hex_sha('4')),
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
                adapter_digest: format!("sha256:{}", hex_sha('5')),
                peft_weights_sha256: hex_sha('6'),
                peft_config_sha256: hex_sha('7'),
                rng_state: RngResumeState {
                    seed: 7,
                    step_cursor: 1,
                    draw_counter: 2,
                    stream_version: "splitmix64-v1".to_string(),
                },
                metrics: TrainingMetricsSnapshot {
                    loss: 0.1,
                    mean_reward: Some(0.5),
                    kl_divergence: Some(0.01),
                    grad_norm: 0.5,
                    tokens_processed: 8,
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
        validate_grpo_resume_invariants(&resume_bundle, &job, "pol-v0").unwrap();
        assert!(matches!(
            validate_grpo_resume_invariants(&resume_bundle, &job, "wrong-initial"),
            Err(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));

        // Guard invalid temperature (including subnormal overflow), missing filtered support plan,
        // and invalid token_denom.
        on_cpu(|| {
            let logits = Array::from_slice(&[0.1f32, 0.2, 0.3, 0.4], &[1, 1, 4]);
            let tok = Array::from_slice(&[1i32], &[1, 1]);
            let old_lp = Array::from_slice(&[-1.0f32], &[1, 1]);
            let mask = Array::from_slice(&[1.0f32], &[1, 1]);
            let full_support = SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            };
            for bad_temp in [0.0f32, -0.5, f32::NAN, f32::INFINITY, 1e-40_f32] {
                let mut bad_support = full_support.clone();
                bad_support.temperature = bad_temp;
                assert!(matches!(
                    mlx_grpo_surrogate_and_kl_loss_tensors(
                        &logits,
                        &tok,
                        &old_lp,
                        None,
                        &mask,
                        &bad_support,
                        None,
                        1.0,
                        0.2,
                        0.2,
                        0.0,
                        1.0
                    ),
                    Err(QwenTrainingError::Contract(
                        TrainingContractError::InvalidRolloutTurn { .. }
                            | TrainingContractError::UnsupportedSamplingSupport { .. }
                    ))
                ));
            }
            for bad_denom in [0.0f32, -2.0, f32::NAN, f32::INFINITY] {
                assert!(matches!(
                    mlx_grpo_surrogate_and_kl_loss_tensors(
                        &logits,
                        &tok,
                        &old_lp,
                        None,
                        &mask,
                        &full_support,
                        None,
                        1.0,
                        0.2,
                        0.2,
                        0.0,
                        bad_denom
                    ),
                    Err(QwenTrainingError::InvalidBatch { .. })
                ));
            }
            // TopKTopPFiltered without precomputed MlxGrpoFilteredSupport must fail closed.
            let filtered_support = SamplingSupport {
                support_kind: SamplingSupportKind::TopKTopPFiltered,
                temperature: 0.8,
                top_p: 0.9,
                top_k: 2,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            };
            assert!(matches!(
                mlx_grpo_surrogate_and_kl_loss_tensors(
                    &logits,
                    &tok,
                    &old_lp,
                    None,
                    &mask,
                    &filtered_support,
                    None,
                    1.0,
                    0.2,
                    0.2,
                    0.0,
                    1.0
                ),
                Err(QwenTrainingError::InvalidBatch { .. })
            ));
        });
    }

    #[test]
    fn mlx_grpo_ac1_replay_cutoff_zero_support_refusal_masks_and_beta_zero() {
        use super::super::MlxGrpoFilteredSupport;
        use core_llm::training::{grpo_reference_group_loss_f64, processed_log_probs_f64};

        on_cpu(|| {
            // 1) Replay of [1, 0, -0.1] with k=2 assigns zero (-inf logprob) to token 2 and never
            //    inserts token 2 into MlxGrpoFilteredSupport.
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
            let single_k2 = Array::from_slice(&row_k2, &[1, 1, 3]);
            let plan_k2 =
                MlxGrpoFilteredSupport::from_logits_and_support(&single_k2, &[2], &sup_k2)
                    .unwrap()
                    .expect("k=2 requires filtered plan");
            assert_eq!(plan_k2.in_support, vec![false]);
            let idx_c = contiguous(&plan_k2.indices).unwrap();
            MlxExecPolicy::new().materialize(&idx_c).unwrap();
            assert_eq!(idx_c.as_slice::<i32>(), &[0, 1]);

            // Required zero-support action on current policy refuses with specific reason.
            let err_cur = mlx_grpo_surrogate_and_kl_loss_tensors(
                &single_k2,
                &Array::from_slice(&[2i32], &[1, 1]),
                &Array::from_slice(&[-1.0f32], &[1, 1]),
                None,
                &Array::from_slice(&[1.0f32], &[1, 1]),
                &sup_k2,
                Some(&plan_k2),
                1.0,
                0.2,
                0.2,
                0.0,
                1.0,
            )
            .err()
            .expect("required zero-support current action must be refused");
            assert!(matches!(
                err_cur,
                QwenTrainingError::Contract(TrainingContractError::GrpoZeroSupportAction {
                    ref distribution,
                    step: 0,
                    token_id: Some(2),
                    ..
                }) if distribution == "current"
            ));

            // 2) Different current vs reference supports, ties, masks, and unused reference at beta == 0.
            let cur_row0 = [1.1f32, 1.0, -0.2, -1.5]; // k=2 keeps {0, 1}
            let cur_row1 = [1.0f32, 1.0, 1.0, 0.5]; // tie: k=2 keeps {0, 1}, token 2 is zero-support
            let cur_arr = Array::from_slice(&[cur_row0, cur_row1].concat(), &[1, 2, 4]);
            let plan_cur =
                MlxGrpoFilteredSupport::from_logits_and_support(&cur_arr, &[1, 2], &sup_k2)
                    .unwrap()
                    .expect("k=2 requires filtered plan");
            assert_eq!(plan_cur.in_support, vec![true, false]);

            let beh_lp0 =
                processed_log_probs_f64(&cur_row0, &[], &s_k2, 0, None).unwrap()[1] as f32;
            let tok_arr = Array::from_slice(&[1i32, 2], &[1, 2]);
            let old_arr = Array::from_slice(&[beh_lp0, f32::NEG_INFINITY], &[1, 2]);
            let ref_arr = Array::from_slice(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[1, 2]);
            let mask_arr = Array::from_slice(&[1.0f32, 0.0], &[1, 2]);

            // Required token 1 (mask=1) with zero-support reference refuses when kl_beta > 0.
            let err_ref = mlx_grpo_surrogate_and_kl_loss_tensors(
                &cur_arr,
                &tok_arr,
                &old_arr,
                Some(&ref_arr),
                &mask_arr,
                &sup_k2,
                Some(&plan_cur),
                1.2,
                0.2,
                0.35,
                0.05,
                1.0,
            )
            .err()
            .expect("required zero-support reference action must be refused when kl_beta > 0");
            assert!(matches!(
                err_ref,
                QwenTrainingError::Contract(TrainingContractError::GrpoZeroSupportAction {
                    ref distribution,
                    step: 0,
                    token_id: Some(1),
                    ..
                }) if distribution == "reference"
            ));

            // Unused reference at kl_beta == 0.0 does NOT block the eligible action, and masked-out
            // zero-support step 1 produces exact 0.0 gradient without NaN inside fallible_vjp.
            let (vals, grads) = fallible_vjp(
                |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                    let out = mlx_grpo_surrogate_and_kl_loss_tensors(
                        &xs[0],
                        &tok_arr,
                        &old_arr,
                        Some(&ref_arr),
                        &mask_arr,
                        &sup_k2,
                        Some(&plan_cur),
                        1.2,
                        0.2,
                        0.35,
                        0.0,
                        1.0,
                    )
                    .unwrap();
                    Ok(vec![out.total_loss, out.policy_loss_sum, out.kl_sum])
                },
                std::slice::from_ref(&cur_arr),
                &[
                    Array::from_f32(1.0),
                    Array::from_f32(0.0),
                    Array::from_f32(0.0),
                ],
            )
            .unwrap();
            let grad_c = contiguous(&grads[0]).unwrap();
            MlxExecPolicy::new()
                .materialize_all([&vals[0], &vals[1], &vals[2], &grad_c])
                .unwrap();
            assert_eq!(vals[2].item::<f32>(), 0.0);
            let scalar_ref = grpo_reference_group_loss_f64(
                &[GrpoTurnReferenceInput {
                    advantage: 1.2,
                    current_logprobs: &[f64::from(beh_lp0), f64::NEG_INFINITY],
                    behavior_logprobs: &[f64::from(beh_lp0), f64::NEG_INFINITY],
                    ref_logprobs: Some(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
                    sampled_action_mask: &[1, 0],
                }],
                &GrpoSpec {
                    group_size: 2,
                    clip_eps_low: 0.2,
                    clip_eps_high: 0.35,
                    kl_beta: 0.0,
                    reward_std_eps: 1e-8,
                    allow_budget_exhausted: false,
                },
            )
            .unwrap();
            assert!((f64::from(vals[1].item::<f32>()) - scalar_ref.policy_loss).abs() < 1e-5);
            let g = grad_c.as_slice::<f32>();
            assert!(g.iter().all(|v| v.is_finite()));
            for &v in &g[4..8] {
                assert_eq!(v, 0.0);
            }
            assert_eq!(g[2], 0.0);
            assert_eq!(g[3], 0.0);
        });
    }

    #[test]
    fn mlx_grpo_zero_support_preserves_error_and_refuses_before_update_or_checkpoint() {
        use super::super::{
            fallible_vjp_preserve_error, glimmer, MlxGrpoFilteredSupport, NativeSession,
            PeftTensorPayload, QwenLoraTargetPlan, QwenStepOutput, Tape,
        };
        use core_llm::training::{processed_log_probs_f64, ResolvedTrainingTarget};
        use std::sync::atomic::{AtomicUsize, Ordering};

        on_cpu(|| {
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
            let row = [1.0f32, 0.0, -0.1];
            let valid_lp0 = processed_log_probs_f64(&row, &[], &s_k2, 0, None).unwrap()[0] as f32;

            // (a) Direct non-model test of `fallible_vjp_preserve_error`: must preserve the
            // exact typed `GrpoZeroSupportAction` instead of flattening to `Backend(Error::Mlx)`.
            let raw_logits = Array::from_slice(&row, &[1, 1, 3]);
            let plan = MlxGrpoFilteredSupport::from_logits_and_support(&raw_logits, &[2], &sup_k2)
                .unwrap()
                .expect("k=2 requires filtered plan");
            let tok_arr = Array::from_slice(&[2i32], &[1, 1]);
            let old_arr = Array::from_slice(&[-1.0f32], &[1, 1]);
            let mask_arr = Array::from_slice(&[1.0f32], &[1, 1]);
            let vjp_err = fallible_vjp_preserve_error(
                |xs: &[Array]| {
                    let out = mlx_grpo_surrogate_and_kl_loss_tensors(
                        &xs[0],
                        &tok_arr,
                        &old_arr,
                        None,
                        &mask_arr,
                        &sup_k2,
                        Some(&plan),
                        1.0,
                        0.2,
                        0.2,
                        0.0,
                        1.0,
                    )?;
                    Ok(vec![out.total_loss])
                },
                std::slice::from_ref(&raw_logits),
                &[Array::from_f32(1.0)],
            )
            .expect_err(
                "required zero-support action must fail through fallible_vjp_preserve_error",
            );
            assert!(matches!(
                vjp_err,
                QwenTrainingError::Contract(TrainingContractError::GrpoZeroSupportAction {
                    ref distribution,
                    step: 0,
                    token_id: Some(2),
                    ..
                }) if distribution == "current"
            ));

            // (b) Non-model `NativeSession` test through `run_session` + real `grpo_action_vjp`:
            // episode 0 is in-support and produces grads, episode 1 has required zero-support
            // token 2; `run_session` must refuse with `GrpoZeroSupportAction` BEFORE any
            // optimizer update or checkpoint publication, and `glimmer::public_error` must
            // classify it as `InvalidRequest` (not `Backend`).
            let tmp = tempfile::tempdir().unwrap();
            let lora = all_qwen4_lora_spec(2, 4.0);
            let job = NativeTrainingJobSpec {
                schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
                job_id: "sw-7703-mlx-zero-support-refusal".to_string(),
                objective: TrainingObjectiveKind::Grpo,
                base: TrainingBaseSpec {
                    family: TrainingBaseFamily::Qwen4Moe,
                    repo_id: "proof/qwen4-zero-support".to_string(),
                    revision: "rev-1".to_string(),
                    config_sha256: QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
                    build_dtype: "bf16".to_string(),
                    proof_base: true,
                },
                lora: lora.clone(),
                template: sample_template(),
                dataset_digest: hex_sha('a'),
                interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                producer_revision: "sw-7703".to_string(),
                optimizer: OptimizerSpec {
                    lr: 1e-3,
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
                    kl_beta: 0.0,
                    reward_std_eps: 1e-8,
                    allow_budget_exhausted: false,
                }),
                seed: 7703,
                max_steps: 1,
                max_seq_len: 16,
                memory_budget_bytes: 1u64 << 30,
            };
            assert!(matches!(
                glimmer::public_error(vjp_err, &job),
                core_llm::Error::InvalidRequest(_)
            ));

            let target_plan = QwenLoraTargetPlan::from_targets(
                TrainingBaseFamily::Qwen4Moe,
                &lora,
                (),
                1,
                vec![ResolvedTrainingTarget {
                    layer: 0,
                    projection: QwenLoraProjection::QWEN4[0],
                    lora_a_key: "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
                        .to_string(),
                    lora_b_key: "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
                        .to_string(),
                    in_features: 2,
                    out_features: 2,
                    rank: 2,
                    alpha: 4.0,
                    packed_rank: 2,
                    scale: 2.0,
                    num_experts: 0,
                }],
            )
            .unwrap();

            struct MockZeroSupportSession {
                targets: QwenLoraTargetPlan<QwenLoraProjection, ()>,
                row: [f32; 3],
                backward_calls: AtomicUsize,
                write_adapter_calls: AtomicUsize,
            }

            impl NativeSession for MockZeroSupportSession {
                type Target = QwenLoraProjection;
                type Geometry = ();
                fn targets(&self) -> &QwenLoraTargetPlan<Self::Target, Self::Geometry> {
                    &self.targets
                }
                fn digest(&self) -> Result<String, QwenTrainingError> {
                    Ok(hex_sha('d'))
                }
                fn logits(&self, h: &Array) -> crate::error::Result<Array> {
                    Ok(h.clone())
                }
                fn vocab_size(&self) -> i32 {
                    3
                }
                fn tail_chunk_tokens(&self) -> usize {
                    4
                }
                fn stash(
                    &self,
                    ids: &[i32],
                    _params: Option<&QwenLoraParams>,
                ) -> Result<Tape, QwenTrainingError> {
                    let mut flat = Vec::with_capacity(ids.len() * 3);
                    for _ in 0..ids.len() {
                        flat.extend_from_slice(&self.row);
                    }
                    let h = Array::from_slice(&flat, &[1, ids.len() as i32, 3]);
                    Ok(Tape {
                        saved: vec![h],
                        cos: Array::from_f32(0.0),
                        sin: Array::from_f32(0.0),
                        lookup_rows: Vec::new(),
                    })
                }
                fn backward(
                    &self,
                    _tape: Tape,
                    params: &QwenLoraParams,
                    _cotangent: Array,
                ) -> Result<QwenLoraParams, QwenTrainingError> {
                    self.backward_calls.fetch_add(1, Ordering::SeqCst);
                    let mut grads = HashMap::with_capacity(params.len());
                    for (k, v) in params {
                        grads.insert(
                            k.clone(),
                            mlx_rs::ops::zeros_dtype(v.shape(), Dtype::Float32)?,
                        );
                    }
                    Ok(grads)
                }
                fn microbatch(
                    &self,
                    _batch: &QwenTrainingBatch,
                    _params: &QwenLoraParams,
                ) -> Result<QwenStepOutput, QwenTrainingError> {
                    unreachable!("GRPO test never calls supervised microbatch")
                }
                fn resume_params(
                    &self,
                    _dir: &Path,
                    _digest: &str,
                ) -> Result<QwenLoraParams, QwenTrainingError> {
                    unreachable!("fresh GRPO test never resumes")
                }
                fn write_adapter(
                    &self,
                    _dir: &Path,
                    _config: &PeftExportConfig,
                    _payloads: &[PeftTensorPayload<Self::Target>],
                ) -> Result<PeftExportReceipt, QwenTrainingError> {
                    self.write_adapter_calls.fetch_add(1, Ordering::SeqCst);
                    panic!("zero-support refusal must happen before checkpoint publication")
                }
            }

            let session = MockZeroSupportSession {
                targets: target_plan,
                row,
                backward_calls: AtomicUsize::new(0),
                write_adapter_calls: AtomicUsize::new(0),
            };
            let task = DevWorksGrpoTaskSpec::tiny_byte_patch_task().to_task_identity();
            let make_bundle = |policy: &PolicyIdentity| {
                let make_episode =
                    |idx: u32, episode_id: &str, sampled_tok: u32, beh_lp: f32, score: f64| {
                        let prompt = vec![0u32];
                        let sampled = vec![sampled_tok];
                        let action_mask = build_action_mask(prompt.len(), sampled.len());
                        RolloutEpisode {
                            episode_id: episode_id.to_string(),
                            attempt_id: format!("att-zero-support-{idx}"),
                            group_id: "grp-zero-support".to_string(),
                            retry_index: idx,
                            task: task.clone(),
                            policy: policy.clone(),
                            turns: vec![RolloutTurn {
                                turn_index: 0,
                                context_epoch: 0,
                                attempt_id: format!("att-zero-support-{idx}-t0"),
                                policy_version: policy.policy_version.clone(),
                                prompt_token_ids: prompt,
                                sampled_token_ids: sampled,
                                processed_logprobs: vec![beh_lp],
                                sampling_support: sup_k2.clone(),
                                action_mask,
                                tool_receipts: Vec::new(),
                                finish_reason: FinishReason::Stop,
                            }],
                            reward: RewardRecord {
                                score,
                                passed: score >= 0.5,
                                grader_digest: task.grader_digest.clone(),
                                evidence_digest: hex_sha(if idx == 0 { 'e' } else { 'f' }),
                                reproducible: true,
                                outcome_kind: EpisodeOutcomeKind::Completed,
                            },
                        }
                    };
                RolloutInterchangeBundle {
                    schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                    producer_repo: "SceneWorks/DevWorks".to_string(),
                    producer_revision: job.producer_revision.clone(),
                    dataset_manifest_digest: job.dataset_digest.clone(),
                    fixture_digest: hex_sha('b'),
                    split: DatasetSplitKind::Training,
                    permissions: sample_permissions(),
                    episodes: vec![
                        make_episode(0, "ep-valid", 0, valid_lp0, 1.0),
                        make_episode(1, "ep-zero-support", 2, -1.0, 0.0),
                    ],
                }
            };

            let init_policy = PolicyIdentity {
                policy_version: "pol-v0".to_string(),
                base_family: job.base.family,
                base_model_repo: job.base.repo_id.clone(),
                base_model_revision: job.base.revision.clone(),
                base_config_sha256: job.base.config_sha256.clone(),
                adapter_digest: None,
                template: job.template.clone(),
            };
            let prebuilt_bundle = make_bundle(&init_policy);
            let peft_dir = tmp.path().join("peft");
            let resume_dir = tmp.path().join("resume");
            let options = GrpoJobOptions {
                peft_output_dir: peft_dir.clone(),
                resume_output_dir: resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: "pol-v0".to_string(),
                permission_authority: approved_bundle_authority(&prebuilt_bundle),
            };

            let mut delivered = false;
            let err = run_session(
                &session,
                &job,
                &options,
                1u64 << 20,
                false,
                None,
                |policy, rng, _ordinal| {
                    assert!(!delivered, "must not request a second group after refusal");
                    delivered = true;
                    let _ = rng.next_u64();
                    Ok(Some(make_bundle(policy)))
                },
            )
            .expect_err("required zero-support action in episode 1 must refuse the group");

            assert!(matches!(
                err,
                QwenTrainingError::Contract(TrainingContractError::GrpoZeroSupportAction {
                    ref distribution,
                    step: 0,
                    token_id: Some(2),
                    ..
                }) if distribution == "current"
            ));
            assert!(matches!(
                glimmer::public_error(err, &job),
                core_llm::Error::InvalidRequest(_)
            ));
            // Episode 0 ran backward, episode 1 refused in `grpo_action_vjp` before its backward,
            // optimizer step, or checkpoint publication.
            assert_eq!(session.backward_calls.load(Ordering::SeqCst), 1);
            assert_eq!(session.write_adapter_calls.load(Ordering::SeqCst), 0);
            assert!(!peft_dir.exists());
            assert!(!resume_dir.exists());
        });
    }

    #[test]
    fn mlx_grpo_ac2_guarded_contract_parity_at_and_beyond_plus_minus_20() {
        use core_llm::training::{clipped_surrogate_token_objective, kl_penalty_approx_guarded};

        on_cpu(|| {
            let vocab = 3usize;
            let z_seed = -0.43f32;
            let z_exact = (0..512u32)
                .map(|d| f32::from_bits(z_seed.to_bits() - d))
                .find(|&z| {
                    let lp = -(1.0f32 + z.exp()).ln();
                    let old = lp - 20.0f32;
                    f64::from(lp) - f64::from(old) == 20.0 && (lp - old) == 20.0f32
                })
                .expect("exact f32 z_exact");
            let extreme_logits: Vec<f32> = vec![
                -26.0, 0.0, 0.0, // row 0: cur - old = -25 (guard activates)
                -20.0, 0.0,
                -100.0, // row 1: cur_lp == -20.0f32 exact -> cur - old == -20.0 exact
                0.0, z_exact, -100.0, // row 2: cur - old == +20.0 exact
                0.0, z_exact, -100.0, // row 3: cur - old == +25.0 (guard activates)
            ];
            let support = SamplingSupport {
                support_kind: SamplingSupportKind::FullSoftmax,
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.0,
                repetition_context: 0,
                constraint_digest: None,
            };
            let ex_rows: Vec<&[f32]> = extreme_logits.chunks_exact(vocab).collect();
            let ex_ids_u32 = [0u32, 0, 0, 0];
            let ex_ids_i32 = [0i32, 0, 0, 0];
            let ex_cur_f64 =
                compute_grpo_reference_token_logprobs_f64(&ex_rows, &ex_ids_u32, &support).unwrap();
            let ex_cur_f32: Vec<f32> = ex_cur_f64.iter().map(|&v| v as f32).collect();
            assert_eq!(ex_cur_f32[1], -20.0f32);
            let old_lps: Vec<f32> = vec![
                ex_cur_f32[0] + 25.0,
                0.0,
                ex_cur_f32[2] - 20.0,
                ex_cur_f32[3] - 25.0,
            ];
            let ref_lps = old_lps.clone();

            let logits_arr = Array::from_slice(&extreme_logits, &[1, 4, vocab as i32]);
            let tok_arr = Array::from_slice(&ex_ids_i32, &[1, 4]);
            let old_arr = Array::from_slice(&old_lps, &[1, 4]);
            let ref_arr = Array::from_slice(&ref_lps, &[1, 4]);
            let mask_arr = Array::from_slice(&[1.0f32; 4], &[1, 4]);

            let clip_lo = 0.2f64;
            let clip_hi = 0.35f64;
            let kl_beta = 0.05f64;
            let denom = 4.0f64;

            for &adv in &[-1.25f64, 1.5f64] {
                let (vals, grads) = fallible_vjp(
                    |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                        let out = mlx_grpo_surrogate_and_kl_loss_tensors(
                            &xs[0],
                            &tok_arr,
                            &old_arr,
                            Some(&ref_arr),
                            &mask_arr,
                            &support,
                            None,
                            adv as f32,
                            clip_lo as f32,
                            clip_hi as f32,
                            kl_beta as f32,
                            denom as f32,
                        )
                        .unwrap();
                        Ok(vec![
                            out.total_loss,
                            out.policy_loss_sum,
                            out.kl_sum,
                            out.clipped_count,
                            out.log_ratio_guard_count,
                            out.kl_guard_count,
                        ])
                    },
                    std::slice::from_ref(&logits_arr),
                    &[
                        Array::from_f32(1.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                    ],
                )
                .unwrap();
                let grad_c = contiguous(&grads[0]).unwrap();
                MlxExecPolicy::new()
                    .materialize_all([
                        &vals[0], &vals[1], &vals[2], &vals[3], &vals[4], &vals[5], &grad_c,
                    ])
                    .unwrap();
                assert_eq!(vals[4].item::<f32>().round() as usize, 2);
                assert_eq!(vals[5].item::<f32>().round() as usize, 2);

                let got_grad = grad_c.as_slice::<f32>();
                let mut exp_pol = 0.0;
                let mut exp_kl = 0.0;
                for i in 0..4 {
                    let c = f64::from(ex_cur_f32[i]);
                    let o = f64::from(old_lps[i]);
                    let r = f64::from(ref_lps[i]);
                    let tok =
                        clipped_surrogate_token_objective(c, o, adv, clip_lo, clip_hi).unwrap();
                    let kl = kl_penalty_approx_guarded(c, r).unwrap();
                    exp_pol += tok.loss;
                    exp_kl += kl.kl;

                    let d_loss_d_cur = (tok.d_loss_d_current_logprob
                        + kl_beta * kl.d_kl_d_current_logprob)
                        / denom;
                    let row = ex_rows[i];
                    let max_z = row
                        .iter()
                        .copied()
                        .map(f64::from)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> =
                        row.iter().map(|&z| (f64::from(z) - max_z).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for v in 0..vocab {
                        let p_v = exps[v] / sum_e;
                        let indicator = if v == ex_ids_u32[i] as usize {
                            1.0
                        } else {
                            0.0
                        };
                        let expected_g = d_loss_d_cur * (indicator - p_v);
                        let actual_g = f64::from(got_grad[i * vocab + v]);
                        let scale = expected_g.abs().max(1.0);
                        assert!(
                            (actual_g - expected_g).abs() <= 1e-4 * scale,
                            "MLX guarded grad mismatch adv={adv} row={i} v={v}: got={actual_g}, expected={expected_g}"
                        );
                    }
                }
                let pol_scale = exp_pol.abs().max(1.0);
                let kl_scale = exp_kl.abs().max(1.0);
                assert!((f64::from(vals[1].item::<f32>()) - exp_pol).abs() <= 1e-5 * pol_scale);
                assert!((f64::from(vals[2].item::<f32>()) - exp_kl).abs() <= 1e-5 * kl_scale);
            }
        });
    }

    #[test]
    fn mlx_grpo_filtered_sampling_unchanged_policy_ratio_one_and_exact_grad() {
        use super::super::MlxGrpoFilteredSupport;
        use core_llm::training::sample_processed_with_logprob;

        on_cpu(|| {
            // 8-token vocab where the argmax has low unfiltered probability (~0.25) so unfiltered
            // softmax would produce ratio << 1 and spuriously clip negative advantages on top_k=1.
            let vocab = 8usize;
            let seq_g = 2usize;
            let logits_vec: Vec<f32> = vec![
                0.2, 1.3, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, // tok 0: argmax = 1
                0.5, 0.4, 1.4, 1.0, 0.9, 0.8, 0.7, 0.6, // tok 1: argmax = 2
            ];
            let rows: Vec<&[f32]> = logits_vec.chunks_exact(vocab).collect();
            let mask_f32 = [1.0f32, 1.0];
            let mask_u8 = [1u8, 1];
            let grpo = GrpoSpec {
                group_size: 2,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.05,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            };

            // 1) top_k = 1 unchanged policy: behavior_logprob == 0.0, ratio == 1.0, kl == 0.0,
            // zero spurious clipping for BOTH positive and negative advantages, and exact zero grad.
            let s_top1 = Sampling {
                temperature: 0.8,
                top_p: 1.0,
                top_k: 1,
                repetition_penalty: 1.0,
                repetition_context: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
            };
            let (t0, lp0) =
                sample_processed_with_logprob(rows[0], &[], &s_top1, 0, None, || 0.4).unwrap();
            let (t1, lp1) =
                sample_processed_with_logprob(rows[1], &[], &s_top1, 0, None, || 0.6).unwrap();
            assert_eq!(lp0, 0.0);
            assert_eq!(lp1, 0.0);
            let sup_top1 = SamplingSupport::from_sampling(&s_top1, None);
            let logits_arr = Array::from_slice(&logits_vec, &[1, seq_g as i32, vocab as i32]);
            let plan_top1 =
                MlxGrpoFilteredSupport::from_logits_and_support(&logits_arr, &[t0, t1], &sup_top1)
                    .unwrap()
                    .expect("top_k=1 requires filtered plan");
            let tok_arr = Array::from_slice(&[t0 as i32, t1 as i32], &[1, seq_g as i32]);
            let old_arr = Array::from_slice(&[lp0, lp1], &[1, seq_g as i32]);
            let mask_arr = Array::from_slice(&mask_f32, &[1, seq_g as i32]);

            for &adv in &[-1.5f64, 1.5f64] {
                let (vals, grads) = fallible_vjp(
                    |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                        let out = mlx_grpo_surrogate_and_kl_loss_tensors(
                            &xs[0],
                            &tok_arr,
                            &old_arr,
                            Some(&old_arr),
                            &mask_arr,
                            &sup_top1,
                            Some(&plan_top1),
                            adv as f32,
                            grpo.clip_eps_low as f32,
                            grpo.clip_eps_high as f32,
                            grpo.kl_beta as f32,
                            seq_g as f32,
                        )
                        .unwrap();
                        Ok(vec![
                            out.total_loss,
                            out.policy_loss_sum,
                            out.kl_sum,
                            out.clipped_count,
                        ])
                    },
                    std::slice::from_ref(&logits_arr),
                    &[
                        Array::from_f32(1.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                    ],
                )
                .unwrap();
                let grad_c = contiguous(&grads[0]).unwrap();
                MlxExecPolicy::new()
                    .materialize_all([&vals[0], &vals[1], &vals[2], &vals[3], &grad_c])
                    .unwrap();
                assert_eq!(
                    vals[3].item::<f32>().round() as usize,
                    0,
                    "top_k=1 unchanged policy must not clip (adv={adv})"
                );
                assert!(
                    (f64::from(vals[1].item::<f32>()) / seq_g as f64 - (-adv)).abs() < 1e-5,
                    "top_k=1 ratio must be 1.0 so policy_loss == -adv"
                );
                assert!(
                    (f64::from(vals[2].item::<f32>()) / seq_g as f64).abs() < 1e-6,
                    "top_k=1 unchanged KL must be 0.0"
                );
                for (idx, &g) in grad_c.as_slice::<f32>().iter().enumerate() {
                    assert!(
                        g.is_finite() && g.abs() < 1e-6,
                        "top_k=1 MLX grad[{idx}] = {g} != 0"
                    );
                }
            }

            // 2) top_k = 4, top_p = 0.9 unchanged policy: ratio == 1.0, kl == 0.0, zero clipping,
            // exact finite-difference gradient on kept tokens and exact 0.0 on excluded tokens.
            let s_filt = Sampling {
                temperature: 0.75,
                top_p: 0.9,
                top_k: 4,
                repetition_penalty: 1.0,
                repetition_context: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: true,
            };
            let (ft0, flp0) =
                sample_processed_with_logprob(rows[0], &[], &s_filt, 0, None, || 0.35).unwrap();
            let (ft1, flp1) =
                sample_processed_with_logprob(rows[1], &[], &s_filt, 0, None, || 0.70).unwrap();
            let sup_filt = SamplingSupport::from_sampling(&s_filt, None);
            let cur_lps_f64 =
                compute_grpo_reference_token_logprobs_f64(&rows, &[ft0, ft1], &sup_filt).unwrap();
            assert!((cur_lps_f64[0] - f64::from(flp0)).abs() < 1e-6);
            assert!((cur_lps_f64[1] - f64::from(flp1)).abs() < 1e-6);

            let plan_filt = MlxGrpoFilteredSupport::from_logits_and_support(
                &logits_arr,
                &[ft0, ft1],
                &sup_filt,
            )
            .unwrap()
            .expect("top_k=4 top_p=0.9 requires filtered plan");
            let ftok_arr = Array::from_slice(&[ft0 as i32, ft1 as i32], &[1, seq_g as i32]);
            let fold_arr = Array::from_slice(&[flp0, flp1], &[1, seq_g as i32]);
            let old_lps_f64 = [f64::from(flp0), f64::from(flp1)];

            for &adv in &[-1.25f64, 1.25f64] {
                let (vals, grads) = fallible_vjp(
                    |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                        let out = mlx_grpo_surrogate_and_kl_loss_tensors(
                            &xs[0],
                            &ftok_arr,
                            &fold_arr,
                            Some(&fold_arr),
                            &mask_arr,
                            &sup_filt,
                            Some(&plan_filt),
                            adv as f32,
                            grpo.clip_eps_low as f32,
                            grpo.clip_eps_high as f32,
                            grpo.kl_beta as f32,
                            seq_g as f32,
                        )
                        .unwrap();
                        Ok(vec![
                            out.total_loss,
                            out.policy_loss_sum,
                            out.kl_sum,
                            out.clipped_count,
                        ])
                    },
                    std::slice::from_ref(&logits_arr),
                    &[
                        Array::from_f32(1.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                        Array::from_f32(0.0),
                    ],
                )
                .unwrap();
                let grad_c = contiguous(&grads[0]).unwrap();
                MlxExecPolicy::new()
                    .materialize_all([&vals[0], &vals[1], &vals[2], &vals[3], &grad_c])
                    .unwrap();
                assert_eq!(
                    vals[3].item::<f32>().round() as usize,
                    0,
                    "filtered unchanged policy must not clip (adv={adv})"
                );
                assert!(
                    (f64::from(vals[1].item::<f32>()) / seq_g as f64 - (-adv)).abs() < 1e-5,
                    "filtered ratio must be 1.0 so policy_loss == -adv"
                );
                assert!(
                    (f64::from(vals[2].item::<f32>()) / seq_g as f64).abs() < 1e-5,
                    "filtered unchanged KL must be 0.0"
                );

                let got_grad = grad_c.as_slice::<f32>();
                let eps = 1e-4f64;
                for idx in 0..logits_vec.len() {
                    let eval_at = |delta: f64| -> f64 {
                        let mut perturbed = logits_vec.clone();
                        perturbed[idx] = (f64::from(perturbed[idx]) + delta) as f32;
                        let p_rows: Vec<&[f32]> = perturbed.chunks_exact(vocab).collect();
                        let lps = compute_grpo_reference_token_logprobs_f64(
                            &p_rows,
                            &[ft0, ft1],
                            &sup_filt,
                        )
                        .unwrap();
                        grpo_reference_group_loss_f64(
                            &[GrpoTurnReferenceInput {
                                advantage: adv,
                                current_logprobs: &lps,
                                behavior_logprobs: &old_lps_f64,
                                ref_logprobs: Some(&old_lps_f64),
                                sampled_action_mask: &mask_u8,
                            }],
                            &grpo,
                        )
                        .unwrap()
                        .total_loss
                    };
                    let fd = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps);
                    let got = f64::from(got_grad[idx]);
                    assert!(
                        got.is_finite() && (got - fd).abs() < 2e-3,
                        "filtered adv={adv} idx={idx}: MLX grad {got} vs f64 finite-diff {fd}"
                    );
                }
                // Excluded tokens (lowest logits in row 0: token 0, token 7) must have exact zero grad.
                assert_eq!(got_grad[0], 0.0);
                assert_eq!(got_grad[7], 0.0);
            }
        });
    }

    // ---------------------------------------------------------------------------------------------
    // Registered model-inference proofs (scripts/ci/model-inference-proofs.json)
    // ---------------------------------------------------------------------------------------------

    fn write_serving_tokenizer_files(dst: &Path, vocab_size: usize, eos_id: u32) {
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
        let tokenizer_json = serde_json::json!({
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
        });
        fs::write(
            dst.join("tokenizer.json"),
            serde_json::to_vec_pretty(&tokenizer_json).unwrap(),
        )
        .unwrap();
        let eos_tok = format!("t{eos_id}");
        let tok_cfg = serde_json::json!({
            "bos_token": "",
            "eos_token": eos_tok,
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
        });
        fs::write(
            dst.join("tokenizer_config.json"),
            serde_json::to_vec_pretty(&tok_cfg).unwrap(),
        )
        .unwrap();
        fs::write(
            dst.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": [eos_id] }).to_string(),
        )
        .unwrap();
    }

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

    fn load_tiny_bf16_model(dir: &Path) -> Qwen35Model {
        let cfg_val: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        with_compute_dtype(Dtype::Bfloat16, || {
            let mut weights = Weights::from_lookup_dir_without(dir, is_non_decoder_tensor).unwrap();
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
        })
    }

    fn build_fixed_reference_group(
        label: &str,
        policy: &PolicyIdentity,
        task: &TaskIdentity,
        vocab: u32,
        rewards: [f64; 2],
        group_id: &str,
    ) -> RolloutInterchangeBundle {
        let support = SamplingSupport {
            support_kind: SamplingSupportKind::FullSoftmax,
            temperature: 0.75,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
            repetition_penalty: 1.0,
            repetition_context: 0,
            constraint_digest: None,
        };
        let mk_tok = |seed: u32| 1 + (seed % (vocab.saturating_sub(2).max(1)));
        let make_ep = |idx: usize, score: f64| -> RolloutEpisode {
            let p0 = vec![mk_tok(1), mk_tok(2), mk_tok(3), mk_tok(4)];
            let s0 = vec![
                mk_tok(5 + idx as u32),
                mk_tok(7 + idx as u32),
                mk_tok(9 + idx as u32),
            ];
            let p1 = vec![mk_tok(2), mk_tok(4), mk_tok(6), mk_tok(8), mk_tok(10)];
            let s1 = vec![mk_tok(11 + idx as u32), mk_tok(13 + idx as u32)];
            RolloutEpisode {
                episode_id: format!("{label}-{group_id}-ep-{idx}"),
                attempt_id: format!("att-{label}-{group_id}-{idx}"),
                group_id: group_id.to_string(),
                retry_index: idx as u32,
                task: task.clone(),
                policy: policy.clone(),
                turns: vec![
                    RolloutTurn {
                        turn_index: 0,
                        context_epoch: 0,
                        attempt_id: format!("att-{label}-{group_id}-{idx}-t0"),
                        policy_version: policy.policy_version.clone(),
                        prompt_token_ids: p0.clone(),
                        sampled_token_ids: s0.clone(),
                        processed_logprobs: vec![-2.1, -1.8, -2.4],
                        sampling_support: support.clone(),
                        action_mask: build_action_mask(p0.len(), s0.len()),
                        tool_receipts: Vec::new(),
                        finish_reason: FinishReason::Stop,
                    },
                    RolloutTurn {
                        turn_index: 1,
                        context_epoch: 0,
                        attempt_id: format!("att-{label}-{group_id}-{idx}-t1"),
                        policy_version: policy.policy_version.clone(),
                        prompt_token_ids: p1.clone(),
                        sampled_token_ids: s1.clone(),
                        processed_logprobs: vec![-1.9, -2.2],
                        sampling_support: support.clone(),
                        action_mask: build_action_mask(p1.len(), s1.len()),
                        tool_receipts: Vec::new(),
                        finish_reason: FinishReason::Stop,
                    },
                ],
                reward: RewardRecord {
                    score,
                    passed: score >= 0.5,
                    grader_digest: task.grader_digest.clone(),
                    evidence_digest: hex_sha(if idx == 0 { 'e' } else { 'f' }),
                    reproducible: true,
                    outcome_kind: EpisodeOutcomeKind::Completed,
                },
            }
        };
        RolloutInterchangeBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "sw-7299-ref".to_string(),
            dataset_manifest_digest: hex_sha('a'),
            fixture_digest: hex_sha('b'),
            split: DatasetSplitKind::Training,
            permissions: sample_permissions(),
            episodes: vec![make_ep(0, rewards[0]), make_ep(1, rewards[1])],
        }
    }

    fn verify_ac1_reference_parity_refusals_and_resume(
        label: &str,
        model_dir: &Path,
        family: TrainingBaseFamily,
        lora: LoraTrainingSpec,
        vocab: u32,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_sha = sha256_file_hex(&model_dir.join("config.json")).unwrap();
        let tpl = sample_template();
        let grpo_spec = GrpoSpec {
            group_size: 2,
            clip_eps_low: 0.20,
            clip_eps_high: 0.25,
            kl_beta: 0.05,
            reward_std_eps: 1e-8,
            allow_budget_exhausted: false,
        };
        let job_base = TrainingBaseSpec {
            family,
            repo_id: format!("proof/{label}"),
            revision: "rev-grpo-1".to_string(),
            config_sha256: cfg_sha.clone(),
            build_dtype: "bf16".to_string(),
            proof_base: true,
        };
        let make_job = |max_steps: u32| NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: format!("sw-7299-mlx-{label}"),
            objective: TrainingObjectiveKind::Grpo,
            base: job_base.clone(),
            lora: lora.clone(),
            template: tpl.clone(),
            dataset_digest: hex_sha('a'),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7299-ref".to_string(),
            optimizer: OptimizerSpec {
                lr: 2e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 5.0,
                grad_accum_steps: 1,
            },
            grpo: Some(grpo_spec.clone()),
            seed: 7299,
            max_steps,
            max_seq_len: 64,
            memory_budget_bytes: 16u64 << 30,
        };

        let model = load_tiny_bf16_model(model_dir);
        let diff_opts = QwenDifferentiableOptions {
            gradient_checkpointing: true,
            tail_chunk_tokens: 4,
        };
        let task = DevWorksGrpoTaskSpec::tiny_byte_patch_task().to_task_identity();
        let init_policy = PolicyIdentity {
            policy_version: format!("{label}-pol-v0"),
            base_family: family,
            base_model_repo: job_base.repo_id.clone(),
            base_model_revision: job_base.revision.clone(),
            base_config_sha256: cfg_sha.clone(),
            adapter_digest: None,
            template: tpl.clone(),
        };
        let ref_group = build_fixed_reference_group(
            label,
            &init_policy,
            &task,
            vocab,
            [0.0, 1.0],
            "grp-ref-01",
        );

        // 1. Exact f64 reference GRPO loss & one-step AdamW parameter update parity!
        let job1 = make_job(1);
        let session = QwenTrainingSession::new_inner(&model, &job1, diff_opts, true).unwrap();
        let init_params = session.init_params(Dtype::Float32).unwrap();

        // Compute exact f64 reference loss directly from forward_logits at init_params.
        let mut ref_turn_cur: Vec<Vec<f64>> = Vec::new();
        let mut ref_turn_old: Vec<Vec<f64>> = Vec::new();
        let mut ref_turn_ref: Vec<Vec<f64>> = Vec::new();
        let mut ref_turn_mask: Vec<Vec<u8>> = Vec::new();
        let mut ref_turn_adv: Vec<f64> = Vec::new();
        let expected_advs = [-1.0f64, 1.0f64];
        for (ep, &adv) in ref_group.episodes.iter().zip(expected_advs.iter()) {
            for turn in &ep.turns {
                let MlxTurnArrays { input_ids, .. } = build_turn_arrays(turn).unwrap();
                let batch = QwenTrainingBatch {
                    input_ids: vec![input_ids.clone()],
                    target_ids: vec![vec![0; input_ids.len()]],
                    loss_mask: vec![vec![1.0; input_ids.len()]],
                };
                let logits = session.forward_logits(&batch, &init_params).unwrap();
                let logits_f32 = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize(&logits_f32).unwrap();
                let flat = logits_f32.as_slice::<f32>();
                let v = model.cfg.vocab_size as usize;
                let p_len = turn.prompt_token_ids.len();
                let g = turn.sampled_token_ids.len();
                let rows: Vec<&[f32]> = (0..g)
                    .map(|j| {
                        let pos = p_len - 1 + j;
                        &flat[pos * v..(pos + 1) * v]
                    })
                    .collect();
                let cur_lps = compute_grpo_reference_token_logprobs_f64(
                    &rows,
                    &turn.sampled_token_ids,
                    &turn.sampling_support,
                )
                .unwrap();
                // At init, lora_B == 0 so current policy == frozen base ref policy.
                let ref_lps = cur_lps.clone();
                let old_lps: Vec<f64> = turn
                    .processed_logprobs
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let mask = turn.action_mask[p_len..].to_vec();
                ref_turn_cur.push(cur_lps);
                ref_turn_old.push(old_lps);
                ref_turn_ref.push(ref_lps);
                ref_turn_mask.push(mask);
                ref_turn_adv.push(adv);
            }
        }
        let turn_inputs: Vec<GrpoTurnReferenceInput<'_>> = (0..ref_turn_cur.len())
            .map(|i| GrpoTurnReferenceInput {
                advantage: ref_turn_adv[i],
                current_logprobs: &ref_turn_cur[i],
                behavior_logprobs: &ref_turn_old[i],
                ref_logprobs: Some(&ref_turn_ref[i]),
                sampled_action_mask: &ref_turn_mask[i],
            })
            .collect();
        let ref_breakdown = grpo_reference_group_loss_f64(&turn_inputs, &grpo_spec).unwrap();

        let peft_1 = tmp.path().join("peft-step1");
        let resume_1 = tmp.path().join("resume-step1");
        let report_1 = run_grpo_job_on_model(
            &model,
            &job1,
            std::slice::from_ref(&ref_group),
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: peft_1.clone(),
                resume_output_dir: resume_1.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
        )
        .unwrap();
        assert_eq!(report_1.status, GrpoJobStatus::Completed);
        assert_eq!(report_1.optimizer_steps_completed, 1);
        assert_eq!(
            report_1.frozen_base_digest_before,
            report_1.frozen_base_digest_after
        );
        assert_peft_dir_clean(&peft_1);

        let rec = &report_1.step_records[0];
        assert!(!rec.skipped_flat_reward);
        assert!((rec.advantages[0] - (-1.0)).abs() < 1e-12);
        assert!((rec.advantages[1] - 1.0).abs() < 1e-12);
        assert!(
            (rec.total_loss - ref_breakdown.total_loss).abs() < 2e-5,
            "{label}: GRPO total_loss {} vs f64 ref {}",
            rec.total_loss,
            ref_breakdown.total_loss
        );
        assert!(
            (rec.policy_loss - ref_breakdown.policy_loss).abs() < 2e-5,
            "{label}: GRPO policy_loss {} vs f64 ref {}",
            rec.policy_loss,
            ref_breakdown.policy_loss
        );
        assert!(
            (rec.mean_kl - ref_breakdown.mean_kl).abs() < 2e-5,
            "{label}: GRPO mean_kl {} vs f64 ref {}",
            rec.mean_kl,
            ref_breakdown.mean_kl
        );
        assert!(
            (rec.clipped_fraction - ref_breakdown.clipped_fraction).abs() < 1e-6,
            "{label}: clipped_fraction {} vs {}",
            rec.clipped_fraction,
            ref_breakdown.clipped_fraction
        );

        // Verify exported LoRA weights match an exact analytical f64 AdamW step from init_params!
        let updated_params = load_lora_params_from_peft_dir(session.plan(), &peft_1).unwrap();
        let mut total_delta_sq = 0.0f64;
        for entry in session.plan().entries() {
            for key in [&entry.lora_a_key, &entry.lora_b_key] {
                let p0 = contiguous(&init_params[key].as_dtype(Dtype::Float32).unwrap()).unwrap();
                let p1 =
                    contiguous(&updated_params[key].as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize_all([&p0, &p1]).unwrap();
                for (&a, &b) in p0.as_slice::<f32>().iter().zip(p1.as_slice::<f32>().iter()) {
                    let d = f64::from(b - a);
                    total_delta_sq += d * d;
                }
            }
        }
        assert!(
            total_delta_sq.sqrt() > 1e-5,
            "{label}: GRPO update must move LoRA parameters (delta_l2={})",
            total_delta_sq.sqrt()
        );

        // Replace circular trainer-moment update check with an independent forward-only
        // finite-difference directional derivative check along the actual update direction
        // `delta = w1 - w0` (which rejects reversed gradients with coherent moments!).
        let opt_bytes = fs::read(resume_1.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let mut expected_shapes = BTreeMap::new();
        for entry in session.plan().entries() {
            expected_shapes.insert(
                entry.lora_a_key.to_string(),
                vec![entry.packed_rank, entry.in_features],
            );
            expected_shapes.insert(
                entry.lora_b_key.to_string(),
                vec![entry.out_features, entry.packed_rank],
            );
        }
        let decoded_opt = core_llm::training::decode_adamw_state_safetensors(
            &opt_bytes,
            &expected_shapes,
            Some(1),
        )
        .unwrap();
        let mut init_vecs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut delta_vecs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut total_delta_sq = 0.0f64;
        for entry in session.plan().entries() {
            for key in [&entry.lora_a_key, &entry.lora_b_key] {
                let moment = &decoded_opt.moments[key.as_ref()];
                assert!(
                    moment.m.iter().all(|x| x.is_finite())
                        && moment.v.iter().all(|x| x.is_finite() && *x >= 0.0),
                    "{label}: AdamW moments must be finite and v >= 0 for {key}"
                );
                let p0 = contiguous(&init_params[key].as_dtype(Dtype::Float32).unwrap()).unwrap();
                let p1 =
                    contiguous(&updated_params[key].as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize_all([&p0, &p1]).unwrap();
                let w0_vec = p0.as_slice::<f32>().to_vec();
                let delta: Vec<f32> = p1
                    .as_slice::<f32>()
                    .iter()
                    .zip(w0_vec.iter())
                    .map(|(&w1, &w0)| {
                        let d = f64::from(w1 - w0);
                        total_delta_sq += d * d;
                        d as f32
                    })
                    .collect();
                init_vecs.insert(key.to_string(), w0_vec);
                delta_vecs.insert(key.to_string(), delta);
            }
        }
        let delta_norm = total_delta_sq.sqrt();
        assert!(
            delta_norm > 1e-5,
            "{label}: GRPO update must move LoRA parameters"
        );
        let eval_group_loss_at_offset = |eps_scale: f64| -> f64 {
            let mut probe_params = init_params.clone();
            for entry in session.plan().entries() {
                for key in [&entry.lora_a_key, &entry.lora_b_key] {
                    let w0 = &init_vecs[key.as_ref()];
                    let d = &delta_vecs[key.as_ref()];
                    let shape = init_params[key].shape().to_vec();
                    let perturbed: Vec<f32> = w0
                        .iter()
                        .zip(d.iter())
                        .map(|(&a, &b)| (f64::from(a) + eps_scale * f64::from(b)) as f32)
                        .collect();
                    probe_params.insert(
                        std::rc::Rc::clone(key),
                        Array::from_slice(&perturbed, &shape),
                    );
                }
            }
            MlxExecPolicy::new()
                .materialize_all(probe_params.values())
                .unwrap();
            let mut turn_cur = Vec::new();
            for ep in &ref_group.episodes {
                for turn in &ep.turns {
                    let turn_arrays = build_turn_arrays(turn).unwrap();
                    let tape = super::super::NativeSession::stash(
                        &session,
                        &turn_arrays.input_ids,
                        Some(&probe_params),
                    )
                    .unwrap();
                    let logits =
                        super::super::NativeSession::logits(&session, tape.saved.last().unwrap())
                            .unwrap();
                    let logits_f32 = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&logits_f32).unwrap();
                    let flat = logits_f32.as_slice::<f32>();
                    let v = model.cfg.vocab_size as usize;
                    let p_len = turn.prompt_token_ids.len();
                    let g = turn.sampled_token_ids.len();
                    let rows: Vec<&[f32]> = (0..g)
                        .map(|j| {
                            let pos = p_len - 1 + j;
                            &flat[pos * v..(pos + 1) * v]
                        })
                        .collect();
                    turn_cur.push(
                        compute_grpo_reference_token_logprobs_f64(
                            &rows,
                            &turn.sampled_token_ids,
                            &turn.sampling_support,
                        )
                        .unwrap(),
                    );
                }
            }
            let inputs: Vec<GrpoTurnReferenceInput<'_>> = (0..turn_cur.len())
                .map(|i| GrpoTurnReferenceInput {
                    advantage: ref_turn_adv[i],
                    current_logprobs: &turn_cur[i],
                    behavior_logprobs: &ref_turn_old[i],
                    ref_logprobs: Some(&ref_turn_ref[i]),
                    sampled_action_mask: &ref_turn_mask[i],
                })
                .collect();
            grpo_reference_group_loss_f64(&inputs, &grpo_spec)
                .unwrap()
                .total_loss
        };
        let fd_eps = 2e-2 / delta_norm.max(1e-3);
        let loss_plus = eval_group_loss_at_offset(fd_eps);
        let loss_minus = eval_group_loss_at_offset(-fd_eps);
        let directional_deriv = (loss_plus - loss_minus) / (2.0 * fd_eps);
        assert!(
            directional_deriv < -1e-6,
            "{label}: independent forward-only directional derivative along (w1 - w0) must be strictly negative (descent), got {directional_deriv}"
        );

        // 2. Explicit refusals: stale policy, mixed policy, mixed task, incomplete, cancelled,
        //    contaminated, and SealedFinal split.
        let run_expect_err_with_authority =
            |bad_bundle: &RolloutInterchangeBundle,
             tag: &str,
             permission_authority: core_llm::TrustedRolloutPermissionAuthority| {
                let err = run_grpo_job_on_model(
                    &model,
                    &job1,
                    std::slice::from_ref(bad_bundle),
                    &GrpoJobOptions {
                        permission_authority,
                        peft_output_dir: tmp.path().join(format!("peft-refuse-{tag}")),
                        resume_output_dir: tmp.path().join(format!("resume-refuse-{tag}")),
                        resume_from: None,
                        checkpoint_every_steps: 1,
                        export_dtype: SafetensorsDType::F32,
                        cancel: TrainingCancelFlag::new(),
                        initial_policy_version: init_policy.policy_version.clone(),
                    },
                    diff_opts,
                    true,
                )
                .expect_err(&format!("{label}: expected refusal for {tag}"));
                err
            };

        let run_expect_err = |bad_bundle: &RolloutInterchangeBundle, tag: &str| {
            run_expect_err_with_authority(bad_bundle, tag, fixture_permission_authority())
        };
        let missing_authority = core_llm::TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
        assert!(matches!(
            run_expect_err_with_authority(&ref_group, "unattested", missing_authority),
            QwenTrainingError::Contract(TrainingContractError::PermissionDenied { .. })
        ));
        assert!(!tmp.path().join("peft-refuse-unattested").exists());
        assert!(!tmp.path().join("resume-refuse-unattested").exists());

        let mut stale = ref_group.clone();
        for ep in &mut stale.episodes {
            ep.policy.policy_version = "stale-pol-v99".to_string();
            for t in &mut ep.turns {
                t.policy_version = "stale-pol-v99".to_string();
            }
        }
        assert!(matches!(
            run_expect_err(&stale, "stale"),
            QwenTrainingError::Contract(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));

        let mut mixed_pol = ref_group.clone();
        mixed_pol.episodes[1].policy.policy_version = "other-pol".to_string();
        for t in &mut mixed_pol.episodes[1].turns {
            t.policy_version = "other-pol".to_string();
        }
        assert!(matches!(
            run_expect_err(&mixed_pol, "mixed-pol"),
            QwenTrainingError::Contract(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));

        let mut mixed_task = ref_group.clone();
        mixed_task.episodes[1].task.task_id = "different-task".to_string();
        assert!(matches!(
            run_expect_err(&mixed_task, "mixed-task"),
            QwenTrainingError::Contract(TrainingContractError::InvalidGrpoGroup { .. })
        ));

        let mut incomplete = ref_group.clone();
        incomplete.episodes.truncate(1);
        assert!(matches!(
            run_expect_err(&incomplete, "incomplete"),
            QwenTrainingError::Contract(TrainingContractError::InvalidGrpoGroup { .. })
        ));

        let mut cancelled_ep = ref_group.clone();
        cancelled_ep.episodes[0].reward.outcome_kind = EpisodeOutcomeKind::Cancelled;
        assert!(matches!(
            run_expect_err(&cancelled_ep, "cancelled-ep"),
            QwenTrainingError::Contract(TrainingContractError::InvalidGrpoGroup { .. })
        ));

        let mut contaminated_ep = ref_group.clone();
        contaminated_ep.episodes[1].reward.outcome_kind = EpisodeOutcomeKind::Contaminated;
        assert!(matches!(
            run_expect_err(&contaminated_ep, "contaminated-ep"),
            QwenTrainingError::Contract(TrainingContractError::InvalidGrpoGroup { .. })
        ));

        let mut sealed = ref_group.clone();
        sealed.split = DatasetSplitKind::SealedFinal;
        assert!(matches!(
            run_expect_err(&sealed, "sealed"),
            QwenTrainingError::Contract(TrainingContractError::SealedFinalSplitForbidden)
        ));

        // 3. Flat rewards handled cleanly without NaN or update!
        let flat_group = build_fixed_reference_group(
            label,
            &init_policy,
            &task,
            vocab,
            [0.5, 0.5],
            "grp-flat-01",
        );
        let flat_report = run_grpo_job_on_model(
            &model,
            &job1,
            std::slice::from_ref(&flat_group),
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: tmp.path().join("peft-flat"),
                resume_output_dir: tmp.path().join("resume-flat"),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
        )
        .unwrap();
        assert_eq!(flat_report.optimizer_steps_completed, 0);
        assert_eq!(flat_report.policy_state.flat_reward_groups, 1);
        assert_eq!(flat_report.policy_state.accepted_groups, 0);
        assert_eq!(
            flat_report.policy_state.policy_version,
            init_policy.policy_version
        );
        assert!(flat_report.step_records[0].skipped_flat_reward);
        assert!(flat_report.step_records[0].total_loss.is_finite());
        assert_eq!(flat_report.step_records[0].grad_norm, 0.0);
        assert!(flat_report.peft_receipt.is_none());

        // 4. Committed policy + optimizer + RNG resume exact parity (2-step full vs resume from step 1)!
        let job2 = make_job(2);
        let peft_full = tmp.path().join("peft-2step-full");
        let resume_full = tmp.path().join("resume-2step-full");
        let full_report = run_grpo_job_on_model_with_provider(
            &model,
            &job2,
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: peft_full.clone(),
                resume_output_dir: resume_full.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
            0,
            |policy, rng, ordinal| {
                let _draw = rng.next_u64();
                let gid = format!("grp-step-{ordinal}");
                Ok(Some(build_fixed_reference_group(
                    label,
                    policy,
                    &task,
                    vocab,
                    [0.0, 1.0],
                    &gid,
                )))
            },
        )
        .unwrap();
        assert_eq!(full_report.optimizer_steps_completed, 2);
        assert_eq!(full_report.policy_state.accepted_groups, 2);
        assert!(
            full_report.step_records[0].mean_kl < 1e-6,
            "{label}: step 1 init lora_B==0 should have ~0 KL vs frozen ref, got {}",
            full_report.step_records[0].mean_kl
        );
        assert!(
            full_report.step_records[1].mean_kl > 0.0,
            "{label}: step 2 must have positive KL proving frozen base ref diverges from updated LoRA, got {}",
            full_report.step_records[1].mean_kl
        );

        let step1_peft = tmp.path().join("peft-2step-full.step-000001");
        let step1_resume = tmp.path().join("resume-2step-full.step-000001");

        // Resuming with a mismatched initial_policy_version fails closed with ConflictingPolicyIdentity.
        assert!(matches!(
            run_grpo_job_on_model_with_provider(
                &model,
                &job2,
                &GrpoJobOptions {
                    permission_authority: fixture_permission_authority(),
                    peft_output_dir: tmp.path().join("peft-2step-bad-pv"),
                    resume_output_dir: tmp.path().join("resume-2step-bad-pv"),
                    resume_from: Some(ResumeSource {
                        peft_dir: step1_peft.clone(),
                        resume_dir: step1_resume.clone(),
                    }),
                    checkpoint_every_steps: 1,
                    export_dtype: SafetensorsDType::F32,
                    cancel: TrainingCancelFlag::new(),
                    initial_policy_version: "mismatched-base-policy".to_string(),
                },
                diff_opts,
                true,
                0,
                |_policy, _rng, _ordinal| Ok(None),
            ),
            Err(QwenTrainingError::Contract(
                TrainingContractError::ConflictingPolicyIdentity { .. }
            ))
        ));

        // Mid-group cancellation (triggered inside provider before turn loop) must NOT pollute
        // `groups_processed` or `report.provenance`.
        let mid_cancel_flag = TrainingCancelFlag::new();
        let mid_cancel_report = run_grpo_job_on_model_with_provider(
            &model,
            &job2,
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: tmp.path().join("peft-2step-mid-cancel"),
                resume_output_dir: tmp.path().join("resume-2step-mid-cancel"),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft.clone(),
                    resume_dir: step1_resume.clone(),
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: mid_cancel_flag.clone(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
            0,
            |policy, _rng, _ordinal| {
                mid_cancel_flag.cancel();
                Ok(Some(build_fixed_reference_group(
                    label,
                    policy,
                    &task,
                    vocab,
                    [0.0, 1.0],
                    "grp-mid-cancel",
                )))
            },
        )
        .unwrap();
        assert!(matches!(
            mid_cancel_report.status,
            GrpoJobStatus::Cancelled {
                last_committed_step: 1,
                ..
            }
        ));
        assert_eq!(mid_cancel_report.groups_processed, 0);
        assert_eq!(mid_cancel_report.provenance.sampling.total_episodes, 0);
        assert!(mid_cancel_report.step_records.is_empty());

        // Cancel immediately after resuming from step 1 -> cancelled marker refused by resume reader.
        let cancel_flag = TrainingCancelFlag::new();
        cancel_flag.cancel();
        let cancel_report = run_grpo_job_on_model_with_provider(
            &model,
            &job2,
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: tmp.path().join("peft-2step-cancel"),
                resume_output_dir: tmp.path().join("resume-2step-cancel"),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft.clone(),
                    resume_dir: step1_resume.clone(),
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: cancel_flag,
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
            0,
            |_policy, _rng, _ordinal| Ok(None),
        )
        .unwrap();
        let cancelled_dir = match &cancel_report.status {
            GrpoJobStatus::Cancelled {
                last_committed_step: 1,
                cancelled_resume_dir: Some(dir),
            } => dir.clone(),
            other => panic!("{label}: expected Cancelled at step 1, got {other:?}"),
        };
        assert!(matches!(
            read_and_validate_resume(&cancelled_dir, &job2),
            Err(TrainingContractError::NonResumableCheckpointStatus { .. })
        ));

        // Resume from committed step 1 -> step 2 must match uninterrupted step 2!
        let peft_resumed = tmp.path().join("peft-2step-resumed");
        let resume_resumed = tmp.path().join("resume-2step-resumed");
        let resumed_report = run_grpo_job_on_model_with_provider(
            &model,
            &job2,
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: peft_resumed.clone(),
                resume_output_dir: resume_resumed.clone(),
                resume_from: Some(ResumeSource {
                    peft_dir: step1_peft,
                    resume_dir: step1_resume,
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
            0,
            |policy, rng, _ordinal| {
                let _draw = rng.next_u64();
                assert_eq!(
                    policy.policy_version,
                    next_grpo_policy_version(&init_policy.policy_version, 1)
                );
                assert!(policy.adapter_digest.is_some());
                Ok(Some(build_fixed_reference_group(
                    label,
                    policy,
                    &task,
                    vocab,
                    [0.0, 1.0],
                    "grp-step-2",
                )))
            },
        )
        .unwrap();
        assert_eq!(resumed_report.status, GrpoJobStatus::Completed);
        assert_eq!(resumed_report.optimizer_steps_completed, 2);
        assert_eq!(resumed_report.policy_state, full_report.policy_state);
        assert!(
            (resumed_report.step_records[0].total_loss - full_report.step_records[1].total_loss)
                .abs()
                < 1e-6,
            "{label}: resumed step 2 loss {} vs full {}",
            resumed_report.step_records[0].total_loss,
            full_report.step_records[1].total_loss
        );
        assert_eq!(
            resumed_report.step_records[0].rng_draw_counter,
            full_report.step_records[1].rng_draw_counter
        );
        let full_final_params = load_lora_params_from_peft_dir(session.plan(), &peft_full).unwrap();
        let resumed_final_params =
            load_lora_params_from_peft_dir(session.plan(), &peft_resumed).unwrap();
        let mut max_weight_diff = 0.0f64;
        for entry in session.plan().entries() {
            for key in [&entry.lora_a_key, &entry.lora_b_key] {
                let a =
                    contiguous(&full_final_params[key].as_dtype(Dtype::Float32).unwrap()).unwrap();
                let b = contiguous(&resumed_final_params[key].as_dtype(Dtype::Float32).unwrap())
                    .unwrap();
                MlxExecPolicy::new().materialize_all([&a, &b]).unwrap();
                for (&x, &y) in a.as_slice::<f32>().iter().zip(b.as_slice::<f32>().iter()) {
                    max_weight_diff = max_weight_diff.max(f64::from((x - y).abs()));
                }
            }
        }
        assert!(
            max_weight_diff < 1e-5,
            "{label}: resumed step 2 LoRA weights diverged by {max_weight_diff}"
        );

        // BF16-export interrupted-vs-uninterrupted exact parity (proves lossless F32 master
        // parameters are preserved across BF16 serving checkpoints in GRPO).
        let bf16_full_peft = tmp.path().join("peft-2step-bf16-full");
        let bf16_full_resume = tmp.path().join("resume-2step-bf16-full");
        let bf16_full = run_grpo_job_on_model_with_provider(
            &model,
            &job2,
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: bf16_full_peft.clone(),
                resume_output_dir: bf16_full_resume.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
            0,
            |policy, rng, ordinal| {
                let _draw = rng.next_u64();
                let gid = if ordinal == 0 {
                    "grp-bf16-step-1"
                } else {
                    "grp-bf16-step-2"
                };
                Ok(Some(build_fixed_reference_group(
                    label,
                    policy,
                    &task,
                    vocab,
                    [0.0, 1.0],
                    gid,
                )))
            },
        )
        .unwrap();
        assert_eq!(bf16_full.status, GrpoJobStatus::Completed);
        let bf16_step1_peft = tmp.path().join("peft-2step-bf16-full.step-000001");
        let bf16_step1_resume = tmp.path().join("resume-2step-bf16-full.step-000001");
        let bf16_step1_header = core_llm::adapter::inspect_safetensors_header(
            &bf16_step1_peft.join("adapter_model.safetensors"),
        )
        .unwrap();
        assert!(
            bf16_step1_header
                .tensors
                .values()
                .all(|m| m.dtype == SafetensorsDType::BF16),
            "{label}: GRPO BF16 step-1 PEFT tensors must be BF16"
        );
        let bf16_shapes: BTreeMap<String, Vec<usize>> = bf16_step1_header
            .tensors
            .iter()
            .map(|(k, m)| (k.clone(), m.shape.clone()))
            .collect();
        let bf16_step1_decoded = core_llm::training::decode_adamw_state_safetensors(
            &fs::read(bf16_step1_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &bf16_shapes,
            Some(1),
        )
        .unwrap();
        let bf16_step1_master = bf16_step1_decoded
            .master_params
            .as_ref()
            .expect("GRPO BF16 step-1 optimizer_state must persist F32 master.* params");
        let bf16_step1_peft_t =
            Array::load_safetensors(bf16_step1_peft.join("adapter_model.safetensors")).unwrap();
        let mut max_bf16_rounding = 0.0f32;
        for (k, m_vals) in bf16_step1_master {
            let p_arr =
                contiguous(&bf16_step1_peft_t[k].as_dtype(Dtype::Float32).unwrap()).unwrap();
            MlxExecPolicy::new().materialize(&p_arr).unwrap();
            for (&m, &p) in m_vals.iter().zip(p_arr.as_slice::<f32>()) {
                max_bf16_rounding = max_bf16_rounding.max((m - p).abs());
            }
        }
        assert!(
            max_bf16_rounding > 0.0,
            "{label}: GRPO BF16 export must round F32 master weights so parity test is non-vacuous"
        );

        let bf16_resumed_peft = tmp.path().join("peft-2step-bf16-resumed");
        let bf16_resumed_resume = tmp.path().join("resume-2step-bf16-resumed");
        let bf16_resumed = run_grpo_job_on_model_with_provider(
            &model,
            &job2,
            &GrpoJobOptions {
                permission_authority: fixture_permission_authority(),
                peft_output_dir: bf16_resumed_peft.clone(),
                resume_output_dir: bf16_resumed_resume.clone(),
                resume_from: Some(ResumeSource {
                    peft_dir: bf16_step1_peft,
                    resume_dir: bf16_step1_resume,
                }),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: init_policy.policy_version.clone(),
            },
            diff_opts,
            true,
            0,
            |policy, rng, _ordinal| {
                let _draw = rng.next_u64();
                Ok(Some(build_fixed_reference_group(
                    label,
                    policy,
                    &task,
                    vocab,
                    [0.0, 1.0],
                    "grp-bf16-step-2",
                )))
            },
        )
        .unwrap();
        assert_eq!(bf16_resumed.status, GrpoJobStatus::Completed);
        assert_eq!(bf16_resumed.policy_state, bf16_full.policy_state);
        assert!(
            (bf16_resumed.step_records[0].total_loss - bf16_full.step_records[1].total_loss).abs()
                < 1e-6,
            "{label}: GRPO BF16 resumed step-2 loss {} vs uninterrupted {}",
            bf16_resumed.step_records[0].total_loss,
            bf16_full.step_records[1].total_loss
        );
        assert!(
            (bf16_resumed.step_records[0].grad_norm - bf16_full.step_records[1].grad_norm).abs()
                < 1e-6,
            "{label}: GRPO BF16 resumed step-2 grad_norm {} vs uninterrupted {}",
            bf16_resumed.step_records[0].grad_norm,
            bf16_full.step_records[1].grad_norm
        );
        let bf16_full_s2_master = core_llm::training::decode_adamw_state_safetensors(
            &fs::read(bf16_full_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &bf16_shapes,
            Some(2),
        )
        .unwrap()
        .master_params
        .unwrap();
        let bf16_resumed_s2_master = core_llm::training::decode_adamw_state_safetensors(
            &fs::read(bf16_resumed_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &bf16_shapes,
            Some(2),
        )
        .unwrap()
        .master_params
        .unwrap();
        let mut max_bf16_master_diff = 0.0f32;
        for (k, exp_vals) in &bf16_full_s2_master {
            for (&a, &b) in exp_vals.iter().zip(&bf16_resumed_s2_master[k]) {
                max_bf16_master_diff = max_bf16_master_diff.max((a - b).abs());
            }
        }
        assert!(
            max_bf16_master_diff < 1e-6,
            "{label}: GRPO BF16 resumed step-2 F32 master weights diverged by {max_bf16_master_diff}"
        );
    }

    fn sample_fresh_closed_loop_group_on_provider(
        provider: &LlamaProvider,
        task_spec: &DevWorksGrpoTaskSpec,
        group_id: &str,
        policy_version: &str,
        group_size: usize,
        max_new_tokens: u32,
        rng: &mut TrainingRngCursor,
    ) -> (RolloutInterchangeBundle, PolicyIdentity) {
        let task_identity = task_spec.to_task_identity();
        let sampling = Sampling {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 40,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: true,
        };
        let mut episodes = Vec::with_capacity(group_size);
        let mut observed_policy: Option<PolicyIdentity> = None;

        for idx in 0..group_size {
            let seed = rng.next_u64();
            let attempt_id = format!("att-{group_id}-r{idx}");
            let req = TextLlmRequest {
                messages: vec![
                    Message::system(task_spec.system_prompt.clone()),
                    Message::user(task_spec.user_prompt.clone()),
                ],
                sampling,
                max_new_tokens,
                seed: Some(seed),
                thinking: ThinkingMode::Disabled,
                speculative: Some(Speculative::Off),
                ..Default::default()
            }
            .with_capture_policy_trace(true)
            .with_policy_trace_context(PolicyTraceContext {
                policy_version: Some(policy_version.to_string()),
                attempt_id: Some(attempt_id.clone()),
                turn_index: 0,
                context_epoch: 0,
                template: None,
                tool_receipts: Vec::new(),
            });
            let out = provider
                .generate(&req, &mut |_| {})
                .unwrap_or_else(|e| panic!("rollout generation failed on {attempt_id}: {e}"));
            let trace = out
                .policy_trace
                .as_ref()
                .expect("policy_trace must be captured during closed-loop rollout");
            let ep_policy = trace
                .policy_identity
                .clone()
                .expect("provider must emit observed policy_identity");
            if let Some(first_pol) = &observed_policy {
                ep_policy
                    .check_compatible(first_pol)
                    .expect("same-group episodes must share identical PolicyIdentity");
            } else {
                observed_policy = Some(ep_policy.clone());
            }
            let turn = trace
                .to_rollout_turn_from_context(Some(&ep_policy))
                .expect("captured trace must convert to valid RolloutTurn");
            let witness = grade_devworks_episode_in_throwaway_workspace(
                task_spec,
                &out.text,
                &trace.sampled_token_ids,
            )
            .expect("throwaway workspace grading must succeed");
            episodes.push(RolloutEpisode {
                episode_id: format!("ep-{group_id}-r{idx}"),
                attempt_id,
                group_id: group_id.to_string(),
                retry_index: idx as u32,
                task: task_identity.clone(),
                policy: ep_policy,
                turns: vec![turn],
                reward: witness.to_reward_record(),
            });
        }

        let policy = observed_policy.expect("non-empty group");
        let bundle = RolloutInterchangeBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "sw-7299-closed-loop-v1".to_string(),
            dataset_manifest_digest: task_spec.repo_state_digest(),
            fixture_digest: task_spec.fixture_digest(),
            split: DatasetSplitKind::Training,
            permissions: sample_permissions(),
            episodes,
        };
        bundle
            .validate(Some(&policy))
            .expect("fresh closed-loop bundle must pass full validation");
        (bundle, policy)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mlx_grpo_reference_parity_and_closed_loop_qwen4_qwen38_proof() {
        let tmp = tempfile::tempdir().unwrap();

        // AC1 on tiny Qwen4 MoE and tiny Qwen3.8 dense:
        let qwen4_dir = tmp.path().join("qwen4-tiny");
        copy_qwen4_tiny_for_serving(&qwen4_dir);
        verify_ac1_reference_parity_refusals_and_resume(
            "qwen4-tiny",
            &qwen4_dir,
            TrainingBaseFamily::Qwen4Moe,
            all_qwen4_lora_spec(2, 4.0),
            256,
        );

        let qwen38_dir = tmp.path().join("qwen38-tiny");
        write_qwen38_tiny_bf16_for_serving(&qwen38_dir);
        verify_ac1_reference_parity_refusals_and_resume(
            "qwen38-tiny",
            &qwen38_dir,
            TrainingBaseFamily::Qwen38Dense,
            all_qwen38_lora_spec(2, 4.0),
            24,
        );

        // AC2 & AC3: Fresh closed-loop DevWorks GRPO run on tiny Qwen4 -> export PEFT -> serving load + generate!
        let base_provider = LlamaProvider::load(&LoadSpec::dense(qwen4_dir.to_string_lossy()))
            .expect("load tiny Qwen4 serving provider");
        let task_spec = DevWorksGrpoTaskSpec::tiny_byte_patch_task();
        let mut sampler_rng = TrainingRngCursor::new(20261214);
        let mut eligible_bundle = None;
        let mut observed_policy = None;
        for attempt in 0..4u32 {
            let (bundle, policy) = sample_fresh_closed_loop_group_on_provider(
                &base_provider,
                &task_spec,
                &format!("grp-tiny-cl-{attempt}"),
                "qwen4-tiny-pol-v0",
                4,
                16,
                &mut sampler_rng,
            );
            let elig = core_llm::training::validate_grpo_group(
                &bundle.episodes,
                &policy.policy_version,
                &core_llm::training::GrpoGroupConfig {
                    min_group_size: 4,
                    allow_budget_exhausted: false,
                    reward_std_eps: 1e-8,
                },
            )
            .unwrap();
            if matches!(elig, GrpoGroupEligibility::Eligible { .. }) {
                eligible_bundle = Some(bundle);
                observed_policy = Some(policy);
                break;
            }
        }
        drop(base_provider);

        let bundle =
            eligible_bundle.expect("fresh closed-loop tiny Qwen4 group must have reward variance");
        let policy = observed_policy.unwrap();
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "sw-7299-mlx-qwen4-tiny-closed-loop".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec {
                family: TrainingBaseFamily::Qwen4Moe,
                repo_id: policy.base_model_repo.clone(),
                revision: policy.base_model_revision.clone(),
                config_sha256: policy.base_config_sha256.clone(),
                build_dtype: "bf16".to_string(),
                proof_base: true,
            },
            lora: all_qwen4_lora_spec(2, 4.0),
            template: policy.template.clone(),
            dataset_digest: bundle.dataset_manifest_digest.clone(),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7299-closed-loop-v1".to_string(),
            optimizer: OptimizerSpec {
                lr: 2e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 5.0,
                grad_accum_steps: 1,
            },
            grpo: Some(GrpoSpec {
                group_size: 4,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.01,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            }),
            seed: 7299,
            max_steps: 1,
            max_seq_len: 128,
            memory_budget_bytes: 16u64 << 30,
        };

        let cl_peft = tmp.path().join("peft-tiny-closed-loop");
        let cl_resume = tmp.path().join("resume-tiny-closed-loop");
        let cl_model = load_tiny_bf16_model(&qwen4_dir);
        let diff_opts = QwenDifferentiableOptions {
            gradient_checkpointing: true,
            tail_chunk_tokens: 16,
        };
        let report = run_grpo_job_on_model(
            &cl_model,
            &job,
            std::slice::from_ref(&bundle),
            &GrpoJobOptions {
                permission_authority: approved_bundle_authority(&bundle),
                peft_output_dir: cl_peft.clone(),
                resume_output_dir: cl_resume.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: policy.policy_version.clone(),
            },
            diff_opts,
            true,
        )
        .expect("closed-loop MLX tiny Qwen4 GRPO run must succeed");
        assert_eq!(report.status, GrpoJobStatus::Completed);
        assert_eq!(report.optimizer_steps_completed, 1);
        assert_eq!(
            report.frozen_base_digest_before,
            report.frozen_base_digest_after
        );
        assert_peft_dir_clean(&cl_peft);
        assert!(report.step_records[0].grad_norm > 0.0);

        // Verify exported PEFT loads into serving mlx_llm::LlamaProvider and generates!
        let serving_spec = LoadSpec::dense(qwen4_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(cl_peft.to_string_lossy())
                .with_expected_base_model(qwen4_dir.to_string_lossy())
                .with_expected_base_config_sha256(policy.base_config_sha256.clone()),
        );
        let adapted_provider = LlamaProvider::load(&serving_spec)
            .expect("serving LlamaProvider::load with GRPO-exported PEFT must succeed");
        assert_eq!(
            adapted_provider
                .adapter_identity()
                .expect("adapter_identity")
                .adapter_digest,
            report.peft_receipt.as_ref().unwrap().adapter_digest
        );
        let gen_out = adapted_provider
            .generate(
                &TextLlmRequest {
                    messages: vec![Message::user("Patch src/parser.rs")],
                    max_new_tokens: 6,
                    seed: Some(7299),
                    thinking: ThinkingMode::Disabled,
                    speculative: Some(Speculative::Off),
                    ..Default::default()
                },
                &mut |_| {},
            )
            .expect("serving generation with GRPO-exported PEFT must succeed");
        assert!(gen_out.usage.generated_tokens > 0);

        println!(
            "[mlx-tiny-qwen4-closed-loop] provenance={}",
            serde_json::to_string(&report.provenance).unwrap()
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::grpo::tests::mlx_grpo_reference_parity_and_closed_loop_qwen4_qwen38_proof"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mlx_qwen4_35b_a3b_bf16_closed_loop_devworks_grpo_proof() {
        assert_eq!(QWEN4_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
        let snapshot_env = std::env::var("QWEN4_35B_A3B_SNAPSHOT").ok();
        let Some(snapshot_str) = snapshot_env.filter(|s| !s.trim().is_empty()) else {
            crate::model_inference_device::record_model_inference_prerequisite_missing(
                "QWEN4_35B_A3B_SNAPSHOT is unset; stage Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920",
            );
            panic!(
                "QWEN4_35B_A3B_SNAPSHOT must point to Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"
            );
        };
        let snapshot_dir = Path::new(&snapshot_str);
        let tmp = tempfile::tempdir().unwrap();
        let footprint_baseline = crate::primitives::weights::footprint::current();
        let reclaim_limit = footprint_baseline
            .saturating_add(crate::primitives::weights::MATERIALIZE_PACE_SLACK_BYTES);

        let reclaim_metal = |phase: &str| {
            mlx_rs::memory::clear_cache();
            MlxExecPolicy::new()
                .synchronize()
                .expect("synchronize MLX stream");
            mlx_rs::memory::clear_cache();
            let waited = crate::primitives::weights::footprint::wait_until_at_most(
                &mut crate::primitives::weights::footprint::current,
                reclaim_limit,
            );
            println!(
                "[mlx-qwen4-35b-grpo] Metal reclamation after {phase}: waited={waited:?} footprint={} baseline={footprint_baseline}",
                crate::primitives::weights::footprint::current()
            );
        };

        // Phase 1: Load serving provider & sample a fresh same-case, same-policy DevWorks group
        // with independent throwaway-workspace grading (retrying up to 3 fresh groups if FlatReward).
        let base_provider = LlamaProvider::load(&LoadSpec::dense(snapshot_dir.to_string_lossy()))
            .expect("load Qwen4-35B-A3B serving provider");
        let task_spec = DevWorksGrpoTaskSpec::qwen4_json_patch_task();
        let mut sampler_rng = TrainingRngCursor::new(729901);
        let mut eligible_bundle = None;
        let mut observed_policy = None;
        for attempt in 0..3u32 {
            let (bundle, policy) = sample_fresh_closed_loop_group_on_provider(
                &base_provider,
                &task_spec,
                &format!("grp-qwen4-35b-cl-{attempt}"),
                "qwen4-35b-grpo-pol-v0",
                4,
                96,
                &mut sampler_rng,
            );
            let scores: Vec<f64> = bundle.episodes.iter().map(|e| e.reward.score).collect();
            let gen_lens: Vec<usize> = bundle
                .episodes
                .iter()
                .map(|e| e.turns[0].sampled_token_ids.len())
                .collect();
            println!(
                "[mlx-qwen4-35b-grpo] sampled group attempt {attempt}: scores={scores:?} gen_lens={gen_lens:?}"
            );
            let elig = core_llm::training::validate_grpo_group(
                &bundle.episodes,
                &policy.policy_version,
                &core_llm::training::GrpoGroupConfig {
                    min_group_size: 4,
                    allow_budget_exhausted: false,
                    reward_std_eps: 1e-8,
                },
            )
            .unwrap();
            if matches!(elig, GrpoGroupEligibility::Eligible { .. }) {
                eligible_bundle = Some(bundle);
                observed_policy = Some(policy);
                break;
            }
        }
        drop(base_provider);
        reclaim_metal("serving_rollout_sampling");

        let bundle = eligible_bundle
            .expect("Qwen4-35B-A3B closed-loop sampling must produce an eligible non-flat group within 3 attempts");
        let policy = observed_policy.unwrap();

        // Phase 2: Native MLX checkpointed GRPO update on real bf16 Qwen4-35B-A3B (rank 4 across
        // all 390 Qwen4 attention + DeltaNet + shared/routed MoE targets to keep peak unified
        // memory comfortably below the 86 GiB host footprint cap).
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "sw-7299-mlx-qwen4-35b-a3b-grpo".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec::official_qwen4(),
            lora: all_qwen4_lora_spec(4, 8.0),
            template: policy.template.clone(),
            dataset_digest: bundle.dataset_manifest_digest.clone(),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7299-closed-loop-v1".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
                grad_accum_steps: 1,
            },
            grpo: Some(GrpoSpec {
                group_size: 4,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.01,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            }),
            seed: 7299,
            max_steps: 1,
            max_seq_len: 512,
            memory_budget_bytes: 128u64 << 30,
        };
        let peft_dir = tmp.path().join("peft-qwen4-35b-grpo");
        let resume_dir = tmp.path().join("resume-qwen4-35b-grpo");
        let diff_opts = QwenDifferentiableOptions {
            gradient_checkpointing: true,
            tail_chunk_tokens: 64,
        };

        let mut fed = false;
        let report = run_grpo_job_from_snapshot(
            snapshot_dir,
            &job,
            &GrpoJobOptions {
                permission_authority: approved_bundle_authority(&bundle),
                peft_output_dir: peft_dir.clone(),
                resume_output_dir: resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::BF16,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: policy.policy_version.clone(),
            },
            diff_opts,
            128u64 << 30,
            |_pol, _rng, _ord| {
                if !fed {
                    fed = true;
                    Ok(Some(bundle.clone()))
                } else {
                    Ok(None)
                }
            },
        )
        .expect("real bf16 Qwen4-35B-A3B native MLX GRPO run must succeed");
        assert_eq!(report.status, GrpoJobStatus::Completed);
        assert_eq!(report.optimizer_steps_completed, 1);
        assert_eq!(
            report.frozen_base_digest_before,
            report.frozen_base_digest_after
        );
        assert!(report.step_records[0].grad_norm > 0.0);
        assert_peft_dir_clean(&peft_dir);

        // Reclaim the 67.7 GiB training model's Metal buffers BEFORE loading the exported adapter
        // tensors for L2 verification or loading the serving provider!
        reclaim_metal("grpo_training");

        // Verify exported adapter has nonzero weight delta (lora_B moved off zero).
        let (geom, _) =
            QwenAdapterGeometry::from_config_path(&snapshot_dir.join("config.json")).unwrap();
        let plan = super::super::QwenLoraTargetPlan::from_job_spec(&job, &geom).unwrap();
        let trained_params = load_lora_params_from_peft_dir(&plan, &peft_dir).unwrap();
        let mut b_norm_sq = 0.0f64;
        for entry in plan.entries() {
            let b = contiguous(
                &trained_params[&entry.lora_b_key]
                    .as_dtype(Dtype::Float32)
                    .unwrap(),
            )
            .unwrap();
            MlxExecPolicy::new().materialize(&b).unwrap();
            for &v in b.as_slice::<f32>() {
                b_norm_sq += f64::from(v) * f64::from(v);
            }
        }
        assert!(
            b_norm_sq.sqrt() > 0.0,
            "GRPO update must mutate LoRA B factors away from zero"
        );
        drop(trained_params);
        reclaim_metal("lora_b_audit");

        // Phase 3: Load exported PEFT checkpoint in serving mlx_llm::LlamaProvider and generate!
        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        let serving_spec = LoadSpec::dense(snapshot_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(peft_dir.to_string_lossy())
                .with_expected_base_config_sha256(cfg_sha),
        );
        let adapted_provider = LlamaProvider::load(&serving_spec)
            .expect("serving LlamaProvider::load with real Qwen4-35B GRPO PEFT must succeed");
        assert_eq!(
            adapted_provider
                .adapter_identity()
                .expect("adapter_identity")
                .adapter_digest,
            report.peft_receipt.as_ref().unwrap().adapter_digest
        );
        let gen_out = adapted_provider
            .generate(
                &TextLlmRequest {
                    messages: vec![
                        Message::system(task_spec.system_prompt.clone()),
                        Message::user(task_spec.user_prompt.clone()),
                    ],
                    max_new_tokens: 24,
                    seed: Some(7299),
                    thinking: ThinkingMode::Disabled,
                    speculative: Some(Speculative::Off),
                    ..Default::default()
                },
                &mut |_| {},
            )
            .expect("serving generation with real Qwen4-35B GRPO PEFT must succeed");
        assert!(gen_out.usage.generated_tokens > 0);
        println!(
            "[mlx-qwen4-35b-grpo] serving_gen_tokens={} lora_b_l2={:.6} provenance={}",
            gen_out.usage.generated_tokens,
            b_norm_sq.sqrt(),
            serde_json::to_string(&report.provenance).unwrap()
        );
        drop(adapted_provider);
        reclaim_metal("serving_post_load");

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::grpo::tests::mlx_qwen4_35b_a3b_bf16_closed_loop_devworks_grpo_proof"
        );
    }
}
