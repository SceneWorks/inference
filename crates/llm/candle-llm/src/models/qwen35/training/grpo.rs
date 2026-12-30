//! Native Candle CPU/CUDA GRPO training runner with exact clipped surrogate + optional Schulman
//! k3 KL loss, fail-closed group validation, flat-reward no-update handling, committed
//! policy/optimizer/RNG resume, cooperative cancellation, CUDA VRAM telemetry, and separated
//! PEFT 0.22 export (`SW-7299`, `SW-F383` E6).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_layers::exec_policy::CandleExecPolicy;
use candle_layers::gen_core::exec_policy::ExecPolicy;
use core_llm::training::{
    checkpoint_artifact_dirs, next_grpo_policy_version, read_and_validate_resume,
    read_committed_optimizer_bytes, sha256_bytes_hex, validate_grpo_job_and_bundle,
    validate_grpo_job_spec, validate_grpo_resume_invariants, verify_resume_peft_binding,
    write_cancelled_resume_unique, write_committed_resume, write_peft_adapter,
    CommittedResumeReceipt, GrpoGroupEligibility, GrpoGroupStepRecord, GrpoJobOptions,
    GrpoJobReport, GrpoJobStatus, GrpoNumericalGuardActivations, GrpoProvenanceAccumulator,
    GrpoProvenanceReport, GrpoResourceProvenance, NativeTrainingJobSpec, PeftExportConfig,
    PeftExportReceipt, PolicyIdentity, PolicyResumeState, ResumeSource, ResumeWriteInput,
    RngResumeState, RolloutInterchangeBundle, TrainingContractError, TrainingMetricsSnapshot,
    TrainingRngCursor, ValidatedResumeBundle, RESUME_OPTIMIZER_FILENAME,
};

use super::super::Qwen35Model;
use super::supervised::{restore_lora_and_optimizer_from_resume, CandleAdamW};
use super::{
    adapter_geometry_from_config, frozen_base_sha256_all, frozen_base_sha256_sampled,
    grpo_turn_forward_and_backward_checkpointed, grpo_turn_ref_logprobs, load_qwen_for_training,
    validate_model_for_training, BaseDtypePolicy, CandleGrpoTurnInput, CudaMemorySnapshot,
    QwenTrainableLora, QwenTrainingError, TrainingMemoryBudget, TrainingResult,
};

const FULL_DIGEST_MAX_LAYERS: usize = 8;
const SAMPLED_DIGEST_ELEMS_PER_END: usize = 128;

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

fn sync_candle_device(device: &Device) -> TrainingResult<()> {
    ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()))
        .map_err(|e| QwenTrainingError::Checkpoint(format!("CandleExecPolicy sync failed: {e}")))
}

fn compute_frozen_base_digest(model: &Qwen35Model) -> TrainingResult<String> {
    if model.cfg.num_layers <= FULL_DIGEST_MAX_LAYERS {
        frozen_base_sha256_all(model)
    } else {
        frozen_base_sha256_sampled(model, SAMPLED_DIGEST_ELEMS_PER_END)
    }
}

/// Admit memory pre-load, load a bf16 (or opt-in F32 proof) Qwen4 or Qwen3.8 snapshot, and
/// execute a native GRPO LoRA job on Candle CPU or CUDA.
#[allow(clippy::too_many_arguments)]
pub fn run_grpo_job_from_snapshot<F>(
    snapshot_dir: &Path,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    device: &Device,
    policy: BaseDtypePolicy,
    budget: TrainingMemoryBudget,
    next_group: F,
) -> TrainingResult<GrpoJobReport>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> TrainingResult<Option<RolloutInterchangeBundle>>,
{
    if policy == BaseDtypePolicy::AllowF32ProofBase && !job.base.proof_base {
        return Err(QwenTrainingError::NonBf16Base {
            reason:
                "BaseDtypePolicy::AllowF32ProofBase is only permitted when job.base.proof_base=true"
                    .to_string(),
        });
    }
    options.validate()?;
    validate_grpo_job_spec(job)?;

    let (model, estimate) = load_qwen_for_training(
        snapshot_dir,
        job,
        1,
        job.max_seq_len,
        device,
        policy,
        budget,
    )?;

    run_grpo_job_on_model_with_provider(
        &model,
        job,
        options,
        policy,
        estimate.total_device_bytes,
        next_group,
    )
}

/// Run a native Candle GRPO LoRA job over a fixed slice of pre-collected rollout groups against
/// an already-loaded [`Qwen35Model`].
pub fn run_grpo_job_on_model(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    groups: &[RolloutInterchangeBundle],
    options: &GrpoJobOptions,
    policy: BaseDtypePolicy,
) -> TrainingResult<GrpoJobReport> {
    let mut cursor = 0usize;
    run_grpo_job_on_model_with_provider(
        model,
        job,
        options,
        policy,
        0,
        |_policy, _rng, _ordinal| {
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

struct RestoredGrpoResume {
    lora: QwenTrainableLora,
    optimizer: CandleAdamW,
    rng: TrainingRngCursor,
    policy_state: PolicyResumeState,
    active_adapter_digest: String,
    total_tokens: u64,
    last_committed: LastCommittedGrpoSnapshot,
}

fn restore_grpo_resume_state_with_hook(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    src: &ResumeSource,
    initial_policy_version: &str,
    policy: BaseDtypePolicy,
    mut on_after_validation: Option<&mut dyn FnMut(&ValidatedResumeBundle)>,
) -> TrainingResult<RestoredGrpoResume> {
    let bundle = read_and_validate_resume(&src.resume_dir, job)?;
    let peft_receipt = verify_resume_peft_binding(&src.peft_dir, &bundle)?;
    validate_grpo_resume_invariants(&bundle, job, initial_policy_version)?;
    if let Some(hook) = on_after_validation.as_deref_mut() {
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
    Ok(RestoredGrpoResume {
        lora,
        optimizer,
        rng,
        policy_state: bundle.policy_state,
        active_adapter_digest: adapter_digest,
        total_tokens: bundle.state.metrics.tokens_processed,
        last_committed: committed,
    })
}

/// Run a native Candle GRPO LoRA job against an already-loaded [`Qwen35Model`] using a live
/// closed-loop rollout group provider closure.
pub fn run_grpo_job_on_model_with_provider<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    policy: BaseDtypePolicy,
    memory_estimate_device_bytes: u64,
    next_group: F,
) -> TrainingResult<GrpoJobReport>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> TrainingResult<Option<RolloutInterchangeBundle>>,
{
    run_grpo_job_on_model_with_provider_inner(
        model,
        job,
        options,
        policy,
        memory_estimate_device_bytes,
        next_group,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
        None,
    )
}

#[cfg(test)]
pub(super) fn run_grpo_job_for_audit<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    policy: BaseDtypePolicy,
    next_group: F,
    initial_adapter: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    on_step_grads: &mut dyn FnMut(u32, &BTreeMap<String, Vec<f32>>),
) -> TrainingResult<GrpoJobReport>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> TrainingResult<Option<RolloutInterchangeBundle>>,
{
    run_grpo_job_on_model_with_provider_inner(
        model,
        job,
        options,
        policy,
        0,
        next_group,
        Some(initial_adapter),
        Some(on_step_grads),
        None,
    )
}

#[cfg(test)]
pub(crate) fn run_grpo_job_on_model_with_provider_and_state_observer<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    policy: BaseDtypePolicy,
    memory_estimate_device_bytes: u64,
    next_group: F,
    mut on_exit: impl FnMut(&QwenTrainableLora, &CandleAdamW) -> TrainingResult<()>,
) -> TrainingResult<GrpoJobReport>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> TrainingResult<Option<RolloutInterchangeBundle>>,
{
    run_grpo_job_on_model_with_provider_inner(
        model,
        job,
        options,
        policy,
        memory_estimate_device_bytes,
        next_group,
        None,
        None,
        Some(&mut on_exit),
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_grpo_job_on_model_with_provider_inner<F>(
    model: &Qwen35Model,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    policy: BaseDtypePolicy,
    memory_estimate_device_bytes: u64,
    mut next_group: F,
    #[cfg(test)] initial_adapter: Option<&BTreeMap<String, (Vec<usize>, Vec<f32>)>>,
    #[cfg(test)] mut on_step_grads: Option<&mut dyn FnMut(u32, &BTreeMap<String, Vec<f32>>)>,
    mut on_exit: Option<&mut dyn FnMut(&QwenTrainableLora, &CandleAdamW) -> TrainingResult<()>>,
) -> TrainingResult<GrpoJobReport>
where
    F: FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> TrainingResult<Option<RolloutInterchangeBundle>>,
{
    if policy == BaseDtypePolicy::AllowF32ProofBase && !job.base.proof_base {
        return Err(QwenTrainingError::NonBf16Base {
            reason:
                "BaseDtypePolicy::AllowF32ProofBase is only permitted when job.base.proof_base=true"
                    .to_string(),
        });
    }
    options.validate()?;
    let grpo = validate_grpo_job_spec(job)?.clone();
    let job_identity_digest = job.identity_digest()?;
    validate_model_for_training(model, policy)?;

    let geometry = adapter_geometry_from_config(&model.cfg);
    let frozen_base_digest_before = compute_frozen_base_digest(model)?;

    let (
        lora,
        mut optimizer,
        mut rng,
        mut policy_state,
        mut active_adapter_digest,
        mut total_tokens,
        mut last_committed,
    ) = if let Some(src) = &options.resume_from {
        let restored = restore_grpo_resume_state_with_hook(
            model,
            job,
            src,
            &options.initial_policy_version,
            policy,
            None,
        )?;
        (
            restored.lora,
            restored.optimizer,
            restored.rng,
            restored.policy_state,
            Some(restored.active_adapter_digest),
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
        let policy_state = PolicyResumeState {
            policy_version: options.initial_policy_version.trim().to_string(),
            accepted_groups: 0,
            rejected_groups: 0,
            flat_reward_groups: 0,
            last_committed_group_ids: Vec::new(),
            last_committed_episode_ids: Vec::new(),
        };
        (lora, optimizer, rng, policy_state, None, 0u64, None)
    };

    let peft_export_config = PeftExportConfig {
        base_family: job.base.family,
        base_model_name_or_path: job.base.repo_id.clone(),
        base_revision: Some(job.base.revision.clone()),
        lora: job.lora.clone(),
    };

    let mut step_records = Vec::new();
    let mut provenance_acc = GrpoProvenanceAccumulator::default();
    let mut status = GrpoJobStatus::Completed;
    let mut groups_processed = 0u64;

    while optimizer.step_count() < job.max_steps {
        if options.cancel.is_cancelled() {
            let cancelled_dir =
                record_cancelled_grpo_marker(options, job, last_committed.as_ref())?;
            status = GrpoJobStatus::Cancelled {
                last_committed_step: last_committed.as_ref().map_or(0, |s| s.step),
                cancelled_resume_dir: cancelled_dir,
            };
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
                    return Err(QwenTrainingError::EmptyLossMask {
                        reason: format!("GRPO group `{group_id}` has zero trainable tokens"),
                    });
                }
                let group_denom_f64 = group_trainable_tokens as f64;

                let Some(accum) = accumulate_eligible_group_turns(
                    &bundle,
                    &advantages,
                    &group_id,
                    &options.cancel,
                    |turn, adv| {
                        let (input_ids, sampled_mask) = build_turn_inputs(turn);

                        let ref_lps = if grpo.kl_beta > 0.0 {
                            Some(grpo_turn_ref_logprobs(
                                model,
                                &lora,
                                &input_ids,
                                turn.prompt_token_ids.len(),
                                &turn.sampled_token_ids,
                                &turn.sampling_support,
                            )?)
                        } else {
                            None
                        };

                        let turn_in = CandleGrpoTurnInput {
                            input_ids: &input_ids,
                            prompt_len: turn.prompt_token_ids.len(),
                            sampled_ids: &turn.sampled_token_ids,
                            behavior_logprobs: &turn.processed_logprobs,
                            ref_logprobs: ref_lps.as_deref(),
                            sampled_action_mask: &sampled_mask,
                            sampling_support: &turn.sampling_support,
                            advantage: adv,
                            clip_eps_low: grpo.clip_eps_low,
                            clip_eps_high: grpo.clip_eps_high,
                            kl_beta: grpo.kl_beta,
                            group_token_denom: group_denom_f64,
                        };
                        let turn_out =
                            grpo_turn_forward_and_backward_checkpointed(model, &lora, &turn_in)?;
                        let mut turn_grads = BTreeMap::new();
                        for (target, (key_a, key_b)) in lora.targets().iter().zip(lora.peft_keys())
                        {
                            for (key, var) in [(key_a, &target.lora_a), (key_b, &target.lora_b)] {
                                let g_turn = match turn_out.grads.get(var.as_tensor()) {
                                    Some(g) => g.detach().to_dtype(DType::F32)?,
                                    None => Tensor::zeros(var.dims(), DType::F32, &model.device)?
                                        .detach(),
                                };
                                turn_grads.insert(key, g_turn);
                            }
                        }
                        let eval = EligibleTurnEval {
                            total_loss_contrib: turn_out.total_loss_contrib,
                            policy_loss_sum: turn_out.policy_loss_sum,
                            kl_sum: turn_out.kl_sum,
                            clipped_tokens: turn_out.clipped_tokens,
                            numerical_guard_activations: turn_out.numerical_guard_activations,
                            grads: turn_grads,
                        };
                        drop(turn_out);
                        super::trim_cuda_mem_pool(&model.device);
                        Ok(eval)
                    },
                )?
                else {
                    super::trim_cuda_mem_pool(&model.device);
                    let cancelled_dir =
                        record_cancelled_grpo_marker(options, job, last_committed.as_ref())?;
                    status = GrpoJobStatus::Cancelled {
                        last_committed_step: last_committed.as_ref().map_or(0, |s| s.step),
                        cancelled_resume_dir: cancelled_dir,
                    };
                    break;
                };
                let EligibleGroupAccum {
                    accum_grads,
                    total_loss_sum,
                    policy_loss_sum,
                    kl_sum,
                    clipped_tokens,
                    numerical_guard_activations,
                } = accum;

                #[cfg(test)]
                if let Some(hook) = on_step_grads.as_deref_mut() {
                    let mut host_grads = BTreeMap::new();
                    for (k, g) in &accum_grads {
                        let v = g
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        host_grads.insert(k.clone(), v);
                    }
                    hook(optimizer.step_count() + 1, &host_grads);
                }

                let opt_out = optimizer.apply_step(&lora, &accum_grads)?;
                drop(accum_grads);
                super::trim_cuda_mem_pool(&model.device);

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
                    let committed_policy_state = policy_state.clone();
                    let resume_input = ResumeWriteInput {
                        step: completed_step,
                        optimizer_step: completed_step,
                        policy_state: committed_policy_state.clone(),
                        rng_state: committed_rng_state.clone(),
                        metrics: metrics.clone(),
                        optimizer_state_safetensors: opt_bytes,
                    };
                    let resume_receipt =
                        write_committed_resume(&resume_dir, job, &peft_receipt, &resume_input)?;
                    drop(resume_input);
                    super::trim_cuda_mem_pool(&model.device);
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
                }
            }
        }
    }

    sync_candle_device(&model.device)?;
    if let Some(observer) = on_exit.as_deref_mut() {
        observer(&lora, &optimizer)?;
    }
    let frozen_base_digest_after = compute_frozen_base_digest(model)?;
    if frozen_base_digest_after != frozen_base_digest_before {
        return Err(QwenTrainingError::Checkpoint(format!(
            "frozen base weights mutated during GRPO job: before={frozen_base_digest_before}, after={frozen_base_digest_after}"
        )));
    }

    let vram = CudaMemorySnapshot::query(&model.device)?;
    let (peft_receipt, resume_receipt) = match last_committed {
        Some(snap) => (Some(snap.peft_receipt), Some(snap.resume_receipt)),
        None => (None, None),
    };
    let (sampling_prov, reward_prov) = provenance_acc.into_parts();
    let backend_name = if model.device.is_cuda() {
        "candle-cuda"
    } else {
        "candle-cpu"
    };
    let provenance = GrpoProvenanceReport {
        job_identity_digest: job_identity_digest.clone(),
        resource: GrpoResourceProvenance {
            backend: backend_name.to_string(),
            memory_estimate_device_bytes,
            peak_memory_bytes: vram
                .and_then(|s| s.pool_high_water_bytes.or(Some(s.driver_used_bytes))),
            active_memory_bytes: vram.and_then(|s| s.pool_used_bytes.or(Some(s.driver_used_bytes))),
            cuda_driver_used_bytes: vram.map(|s| s.driver_used_bytes),
            cuda_pool_high_water_bytes: vram.and_then(|s| s.pool_high_water_bytes),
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

struct EligibleTurnEval {
    total_loss_contrib: f64,
    policy_loss_sum: f64,
    kl_sum: f64,
    clipped_tokens: usize,
    numerical_guard_activations: GrpoNumericalGuardActivations,
    grads: BTreeMap<String, Tensor>,
}

struct EligibleGroupAccum {
    accum_grads: BTreeMap<String, Tensor>,
    total_loss_sum: f64,
    policy_loss_sum: f64,
    kl_sum: f64,
    clipped_tokens: usize,
    numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// Evaluate and accumulate every turn of an eligible GRPO group before any
/// optimizer update or checkpoint publication. Returns `Ok(None)` if cancelled
/// before the group completes, or `Err(..)` on any turn refusal (such as a
/// required zero-support action) so the caller never mutates optimizer state
/// or publishes checkpoints.
fn accumulate_eligible_group_turns<F>(
    bundle: &RolloutInterchangeBundle,
    advantages: &[f64],
    group_id: &str,
    cancel: &core_llm::training::TrainingCancelFlag,
    mut eval_turn: F,
) -> TrainingResult<Option<EligibleGroupAccum>>
where
    F: FnMut(&core_llm::training::RolloutTurn, f64) -> TrainingResult<EligibleTurnEval>,
{
    let mut accum_grads: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut total_loss_sum = 0.0f64;
    let mut policy_loss_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut clipped_tokens = 0usize;
    let mut numerical_guard_activations = GrpoNumericalGuardActivations::default();

    for (ep, &adv) in bundle.episodes.iter().zip(advantages.iter()) {
        for turn in &ep.turns {
            if cancel.is_cancelled() {
                return Ok(None);
            }
            let turn_out = eval_turn(turn, adv)?;
            if !turn_out.total_loss_contrib.is_finite() {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: format!(
                        "non-finite GRPO loss ({}) on group `{group_id}` episode `{}` turn {}",
                        turn_out.total_loss_contrib, ep.episode_id, turn.turn_index
                    ),
                });
            }
            total_loss_sum += turn_out.total_loss_contrib;
            policy_loss_sum += turn_out.policy_loss_sum;
            kl_sum += turn_out.kl_sum;
            clipped_tokens = clipped_tokens.saturating_add(turn_out.clipped_tokens);
            numerical_guard_activations =
                numerical_guard_activations.saturating_add(turn_out.numerical_guard_activations);
            for (key, g_turn) in turn_out.grads {
                let next = match accum_grads.remove(&key) {
                    Some(prev) => (prev + g_turn)?.detach(),
                    None => g_turn,
                };
                accum_grads.insert(key, next);
            }
        }
    }

    if cancel.is_cancelled() {
        return Ok(None);
    }

    Ok(Some(EligibleGroupAccum {
        accum_grads,
        total_loss_sum,
        policy_loss_sum,
        kl_sum,
        clipped_tokens,
        numerical_guard_activations,
    }))
}

pub(crate) fn build_turn_inputs(turn: &core_llm::training::RolloutTurn) -> (Vec<u32>, Vec<f32>) {
    let prompt_len = turn.prompt_token_ids.len();
    let g = turn.sampled_token_ids.len();
    let mut input_ids = Vec::with_capacity(prompt_len + g - 1);
    input_ids.extend_from_slice(&turn.prompt_token_ids);
    if g > 1 {
        input_ids.extend_from_slice(&turn.sampled_token_ids[..g - 1]);
    }
    let sampled_mask: Vec<f32> = turn.action_mask[prompt_len..]
        .iter()
        .map(|&flag| if flag == 1 { 1.0f32 } else { 0.0f32 })
        .collect();
    (input_ids, sampled_mask)
}

fn record_cancelled_grpo_marker(
    options: &GrpoJobOptions,
    job: &NativeTrainingJobSpec,
    last_committed: Option<&LastCommittedGrpoSnapshot>,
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
    use super::super::supervised::load_lora_from_peft_dir;
    use super::*;
    use std::collections::BTreeSet;

    use candle_core::Var;
    use core_llm::adapter::{LlmAdapterSpec, QwenLoraProjection, SafetensorsDType};
    use core_llm::output::FinishReason;
    use core_llm::request::{LoadSpec, PolicyTraceContext, Sampling, TextLlmRequest, ThinkingMode};
    use core_llm::training::{
        build_action_mask, compute_grpo_reference_token_logprobs_f64,
        decode_adamw_state_safetensors, grade_devworks_episode_in_throwaway_workspace,
        grpo_reference_group_loss_f64, sha256_file_hex, DataPermissionBinding, DatasetSplitKind,
        DevWorksGrpoTaskSpec, EpisodeOutcomeKind, GrpoSpec, GrpoTurnReferenceInput,
        LoraTrainingSpec, OptimizerSpec, ResumeSource, RewardRecord, RolloutEpisode, RolloutTurn,
        SamplingSupport, SamplingSupportKind, TaskIdentity, TemplateIdentity, TrainingBaseFamily,
        TrainingBaseSpec, TrainingCancelFlag, TrainingDestinationKind, TrainingObjectiveKind,
        NATIVE_TRAINING_JOB_SCHEMA_VERSION, QWEN4_OFFICIAL_BASE_CONFIG_SHA256,
        ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };
    use core_llm::{Message, Speculative, TextLlm};
    use serde_json::Value;

    use crate::models::block_draft::tests::proof_device;
    use crate::models::qwen35::training::{
        candle_grpo_surrogate_and_kl_loss_tensors, forward_logits,
    };
    use crate::primitives::Weights;
    use crate::provider::LlamaProvider;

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
    fn candle_grpo_tensor_loss_and_grad_match_f64_reference_exact() {
        let vocab = 6usize;
        let seq_g = 3usize;
        let logits_vec: Vec<f32> = vec![
            0.2, 0.7, -0.4, 0.1, -0.3, 0.5, // tok 0
            -0.1, 0.3, 0.9, -0.5, 0.2, 0.0, // tok 1
            0.6, -0.2, 0.1, 0.4, -0.7, 0.3, // tok 2
        ];
        let sampled_ids = [0u32, 2, 3];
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
            compute_grpo_reference_token_logprobs_f64(&rows, &sampled_ids, &support).unwrap();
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

            let logits_var = Var::from_tensor(
                &Tensor::from_vec(logits_vec.clone(), (seq_g, vocab), &Device::Cpu).unwrap(),
            )
            .unwrap();
            let out = candle_grpo_surrogate_and_kl_loss_tensors(
                logits_var.as_tensor(),
                &sampled_ids,
                &old_lps_f32,
                Some(&ref_lps_f32),
                &mask_f32,
                &support,
                adv,
                grpo.clip_eps_low,
                grpo.clip_eps_high,
                grpo.kl_beta,
                seq_g as f64,
            )
            .unwrap();

            let got_total = f64::from(out.total_loss.to_scalar::<f32>().unwrap());
            let got_pol = out.policy_loss_sum / (seq_g as f64);
            let got_kl = out.kl_sum / (seq_g as f64);
            let got_clip = (out.clipped_tokens as f64) / (seq_g as f64);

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

            let grads = out.total_loss.backward().unwrap();
            let got_grad = grads
                .get(logits_var.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let eps = 1e-4f64;
            for idx in 0..logits_vec.len() {
                let eval_at = |delta: f64| -> f64 {
                    let mut perturbed = logits_vec.clone();
                    perturbed[idx] = (f64::from(perturbed[idx]) + delta) as f32;
                    let p_rows: Vec<&[f32]> = perturbed.chunks_exact(vocab).collect();
                    let lps =
                        compute_grpo_reference_token_logprobs_f64(&p_rows, &sampled_ids, &support)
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
                    "adv={adv} idx={idx}: Candle grad {got} vs f64 finite-diff {fd}"
                );
            }
        }
    }

    #[test]
    fn candle_grpo_options_and_resume_invariants_refusal_contract() {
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
                peft_dir: dir_c.clone(),
                resume_dir: dir_b.clone(),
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
            checkpoint_every_steps: 0,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "pol-v0".to_string(),
        };
        assert!(matches!(
            opts_bad_cadence.validate(),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));
        let opts_bad_dtype = GrpoJobOptions {
            permission_authority: fixture_permission_authority(),
            peft_output_dir: dir_a,
            resume_output_dir: dir_b,
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F16,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "pol-v0".to_string(),
        };
        assert!(matches!(
            opts_bad_dtype.validate(),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));

        // Exercise validate_grpo_resume_invariants including initial_policy_version binding.
        let tpl = sample_template();
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "candle-grpo-resume-contract".to_string(),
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

        // Guard invalid temperature (including subnormal f32 overflow), unsupported supports,
        // and invalid token_denom.
        let logits = Tensor::from_vec(vec![0.1f32, 0.2, 0.3, 0.4], (1, 4), &Device::Cpu).unwrap();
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
                candle_grpo_surrogate_and_kl_loss_tensors(
                    &logits,
                    &[1],
                    &[-1.0],
                    None,
                    &[1.0],
                    &bad_support,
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
        for bad_denom in [0.0f64, -2.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                candle_grpo_surrogate_and_kl_loss_tensors(
                    &logits,
                    &[1],
                    &[-1.0],
                    None,
                    &[1.0],
                    &full_support,
                    1.0,
                    0.2,
                    0.2,
                    0.0,
                    bad_denom
                ),
                Err(QwenTrainingError::InvalidBatch { .. })
            ));
        }
    }

    #[test]
    fn candle_grpo_restore_binds_committed_optimizer_and_adapter_qwen4_and_qwen38() {
        use core_llm::training::{
            encode_adamw_state_safetensors, encode_adamw_state_with_master_params_safetensors,
            AdamWMomentEntry,
        };

        let tmp = tempfile::tempdir().unwrap();
        let qwen4_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4/tiny");
        let qwen38_dir = tmp.path().join("qwen38-tiny");
        write_qwen38_tiny_bf16_for_serving(&qwen38_dir);

        let cases = [
            (
                "qwen4",
                qwen4_dir.as_path(),
                TrainingBaseFamily::Qwen4Moe,
                all_qwen4_lora_spec(2, 4.0),
                DType::F32,
                BaseDtypePolicy::AllowF32ProofBase,
            ),
            (
                "qwen38",
                qwen38_dir.as_path(),
                TrainingBaseFamily::Qwen38Dense,
                all_qwen38_lora_spec(2, 4.0),
                DType::BF16,
                BaseDtypePolicy::Bf16Only,
            ),
        ];

        for (label, dir, family, lora_spec, load_dtype, policy) in cases {
            let cfg_val: Value =
                serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap())
                    .unwrap();
            let cfg = crate::models::Qwen35Config::from_json(&cfg_val).unwrap();
            let weights = Weights::from_dir(dir, &Device::Cpu).unwrap();
            let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
                "model.language_model"
            } else {
                "model"
            };
            let model = crate::models::Qwen35Model::from_weights_dtype(
                &weights, prefix, cfg, None, load_dtype,
            )
            .unwrap();
            let cfg_sha = sha256_file_hex(&dir.join("config.json")).unwrap();
            let geometry = adapter_geometry_from_config(&model.cfg);

            let job = NativeTrainingJobSpec {
                schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
                job_id: format!("candle-grpo-bind-{label}"),
                objective: TrainingObjectiveKind::Grpo,
                base: TrainingBaseSpec {
                    family,
                    repo_id: dir.to_string_lossy().into_owned(),
                    revision: "rev-1".to_string(),
                    config_sha256: cfg_sha,
                    build_dtype: "bf16".to_string(),
                    proof_base: true,
                },
                lora: lora_spec.clone(),
                template: sample_template(),
                dataset_digest: hex_sha('a'),
                interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                producer_revision: "rev-1".to_string(),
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
                seed: 91,
                max_steps: 4,
                max_seq_len: 32,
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
                synthetic_grads.insert(
                    key_a.clone(),
                    Tensor::from_vec(
                        vec![0.02f32 + (idx as f32) * 1e-4; a_len],
                        a_dims.as_slice(),
                        &Device::Cpu,
                    )
                    .unwrap(),
                );
                synthetic_grads.insert(
                    key_b.clone(),
                    Tensor::from_vec(
                        vec![-0.01f32 - (idx as f32) * 1e-4; b_len],
                        b_dims.as_slice(),
                        &Device::Cpu,
                    )
                    .unwrap(),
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
            let _ = rng_step1.select_indices(4, 1);
            let expected_rng = rng_step1.state();
            let expected_policy = PolicyResumeState {
                policy_version: "pol-v0-step-1".to_string(),
                accepted_groups: 1,
                rejected_groups: 0,
                flat_reward_groups: 0,
                last_committed_group_ids: vec!["grp-1".to_string()],
                last_committed_episode_ids: vec!["ep-1".to_string(), "ep-2".to_string()],
            };

            // AC2: Valid F32 and BF16 exports restore matching masters, moments, policy, and RNG.
            for export_dtype in [SafetensorsDType::F32, SafetensorsDType::BF16] {
                let tag = format!("{label}-{}", export_dtype.as_str().to_ascii_lowercase());
                let peft_dir = tmp.path().join(format!("grpo-peft-{tag}"));
                let resume_dir = tmp.path().join(format!("grpo-resume-{tag}"));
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
                        policy_state: expected_policy.clone(),
                        rng_state: expected_rng.clone(),
                        metrics: TrainingMetricsSnapshot {
                            loss: 0.4,
                            mean_reward: Some(0.5),
                            kl_divergence: Some(0.01),
                            grad_norm: 0.3,
                            tokens_processed: 12,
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
                    restore_grpo_resume_state_with_hook(&model, &job, &src, "pol-v0", policy, None)
                        .unwrap();
                assert_eq!(restored.optimizer.step_count(), 1);
                assert_eq!(restored.policy_state, expected_policy);
                assert_eq!(restored.rng.state(), expected_rng);
                assert_eq!(restored.active_adapter_digest, peft_receipt.adapter_digest);
                assert_eq!(
                    restored
                        .optimizer
                        .to_safetensors_bytes_with_master_params(&restored.lora)
                        .unwrap(),
                    expected_opt_bytes,
                    "{tag}: restored GRPO F32 masters and moments must match bit-for-bit"
                );

                // AC2: Legacy moment-only checkpoint succeeds for F32 and fails closed for BF16.
                let legacy_entries: Vec<AdamWMomentEntry> =
                    decoded_orig.moments.values().cloned().collect();
                let moment_only_bytes = encode_adamw_state_safetensors(1, &legacy_entries).unwrap();
                let legacy_resume_dir = tmp.path().join(format!("grpo-resume-legacy-{tag}"));
                write_committed_resume(
                    &legacy_resume_dir,
                    &job,
                    &peft_receipt,
                    &ResumeWriteInput {
                        step: 1,
                        optimizer_step: 1,
                        policy_state: expected_policy.clone(),
                        rng_state: expected_rng.clone(),
                        metrics: TrainingMetricsSnapshot {
                            loss: 0.4,
                            mean_reward: Some(0.5),
                            kl_divergence: Some(0.01),
                            grad_norm: 0.3,
                            tokens_processed: 12,
                        },
                        optimizer_state_safetensors: moment_only_bytes,
                    },
                )
                .unwrap();
                let legacy_src = ResumeSource {
                    peft_dir: peft_dir.clone(),
                    resume_dir: legacy_resume_dir,
                };
                let legacy_res = restore_grpo_resume_state_with_hook(
                    &model,
                    &job,
                    &legacy_src,
                    "pol-v0",
                    policy,
                    None,
                );
                if export_dtype == SafetensorsDType::F32 {
                    assert!(
                        legacy_res.is_ok(),
                        "{tag}: legacy F32 GRPO moment-only restore must succeed"
                    );
                } else {
                    assert!(
                        matches!(
                            legacy_res,
                            Err(QwenTrainingError::Contract(
                                TrainingContractError::CorruptCheckpoint { .. }
                            ))
                        ),
                        "{tag}: legacy BF16 GRPO moment-only restore must fail closed"
                    );
                }
            }

            // AC1: Deterministic post-validation swaps on the BF16 GRPO checkpoint.
            let bf16_peft = tmp.path().join(format!("grpo-peft-{label}-bf16"));
            let bf16_resume = tmp.path().join(format!("grpo-resume-{label}-bf16"));
            let src = ResumeSource {
                peft_dir: bf16_peft.clone(),
                resume_dir: bf16_resume.clone(),
            };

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
            let opt_swap_err = restore_grpo_resume_state_with_hook(
                &model,
                &job,
                &src,
                "pol-v0",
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
                "{label}: GRPO post-validation single-moment optimizer swap must fail closed"
            );
            fs::write(&opt_path, &expected_opt_bytes).unwrap();

            // Post-validation adapter weights swap fails closed.
            let weights_path = bf16_peft.join("adapter_model.safetensors");
            let orig_weights = fs::read(&weights_path).unwrap();
            let mut swapped_weights = orig_weights.clone();
            let last = swapped_weights.len() - 1;
            swapped_weights[last] ^= 0x01;
            let mut weights_swap_hook = |_bundle: &ValidatedResumeBundle| {
                fs::write(&weights_path, &swapped_weights).unwrap();
            };
            let weights_swap_err = restore_grpo_resume_state_with_hook(
                &model,
                &job,
                &src,
                "pol-v0",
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
                "{label}: GRPO post-validation adapter weights swap must fail closed"
            );
            fs::write(&weights_path, &orig_weights).unwrap();

            // Post-validation adapter config swap fails closed.
            let config_path = bf16_peft.join("adapter_config.json");
            let orig_config = fs::read(&config_path).unwrap();
            let mut swapped_config = orig_config.clone();
            swapped_config.push(b'\n');
            let mut config_swap_hook = |_bundle: &ValidatedResumeBundle| {
                fs::write(&config_path, &swapped_config).unwrap();
            };
            let config_swap_err = restore_grpo_resume_state_with_hook(
                &model,
                &job,
                &src,
                "pol-v0",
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
                "{label}: GRPO post-validation adapter config swap must fail closed"
            );
            fs::write(&config_path, &orig_config).unwrap();
        }
    }

    #[test]
    fn candle_grpo_ac1_replay_cutoff_zero_support_refusal_masks_and_beta_zero() {
        use crate::models::qwen35::training::reference_logprobs_for_chunk;
        use core_llm::training::{
            build_grpo_filtered_support_plan, grpo_reference_group_loss_f64,
            processed_log_probs_f64,
        };

        // 1) Replay of [1, 0, -0.1] with k=2 assigns zero (-inf logprob) to token 2.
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
        let logits_k2 =
            Tensor::from_vec([row_k2, row_k2, row_k2].concat(), (3, 3), &Device::Cpu).unwrap();
        let ref_picked = reference_logprobs_for_chunk(&logits_k2, &[0, 1, 2], &sup_k2).unwrap();
        let exact_lp = processed_log_probs_f64(&row_k2, &[], &s_k2, 0, None).unwrap();
        assert!((f64::from(ref_picked[0]) - exact_lp[0]).abs() < 1e-6);
        assert!((f64::from(ref_picked[1]) - exact_lp[1]).abs() < 1e-6);
        assert_eq!(ref_picked[2], f32::NEG_INFINITY);
        assert_eq!(ref_picked[2].exp(), 0.0);

        // Required zero-support action on current policy refuses with specific reason.
        let single_k2 = Tensor::from_vec(row_k2.to_vec(), (1, 3), &Device::Cpu).unwrap();
        let err_cur = candle_grpo_surrogate_and_kl_loss_tensors(
            &single_k2,
            &[2],
            &[-1.0],
            None,
            &[1.0],
            &sup_k2,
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
        let ref_row0 = [1.3f32, -0.8, 0.7, -1.0]; // k=2 keeps {0, 2} -> token 1 is zero-support!
        let ref_row1 = [1.0f32, 0.5, 0.2, 0.1]; // k=2 keeps {0, 1} -> token 2 is zero-support!
        let cur_logits = Var::from_tensor(
            &Tensor::from_vec([cur_row0, cur_row1].concat(), (2, 4), &Device::Cpu).unwrap(),
        )
        .unwrap();
        let ref_logits =
            Tensor::from_vec([ref_row0, ref_row1].concat(), (2, 4), &Device::Cpu).unwrap();
        let ref_lps = reference_logprobs_for_chunk(&ref_logits, &[1, 2], &sup_k2).unwrap();
        assert_eq!(ref_lps[0], f32::NEG_INFINITY);
        assert_eq!(ref_lps[1], f32::NEG_INFINITY);

        let beh_lp0 = processed_log_probs_f64(&cur_row0, &[], &s_k2, 0, None).unwrap()[1] as f32;
        // Required token 1 (mask=1) with zero-support reference refuses when kl_beta > 0.
        let err_ref = candle_grpo_surrogate_and_kl_loss_tensors(
            cur_logits.as_tensor(),
            &[1, 2],
            &[beh_lp0, f32::NEG_INFINITY],
            Some(&ref_lps),
            &[1.0, 0.0],
            &sup_k2,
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
        // zero-support step 1 produces exact 0.0 gradient without NaN.
        let ok_beta0 = candle_grpo_surrogate_and_kl_loss_tensors(
            cur_logits.as_tensor(),
            &[1, 2],
            &[beh_lp0, f32::NEG_INFINITY],
            Some(&ref_lps),
            &[1.0, 0.0],
            &sup_k2,
            1.2,
            0.2,
            0.35,
            0.0,
            1.0,
        )
        .unwrap();
        assert_eq!(ok_beta0.kl_sum, 0.0);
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
        assert!((ok_beta0.policy_loss_sum - scalar_ref.policy_loss).abs() < 1e-5);
        let grads = ok_beta0.total_loss.backward().unwrap();
        let g = grads
            .get(cur_logits.as_tensor())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(g.iter().all(|v| v.is_finite()));
        // Row 1 is masked out -> exact 0.0 gradient.
        for &v in &g[4..8] {
            assert_eq!(v, 0.0);
        }
        // Row 0 excluded tokens {2, 3} -> exact 0.0 gradient.
        assert_eq!(g[2], 0.0);
        assert_eq!(g[3], 0.0);
        let _ = build_grpo_filtered_support_plan(&[&cur_row0[..]], &[1], &sup_k2).unwrap();
    }

    #[test]
    fn candle_grpo_zero_support_refuses_before_optimizer_update_or_checkpoint() {
        use crate::models::qwen35::training::reference_logprobs_for_chunk;
        use core_llm::training::processed_log_probs_f64;

        let tmp = tempfile::tempdir().unwrap();
        let peft_dir = tmp.path().join("peft");
        let resume_dir = tmp.path().join("resume");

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

        // Real CandleAdamW + raw Var parameter (no learned model).
        let param_key = "test.lora_A.weight".to_string();
        let init_vals = [1.0f32, 0.0, -0.1];
        let param_var =
            Var::from_tensor(&Tensor::from_vec(init_vals.to_vec(), (1, 3), &Device::Cpu).unwrap())
                .unwrap();
        let mut vars = BTreeMap::new();
        vars.insert(param_key.clone(), param_var.clone());
        let mut shapes = BTreeMap::new();
        shapes.insert(param_key.clone(), vec![1usize, 3]);
        let mut optimizer = CandleAdamW::from_shapes(
            &shapes,
            OptimizerSpec {
                lr: 1e-2,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
                grad_accum_steps: 1,
            },
            &Device::Cpu,
        )
        .unwrap();

        let task = DevWorksGrpoTaskSpec::tiny_byte_patch_task().to_task_identity();
        let policy = PolicyIdentity {
            policy_version: "pol-v0".to_string(),
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_repo: "proof/qwen4-zero-support".to_string(),
            base_model_revision: "rev-1".to_string(),
            base_config_sha256: QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
            adapter_digest: None,
            template: sample_template(),
        };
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

        let bundle = RolloutInterchangeBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "sw-7703".to_string(),
            dataset_manifest_digest: hex_sha('a'),
            fixture_digest: hex_sha('b'),
            split: DatasetSplitKind::Training,
            permissions: sample_permissions(),
            episodes: vec![
                make_episode(0, "ep-valid", 0, valid_lp0, 1.0),
                make_episode(1, "ep-zero-support", 2, -1.0, 0.0),
            ],
        };
        let cancel = TrainingCancelFlag::new();
        let mut checkpoint_published = false;

        // 1) Current-policy required zero-support action on episode 1 refuses the group.
        let run_group = |kl_beta: f64,
                         ref_row: Option<[f32; 3]>,
                         optimizer: &mut CandleAdamW,
                         checkpoint_published: &mut bool|
         -> TrainingResult<()> {
            let Some(accum) = accumulate_eligible_group_turns(
                &bundle,
                &[1.0, -1.0],
                "grp-zero-support",
                &cancel,
                |turn, adv| {
                    let (_, sampled_mask) = build_turn_inputs(turn);
                    let ref_lps = if kl_beta > 0.0 {
                        let ref_logits = Tensor::from_vec(
                            ref_row.expect("ref_row").to_vec(),
                            (1, 3),
                            &Device::Cpu,
                        )?;
                        Some(reference_logprobs_for_chunk(
                            &ref_logits,
                            &turn.sampled_token_ids,
                            &turn.sampling_support,
                        )?)
                    } else {
                        None
                    };
                    let loss = candle_grpo_surrogate_and_kl_loss_tensors(
                        param_var.as_tensor(),
                        &turn.sampled_token_ids,
                        &turn.processed_logprobs,
                        ref_lps.as_deref(),
                        &sampled_mask,
                        &turn.sampling_support,
                        adv,
                        0.2,
                        0.2,
                        kl_beta,
                        2.0,
                    )?;
                    let grads_store = loss.total_loss.backward()?;
                    let g = grads_store
                        .get(param_var.as_tensor())
                        .expect("connected logit gradient")
                        .detach()
                        .to_dtype(DType::F32)?;
                    let mut grads = BTreeMap::new();
                    grads.insert(param_key.clone(), g);
                    Ok(EligibleTurnEval {
                        total_loss_contrib: f64::from(loss.total_loss.to_scalar::<f32>()?),
                        policy_loss_sum: loss.policy_loss_sum,
                        kl_sum: loss.kl_sum,
                        clipped_tokens: loss.clipped_tokens,
                        numerical_guard_activations: loss.numerical_guard_activations,
                        grads,
                    })
                },
            )?
            else {
                return Ok(());
            };
            optimizer.apply_step_to_vars(&vars, &accum.accum_grads)?;
            *checkpoint_published = true;
            std::fs::create_dir_all(&peft_dir).unwrap();
            std::fs::create_dir_all(&resume_dir).unwrap();
            Ok(())
        };

        let err_cur = run_group(0.0, None, &mut optimizer, &mut checkpoint_published)
            .err()
            .expect("required zero-support current action must refuse before update");
        assert!(matches!(
            err_cur,
            QwenTrainingError::Contract(TrainingContractError::GrpoZeroSupportAction {
                ref distribution,
                step: 0,
                token_id: Some(2),
                ..
            }) if distribution == "current"
        ));
        assert_eq!(optimizer.step_count(), 0);
        assert!(!checkpoint_published);
        assert!(!peft_dir.exists());
        assert!(!resume_dir.exists());
        let after_cur = param_var
            .as_tensor()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(after_cur, init_vals);

        // 2) Reference-policy required zero-support action on episode 0 when kl_beta > 0
        //    also refuses before optimizer update or checkpoint publication.
        let ref_excludes_tok0 = [-0.5f32, 1.0, 0.8]; // k=2 keeps {1, 2}, excluding token 0
        let err_ref = run_group(
            0.05,
            Some(ref_excludes_tok0),
            &mut optimizer,
            &mut checkpoint_published,
        )
        .err()
        .expect("required zero-support reference action must refuse before update");
        assert!(matches!(
            err_ref,
            QwenTrainingError::Contract(TrainingContractError::GrpoZeroSupportAction {
                ref distribution,
                step: 0,
                token_id: Some(0),
                ..
            }) if distribution == "reference"
        ));
        assert_eq!(optimizer.step_count(), 0);
        assert!(!checkpoint_published);
        assert!(!peft_dir.exists());
        assert!(!resume_dir.exists());
        let after_ref = param_var
            .as_tensor()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(after_ref, init_vals);
    }

    #[test]
    fn candle_grpo_ac2_guarded_contract_parity_at_and_beyond_plus_minus_20() {
        use core_llm::training::{
            clipped_surrogate_token_objective, kl_penalty_approx_guarded,
            GrpoNumericalGuardActivations,
        };

        // 4 tokens exercising: -25 (guarded), -20 (exact boundary), +20 (exact boundary), +25 (guarded)
        let vocab = 3usize;
        let logits_vec: Vec<f32> = vec![
            0.4, -0.2, 0.1, // row 0
            -0.3, 0.5, 0.2, // row 1
            0.2, 0.1, -0.4, // row 2
            0.6, -0.1, 0.3, // row 3
        ];
        let sampled_ids = [0u32, 1, 2, 0];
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
        let rows: Vec<&[f32]> = logits_vec.chunks_exact(vocab).collect();
        let cur_lps_f64 =
            compute_grpo_reference_token_logprobs_f64(&rows, &sampled_ids, &support).unwrap();
        let cur_lps_f32: Vec<f32> = cur_lps_f64.iter().map(|&v| v as f32).collect();

        // Construct 4 rows exercising exact -25, -20, +20, +25 deltas in both f32 and f64:
        // - row 0: cur_lp ~ -26.693, old/ref = cur + 25 -> cur - old = -25 (guard activates)
        // - row 1: cur_lp == -20.0 exactly (exp(-20) < f32 eps), old/ref = 0.0 -> cur - old == -20.0 exact
        // - row 2: cur_lp == -0.5 exactly (z1 = ln(e^0.5 - 1)), old/ref = -20.5 -> cur - old == +20.0 exact
        // - row 3: cur_lp == -0.5 exactly, old/ref = -25.5 -> cur - old == +25.0 (guard activates)
        let z_seed = -0.43f32;
        // Pick z_exact so cur_lp = -(1 + exp(z_exact)).ln() in f32 has exact +/-20.0 delta in
        // both f32 and f64 with zero rounding drift across the boundary.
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
            -20.0, 0.0, -100.0, // row 1: cur_lp == -20.0f32 exact -> cur - old == -20.0 exact
            0.0, z_exact, -100.0, // row 2: cur - old == +20.0 exact
            0.0, z_exact, -100.0, // row 3: cur - old == +25.0 (guard activates)
        ];
        let ex_rows: Vec<&[f32]> = extreme_logits.chunks_exact(vocab).collect();
        let ex_ids = [0u32, 0, 0, 0];
        let ex_cur_f64 =
            compute_grpo_reference_token_logprobs_f64(&ex_rows, &ex_ids, &support).unwrap();
        let ex_cur_f32: Vec<f32> = ex_cur_f64.iter().map(|&v| v as f32).collect();
        assert_eq!(ex_cur_f32[1], -20.0f32);
        let old_lps: Vec<f32> = vec![
            ex_cur_f32[0] + 25.0,
            0.0,
            ex_cur_f32[2] - 20.0,
            ex_cur_f32[3] - 25.0,
        ];
        let ref_lps = old_lps.clone();
        let mask_f32 = [1.0f32; 4];
        let clip_lo = 0.2;
        let clip_hi = 0.35;
        let kl_beta = 0.05;
        let denom = 4.0;

        for &adv in &[-1.25f64, 1.5f64] {
            let logits_var = Var::from_tensor(
                &Tensor::from_vec(extreme_logits.clone(), (4, vocab), &Device::Cpu).unwrap(),
            )
            .unwrap();
            let out = candle_grpo_surrogate_and_kl_loss_tensors(
                logits_var.as_tensor(),
                &ex_ids,
                &old_lps,
                Some(&ref_lps),
                &mask_f32,
                &support,
                adv,
                clip_lo,
                clip_hi,
                kl_beta,
                denom,
            )
            .unwrap();
            assert_eq!(
                out.numerical_guard_activations,
                GrpoNumericalGuardActivations {
                    log_ratio: 2,
                    kl_delta: 2,
                }
            );
            let grads = out.total_loss.backward().unwrap();
            let got_grad = grads
                .get(logits_var.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            // Compare each row's exact analytical gradient against the single guarded contract.
            let mut exp_pol = 0.0;
            let mut exp_kl = 0.0;
            for i in 0..4 {
                let c = f64::from(ex_cur_f32[i]);
                let o = f64::from(old_lps[i]);
                let r = f64::from(ref_lps[i]);
                let tok = clipped_surrogate_token_objective(c, o, adv, clip_lo, clip_hi).unwrap();
                let kl = kl_penalty_approx_guarded(c, r).unwrap();
                exp_pol += tok.loss;
                exp_kl += kl.kl;

                let d_loss_d_cur =
                    (tok.d_loss_d_current_logprob + kl_beta * kl.d_kl_d_current_logprob) / denom;
                // Softmax probs for row i
                let row = ex_rows[i];
                let max_z = row
                    .iter()
                    .copied()
                    .map(f64::from)
                    .fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = row.iter().map(|&z| (f64::from(z) - max_z).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for v in 0..vocab {
                    let p_v = exps[v] / sum_e;
                    let indicator = if v == ex_ids[i] as usize { 1.0 } else { 0.0 };
                    let expected_g = d_loss_d_cur * (indicator - p_v);
                    let actual_g = f64::from(got_grad[i * vocab + v]);
                    let scale = expected_g.abs().max(1.0);
                    assert!(
                        (actual_g - expected_g).abs() <= 1e-4 * scale,
                        "Candle guarded grad mismatch adv={adv} row={i} v={v}: got={actual_g}, expected={expected_g}"
                    );
                }
            }
            let pol_scale = exp_pol.abs().max(1.0);
            let kl_scale = exp_kl.abs().max(1.0);
            assert!((out.policy_loss_sum - exp_pol).abs() <= 1e-5 * pol_scale);
            assert!((out.kl_sum - exp_kl).abs() <= 1e-5 * kl_scale);
        }
        let _ = cur_lps_f32;
    }

    #[test]
    fn candle_grpo_filtered_sampling_unchanged_policy_ratio_one_and_exact_grad() {
        use core_llm::training::sample_processed_with_logprob;

        // 8-token vocab where the argmax has low unfiltered probability (~0.25) so unfiltered
        // softmax would produce ratio << 1 and spuriously clip negative advantages on top_k=1.
        let vocab = 8usize;
        let logits_vec: Vec<f32> = vec![
            0.2, 1.3, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, // tok 0: argmax = 1
            0.5, 0.4, 1.4, 1.0, 0.9, 0.8, 0.7, 0.6, // tok 1: argmax = 2
        ];
        let seq_g = 2usize;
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
        for &adv in &[-1.5f64, 1.5f64] {
            let logits_var = Var::from_tensor(
                &Tensor::from_vec(logits_vec.clone(), (seq_g, vocab), &Device::Cpu).unwrap(),
            )
            .unwrap();
            let out = candle_grpo_surrogate_and_kl_loss_tensors(
                logits_var.as_tensor(),
                &[t0, t1],
                &[lp0, lp1],
                Some(&[lp0, lp1]),
                &mask_f32,
                &sup_top1,
                adv,
                grpo.clip_eps_low,
                grpo.clip_eps_high,
                grpo.kl_beta,
                seq_g as f64,
            )
            .unwrap();
            assert_eq!(
                out.clipped_tokens, 0,
                "top_k=1 unchanged policy must not clip (adv={adv})"
            );
            assert!(
                (out.policy_loss_sum / seq_g as f64 - (-adv)).abs() < 1e-5,
                "top_k=1 ratio must be 1.0 so policy_loss == -adv"
            );
            assert!(
                (out.kl_sum / seq_g as f64).abs() < 1e-6,
                "top_k=1 unchanged KL must be 0.0"
            );
            let grads = out.total_loss.backward().unwrap();
            let got_grad = grads
                .get(logits_var.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (idx, &g) in got_grad.iter().enumerate() {
                assert!(
                    g.is_finite() && g.abs() < 1e-6,
                    "top_k=1 grad[{idx}] = {g} != 0"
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

        let old_lps_f64 = [f64::from(flp0), f64::from(flp1)];
        for &adv in &[-1.25f64, 1.25f64] {
            let logits_var = Var::from_tensor(
                &Tensor::from_vec(logits_vec.clone(), (seq_g, vocab), &Device::Cpu).unwrap(),
            )
            .unwrap();
            let out = candle_grpo_surrogate_and_kl_loss_tensors(
                logits_var.as_tensor(),
                &[ft0, ft1],
                &[flp0, flp1],
                Some(&[flp0, flp1]),
                &mask_f32,
                &sup_filt,
                adv,
                grpo.clip_eps_low,
                grpo.clip_eps_high,
                grpo.kl_beta,
                seq_g as f64,
            )
            .unwrap();
            assert_eq!(
                out.clipped_tokens, 0,
                "filtered unchanged policy must not clip (adv={adv})"
            );
            assert!(
                (out.policy_loss_sum / seq_g as f64 - (-adv)).abs() < 1e-5,
                "filtered ratio must be 1.0 so policy_loss == -adv (got {})",
                out.policy_loss_sum / seq_g as f64
            );
            assert!(
                (out.kl_sum / seq_g as f64).abs() < 1e-5,
                "filtered unchanged KL must be 0.0 (got {})",
                out.kl_sum / seq_g as f64
            );

            let grads = out.total_loss.backward().unwrap();
            let got_grad = grads
                .get(logits_var.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let eps = 1e-4f64;
            for idx in 0..logits_vec.len() {
                let eval_at = |delta: f64| -> f64 {
                    let mut perturbed = logits_vec.clone();
                    perturbed[idx] = (f64::from(perturbed[idx]) + delta) as f32;
                    let p_rows: Vec<&[f32]> = perturbed.chunks_exact(vocab).collect();
                    let lps =
                        compute_grpo_reference_token_logprobs_f64(&p_rows, &[ft0, ft1], &sup_filt)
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
                    "filtered adv={adv} idx={idx}: Candle grad {got} vs f64 finite-diff {fd}"
                );
            }
            // Excluded tokens (lowest logits in row 0: token 0, token 7) must have exact zero grad.
            assert_eq!(got_grad[0], 0.0);
            assert_eq!(got_grad[7], 0.0);
        }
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

    fn load_tiny_model(dir: &Path, device: &Device) -> (Qwen35Model, BaseDtypePolicy) {
        let cfg_val: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        let cfg = crate::models::Qwen35Config::from_json(&cfg_val).unwrap();
        let (dtype, policy) = if device.is_cuda() {
            (DType::BF16, BaseDtypePolicy::Bf16Only)
        } else {
            (DType::F32, BaseDtypePolicy::AllowF32ProofBase)
        };
        let weights = Weights::from_dir(dir, device).unwrap();
        let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };
        let model = Qwen35Model::from_weights_dtype(&weights, prefix, cfg, None, dtype).unwrap();
        (model, policy)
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
        device: &Device,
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
            job_id: format!("sw-7299-candle-{label}"),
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

        let (model, policy_dtype) = load_tiny_model(model_dir, device);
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
        let init_lora = QwenTrainableLora::init_from_job(&model, &job1, policy_dtype).unwrap();
        let mut init_param_vecs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for (target, (ka, kb)) in init_lora.targets().iter().zip(init_lora.peft_keys()) {
            init_param_vecs.insert(
                ka,
                target
                    .lora_a
                    .as_tensor()
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
            init_param_vecs.insert(
                kb,
                target
                    .lora_b
                    .as_tensor()
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
        }

        let mut ref_turn_cur: Vec<Vec<f64>> = Vec::new();
        let mut ref_turn_old: Vec<Vec<f64>> = Vec::new();
        let mut ref_turn_ref: Vec<Vec<f64>> = Vec::new();
        let mut ref_turn_mask: Vec<Vec<u8>> = Vec::new();
        let mut ref_turn_adv: Vec<f64> = Vec::new();
        let expected_advs = [-1.0f64, 1.0f64];
        for (ep, &adv) in ref_group.episodes.iter().zip(expected_advs.iter()) {
            for turn in &ep.turns {
                let (input_ids, _) = build_turn_inputs(turn);
                let logits = forward_logits(&model, &init_lora, &[input_ids]).unwrap();
                let flat = logits
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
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
            policy_dtype,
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

        let updated_lora = load_lora_from_peft_dir(&model, &job1, &peft_1, policy_dtype).unwrap();
        let opt_bytes = fs::read(resume_1.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        let mut expected_shapes = BTreeMap::new();
        for (target, (ka, kb)) in updated_lora.targets().iter().zip(updated_lora.peft_keys()) {
            expected_shapes.insert(ka, target.lora_a.dims().to_vec());
            expected_shapes.insert(kb, target.lora_b.dims().to_vec());
        }
        let decoded_opt =
            decode_adamw_state_safetensors(&opt_bytes, &expected_shapes, Some(1)).unwrap();

        // Replace circular trainer-moment update check with an independent forward-only
        // finite-difference directional derivative check along the actual update direction
        // `delta = w1 - w0` (which rejects reversed gradients with coherent moments!).
        let mut delta_vecs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut total_delta_sq = 0.0f64;
        for (target, (ka, kb)) in updated_lora.targets().iter().zip(updated_lora.peft_keys()) {
            for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                let w1_vec = var
                    .as_tensor()
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let w0_vec = &init_param_vecs[&key];
                let delta: Vec<f32> = w1_vec
                    .iter()
                    .zip(w0_vec.iter())
                    .map(|(&w1, &w0)| {
                        let d = f64::from(w1 - w0);
                        total_delta_sq += d * d;
                        d as f32
                    })
                    .collect();
                let moment = &decoded_opt.moments[&key];
                assert!(
                    moment.m.iter().all(|x| x.is_finite())
                        && moment.v.iter().all(|x| x.is_finite() && *x >= 0.0),
                    "{label}: AdamW moments must be finite and v >= 0 for {key}"
                );
                delta_vecs.insert(key, delta);
            }
        }
        let delta_norm = total_delta_sq.sqrt();
        assert!(
            delta_norm > 1e-5,
            "{label}: GRPO update must move LoRA parameters"
        );
        let eval_group_loss_at_offset = |eps_scale: f64| -> f64 {
            let probe_lora = QwenTrainableLora::init_from_job(&model, &job1, policy_dtype).unwrap();
            for (target, (ka, kb)) in probe_lora.targets().iter().zip(probe_lora.peft_keys()) {
                for (key, var) in [(ka, &target.lora_a), (kb, &target.lora_b)] {
                    let w0 = &init_param_vecs[&key];
                    let d = &delta_vecs[&key];
                    let perturbed: Vec<f32> = w0
                        .iter()
                        .zip(d.iter())
                        .map(|(&a, &b)| (f64::from(a) + eps_scale * f64::from(b)) as f32)
                        .collect();
                    let t = Tensor::from_slice(&perturbed, var.dims(), &model.device).unwrap();
                    var.set(&t).unwrap();
                }
            }
            let mut turn_cur = Vec::new();
            for ep in &ref_group.episodes {
                for turn in &ep.turns {
                    let (input_ids, _) = build_turn_inputs(turn);
                    let logits = forward_logits(&model, &probe_lora, &[input_ids]).unwrap();
                    let flat = logits
                        .to_device(&Device::Cpu)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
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
        let fd_eps = 1e-3 / delta_norm.max(1e-3);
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
                run_grpo_job_on_model(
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
                    policy_dtype,
                )
                .expect_err(&format!("{label}: expected refusal for {tag}"))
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

        // 3. Flat rewards cleanly skipped without NaN or weight mutation!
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
            policy_dtype,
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
            policy_dtype,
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

        // Enforce job.base.proof_base when BaseDtypePolicy::AllowF32ProofBase is passed.
        let mut non_proof_job = job1.clone();
        non_proof_job.base = match family {
            TrainingBaseFamily::Glimmer => panic!("Qwen fixture helper received Glimmer"),
            TrainingBaseFamily::Qwen4Moe => TrainingBaseSpec::official_qwen4(),
            TrainingBaseFamily::Qwen38Dense => TrainingBaseSpec::official_qwen38(),
        };
        assert!(!non_proof_job.base.proof_base);
        assert!(matches!(
            run_grpo_job_on_model(
                &model,
                &non_proof_job,
                std::slice::from_ref(&ref_group),
                &GrpoJobOptions {
                    permission_authority: fixture_permission_authority(),
                    peft_output_dir: tmp.path().join("peft-non-proof"),
                    resume_output_dir: tmp.path().join("resume-non-proof"),
                    resume_from: None,
                    checkpoint_every_steps: 1,
                    export_dtype: SafetensorsDType::F32,
                    cancel: TrainingCancelFlag::new(),
                    initial_policy_version: init_policy.policy_version.clone(),
                },
                BaseDtypePolicy::AllowF32ProofBase,
            ),
            Err(QwenTrainingError::NonBf16Base { .. })
        ));

        // Resuming with mismatched initial_policy_version fails closed with ConflictingPolicyIdentity.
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
                policy_dtype,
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
            policy_dtype,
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
            policy_dtype,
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
            policy_dtype,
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
        let full_final_lora =
            load_lora_from_peft_dir(&model, &job2, &peft_full, policy_dtype).unwrap();
        let resumed_final_lora =
            load_lora_from_peft_dir(&model, &job2, &peft_resumed, policy_dtype).unwrap();
        let mut max_weight_diff = 0.0f64;
        for (ft, rt) in full_final_lora
            .targets()
            .iter()
            .zip(resumed_final_lora.targets().iter())
        {
            for (fv, rv) in [(&ft.lora_a, &rt.lora_a), (&ft.lora_b, &rt.lora_b)] {
                let fa = fv
                    .as_tensor()
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let ra = rv
                    .as_tensor()
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for (&x, &y) in fa.iter().zip(ra.iter()) {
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
            policy_dtype,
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
        let bf16_step1_decoded = decode_adamw_state_safetensors(
            &fs::read(bf16_step1_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &bf16_shapes,
            Some(1),
        )
        .unwrap();
        let bf16_step1_master = bf16_step1_decoded
            .master_params
            .as_ref()
            .expect("GRPO BF16 step-1 optimizer_state must persist F32 master.* params");
        let bf16_step1_peft_t = candle_core::safetensors::load(
            bf16_step1_peft.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .unwrap();
        let mut max_bf16_rounding = 0.0f32;
        for (k, m_vals) in bf16_step1_master {
            let p_vals = bf16_step1_peft_t[k]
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
            policy_dtype,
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
        let bf16_full_s2_master = decode_adamw_state_safetensors(
            &fs::read(bf16_full_resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap(),
            &bf16_shapes,
            Some(2),
        )
        .unwrap()
        .master_params
        .unwrap();
        let bf16_resumed_s2_master = decode_adamw_state_safetensors(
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
    fn candle_grpo_reference_parity_and_closed_loop_qwen4_qwen38_proof() {
        let (_guard, device) = proof_device();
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
            &device,
        );

        let qwen38_dir = tmp.path().join("qwen38-tiny");
        write_qwen38_tiny_bf16_for_serving(&qwen38_dir);
        verify_ac1_reference_parity_refusals_and_resume(
            "qwen38-tiny",
            &qwen38_dir,
            TrainingBaseFamily::Qwen38Dense,
            all_qwen38_lora_spec(2, 4.0),
            24,
            &device,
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
            job_id: "sw-7299-candle-qwen4-tiny-closed-loop".to_string(),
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
        let (cl_model, cl_policy) = load_tiny_model(&qwen4_dir, &device);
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
            cl_policy,
        )
        .expect("closed-loop Candle tiny Qwen4 GRPO run must succeed");
        assert_eq!(report.status, GrpoJobStatus::Completed);
        assert_eq!(report.optimizer_steps_completed, 1);
        assert_eq!(
            report.frozen_base_digest_before,
            report.frozen_base_digest_after
        );
        assert_peft_dir_clean(&cl_peft);
        assert!(report.step_records[0].grad_norm > 0.0);

        let serving_spec = LoadSpec::dense(qwen4_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(cl_peft.to_string_lossy())
                .with_expected_base_model(qwen4_dir.to_string_lossy())
                .with_expected_base_config_sha256(policy.base_config_sha256.clone()),
        );
        let adapted_provider = LlamaProvider::load(&serving_spec)
            .expect("serving candle_llm::LlamaProvider::load with GRPO PEFT must succeed");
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
            "[candle-tiny-qwen4-closed-loop] provenance={}",
            serde_json::to_string(&report.provenance).unwrap()
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::grpo::tests::candle_grpo_reference_parity_and_closed_loop_qwen4_qwen38_proof"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn candle_cuda_qwen4_35b_a3b_bf16_closed_loop_devworks_grpo_proof() {
        assert_eq!(QWEN4_OFFICIAL_BASE_CONFIG_SHA256.len(), 64);
        let snapshot_env = std::env::var("QWEN4_35B_A3B_SNAPSHOT").ok();
        let Some(snapshot_str) = snapshot_env.filter(|s| !s.trim().is_empty()) else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work(
                "QWEN4_35B_A3B_SNAPSHOT is unset; stage Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920",
            );
            panic!(
                "QWEN4_35B_A3B_SNAPSHOT must point to Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"
            );
        };
        let snapshot_dir = Path::new(&snapshot_str);
        let (_guard, device) = proof_device();
        assert!(
            device.is_cuda(),
            "real-weight Candle GRPO proof requires CUDA"
        );
        let tmp = tempfile::tempdir().unwrap();

        // Phase 1: Load serving provider on CUDA & sample a fresh same-case, same-policy DevWorks
        // group with independent throwaway-workspace grading (retrying up to 3 groups if FlatReward).
        let base_provider = LlamaProvider::load(&LoadSpec::dense(snapshot_dir.to_string_lossy()))
            .expect("load Qwen4-35B-A3B serving provider on CUDA");
        let task_spec = DevWorksGrpoTaskSpec::qwen4_json_patch_task();
        let mut sampler_rng = TrainingRngCursor::new(729901);
        let mut eligible_bundle = None;
        let mut observed_policy = None;
        for attempt in 0..3u32 {
            let (bundle, policy) = sample_fresh_closed_loop_group_on_provider(
                &base_provider,
                &task_spec,
                &format!("grp-qwen4-35b-cuda-{attempt}"),
                "qwen4-35b-cuda-grpo-pol-v0",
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
                "[candle-cuda-qwen4-35b-grpo] sampled group attempt {attempt}: scores={scores:?} gen_lens={gen_lens:?}"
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
        sync_candle_device(&device).unwrap();
        crate::tp::trim_cuda_mem_pools(std::slice::from_ref(&device));

        let bundle = eligible_bundle
            .expect("Qwen4-35B-A3B CUDA closed-loop sampling must produce an eligible non-flat group within 3 attempts");
        let policy = observed_policy.unwrap();

        // Phase 2: Native Candle CUDA checkpointed GRPO update on real bf16 Qwen4-35B-A3B.
        let job = NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "sw-7299-candle-cuda-qwen4-35b-a3b-grpo".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec::official_qwen4(),
            lora: all_qwen4_lora_spec(8, 16.0),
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
            memory_budget_bytes: 96u64 << 30,
        };
        let peft_dir = tmp.path().join("peft-qwen4-35b-cuda-grpo");
        let resume_dir = tmp.path().join("resume-qwen4-35b-cuda-grpo");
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

        let mut fed = false;
        let report = run_grpo_job_on_model_with_provider(
            &model,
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
            BaseDtypePolicy::Bf16Only,
            estimate.total_device_bytes,
            |_pol, _rng, _ord| {
                if !fed {
                    fed = true;
                    Ok(Some(bundle.clone()))
                } else {
                    Ok(None)
                }
            },
        )
        .expect("real bf16 Qwen4-35B-A3B native Candle CUDA GRPO run must succeed");
        assert_eq!(report.status, GrpoJobStatus::Completed);
        assert_eq!(report.optimizer_steps_completed, 1);
        assert_eq!(
            report.frozen_base_digest_before,
            report.frozen_base_digest_after
        );
        assert!(report.step_records[0].grad_norm > 0.0);
        assert_peft_dir_clean(&peft_dir);

        // Drop the 67.7 GiB training model and trim CUDA pools BEFORE auditing exported LoRA B
        // factors on CPU or loading the serving provider on CUDA.
        drop(model);
        sync_candle_device(&device).unwrap();
        crate::tp::trim_cuda_mem_pools(std::slice::from_ref(&device));

        // Verify exported LoRA B factors moved off zero on CPU without allocating extra CUDA VRAM.
        let exported_tensors = candle_core::safetensors::load(
            peft_dir.join("adapter_model.safetensors"),
            &Device::Cpu,
        )
        .expect("load exported PEFT safetensors on CPU");
        let mut b_tensor_count = 0usize;
        let mut b_norm_sq = 0.0f64;
        for (name, tensor) in &exported_tensors {
            if name.ends_with(".lora_B.weight") || name.ends_with(".lora_B") {
                b_tensor_count += 1;
                let vals = tensor
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for v in vals {
                    b_norm_sq += f64::from(v) * f64::from(v);
                }
            }
        }
        assert!(
            b_tensor_count > 0,
            "exported PEFT safetensors must contain LoRA B tensors"
        );
        assert!(
            b_norm_sq.sqrt() > 0.0,
            "GRPO update must mutate LoRA B factors away from zero"
        );
        drop(exported_tensors);

        // Phase 3: Load exported PEFT checkpoint in serving candle_llm::LlamaProvider on CUDA and generate!
        let cfg_sha = sha256_file_hex(&snapshot_dir.join("config.json")).unwrap();
        let serving_spec = LoadSpec::dense(snapshot_dir.to_string_lossy()).with_adapter_spec(
            LlmAdapterSpec::from_source(peft_dir.to_string_lossy())
                .with_expected_base_config_sha256(cfg_sha),
        );
        let adapted_provider = LlamaProvider::load(&serving_spec).expect(
            "serving candle_llm::LlamaProvider::load with real Qwen4-35B GRPO PEFT must succeed",
        );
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
            "[candle-cuda-qwen4-35b-grpo] serving_gen_tokens={} lora_b_l2={:.6} provenance={}",
            gen_out.usage.generated_tokens,
            b_norm_sq.sqrt(),
            serde_json::to_string(&report.provenance).unwrap()
        );
        drop(adapted_provider);
        sync_candle_device(&device).unwrap();
        crate::tp::trim_cuda_mem_pools(std::slice::from_ref(&device));

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::grpo::tests::candle_cuda_qwen4_35b_a3b_bf16_closed_loop_devworks_grpo_proof"
        );
    }
}
