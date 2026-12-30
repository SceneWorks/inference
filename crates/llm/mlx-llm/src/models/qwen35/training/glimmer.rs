//! Frozen Glimmer BF16 text training on the native MLX checkpointing runtime.
//! Metadata-only admission precedes native allocation. The public entry
//! requires the official backend qualification; the ignored proof exercises
//! this same implementation before the release records that qualification.
use super::*;
use core_llm::adapter::glimmer::Projection as Target;
use core_llm::glimmer as g;
use core_llm::training::TrainingBaseSpec;

fn validated_targets(
    job: &NativeTrainingJobSpec,
) -> Result<Vec<core_llm::training::ResolvedTrainingTarget<Target>>, QwenTrainingError> {
    job.validate()?;
    job.base
        .check_compatible(&TrainingBaseSpec::official_glimmer())?;
    let items = job.lora.resolve_glimmer_target_specs()?;
    for target in &items {
        let scale = target.scale as f32;
        if target.layer >= g::NUM_LAYERS
            || target.rank == 0
            || target.rank > i32::MAX as u32
            || target.packed_rank != target.rank as usize
            || !scale.is_finite()
            || scale == 0.
            || target.projection.shape() != (target.out_features, target.in_features)
        {
            return Err(QwenTrainingError::Unsupported {
                reason: "invalid Glimmer FP32 LoRA target geometry or scale".into(),
            });
        }
    }
    Ok(items)
}

fn config() -> Result<Value, QwenTrainingError> {
    serde_json::from_str(include_str!(
        "../../../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .map_err(|e| Error::Config(e.to_string()).into())
}

/// One sequence per microbatch. Only the embedding, norm and vocabulary
/// head stay resident. The frozen interior stages one indexed layer at a
/// time in both directions. This is an allocation estimate, not measured fit.
pub fn estimate_training_memory(
    job: &NativeTrainingJobSpec,
    available_bytes: u64,
) -> Result<QwenTrainingMemoryBreakdown, QwenTrainingError> {
    let targets = validated_targets(job)?;
    let contract = crate::config::glimmer_bf16(&config()?)?;
    // The same BF16 weights, folded norm copies, temporaries and page
    // rounding as the serving stack. Exclude vision and all other layers.
    let mut base_weights_bytes = crate::load_memory::glimmer_decoder_layer_bytes(contract);
    for (name, (dtype, shape)) in contract.tensors() {
        if crate::provider::glimmer::is_vision(&name)
            || crate::residency::layer_index_of(&name).is_some()
        {
            continue;
        }
        let bytes = shape.into_iter().try_fold(
            safetensors_dtype_bytes(&dtype).ok_or_else(mem_overflow)?,
            |total, dim| total.checked_mul(dim as u64).ok_or_else(mem_overflow),
        )?;
        base_weights_bytes += bytes + crate::load_memory::ALLOCATION_ROUNDING;
    }
    let mut lora_rows = [0u64; g::NUM_LAYERS];
    for t in &targets {
        lora_rows[t.layer] += crate::load_memory::adapter_row_bytes_for_shape(
            t.in_features,
            t.packed_rank,
            t.out_features,
        )
        .ok_or_else(mem_overflow)?;
    }
    let plan =
        QwenLoraTargetPlan::from_targets(job.base.family, &job.lora, (), g::NUM_LAYERS, targets)?;
    let count = plan.total_parameter_count()?;
    let p = count.checked_mul(4).ok_or_else(mem_overflow)?;
    let s = job.max_seq_len as u64;
    let h = g::HIDDEN_SIZE as u64;
    let f = g::INTERMEDIATE_SIZE as u64;
    let v = g::VOCAB_SIZE as u64;
    // Hold every BF16 boundary. Bound one recomputed layer with FP32
    // attention scores, masks, probabilities, their cotangents and strict
    // FP32 GEMV layout copies. Allow Q/K/V, norms, gates, SiLU and reverse work.
    let boundaries = (g::NUM_LAYERS as u64 + 1) * s * h * 2;
    let scores = crate::models::llama::glimmer_training_attention::score_workspace_bytes(
        s,
        g::NUM_HEADS as u64,
    )
    .ok_or_else(mem_overflow)?;
    let active =
        4 * s * (32 * h + 12 * f) + 3 * s * lora_rows.into_iter().max().unwrap_or_default();
    // CE and filtered-support GRPO use the same chunk limit. Include CPU
    // support selection and detached logits alongside the head VJP.
    let tail = 16 * 4 * s.min(DEFAULT_TAIL_CHUNK_TOKENS as u64) * v;
    // Allow accumulation, clipped gradients, AdamW intermediates, master
    // serialization and PEFT conversion alongside parameters and moments.
    let activation_working_set_bytes = (boundaries + scores + active + tail)
        .checked_add(p.checked_mul(12).ok_or_else(mem_overflow)?)
        .ok_or_else(mem_overflow)?;
    let page_slack = crate::load_memory::adapter_resident_bytes(0, 2 * plan.entries().len())
        .map_err(|_| mem_overflow())?;
    let runtime_reserve_bytes = (4u64 << 30) + 16 * page_slack;
    let total_required_bytes = base_weights_bytes
        .checked_add(activation_working_set_bytes)
        .and_then(|n| n.checked_add(runtime_reserve_bytes))
        .and_then(|n| n.checked_add(p.checked_mul(4)?))
        .ok_or_else(mem_overflow)?;
    Ok(QwenTrainingMemoryBreakdown {
        base_weights_bytes,
        lora_params_bytes: p,
        lora_grads_bytes: p,
        optimizer_state_bytes: 2 * p,
        activation_working_set_bytes,
        runtime_reserve_bytes,
        total_required_bytes,
        effective_budget_bytes: job.memory_budget_bytes.min(available_bytes),
        target_projection_count: plan.entries().len(),
        trainable_parameter_count: count,
    })
}

pub(super) fn public_error(
    error: QwenTrainingError,
    job: &NativeTrainingJobSpec,
) -> core_llm::Error {
    match error {
        QwenTrainingError::Contract(error) => error.into(),
        QwenTrainingError::Backend(error) => crate::error::to_core(error),
        QwenTrainingError::InsufficientMemory {
            required_bytes,
            effective_budget_bytes,
            ..
        } => core_llm::Error::RequestResourceExhausted(core_llm::RequestResourceExhausted {
            mid_request: false,
            prompt_tokens: job.max_seq_len,
            max_new_tokens: 0,
            max_context_tokens: job.max_seq_len,
            required_bytes,
            available_bytes: effective_budget_bytes,
        }),
        QwenTrainingError::Unsupported { reason }
        | QwenTrainingError::NonBf16BaseRefused { reason } => core_llm::Error::Unsupported(reason),
        other => core_llm::Error::InvalidRequest(other.to_string()),
    }
}

fn current_capacity(caller_ceiling: u64) -> core_llm::Result<u64> {
    if !cfg!(target_os = "macos") {
        return Err(core_llm::Error::Unsupported(
            "Glimmer MLX training requires Metal".into(),
        ));
    }
    let device = mlx_rs::Stream::task_local_or_default()
        .get_device()
        .and_then(|device| device.get_type())
        .map_err(core_llm::Error::backend)?;
    if !matches!(device, mlx_rs::DeviceType::Gpu) {
        return Err(core_llm::Error::Unsupported(
            "Glimmer MLX training requires Metal".into(),
        ));
    }
    let ceiling = core_llm::operational_memory_override()?
        .map_or(caller_ceiling, |cap| caller_ceiling.min(cap));
    let available =
        core_llm::effective_memory_budget(core_llm::available_host_memory_bytes(), Some(ceiling))?;
    // The guarded training controller prices two original shard mappings
    // and process headroom separately from the native tensor estimate. Use
    // the same allowance for a normal caller's physical memory ceiling.
    let overhead = core_llm::adapter::glimmer::Variant::Bf16
        .largest_weight_shard_bytes()?
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(4 << 30))
        .ok_or_else(|| {
            core_llm::Error::InvalidRequest("Glimmer training mapping estimate overflow".into())
        })?;
    Ok(usable_capacity(
        available,
        overhead,
        mlx_rs::memory::get_memory_limit() as u64,
        mlx_rs::memory::get_active_memory() as u64,
    ))
}

// Both shared objective runners use the same paired publication boundary.
// The final cancellation check occurs before the optimizer mutation. Once
// the update is prepared, complete both writes without polling cancellation.
pub(super) fn publish_pair<P, R>(
    peft_dir: &Path,
    resume_dir: &Path,
    write_peft: impl FnOnce() -> Result<P, QwenTrainingError>,
    write_resume: impl FnOnce(&P) -> Result<R, QwenTrainingError>,
) -> Result<(P, R), QwenTrainingError> {
    core_llm::training::ensure_new_checkpoint_dirs(peft_dir, resume_dir)?;
    let peft = write_peft()?;
    let resume = write_resume(&peft)?;
    Ok((peft, resume))
}

fn preflight_supervised_outputs(
    job: &NativeTrainingJobSpec,
    options: &core_llm::training::SupervisedJobOptions,
) -> Result<(), QwenTrainingError> {
    use core_llm::training::{
        checkpoint_artifact_dirs, ensure_new_checkpoint_dirs, read_and_validate_resume,
        validate_supervised_resume_invariants, verify_resume_peft_binding,
    };
    let prior = if let Some(source) = &options.resume_from {
        let resume = read_and_validate_resume(&source.resume_dir, job)?;
        verify_resume_peft_binding(&source.peft_dir, &resume)?;
        validate_supervised_resume_invariants(&resume, job)?;
        resume.state.step
    } else {
        0
    };
    let cadence = options.checkpoint_every_steps;
    if let Some(previous_cadence) = prior.checked_div(cadence) {
        let first = previous_cadence
            .checked_add(1)
            .and_then(|next| next.checked_mul(cadence))
            .unwrap_or(job.max_steps);
        for step in (first..job.max_steps).step_by(cadence as usize) {
            options.cancel.check("Glimmer checkpoint destinations")?;
            let (peft, resume) = checkpoint_artifact_dirs(
                &options.peft_output_dir,
                &options.resume_output_dir,
                step,
                job.max_steps,
            )?;
            ensure_new_checkpoint_dirs(&peft, &resume)?;
            // Intermediate siblings must also stay disjoint from the final
            // pair (e.g. a caller's final resume named peft.step-000001).
            for path in [&peft, &resume] {
                for final_dir in [&options.peft_output_dir, &options.resume_output_dir] {
                    core_llm::training::ensure_disjoint_artifact_dirs(path, final_dir)?;
                }
            }
        }
    }
    options.cancel.check("Glimmer checkpoint destinations")?;
    ensure_new_checkpoint_dirs(&options.peft_output_dir, &options.resume_output_dir)?;
    Ok(())
}

fn usable_capacity(host: u64, outer_reserve: u64, allocator_limit: u64, active: u64) -> u64 {
    host.saturating_sub(outer_reserve)
        .min(allocator_limit.saturating_sub(active))
}

/// Authorized supervised BF16 Glimmer training on the current Metal device.
/// Missing native qualification fails before source reads or native allocation.
pub fn supervised_job(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    dataset: &core_llm::training::SupervisedDatasetBundle,
    authority: &core_llm::training::TrustedRolloutPermissionAuthority,
    options: &core_llm::training::SupervisedJobOptions,
    available_bytes: u64,
) -> core_llm::Result<core_llm::training::SupervisedJobReport> {
    core_llm::glimmer::qualification::require_training(core_llm::DecodeBackend::Mlx)?;
    options.validate()?;
    job.validate()?;
    options.cancel.check("Glimmer training admission")?;
    let available = current_capacity(available_bytes)?;
    qualification::supervised_job(dir, job, dataset, authority, options, available)
        .map_err(|error| public_error(error, job))
}

/// Obtain a bounded group of fresh authorized rollouts with no trainer
/// allocated. Commit at most one update, release all training resources, and
/// return the exact next resume and serving-adapter pair to the caller.
pub fn grpo_update(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    options: &core_llm::training::GrpoJobOptions,
    available_bytes: u64,
    max_groups: u32,
    next_group: impl FnMut(
        &core_llm::training::PolicyIdentity,
        &mut core_llm::training::TrainingRngCursor,
        u32,
    )
        -> core_llm::Result<Option<core_llm::training::RolloutInterchangeBundle>>,
) -> core_llm::Result<core_llm::training::GlimmerGrpoUpdateReport> {
    core_llm::glimmer::qualification::require_training(core_llm::DecodeBackend::Mlx)?;
    run_grpo_update(
        dir,
        job,
        options,
        available_bytes,
        max_groups,
        None,
        next_group,
    )
    .map(|(report, _)| report)
}

// The only nongated staged runner. The ignored proof reaches this private
// entry after its external source/device/grant controller has admitted it.
fn run_grpo_update(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    options: &core_llm::training::GrpoJobOptions,
    available_bytes: u64,
    max_groups: u32,
    observe_commit: Option<grpo::CommitObserver<'_>>,
    next_group: impl FnMut(
        &core_llm::training::PolicyIdentity,
        &mut core_llm::training::TrainingRngCursor,
        u32,
    )
        -> core_llm::Result<Option<core_llm::training::RolloutInterchangeBundle>>,
) -> core_llm::Result<(
    core_llm::training::GlimmerGrpoUpdateReport,
    Option<core_llm::training::GrpoJobReport>,
)> {
    use core_llm::training::{
        read_and_validate_resume_with_pins, stage_glimmer_grpo_update, validate_grpo_job_spec,
        verify_resume_peft_binding, GlimmerGrpoCommit, GlimmerGrpoUpdateReport,
        GlimmerGrpoUpdateStatus, GrpoJobStatus,
    };
    options.validate()?;
    validate_grpo_job_spec(job)?;
    if max_groups == 0 {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: "Glimmer GRPO requires a positive group cap".into(),
        }
        .into());
    }
    // The callback can consume a fresh grant/cursor. Bind its exact model
    // and fresh destinations before requesting any work from that callback.
    let mut verified = None;
    if !options.cancel.is_cancelled() {
        core_llm::training::ensure_new_checkpoint_dirs(
            &options.peft_output_dir,
            &options.resume_output_dir,
        )?;
        match qualification::verify_source(dir, job, &options.cancel)
            .map_err(|error| public_error(error, job))
        {
            Ok(base) => verified = Some(base),
            Err(core_llm::Error::Canceled) if options.cancel.is_cancelled() => {}
            Err(error) => return Err(error),
        }
        if !options.cancel.is_cancelled() {
            let available = current_capacity(available_bytes)?;
            admit(estimate_training_memory(job, available).map_err(|e| public_error(e, job))?)
                .map_err(|e| public_error(e, job))?;
        }
    }
    let mut stage = stage_glimmer_grpo_update(job, options, max_groups, next_group)?;
    let mut report = GlimmerGrpoUpdateReport {
        status: GlimmerGrpoUpdateStatus::NoEligibleGroups,
        job_identity_digest: job.identity_digest()?,
        last_committed_step: stage.prior_step(),
        groups_drawn: stage.groups_drawn(),
        flat_groups: stage.flat_groups(),
        commit: None,
    };
    if stage.is_cancelled() || options.cancel.is_cancelled() {
        report.status = GlimmerGrpoUpdateStatus::Cancelled;
        return Ok((report, None));
    }
    if !stage.has_eligible_group() {
        return Ok((report, None));
    }
    // The fresh draw ran before any trainer allocation. Re-observe capacity
    // after it exits; the caller's ceiling still applies.
    let available = current_capacity(available_bytes)?;
    if options.cancel.is_cancelled() {
        report.status = GlimmerGrpoUpdateStatus::Cancelled;
        return Ok((report, None));
    }
    let base = verified
        .ok_or_else(|| core_llm::Error::Load("missing verified Glimmer training source".into()))?;
    base.ensure_unchanged()?;
    let result = match qualification::staged_grpo_job(
        dir,
        job,
        options,
        available,
        base,
        &mut stage,
        observe_commit,
    )
    .map_err(|error| public_error(error, job))
    {
        Ok(result) => result,
        Err(core_llm::Error::Canceled) if options.cancel.is_cancelled() => {
            report.status = GlimmerGrpoUpdateStatus::Cancelled;
            return Ok((report, None));
        }
        Err(error) => return Err(error),
    };
    if result.optimizer_steps_completed == report.last_committed_step
        && matches!(result.status, GrpoJobStatus::Cancelled { .. })
    {
        report.status = GlimmerGrpoUpdateStatus::Cancelled;
        return Ok((report, None));
    }
    let next = report.last_committed_step.checked_add(1).ok_or_else(|| {
        core_llm::Error::InvalidRequest("Glimmer training step counter overflow".into())
    })?;
    if result.optimizer_steps_completed != next
        || result.steps_completed != next
        || !stage.is_empty()
        || result.groups_processed != u64::from(report.groups_drawn)
        || result.job_identity_digest != report.job_identity_digest
        || result.frozen_base_digest_before != result.frozen_base_digest_after
    {
        return Err(core_llm::Error::Load(
            "Glimmer staged training did not commit exactly one update".into(),
        ));
    }
    let peft = result
        .peft_receipt
        .clone()
        .ok_or_else(|| core_llm::Error::Load("missing Glimmer committed PEFT".into()))?;
    let resume = result
        .resume_receipt
        .clone()
        .ok_or_else(|| core_llm::Error::Load("missing Glimmer committed resume".into()))?;
    let committed = read_and_validate_resume_with_pins(
        &resume.resume_dir,
        job,
        Some(&resume.checkpoint_digest),
        Some(&resume.adapter_digest),
    )?;
    if resume.step != next
        || resume.optimizer_step != next
        || resume.job_identity_digest != report.job_identity_digest
        || committed.state.step != next
        || committed.state.optimizer_step != next
        || committed.policy_state != result.policy_state
        || verify_resume_peft_binding(&peft.peft_dir, &committed)? != peft
    {
        return Err(core_llm::Error::Load(
            "Glimmer committed serving/resume pair changed".into(),
        ));
    }
    let numerical_guard_activations = result
        .step_records
        .iter()
        .rev()
        .find(|record| !record.skipped_flat_reward && record.step == next)
        .map(|record| record.numerical_guard_activations)
        .ok_or_else(|| {
            core_llm::Error::Load("missing Glimmer committed GRPO step record".into())
        })?;
    // A stop after the indivisible optimizer + PEFT + resume commit cannot
    // revoke that update. Earlier stops returned a cancelled no-commit report.
    report.last_committed_step = next;
    report.status = GlimmerGrpoUpdateStatus::Committed;
    report.commit = Some(GlimmerGrpoCommit {
        peft,
        resume,
        metrics: committed.state.metrics,
        policy: committed.policy_state,
        rng: committed.state.rng_state,
        frozen_base_digest_before: result.frozen_base_digest_before.clone(),
        frozen_base_digest_after: result.frozen_base_digest_after.clone(),
        numerical_guard_activations,
    });
    Ok((report, Some(result)))
}

// The historical module name keeps the registered ignored proof FQN stable.
// It is private and compiled for ordinary runtime callers as well.
mod qualification {
    #[cfg(all(test, feature = "model-inference-proof"))]
    mod proof;

    use super::*;
    use crate::config::ModelConfig;
    use crate::models::llama::{CausalLm, LayerPlan, MaskNarrowing, RopeTables, SharedKv};
    use crate::primitives::{
        glimmer_lora::{check_shards, TrainingFactors},
        Weights,
    };
    use crate::residency::{ShardPlan, WeightsSource};
    use core_llm::adapter::glimmer::{validate_peft_dir_for_base, Base};
    use core_llm::training::{
        peft_export::write_glimmer_peft_adapter, validate_grpo_job_spec, GrpoJobOptions,
        GrpoJobReport, PeftExportConfig, PeftExportReceipt, SupervisedDatasetBundle,
        SupervisedJobOptions, SupervisedJobPlan, SupervisedJobReport, TrainingCancelFlag,
        TrustedRolloutPermissionAuthority,
    };

    fn source_error(err: core_llm::Error) -> QwenTrainingError {
        match err {
            core_llm::Error::Canceled => Error::Canceled.into(),
            core_llm::Error::Unsupported(reason) => Error::Unsupported(reason).into(),
            core_llm::Error::RequestResourceExhausted(evidence) => {
                Error::ResourceExhausted(evidence).into()
            }
            core_llm::Error::Io(error) => Error::Io(error).into(),
            core_llm::Error::FileUnreadable(error) => Error::FileUnreadable(error).into(),
            other => Error::Config(other.to_string()).into(),
        }
    }

    pub(super) fn verify_source(
        dir: &Path,
        job: &NativeTrainingJobSpec,
        cancel: &TrainingCancelFlag,
    ) -> Result<Base, QwenTrainingError> {
        cancel.check("Glimmer frozen source")?;
        job.base
            .check_compatible(&TrainingBaseSpec::official_glimmer())?;
        let flag = cancel.as_load_cancel();
        let _guard = core_llm::install_load_cancel(Some(flag.clone()));
        let spec =
            core_llm::LoadSpec::from_weights_source(core_llm::WeightsSource::Dir(dir.to_owned()))
                .with_cancel(flag);
        let base = crate::provider::glimmer::verify(&spec).map_err(source_error)?;
        job.base.validate_against_glimmer(&base)?;
        // The official BF16 manifest owns config/index/shards; the
        // independent pinned tokenizer reader verifies the same bytes used
        // for token interpretation before the caller may obtain a draw.
        g::load_tokenizer(dir).map_err(source_error)?;
        base.ensure_unchanged().map_err(source_error)?;
        Ok(base)
    }

    struct Session {
        targets: QwenLoraTargetPlan<Target, Base>,
        decoder: CausalLm,
        cfg: ModelConfig,
        layers: LayerPlan,
        shards: ShardPlan,
        max_seq_len: usize,
        cancel: TrainingCancelFlag,
    }

    impl Session {
        fn open(
            dir: &Path,
            job: &NativeTrainingJobSpec,
            cancel: &TrainingCancelFlag,
        ) -> Result<Self, QwenTrainingError> {
            let base = verify_source(dir, job, cancel)?;
            Self::open_verified(dir, job, cancel, base)
        }

        fn open_verified(
            dir: &Path,
            job: &NativeTrainingJobSpec,
            cancel: &TrainingCancelFlag,
            base: Base,
        ) -> Result<Self, QwenTrainingError> {
            let result = Self::open_verified_inner(dir, job, cancel, base);
            if result.is_err() {
                // A failed partial load drops all temporary arrays before
                // this cleanup. Preserve the loader's primary error.
                let _ = release_device();
            }
            result
        }

        fn open_verified_inner(
            dir: &Path,
            job: &NativeTrainingJobSpec,
            cancel: &TrainingCancelFlag,
            base: Base,
        ) -> Result<Self, QwenTrainingError> {
            cancel.check("Glimmer frozen source")?;
            let flag = cancel.as_load_cancel();
            let _guard = core_llm::install_load_cancel(Some(flag.clone()));
            job.base.validate_against_glimmer(&base)?;
            base.ensure_unchanged().map_err(source_error)?;
            // Replay the complete inventory/sidecars with caller-prepared
            // content pins from the actual preflight. This refuses extra
            // package files or drift during the draw without hashing the
            // same frozen shards again. The normal tokenizer reader still
            // authenticates its own pinned bytes.
            let pins = core_llm::PreparedSourcePins::from_parts(
                true,
                true,
                base.seals()
                    .iter()
                    .map(|seal| (seal.loader_path().to_path_buf(), seal.clone()))
                    .collect(),
            );
            let spec = core_llm::LoadSpec::from_weights_source(core_llm::WeightsSource::Dir(
                dir.to_owned(),
            ))
            .with_prepared_pins(pins)
            .with_cancel(flag.clone());
            let checked = crate::provider::glimmer::verify(&spec).map_err(source_error)?;
            job.base.validate_against_glimmer(&checked)?;
            if checked.seals() != base.seals() {
                return Err(Error::Config(
                    "Glimmer training source seals changed after preflight".into(),
                )
                .into());
            }
            g::load_tokenizer(dir).map_err(source_error)?;
            let source = WeightsSource::validated_dir(
                &std::path::absolute(dir).map_err(Error::Io)?,
                base.shards().map(ToOwned::to_owned).collect(),
            );
            let shards = source.resolve_shard_plan()?;
            let cfg = ModelConfig::from_json(&config()?)?;
            let mut weights =
                source.open_non_layer_excluding(crate::provider::glimmer::is_vision)?;
            let decoder =
                CausalLm::build_sequential_lazy(&weights, source, "", cfg.clone(), None, 1)?;
            weights.verify_accessed_gpu_view_with_cancel(Some(&flag))?;
            crate::primitives::weights::eval_groups_with_cancel(
                &decoder.param_groups(),
                Some(&flag),
            )?;
            weights.remove_accessed();
            base.ensure_unchanged().map_err(source_error)?;
            let targets = QwenLoraTargetPlan::from_targets(
                job.base.family,
                &job.lora,
                base,
                g::NUM_LAYERS,
                validated_targets(job)?,
            )?;
            let layers = LayerPlan::new(
                &cfg,
                "model.language_model".into(),
                Dtype::Bfloat16,
                Dtype::Bfloat16,
                false,
            );
            Ok(Self {
                targets,
                decoder,
                cfg,
                layers,
                shards,
                max_seq_len: job.max_seq_len,
                cancel: cancel.clone(),
            })
        }

        fn stage(&self, i: usize) -> Result<Weights, QwenTrainingError> {
            self.check_cancel()?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            mlx_layers::strict_training::diagnostic_rms::flush().map_err(Error::from)?;
            mlx_rs::memory::clear_cache();
            let paths = self.shards.shards_for_layer(i)?;
            let seals = self.targets.geometry.seals();
            check_shards(seals, paths)?;
            let flag = self.cancel.as_load_cancel();
            let _guard = core_llm::install_load_cancel(Some(flag.clone()));
            let w = self.shards.open_for_layer(i)?;
            // All of these tensors belong to exactly this frozen block. Resolve
            // the file and coherence barriers before entering the VJP.
            for key in w.keys() {
                w.require(key)?;
            }
            w.verify_accessed_gpu_view_with_cancel(Some(&flag))?;
            check_shards(seals, paths)?;
            Ok(w)
        }

        fn layer(
            &self,
            i: usize,
            w: &Weights,
            h: &Array,
            rope: &RopeTables,
            overlay: &TrainingFactors,
        ) -> MlxLlmResult<Array> {
            let flag = self.cancel.as_load_cancel();
            let _watch = crate::decode::cancel::watch_prefill(&flag);
            let layer =
                self.layers
                    .load_with_bindings(w, &self.cfg, None, i, Some(overlay.bindings()))?;
            layer.forward(
                h,
                rope,
                AttnMask::Causal,
                MaskNarrowing::Causal,
                None,
                i,
                &mut SharedKv::default(),
            )
        }

        fn supervised_tail(
            &self,
            hidden: &Array,
            batch: &ValidatedBatch,
            mask: &[f32],
        ) -> Result<(f32, Array), QwenTrainingError> {
            let span = core_llm::training::glimmer_objective::active_span(mask)
                .map_err(|_| QwenTrainingError::EmptyLossMask)?;
            let active = span.start as i32..span.end as i32;
            let slice = |x: &Array| x.try_index((.., active.clone()));
            let targets = ValidatedBatch {
                seq_len: active.end - active.start,
                input_ids_arr: slice(&batch.input_ids_arr)?,
                target_ids_arr: slice(&batch.target_ids_arr)?,
                loss_mask_arr: slice(&batch.loss_mask_arr)?,
                mask_weight_sum: batch.mask_weight_sum,
            };
            let (loss, grad) =
                self.tail_loss_and_vjp(&hidden.try_index((.., active.clone(), ..))?, &targets)?;
            // Preserve every causal position for the decoder backward.
            let mut parts = Vec::new();
            let zeros = |n| zeros_dtype(&[1, n, hidden.shape()[2]], hidden.dtype());
            if active.start > 0 {
                parts.push(zeros(active.start)?);
            }
            parts.push(grad);
            if active.end < batch.seq_len {
                parts.push(zeros(batch.seq_len - active.end)?);
            }
            Ok((
                loss,
                concatenate_axis(&parts.iter().collect::<Vec<_>>(), 1)?,
            ))
        }
    }

    impl NativeSession for Session {
        type Target = Target;
        type Geometry = Base;
        fn targets(&self) -> &QwenLoraTargetPlan<Target, Base> {
            &self.targets
        }
        fn vocab_size(&self) -> i32 {
            g::VOCAB_SIZE as i32
        }
        fn tail_chunk_tokens(&self) -> usize {
            DEFAULT_TAIL_CHUNK_TOKENS
        }
        fn check_cancel(&self) -> Result<(), QwenTrainingError> {
            Ok(self.cancel.check("Glimmer training")?)
        }
        fn digest(&self) -> Result<String, QwenTrainingError> {
            let base = &self.targets.geometry;
            base.ensure_unchanged().map_err(source_error)?;
            let mut hash = Sha256::new();
            for seal in base.seals() {
                hash.update(seal.require_content_sha256().map_err(source_error)?);
            }
            // Stage files cannot outlive a pass. Also witness both ends of
            // each resident tensor, as for large frozen Qwen checkpoints.
            for group in self.decoder.param_groups() {
                hash_sampled_arrays(&group, supervised::SAMPLED_DIGEST_ELEMS_PER_END, &mut hash)?;
            }
            Ok(format!("sha256:{:x}", hash.finalize()))
        }
        fn logits(&self, h: &Array) -> MlxLlmResult<Array> {
            self.decoder.project_training_logits(h)
        }

        fn stash(
            &self,
            ids: &[i32],
            params: Option<&QwenLoraParams>,
        ) -> Result<Tape, QwenTrainingError> {
            self.check_cancel()?;
            if ids.is_empty()
                || ids.len() > self.max_seq_len
                || ids.iter().any(|&id| id < 0 || id >= self.vocab_size())
            {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: "invalid Glimmer sequence length or token".into(),
                });
            }
            if let Some(params) = params {
                self.targets.validate_params(params)?;
            }
            let n = ids.len() as i32;
            let (cos, sin) = self.decoder.rope_tables_seq(n, 0)?;
            let rope = RopeTables::uniform(cos.clone(), sin.clone());
            #[cfg(feature = "model-inference-proof")]
            {
                use crate::primitives::nn::to_f32_host;
                use core_llm::math_record::{self as math, ROPE_COS, ROPE_SIN};
                math::note(ROPE_COS, None, cos.dtype());
                math::note(ROPE_SIN, None, sin.dtype());
                math::rope(|| -> Result<_, Error> {
                    Ok([to_f32_host(&cos)?, to_f32_host(&sin)?])
                })?;
            }
            // Match the differentiable block path, including the frozen
            // reference pass. Serving uses a distinct full-row Metal kernel.
            let raw = self.decoder.embed_raw(&Array::from_slice(ids, &[1, n]))?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            let observed = mlx_layers::strict_training::diagnostic_rms::normalize(
                &raw,
                None,
                self.cfg.rms_norm_eps,
                true,
            )
            .map_err(Error::from)?;
            #[cfg(not(all(test, feature = "model-inference-proof")))]
            let observed = None;
            let mut h = match observed {
                Some(y) => y,
                None => crate::primitives::nn::rms_norm_unscaled(&raw, self.cfg.rms_norm_eps)?,
            };
            let policy = MlxExecPolicy::new();
            policy
                .materialize_all([&cos, &sin, &h])
                .map_err(Error::from)?;
            let mut saved = Vec::with_capacity(g::NUM_LAYERS + 1);
            for i in 0..g::NUM_LAYERS {
                let w = self.stage(i)?;
                let mut overlay = TrainingFactors::default();
                if let Some(params) = params {
                    saved.push(h.clone());
                    for &idx in self.targets.layer_entry_indices(i) {
                        let t = &self.targets.entries[idx];
                        overlay.insert(
                            i,
                            t.projection,
                            &params[&t.lora_a_key],
                            &params[&t.lora_b_key],
                            t.scale,
                        )?;
                    }
                }
                h = self.layer(i, &w, &h, &rope, &overlay)?;
                policy.materialize(&h).map_err(Error::from)?;
            }
            saved.push(h);
            Ok(Tape {
                saved,
                cos,
                sin,
                lookup_rows: Vec::new(),
            })
        }

        fn backward(
            &self,
            tape: Tape,
            params: &QwenLoraParams,
            cotangent: Array,
        ) -> Result<QwenLoraParams, QwenTrainingError> {
            let rope = RopeTables::uniform(tape.cos, tape.sin);
            let canceled = std::cell::Cell::new(false);
            let grads = backward_recomputed(
                &self.targets,
                tape.saved,
                params,
                cotangent,
                |i| self.stage(i),
                |i, w, indices, xs| {
                    let mut overlay = TrainingFactors::default();
                    for (slot, &idx) in indices.iter().enumerate() {
                        let t = &self.targets.entries[idx];
                        overlay
                            .insert(
                                i,
                                t.projection,
                                &xs[1 + 2 * slot],
                                &xs[2 + 2 * slot],
                                t.scale,
                            )
                            .map_err(mlx_err)?;
                    }
                    self.layer(i, w, &xs[0], &rope, &overlay).map_err(|error| {
                        if matches!(&error, Error::Canceled) {
                            canceled.set(true);
                        }
                        mlx_err(error)
                    })
                },
            );
            if canceled.get() {
                return Err(Error::Canceled.into());
            }
            let grads = grads?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            mlx_layers::strict_training::diagnostic_rms::flush().map_err(Error::from)?;
            self.targets
                .geometry
                .ensure_unchanged()
                .map_err(source_error)?;
            self.check_cancel()?;
            Ok(grads)
        }

        fn microbatch(
            &self,
            batch: &QwenTrainingBatch,
            params: &QwenLoraParams,
        ) -> Result<QwenStepOutput, QwenTrainingError> {
            if batch.input_ids.len() != 1 {
                return Err(QwenTrainingError::InvalidBatch {
                    reason: "Glimmer stages one sequence per microbatch".into(),
                });
            }
            let valid = batch.validate(g::VOCAB_SIZE, self.max_seq_len)?;
            with_op_mode(OpMode::Composable, || {
                let mut tape = self.stash(&batch.input_ids[0], Some(params))?;
                let h = tape.saved.pop().expect("saved contains h_L");
                let (loss, cotangent) = self.supervised_tail(&h, &valid, &batch.loss_mask[0])?;
                let grads = self.backward(tape, params, cotangent)?;
                Ok(QwenStepOutput {
                    loss,
                    grads,
                    mask_weight_sum: valid.mask_weight_sum,
                })
            })
        }

        fn resume_params(
            &self,
            dir: &Path,
            digest: &str,
        ) -> Result<QwenLoraParams, QwenTrainingError> {
            self.check_cancel()?;
            let adapter =
                validate_peft_dir_for_base(dir, &self.targets.geometry).map_err(source_error)?;
            if adapter.identity.adapter_digest != digest {
                return Err(TrainingContractError::CorruptCheckpoint {
                    path: dir.display().to_string(),
                    reason: "Glimmer serving adapter differs from committed resume".into(),
                }
                .into());
            }
            let params =
                supervised::load_validated_params(&self.targets, &adapter, Target::peft_suffix)?;
            adapter.geometry.ensure_unchanged().map_err(source_error)?;
            Ok(params)
        }

        fn write_adapter(
            &self,
            dir: &Path,
            config: &PeftExportConfig,
            payloads: &[PeftTensorPayload<Target>],
        ) -> Result<PeftExportReceipt, QwenTrainingError> {
            self.targets
                .geometry
                .ensure_unchanged()
                .map_err(source_error)?;
            Ok(write_glimmer_peft_adapter(dir, &config.lora, payloads)?)
        }
    }

    fn release_device() -> Result<(), QwenTrainingError> {
        let sync = MlxExecPolicy::new().synchronize().map_err(Error::from);
        mlx_rs::memory::clear_cache();
        Ok(sync?)
    }

    fn release_session<T>(
        session: Session,
        result: Result<T, QwenTrainingError>,
    ) -> Result<T, QwenTrainingError> {
        drop(session);
        let cleanup = release_device();
        let value = result?;
        cleanup?;
        Ok(value)
    }

    /// The local authority must independently cover the exact supervised bundle.
    pub(super) fn supervised_job(
        dir: &Path,
        job: &NativeTrainingJobSpec,
        dataset: &SupervisedDatasetBundle,
        authority: &TrustedRolloutPermissionAuthority,
        options: &SupervisedJobOptions,
        available_bytes: u64,
    ) -> Result<SupervisedJobReport, QwenTrainingError> {
        options.validate()?;
        let data = SupervisedJobPlan::build_authorized(job, dataset, authority)?;
        preflight_supervised_outputs(job, options)?;
        let memory = admit(estimate_training_memory(job, available_bytes)?)?;
        let session = Session::open(dir, job, &options.cancel)?;
        let result = supervised::run_session(
            &session,
            job,
            data,
            options,
            memory.total_required_bytes,
            None,
        );
        release_session(session, result)
    }

    /// A production staged job replays only the authorized finite batch and
    /// ends at the first committed update, before asking another sampler.
    pub(super) fn staged_grpo_job(
        dir: &Path,
        job: &NativeTrainingJobSpec,
        options: &GrpoJobOptions,
        available_bytes: u64,
        base: Base,
        stage: &mut core_llm::training::GlimmerGrpoStage,
        observe_commit: Option<grpo::CommitObserver<'_>>,
    ) -> Result<GrpoJobReport, QwenTrainingError> {
        options.validate()?;
        validate_grpo_job_spec(job)?;
        let memory = admit(estimate_training_memory(job, available_bytes)?)?;
        core_llm::training::ensure_new_checkpoint_dirs(
            &options.peft_output_dir,
            &options.resume_output_dir,
        )?;
        let session = Session::open_verified(dir, job, &options.cancel, base)?;
        let result = grpo::run_session(
            &session,
            job,
            options,
            memory.total_required_bytes,
            true,
            observe_commit,
            |policy, rng, ordinal| stage.next(policy, rng, ordinal).map_err(source_error),
        );
        release_session(session, result)
    }
}

#[cfg(test)]
mod learning_and_resume;

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::training::{
        SupervisedDatasetBundle, SupervisedJobPlan, TrainingCancelFlag,
        TrustedRolloutPermissionAuthority,
    };

    fn job() -> NativeTrainingJobSpec {
        serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/supervised_job.json"
        ))
        .unwrap()
    }

    #[test]
    fn shared_history_rechecks_prompt_boundary_and_each_teacher_forced_token() {
        let support = SamplingSupport::from_sampling(&core_llm::Sampling::default(), None);
        let other = SamplingSupport {
            temperature: 2.,
            ..support.clone()
        };
        let turn = || MlxGrpoTurnInput {
            input_ids: &[1, 2, 3],
            prompt_len: 2,
            sampled_ids: &[3, 4],
            behavior_logprobs: &[-2., -1.],
            ref_logprobs: None,
            sampled_action_mask: &[1., 1.],
            sampling_support: &support,
            advantage: 1.,
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_beta: 0.1,
            group_token_denom: 3.,
        };
        let second = MlxGrpoTurnInput {
            sampled_ids: &[3, 5],
            sampled_action_mask: &[0., 1.],
            sampling_support: &other,
            advantage: -1.,
            ..turn()
        };
        validate_history(&[turn(), second], 6).unwrap();
        validate_history(&[turn()], 6).unwrap();
        assert!(validate_history(&[], 6).is_err());
        for invalid in [
            MlxGrpoTurnInput {
                input_ids: &[2, 2, 3],
                ..turn()
            },
            MlxGrpoTurnInput {
                sampled_ids: &[4, 3],
                ..turn()
            },
            MlxGrpoTurnInput {
                sampled_ids: &[3, 6],
                ..turn()
            },
            MlxGrpoTurnInput {
                sampled_action_mask: &[1.],
                ..turn()
            },
            MlxGrpoTurnInput {
                group_token_denom: 2.,
                ..turn()
            },
            MlxGrpoTurnInput {
                prompt_len: 3,
                sampled_ids: &[4],
                sampled_action_mask: &[1.],
                behavior_logprobs: &[-1.],
                ..turn()
            },
        ] {
            assert!(validate_history(&[turn(), invalid], 6).is_err());
        }
    }

    #[test]
    fn current_capacity_reserves_host_and_allocator_independently() {
        assert_eq!(usable_capacity(100, 20, 70, 10), 60);
        assert_eq!(usable_capacity(100, 20, 150, 5), 80);
        assert_eq!(usable_capacity(100, 20, 10, 10), 0);
        assert_eq!(usable_capacity(10, 20, 90, 1), 0);
        assert_eq!(usable_capacity(100, 20, 0, 0), 0);
    }

    #[test]
    fn staged_preflight_never_calls_draw_for_missing_source_or_existing_resume() {
        let root = tempfile::tempdir().unwrap();
        let job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        let options = core_llm::training::GrpoJobOptions {
            permission_authority: TrustedRolloutPermissionAuthority::new(|_, _| Ok(None)),
            peft_output_dir: root.path().join("peft"),
            resume_output_dir: root.path().join("resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "base".into(),
        };
        let never =
            |_: &core_llm::training::PolicyIdentity,
             _: &mut core_llm::training::TrainingRngCursor,
             _: u32|
             -> core_llm::Result<Option<core_llm::training::RolloutInterchangeBundle>> {
                panic!("invalid source/destination must not draw")
            };
        let absent = root.path().join("missing-checkpoint");
        assert!(
            matches!(run_grpo_update(&absent, &job, &options, u64::MAX, 0, None, never),
            Err(core_llm::Error::InvalidRequest(reason)) if reason.contains("positive group cap"))
        );
        assert!(!options.peft_output_dir.exists());
        assert!(!options.resume_output_dir.exists());
        assert!(run_grpo_update(&absent, &job, &options, u64::MAX, 1, None, never).is_err());
        std::fs::create_dir(&options.resume_output_dir).unwrap();
        let error = run_grpo_update(&absent, &job, &options, u64::MAX, 1, None, never)
            .err()
            .unwrap();
        assert!(error
            .to_string()
            .contains("existing checkpoint destination"));
        assert!(!options.peft_output_dir.exists());
    }

    #[test]
    fn supervised_cadence_paths_are_preflighted_before_training() {
        let dir = tempfile::tempdir().unwrap();
        let job = job();
        let mut options = core_llm::training::SupervisedJobOptions {
            peft_output_dir: dir.path().join("peft"),
            resume_output_dir: dir.path().join("resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        };
        assert!(job.max_steps > 1);
        preflight_supervised_outputs(&job, &options).unwrap();
        let (_, first_resume) = core_llm::training::checkpoint_artifact_dirs(
            &options.peft_output_dir,
            &options.resume_output_dir,
            1,
            job.max_steps,
        )
        .unwrap();
        std::fs::create_dir(&first_resume).unwrap();
        assert!(preflight_supervised_outputs(&job, &options).is_err());
        std::fs::remove_dir(&first_resume).unwrap();
        options.resume_output_dir = dir.path().join("peft.step-000001");
        assert!(preflight_supervised_outputs(&job, &options).is_err());
    }

    #[test]
    fn paired_publication_finishes_resume_after_late_cancel_and_refuses_collision() {
        let dir = tempfile::tempdir().unwrap();
        let peft = dir.path().join("peft");
        let resume = dir.path().join("resume");
        let cancel = TrainingCancelFlag::new();
        let (written, checkpoint) = publish_pair(
            &peft,
            &resume,
            || {
                std::fs::create_dir(&peft).map_err(Error::Io)?;
                cancel.cancel();
                Ok(7)
            },
            |id| {
                assert!(cancel.is_cancelled());
                assert_eq!(*id, 7);
                std::fs::create_dir(&resume).map_err(Error::Io)?;
                Ok(8)
            },
        )
        .unwrap();
        assert_eq!((written, checkpoint), (7, 8));
        let other = dir.path().join("new-peft");
        let collided: Result<((), ()), QwenTrainingError> = publish_pair(
            &other,
            &resume,
            || panic!("must not publish PEFT"),
            |_| panic!("must not publish resume"),
        );
        assert!(collided.is_err());
        assert!(!other.exists());
    }

    #[test]
    fn public_training_memory_error_retains_exact_admission_evidence() {
        let job = job();
        let estimate = estimate_training_memory(&job, 0).unwrap();
        let error = public_error(admit(estimate.clone()).unwrap_err(), &job);
        assert!(
            matches!(error, core_llm::Error::RequestResourceExhausted(evidence)
            if evidence.required_bytes == estimate.total_required_bytes && evidence.available_bytes == 0
                && evidence.prompt_tokens == job.max_seq_len)
        );
        assert_eq!(
            core_llm::adapter::glimmer::Variant::Bf16
                .largest_weight_shard_bytes()
                .unwrap(),
            5_275_714_656
        );
    }

    #[test]
    fn public_training_gate_precedes_source_and_callback() {
        if core_llm::glimmer::qualification::require_training(core_llm::DecodeBackend::Mlx).is_ok()
        {
            // A released runtime uses the authenticated ordinary API; it must
            // not execute learned work in this metadata-only test.
            return;
        }
        let job = job();
        let dataset: SupervisedDatasetBundle = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/supervised.json"
        ))
        .unwrap();
        let authority = TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
        let dir = Path::new("nonexistent-glimmer-model-validation-only");
        let options = core_llm::training::SupervisedJobOptions {
            peft_output_dir: dir.join("peft"),
            resume_output_dir: dir.join("resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        };
        assert!(matches!(
            supervised_job(dir, &job, &dataset, &authority, &options, 0),
            Err(core_llm::Error::Unsupported(_))
        ));
        let grpo: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        let options = core_llm::training::GrpoJobOptions {
            permission_authority: authority,
            peft_output_dir: dir.join("peft"),
            resume_output_dir: dir.join("resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "base".into(),
        };
        assert!(matches!(
            grpo_update(dir, &grpo, &options, 0, 1, |_, _, _| panic!(
                "unqualified callback"
            )),
            Err(core_llm::Error::Unsupported(_))
        ));
    }

    #[test]
    fn glimmer_training_stages_one_block_and_prices_all_eight_targets() {
        let mut job = job();
        let mem = estimate_training_memory(&job, u64::MAX).unwrap();
        assert_eq!(mem.target_projection_count, 8);
        assert_eq!(mem.trainable_parameter_count, 136_704);
        assert_eq!(mem.lora_params_bytes, 546_816);
        assert_eq!(mem.lora_grads_bytes, mem.lora_params_bytes);
        assert_eq!(mem.optimizer_state_bytes, 2 * mem.lora_params_bytes);
        // Untied input/output, final norm, eight BF16 projection matrices,
        // and four block scales with BF16 input and FP32 convert+offset.
        let resident = 2 * 6656 * (2 * 202048 + 1) + 3 * 16_384;
        let staged = 2 * 6656 * (3 * 4096 + 2 * 256 + 3 * 19968) + 10 * 4 * 6656 + 20 * 16_384;
        assert_eq!(mem.base_weights_bytes, resident + staged);
        let limit = mem.total_required_bytes;
        assert!(admit(estimate_training_memory(&job, limit).unwrap()).is_ok());
        assert!(
            matches!(admit(estimate_training_memory(&job, limit-1).unwrap()),
            Err(QwenTrainingError::InsufficientMemory{required_bytes,..}) if required_bytes==limit)
        );
        job.memory_budget_bytes = limit - 1;
        assert!(admit(estimate_training_memory(&job, u64::MAX).unwrap()).is_err());
        job.max_seq_len = 2049;
        let larger = estimate_training_memory(&job, u64::MAX).unwrap();
        assert_eq!(larger.base_weights_bytes, mem.base_weights_bytes);
        assert!(
            larger.activation_working_set_bytes
                > mem.activation_working_set_bytes + 4 * 32 * 2049 * 2049
        );
        let grpo: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        assert_eq!(
            estimate_training_memory(&grpo, u64::MAX)
                .unwrap()
                .total_required_bytes,
            limit
        );
    }

    #[test]
    fn glimmer_training_refuses_wrong_base_targets_authority_and_generic_route() {
        let job = job();
        let dataset: SupervisedDatasetBundle = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/supervised.json"
        ))
        .unwrap();
        assert!(SupervisedJobPlan::build(&job, &dataset).is_err());
        let deny = TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
        assert!(SupervisedJobPlan::build_authorized(&job, &dataset, &deny).is_err());
        let qwen = QwenAdapterGeometry::from_json_value(
            &serde_json::from_str(include_str!(
                "../../../../../testdata/qwen4/tiny/config.json"
            ))
            .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            QwenLoraTargetPlan::from_job_spec(&job, &qwen),
            Err(QwenTrainingError::Unsupported { .. })
        ));
        let mut wrong = job.clone();
        wrong.base.revision = "0".repeat(40);
        assert!(estimate_training_memory(&wrong, u64::MAX).is_err());
        for key in [
            "model.language_model.embed_tokens",
            "lm_head",
            "model.vision_tower.layers.0.attn.k_proj",
        ] {
            let mut invalid = job.clone();
            invalid.lora.target_modules.push(key.into());
            assert!(estimate_training_memory(&invalid, u64::MAX).is_err());
        }
    }

    #[test]
    fn glimmer_training_only_stops_on_requested_cancellation() {
        let flag = TrainingCancelFlag::new();
        let load_flag = flag.as_load_cancel();
        assert!(completed_work::<()>(Err(Error::Canceled.into()), &flag).is_err());
        flag.cancel();
        assert!(load_flag.is_cancelled());
        assert_eq!(
            completed_work(flag.check("layer").map_err(Into::into), &flag).unwrap(),
            None
        );
        assert_eq!(
            completed_work::<()>(Err(Error::Canceled.into()), &flag).unwrap(),
            None
        );
        assert!(
            completed_work::<()>(Err(Error::Config("changed seal".into()).into()), &flag).is_err()
        );
    }

    fn load_tiny_glimmer_mlx_config(tiny_dir: &Path) -> crate::ModelConfig {
        use std::collections::BTreeMap;
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(tiny_dir.join("config.json")).unwrap()).unwrap();
        let v = &raw["text_config"];
        let num_layers = v["num_hidden_layers"].as_u64().unwrap() as usize;
        let uniform_sliding = core_llm::model_config::UniformSlidingAttention::from_json(
            v,
            crate::config::Architecture::Glimmer,
            num_layers,
        )
        .unwrap()
        .map(Box::new);
        crate::ModelConfig {
            hidden_size: v["hidden_size"].as_i64().unwrap() as i32,
            intermediate_size: v["intermediate_size"].as_i64().unwrap() as i32,
            num_layers,
            num_heads: v["num_attention_heads"].as_i64().unwrap() as i32,
            num_kv_heads: v["num_key_value_heads"].as_i64().unwrap() as i32,
            head_dim: v["head_dim"].as_i64().unwrap() as i32,
            vocab_size: v["vocab_size"].as_i64().unwrap() as i32,
            rms_norm_eps: v["rms_norm_eps"].as_f64().unwrap() as f32,
            rope_theta: v["rope_parameters"]["rope_theta"].as_f64().unwrap() as f32,
            rope_scaling: None,
            tie_word_embeddings: v["tie_word_embeddings"].as_bool().unwrap(),
            architecture: crate::config::Architecture::Glimmer,
            max_position_embeddings: v["max_position_embeddings"].as_i64().unwrap() as i32,
            quantization: None,
            quantization_overrides: BTreeMap::new(),
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: v["final_logit_softcapping"].as_f64().map(|x| x as f32),
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: None,
            gemma4: None,
            uniform_sliding,
            activation_role: crate::primitives::activation::ActivationRole::LlmDecode,
        }
    }

    fn parse_glimmer_target_projection(module_path: &str) -> (usize, Target) {
        let rest = module_path
            .strip_prefix("model.language_model.layers.")
            .expect("Glimmer module_path prefix");
        let (layer_str, suffix) = rest.split_once('.').expect("layer.suffix");
        let layer: usize = layer_str.parse().expect("layer index");
        let proj = Target::ALL
            .into_iter()
            .find(|p| p.peft_suffix() == suffix)
            .unwrap_or_else(|| panic!("unknown Glimmer projection suffix: {suffix}"));
        (layer, proj)
    }

    struct TinyGlimmerSession {
        targets: QwenLoraTargetPlan<Target, ()>,
        decoder: crate::models::llama::CausalLm,
        cfg: crate::ModelConfig,
        layers: crate::models::llama::LayerPlan,
        weights: crate::primitives::Weights,
        max_seq_len: usize,
    }

    impl TinyGlimmerSession {
        fn open(
            tiny_dir: &Path,
            job: &NativeTrainingJobSpec,
            fixture: &super::super::tests::training_audit::AuditFixture,
            use_rslora_override: Option<bool>,
            omit_last_target: bool,
        ) -> Self {
            use core_llm::training::ResolvedTrainingTarget;
            let cfg = load_tiny_glimmer_mlx_config(tiny_dir);
            let abs_dir = std::path::absolute(tiny_dir).unwrap();
            let source = crate::residency::WeightsSource::validated_dir(
                &abs_dir,
                vec![abs_dir.join("model.safetensors")],
            );
            let (decoder, weights) =
                crate::models::qwen35::with_compute_dtype(mlx_rs::Dtype::Float32, || {
                    let w = crate::primitives::Weights::from_dir(tiny_dir).unwrap();
                    let dec = crate::models::llama::CausalLm::build_sequential_lazy(
                        &w,
                        source,
                        "model.language_model",
                        cfg.clone(),
                        None,
                        1,
                    )
                    .unwrap();
                    crate::primitives::weights::eval_groups_with_cancel(&dec.param_groups(), None)
                        .unwrap();
                    (dec, w)
                });
            let mut resolved: Vec<ResolvedTrainingTarget<Target>> = fixture
                .manifest
                .lora
                .effective_targets
                .iter()
                .map(|t| {
                    let (layer, projection) = parse_glimmer_target_projection(&t.module_path);
                    let use_rslora = use_rslora_override.unwrap_or(t.use_rslora);
                    let scale = if use_rslora {
                        t.alpha / (t.rank as f64).sqrt()
                    } else {
                        t.alpha / (t.rank as f64)
                    };
                    ResolvedTrainingTarget {
                        layer,
                        projection,
                        rank: t.rank,
                        alpha: t.alpha,
                        scale,
                        in_features: t.lora_a_shape[1],
                        out_features: t.lora_b_shape[0],
                        num_experts: 0,
                        packed_rank: t.rank as usize,
                        lora_a_key: t.lora_a_key.clone(),
                        lora_b_key: t.lora_b_key.clone(),
                    }
                })
                .collect();
            if omit_last_target {
                resolved.pop();
            }
            let targets = QwenLoraTargetPlan::from_targets(
                job.base.family,
                &job.lora,
                (),
                cfg.num_layers,
                resolved,
            )
            .unwrap();
            let layers = crate::models::llama::LayerPlan::new(
                &cfg,
                "model.language_model".into(),
                mlx_rs::Dtype::Float32,
                mlx_rs::Dtype::Float32,
                false,
            );
            Self {
                targets,
                decoder,
                cfg,
                layers,
                weights,
                max_seq_len: job.max_seq_len,
            }
        }

        fn layer(
            &self,
            i: usize,
            h: &mlx_rs::Array,
            rope: &crate::models::llama::RopeTables,
            overlay: &crate::primitives::glimmer_lora::TrainingFactors,
        ) -> crate::error::Result<mlx_rs::Array> {
            use crate::models::llama::{MaskNarrowing, SharedKv};
            use crate::primitives::AttnMask;
            let layer = self.layers.load_with_bindings(
                &self.weights,
                &self.cfg,
                None,
                i,
                Some(overlay.bindings()),
            )?;
            layer.forward(
                h,
                rope,
                AttnMask::Causal,
                MaskNarrowing::Causal,
                None,
                i,
                &mut SharedKv::default(),
            )
        }
    }

    impl super::NativeSession for TinyGlimmerSession {
        type Target = Target;
        type Geometry = ();

        fn targets(&self) -> &QwenLoraTargetPlan<Target, ()> {
            &self.targets
        }
        fn vocab_size(&self) -> i32 {
            self.cfg.vocab_size
        }
        fn tail_chunk_tokens(&self) -> usize {
            super::DEFAULT_TAIL_CHUNK_TOKENS
        }
        fn check_cancel(&self) -> Result<(), QwenTrainingError> {
            Ok(())
        }
        fn digest(&self) -> Result<String, QwenTrainingError> {
            use sha2::{Digest, Sha256};
            let mut hash = Sha256::new();
            for group in self.decoder.param_groups() {
                super::hash_sampled_arrays(
                    &group,
                    super::supervised::SAMPLED_DIGEST_ELEMS_PER_END,
                    &mut hash,
                )?;
            }
            Ok(format!("sha256:{:x}", hash.finalize()))
        }
        fn logits(&self, h: &mlx_rs::Array) -> crate::error::Result<mlx_rs::Array> {
            self.decoder.project_training_logits(h)
        }
        fn stash(
            &self,
            ids: &[i32],
            params: Option<&super::QwenLoraParams>,
        ) -> Result<super::Tape, QwenTrainingError> {
            use crate::models::llama::RopeTables;
            use crate::primitives::glimmer_lora::TrainingFactors;
            let n = ids.len() as i32;
            let (cos, sin) = self.decoder.rope_tables_seq(n, 0)?;
            let rope = RopeTables::uniform(cos.clone(), sin.clone());
            let raw = self
                .decoder
                .embed_raw(&mlx_rs::Array::from_slice(ids, &[1, n]))?
                .as_dtype(mlx_rs::Dtype::Float32)?;
            let mut h = crate::primitives::nn::rms_norm_unscaled(&raw, self.cfg.rms_norm_eps)?;
            let policy = MlxExecPolicy::new();
            policy
                .materialize_all([&cos, &sin, &h])
                .map_err(crate::Error::from)?;
            let mut saved = Vec::with_capacity(self.cfg.num_layers + 1);
            for i in 0..self.cfg.num_layers {
                let mut overlay = TrainingFactors::default();
                if let Some(params) = params {
                    saved.push(h.clone());
                    for &idx in self.targets.layer_entry_indices(i) {
                        let t = &self.targets.entries[idx];
                        overlay.insert_for_audit(
                            i,
                            t.projection,
                            &params[&t.lora_a_key],
                            &params[&t.lora_b_key],
                            t.scale,
                        )?;
                    }
                }
                h = self.layer(i, &h, &rope, &overlay)?;
                policy.materialize(&h).map_err(crate::Error::from)?;
            }
            saved.push(h);
            Ok(super::Tape {
                saved,
                cos,
                sin,
                lookup_rows: Vec::new(),
            })
        }
        fn backward(
            &self,
            tape: super::Tape,
            params: &super::QwenLoraParams,
            cotangent: mlx_rs::Array,
        ) -> Result<super::QwenLoraParams, QwenTrainingError> {
            use crate::models::llama::RopeTables;
            use crate::primitives::glimmer_lora::TrainingFactors;
            let rope = RopeTables::uniform(tape.cos, tape.sin);
            super::backward_recomputed(
                &self.targets,
                tape.saved,
                params,
                cotangent,
                |_i| Ok(()),
                |i, _w, indices, xs| {
                    let mut overlay = TrainingFactors::default();
                    for (slot, &idx) in indices.iter().enumerate() {
                        let t = &self.targets.entries[idx];
                        overlay
                            .insert_for_audit(
                                i,
                                t.projection,
                                &xs[1 + 2 * slot],
                                &xs[2 + 2 * slot],
                                t.scale,
                            )
                            .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
                    }
                    self.layer(i, &xs[0], &rope, &overlay)
                        .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))
                },
            )
        }
        fn microbatch(
            &self,
            batch: &super::QwenTrainingBatch,
            params: &super::QwenLoraParams,
        ) -> Result<super::QwenStepOutput, QwenTrainingError> {
            use mlx_layers::op_mode::{with_op_mode, OpMode};
            use mlx_rs::ops::{concatenate_axis, zeros_dtype};
            let valid = batch.validate(self.cfg.vocab_size as usize, self.max_seq_len)?;
            with_op_mode(OpMode::Composable, || {
                let mut tape = self.stash(&batch.input_ids[0], Some(params))?;
                let h = tape.saved.pop().expect("saved contains h_L");
                let span = core_llm::training::glimmer_objective::active_span(&batch.loss_mask[0])
                    .map_err(|_| QwenTrainingError::EmptyLossMask)?;
                let active = span.start as i32..span.end as i32;
                let slice = |x: &mlx_rs::Array| x.try_index((.., active.clone()));
                let targets = super::ValidatedBatch {
                    seq_len: active.end - active.start,
                    input_ids_arr: slice(&valid.input_ids_arr)?,
                    target_ids_arr: slice(&valid.target_ids_arr)?,
                    loss_mask_arr: slice(&valid.loss_mask_arr)?,
                    mask_weight_sum: valid.mask_weight_sum,
                };
                let (loss, grad) =
                    self.tail_loss_and_vjp(&h.try_index((.., active.clone(), ..))?, &targets)?;
                let mut parts = Vec::new();
                let zeros = |n| zeros_dtype(&[1, n, h.shape()[2]], h.dtype());
                if active.start > 0 {
                    parts.push(zeros(active.start)?);
                }
                parts.push(grad);
                if active.end < valid.seq_len {
                    parts.push(zeros(valid.seq_len - active.end)?);
                }
                let cotangent = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 1)?;
                let grads = self.backward(tape, params, cotangent)?;
                Ok(super::QwenStepOutput {
                    loss,
                    grads,
                    mask_weight_sum: valid.mask_weight_sum,
                })
            })
        }
        fn resume_params(
            &self,
            _dir: &Path,
            _digest: &str,
        ) -> Result<super::QwenLoraParams, QwenTrainingError> {
            unreachable!("tiny audit does not resume")
        }
        fn write_adapter(
            &self,
            dir: &Path,
            config: &core_llm::training::PeftExportConfig,
            payloads: &[core_llm::training::PeftTensorPayload<Target>],
        ) -> Result<core_llm::training::PeftExportReceipt, QwenTrainingError> {
            use core_llm::training::{
                encode_safetensors, sha256_bytes_hex, PeftExportReceipt, SafetensorsWriteEntry,
            };
            use std::collections::BTreeMap;
            std::fs::create_dir_all(dir)
                .map_err(|e| QwenTrainingError::Backend(crate::Error::Io(e)))?;
            let mut entries = Vec::with_capacity(payloads.len() * 2);
            for p in payloads {
                let stem = format!(
                    "base_model.model.model.language_model.layers.{}.{}",
                    p.layer,
                    p.projection.peft_suffix()
                );
                entries.push(SafetensorsWriteEntry {
                    name: format!("{stem}.lora_A.weight"),
                    dtype: p.dtype,
                    shape: vec![p.rank as usize, p.in_features],
                    bytes: p.lora_a_bytes.clone(),
                });
                entries.push(SafetensorsWriteEntry {
                    name: format!("{stem}.lora_B.weight"),
                    dtype: p.dtype,
                    shape: vec![p.out_features, p.rank as usize],
                    bytes: p.lora_b_bytes.clone(),
                });
            }
            let weights_bytes = encode_safetensors(&entries, &BTreeMap::new())?;
            let tier = core_llm::adapter::glimmer::Variant::Bf16.origin();
            let lora = &config.lora;
            let mut config_obj = serde_json::Map::new();
            config_obj.insert("peft_version".into(), serde_json::json!("0.22.0"));
            config_obj.insert("peft_type".into(), serde_json::json!("LORA"));
            config_obj.insert("task_type".into(), serde_json::json!("CAUSAL_LM"));
            config_obj.insert(
                "base_model_name_or_path".into(),
                serde_json::json!(tier.repository()),
            );
            config_obj.insert("revision".into(), serde_json::json!(tier.revision()));
            config_obj.insert("r".into(), serde_json::json!(lora.rank));
            config_obj.insert("lora_alpha".into(), serde_json::json!(lora.alpha));
            config_obj.insert("use_rslora".into(), serde_json::json!(lora.use_rslora));
            config_obj.insert("bias".into(), serde_json::json!("none"));
            config_obj.insert("inference_mode".into(), serde_json::json!(true));
            config_obj.insert(
                "target_modules".into(),
                serde_json::json!(lora.target_modules),
            );
            if !lora.target_parameters.is_empty() {
                config_obj.insert(
                    "target_parameters".into(),
                    serde_json::json!(lora.target_parameters),
                );
            }
            if !lora.rank_pattern.is_empty() {
                config_obj.insert("rank_pattern".into(), serde_json::json!(lora.rank_pattern));
            }
            if !lora.alpha_pattern.is_empty() {
                config_obj.insert(
                    "alpha_pattern".into(),
                    serde_json::json!(lora.alpha_pattern),
                );
            }
            let config_bytes = serde_json::to_vec_pretty(&serde_json::Value::Object(config_obj))
                .map_err(|e| QwenTrainingError::Backend(crate::Error::Config(e.to_string())))?;
            std::fs::write(dir.join("adapter_model.safetensors"), &weights_bytes)
                .map_err(|e| QwenTrainingError::Backend(crate::Error::Io(e)))?;
            std::fs::write(dir.join("adapter_config.json"), &config_bytes)
                .map_err(|e| QwenTrainingError::Backend(crate::Error::Io(e)))?;
            let config_sha256 = sha256_bytes_hex(&config_bytes);
            let weights_sha256 = sha256_bytes_hex(&weights_bytes);
            let adapter_digest =
                core_llm::adapter::canonical_adapter_digest(&config_sha256, &weights_sha256)
                    .map_err(|e| QwenTrainingError::Backend(crate::Error::Config(e.to_string())))?;
            Ok(PeftExportReceipt {
                peft_dir: dir.to_path_buf(),
                config_sha256,
                weights_sha256,
                adapter_digest,
            })
        }
    }

    /// SW-7706 (Glimmer MLX): Independent two-update SFT & GRPO audit against SW-7705 fixtures,
    /// directional derivatives, per-target gradients, AdamW moments & FP32 masters, config
    /// sensitivity without silent clamps, KL beta=0 vs nonzero gradient sensitivity & defect
    /// rejection, and all AC3 mutation rejections on the production MLX Glimmer session path.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mlx_glimmer_tiny_independent_two_step_audit_proof() {
        crate::glimmer_app_build::require();
        use super::super::tests::training_audit::{
            self, audit_glimmer_template, audit_permission_authority, audit_permissions,
            build_fixed_support_plan, check_scalar, grade_observed_update,
            independent_adamw_step_f64, logprobs_with_fixed_support_f64,
            verify_ac3_mutation_rejections, verify_kl_directional_fd,
            verify_kl_gradient_sensitivity_and_defects, AuditFixture, AuditTolerances,
            ObservedUpdate,
        };
        use crate::primitives::contiguous;
        use core_llm::adapter::SafetensorsDType;
        use core_llm::training::{
            checkpoint_artifact_dirs, compute_grpo_reference_token_logprobs_f64,
            decode_adamw_state_safetensors, grpo_reference_group_loss_f64, GrpoJobOptions,
            GrpoJobStatus, GrpoTurnReferenceInput, OptimizerSpec, SupervisedJobOptions,
            SupervisedJobStatus, TrainingBaseSpec, TrainingObjectiveKind,
            RESUME_OPTIMIZER_FILENAME, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
        };
        use mlx_rs::{Array, Dtype};
        use std::cell::RefCell;
        use std::collections::{BTreeMap, HashMap};
        use std::fs;
        use std::rc::Rc;

        let fixture = AuditFixture::load("glimmer");
        let tol = AuditTolerances::f32_strict();
        let template = audit_glimmer_template();
        let permissions = audit_permissions();
        let base_spec = TrainingBaseSpec::official_glimmer();
        let lora_spec = fixture.lora_spec();
        let active_keys = fixture.active_keys();
        let init_master: BTreeMap<String, Vec<f32>> = fixture
            .initial_adapter
            .iter()
            .map(|(k, (_, v))| (k.clone(), v.clone()))
            .collect();
        let zero_moments: BTreeMap<String, Vec<f32>> = init_master
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
            .collect();
        let expected_shapes: BTreeMap<String, Vec<usize>> = fixture
            .initial_adapter
            .iter()
            .map(|(k, (s, _))| (k.clone(), s.clone()))
            .collect();
        let extract_expected = |map: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                                prefix: &str|
         -> BTreeMap<String, Vec<f32>> {
            active_keys
                .iter()
                .map(|k| (k.clone(), map[&format!("{prefix}.{k}")].1.clone()))
                .collect()
        };

        let tmp = tempfile::tempdir().unwrap();

        // ---------------------------------------------------------------------
        // AC1 (Supervised): Two production updates via supervised::run_session_for_audit
        // ---------------------------------------------------------------------
        let sft_dataset = fixture.supervised_dataset(&template, &permissions);
        let sft_dataset_digest = sft_dataset
            .validate(Some(&template))
            .unwrap()
            .dataset_digest;
        let sft_job = NativeTrainingJobSpec {
            schema_version: "sceneworks.llm_lora_job.v1".to_string(),
            job_id: "sw-7706-mlx-glimmer-sft".to_string(),
            objective: TrainingObjectiveKind::SupervisedLora,
            base: base_spec.clone(),
            lora: lora_spec.clone(),
            template: template.clone(),
            dataset_digest: sft_dataset_digest,
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7706".to_string(),
            optimizer: fixture.manifest.supervised.optimizer.to_spec(),
            grpo: None,
            seed: fixture.manifest.supervised.seed,
            max_steps: 2,
            max_seq_len: 128,
            memory_budget_bytes: 16 * 1024 * 1024 * 1024,
        };
        let sft_session =
            TinyGlimmerSession::open(&fixture.tiny_dir, &sft_job, &fixture, None, false);
        let sft_plan = SupervisedJobPlan::build_authorized(
            &sft_job,
            &sft_dataset,
            &audit_permission_authority(),
        )
        .unwrap();
        let sft_peft_dir = tmp.path().join("sft-peft");
        let sft_resume_dir = tmp.path().join("sft-resume");
        let sft_step_grads: RefCell<BTreeMap<u32, BTreeMap<String, Vec<f32>>>> =
            RefCell::new(BTreeMap::new());
        let sft_report = super::supervised::run_session_for_audit(
            &sft_session,
            &sft_job,
            sft_plan,
            &SupervisedJobOptions {
                peft_output_dir: sft_peft_dir.clone(),
                resume_output_dir: sft_resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            &fixture.initial_adapter,
            &mut |step, grads| {
                sft_step_grads.borrow_mut().insert(step, grads.clone());
            },
        )
        .unwrap();
        assert_eq!(sft_report.status, SupervisedJobStatus::Completed);
        assert_eq!(sft_report.optimizer_steps_completed, 2);
        assert_eq!(
            sft_report.frozen_base_digest_before, sft_report.frozen_base_digest_after,
            "Glimmer MLX SFT mutated frozen base weights"
        );

        let mut sft_prev_master = init_master.clone();
        let mut sft_prev_m = zero_moments.clone();
        let mut sft_prev_v = zero_moments.clone();
        let mut sft_obs_step1: Option<ObservedUpdate> = None;
        for (idx, exp_upd) in fixture.manifest.supervised.updates.iter().enumerate() {
            let step = exp_upd.update;
            let rec = &sft_report.step_records[idx];
            assert_eq!(rec.step, exp_upd.counters.step);
            assert_eq!(rec.rng_draw_counter, exp_upd.counters.rng_draw_counter);
            let (_, rdir) =
                checkpoint_artifact_dirs(&sft_peft_dir, &sft_resume_dir, step, sft_job.max_steps)
                    .unwrap();
            let opt_bytes = fs::read(rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
            let decoded =
                decode_adamw_state_safetensors(&opt_bytes, &expected_shapes, Some(step)).unwrap();
            let m_map: BTreeMap<String, Vec<f32>> = decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.m.clone()))
                .collect();
            let v_map: BTreeMap<String, Vec<f32>> = decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.v.clone()))
                .collect();
            let master_map = decoded.master_params.clone().unwrap();
            let obs = ObservedUpdate {
                loss: rec.loss,
                policy_loss: None,
                mean_kl: None,
                clipped_fraction: None,
                grad_norm: rec.grad_norm,
                clipped_grad_norm: rec.clipped_grad_norm,
                grads: sft_step_grads.borrow()[&step].clone(),
                m: m_map.clone(),
                v: v_map.clone(),
                master: master_map.clone(),
            };
            grade_observed_update(
                &obs,
                &sft_prev_master,
                &sft_prev_m,
                &sft_prev_v,
                step,
                &sft_job.optimizer,
                exp_upd.loss,
                None,
                None,
                None,
                exp_upd.grad_norm,
                exp_upd.clipped_grad_norm,
                &extract_expected(&fixture.expected_sft, &format!("u{step}.grad")),
                &extract_expected(&fixture.expected_sft, &format!("u{step}.m")),
                &extract_expected(&fixture.expected_sft, &format!("u{step}.v")),
                &extract_expected(&fixture.expected_sft, &format!("u{step}.master")),
                &tol,
                &format!("mlx.glimmer.sft.u{step}"),
            )
            .unwrap_or_else(|e| panic!("{e}"));
            if step == 1 {
                sft_obs_step1 = Some(obs);
            }
            sft_prev_master = master_map;
            sft_prev_m = m_map;
            sft_prev_v = v_map;
        }

        let mut first_cd_pair: Option<(f64, f64)> = None;
        let kl_grad_diff_pair: Option<(Vec<f32>, Vec<f32>)>;

        // AC1: Directional derivatives on native MLX Glimmer SFT forward pass.
        {
            let mut init_params = sft_session.targets.init_params(Dtype::Float32).unwrap();
            for (k, arr) in init_params.iter_mut() {
                let (shape, vals) = &fixture.initial_adapter[k.as_ref()];
                let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                *arr = Array::from_slice(vals, &shape_i32);
            }
            MlxExecPolicy::new()
                .materialize_all(init_params.values())
                .unwrap();
            let ex0 = &fixture.manifest.supervised.examples[0];
            let batch0 = super::QwenTrainingBatch {
                input_ids: vec![ex0.token_ids[..ex0.token_ids.len() - 1]
                    .iter()
                    .map(|&t| t as i32)
                    .collect()],
                target_ids: vec![ex0.token_ids[1..].iter().map(|&t| t as i32).collect()],
                loss_mask: vec![ex0.loss_mask[1..].iter().map(|&m| f32::from(m)).collect()],
            };
            let step0 =
                super::NativeSession::microbatch(&sft_session, &batch0, &init_params).unwrap();
            for probe in &fixture.manifest.central_differences.supervised {
                let key_rc = init_params
                    .keys()
                    .find(|k| k.as_ref() == probe.param_key)
                    .cloned()
                    .unwrap();
                let (shape, base_vals) = &fixture.initial_adapter[&probe.param_key];
                let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                let flat_idx = probe.coord[0] * shape[1] + probe.coord[1];
                let h = (probe.step_size as f32).max(1e-3);
                let eval_loss = |delta: f32| -> f64 {
                    let mut p = init_params.clone();
                    let mut vals = base_vals.clone();
                    vals[flat_idx] += delta;
                    p.insert(Rc::clone(&key_rc), Array::from_slice(&vals, &shape_i32));
                    MlxExecPolicy::new().materialize(&p[&key_rc]).unwrap();
                    f64::from(
                        super::NativeSession::microbatch(&sft_session, &batch0, &p)
                            .unwrap()
                            .loss,
                    )
                };
                let native_fd = (eval_loss(h) - eval_loss(-h)) / (2.0 * f64::from(h));
                let gf =
                    contiguous(&step0.grads[&key_rc].as_dtype(Dtype::Float32).unwrap()).unwrap();
                MlxExecPolicy::new().materialize(&gf).unwrap();
                let native_grad = f64::from(gf.as_slice::<f32>()[flat_idx]);
                if first_cd_pair.is_none() {
                    first_cd_pair = Some((native_grad, native_fd));
                }
                check_scalar(
                    native_grad,
                    probe.central_diff,
                    tol.fd_abs,
                    tol.fd_rel,
                    &format!("mlx.glimmer.sft.grad_vs_manifest.{}", probe.param_key),
                )
                .unwrap();
                check_scalar(
                    native_fd,
                    probe.central_diff,
                    tol.fd_abs,
                    tol.fd_rel,
                    &format!("mlx.glimmer.sft.fd_vs_manifest.{}", probe.param_key),
                )
                .unwrap();
            }
        }

        // AC1: Inactive target invariance.
        {
            let omitted = fixture
                .manifest
                .lora
                .effective_targets
                .last()
                .unwrap()
                .lora_a_key
                .clone();
            let mut subset_job = sft_job.clone();
            subset_job.max_steps = 1;
            let subset_session =
                TinyGlimmerSession::open(&fixture.tiny_dir, &subset_job, &fixture, None, true);
            let subset_plan = SupervisedJobPlan::build_authorized(
                &subset_job,
                &sft_dataset,
                &audit_permission_authority(),
            )
            .unwrap();
            let subset_report = super::supervised::run_session(
                &subset_session,
                &subset_job,
                subset_plan,
                &SupervisedJobOptions {
                    peft_output_dir: tmp.path().join("sft-subset-peft"),
                    resume_output_dir: tmp.path().join("sft-subset-resume"),
                    resume_from: None,
                    checkpoint_every_steps: 1,
                    export_dtype: SafetensorsDType::F32,
                    cancel: TrainingCancelFlag::new(),
                },
                0,
                None,
            )
            .unwrap();
            assert_eq!(
                subset_report.frozen_base_digest_before,
                subset_report.frozen_base_digest_after
            );
            let peft_weights = training_audit::load_f32_safetensors(
                &tmp.path()
                    .join("sft-subset-peft")
                    .join("adapter_model.safetensors"),
            );
            assert!(!peft_weights.contains_key(&omitted));
        }

        // ---------------------------------------------------------------------
        // AC1 (GRPO): Two production updates + flat-reward skip
        // ---------------------------------------------------------------------
        let grpo_spec = fixture.manifest.grpo.config.to_spec();
        let grpo_job = NativeTrainingJobSpec {
            schema_version: "sceneworks.llm_lora_job.v1".to_string(),
            job_id: "sw-7706-mlx-glimmer-grpo".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: base_spec.clone(),
            lora: lora_spec.clone(),
            template: template.clone(),
            dataset_digest: "a".repeat(64),
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "sw-7706".to_string(),
            optimizer: fixture.manifest.grpo.optimizer.to_spec(),
            grpo: Some(grpo_spec.clone()),
            seed: fixture.manifest.grpo.seed,
            max_steps: 2,
            max_seq_len: 128,
            memory_budget_bytes: 16 * 1024 * 1024 * 1024,
        };
        let grpo_session =
            TinyGlimmerSession::open(&fixture.tiny_dir, &grpo_job, &fixture, None, false);
        let grpo_peft_dir = tmp.path().join("grpo-peft");
        let grpo_resume_dir = tmp.path().join("grpo-resume");
        let grpo_step_grads: RefCell<BTreeMap<u32, BTreeMap<String, Vec<f32>>>> =
            RefCell::new(BTreeMap::new());
        let mut group_cursor = 0usize;
        let grpo_report = super::grpo::run_session_for_audit(
            &grpo_session,
            &grpo_job,
            &GrpoJobOptions {
                permission_authority: audit_permission_authority(),
                peft_output_dir: grpo_peft_dir.clone(),
                resume_output_dir: grpo_resume_dir.clone(),
                resume_from: None,
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
                initial_policy_version: fixture.manifest.grpo.initial_policy_version.clone(),
            },
            |pol, _rng, _ordinal| {
                if group_cursor >= fixture.manifest.grpo.groups.len() {
                    return Ok(None);
                }
                let b = fixture.grpo_bundle(group_cursor, pol, &permissions);
                group_cursor += 1;
                Ok(Some(b))
            },
            &fixture.initial_adapter,
            &mut |step, grads| {
                grpo_step_grads.borrow_mut().insert(step, grads.clone());
            },
        )
        .unwrap();
        assert_eq!(grpo_report.status, GrpoJobStatus::Completed);
        assert_eq!(grpo_report.optimizer_steps_completed, 2);
        assert_eq!(grpo_report.policy_state.accepted_groups, 2);
        assert_eq!(grpo_report.policy_state.flat_reward_groups, 1);
        assert_eq!(
            grpo_report.frozen_base_digest_before, grpo_report.frozen_base_digest_after,
            "Glimmer MLX GRPO mutated frozen base weights"
        );

        let mut grpo_prev_master = init_master.clone();
        let mut grpo_prev_m = zero_moments.clone();
        let mut grpo_prev_v = zero_moments.clone();
        let mut grpo_obs_step1: Option<ObservedUpdate> = None;
        for (g_idx, exp_grp) in fixture.manifest.grpo.groups.iter().enumerate() {
            let rec = &grpo_report.step_records[g_idx];
            assert_eq!(rec.skipped_flat_reward, exp_grp.skipped_flat_reward);
            if exp_grp.skipped_flat_reward {
                assert_eq!(rec.grad_norm, 0.0);
                assert_eq!(rec.step, exp_grp.counters.step);
                continue;
            }
            let opt_step = exp_grp.counters.optimizer_step;
            let (_, rdir) = checkpoint_artifact_dirs(
                &grpo_peft_dir,
                &grpo_resume_dir,
                opt_step,
                grpo_job.max_steps,
            )
            .unwrap();
            let opt_bytes = fs::read(rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
            let decoded =
                decode_adamw_state_safetensors(&opt_bytes, &expected_shapes, Some(opt_step))
                    .unwrap();
            let m_map: BTreeMap<String, Vec<f32>> = decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.m.clone()))
                .collect();
            let v_map: BTreeMap<String, Vec<f32>> = decoded
                .moments
                .iter()
                .map(|(k, v)| (k.clone(), v.v.clone()))
                .collect();
            let master_map = decoded.master_params.clone().unwrap();
            let obs = ObservedUpdate {
                loss: rec.total_loss,
                policy_loss: Some(rec.policy_loss),
                mean_kl: Some(rec.mean_kl),
                clipped_fraction: Some(rec.clipped_fraction),
                grad_norm: rec.grad_norm,
                clipped_grad_norm: rec.clipped_grad_norm,
                grads: grpo_step_grads.borrow()[&opt_step].clone(),
                m: m_map.clone(),
                v: v_map.clone(),
                master: master_map.clone(),
            };
            grade_observed_update(
                &obs,
                &grpo_prev_master,
                &grpo_prev_m,
                &grpo_prev_v,
                opt_step,
                &grpo_job.optimizer,
                exp_grp.total_loss.unwrap(),
                exp_grp.policy_loss,
                exp_grp.mean_kl,
                exp_grp.clipped_fraction,
                exp_grp.grad_norm.unwrap(),
                exp_grp.clipped_grad_norm.unwrap(),
                &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.grad")),
                &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.m")),
                &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.v")),
                &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.master")),
                &tol,
                &format!("mlx.glimmer.grpo.g{g_idx}"),
            )
            .unwrap_or_else(|e| panic!("{e}"));
            if opt_step == 1 {
                grpo_obs_step1 = Some(obs);
            }
            grpo_prev_master = master_map;
            grpo_prev_m = m_map;
            grpo_prev_v = v_map;
        }

        // ---------------------------------------------------------------------
        // AC1: Optimizer config sensitivity (LR, beta1, beta2, eps, decay, clip)
        // ---------------------------------------------------------------------
        {
            let base_opt = fixture.manifest.supervised.optimizer.to_spec();
            let sft_g1 = &sft_step_grads.borrow()[&1];
            let sft_g2 = &sft_step_grads.borrow()[&2];
            let run_opt_two_steps = |opt_cfg: &OptimizerSpec| -> (
                BTreeMap<String, Vec<f32>>,
                BTreeMap<String, Vec<f32>>,
            ) {
                let mut params = sft_session.targets.init_params(Dtype::Float32).unwrap();
                let mut g1_map: super::QwenLoraParams = HashMap::new();
                let mut g2_map: super::QwenLoraParams = HashMap::new();
                for (k, arr) in params.iter_mut() {
                    let (shape, vals) = &fixture.initial_adapter[k.as_ref()];
                    let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    *arr = Array::from_slice(vals, &shape_i32);
                    g1_map.insert(
                        Rc::clone(k),
                        Array::from_slice(&sft_g1[k.as_ref()], &shape_i32),
                    );
                    g2_map.insert(
                        Rc::clone(k),
                        Array::from_slice(&sft_g2[k.as_ref()], &shape_i32),
                    );
                }
                let mut opt =
                    super::supervised::MlxAdamW::new(&sft_session.targets, opt_cfg.clone())
                        .unwrap();
                opt.apply_step(&sft_session.targets, &mut params, &g1_map)
                    .unwrap();
                opt.apply_step(&sft_session.targets, &mut params, &g2_map)
                    .unwrap();
                let bytes = opt.to_safetensors_bytes(&sft_session.targets).unwrap();
                let decoded =
                    decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(2)).unwrap();
                let mut masters = BTreeMap::new();
                for (k, arr) in &params {
                    let c = contiguous(&arr.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&c).unwrap();
                    masters.insert(k.to_string(), c.as_slice::<f32>().to_vec());
                }
                let m2 = decoded.moments.into_iter().map(|(k, v)| (k, v.m)).collect();
                (masters, m2)
            };
            let (base_masters, base_m2) = run_opt_two_steps(&base_opt);
            let variants: Vec<(&str, OptimizerSpec)> = vec![
                (
                    "lr",
                    OptimizerSpec {
                        lr: base_opt.lr * 0.5,
                        ..base_opt.clone()
                    },
                ),
                (
                    "beta1",
                    OptimizerSpec {
                        beta1: 0.7,
                        ..base_opt.clone()
                    },
                ),
                (
                    "beta2",
                    OptimizerSpec {
                        beta2: 0.9,
                        ..base_opt.clone()
                    },
                ),
                (
                    "eps",
                    OptimizerSpec {
                        eps: 1e-2,
                        ..base_opt.clone()
                    },
                ),
                (
                    "weight_decay",
                    OptimizerSpec {
                        weight_decay: 0.2,
                        ..base_opt.clone()
                    },
                ),
                (
                    "max_grad_norm",
                    OptimizerSpec {
                        max_grad_norm: 0.25,
                        ..base_opt.clone()
                    },
                ),
            ];
            for (name, v_opt) in variants {
                let (got_masters, got_m2) = run_opt_two_steps(&v_opt);
                let s1 = independent_adamw_step_f64(
                    &init_master,
                    sft_g1,
                    &zero_moments,
                    &zero_moments,
                    1,
                    &v_opt,
                );
                let s2 = independent_adamw_step_f64(&s1.master, sft_g2, &s1.m, &s1.v, 2, &v_opt);
                let mut max_err = 0.0f64;
                let mut max_diff_from_base = 0.0f64;
                for k in &active_keys {
                    max_err = max_err
                        .max(training_audit::max_abs_diff(&got_masters[k], &s2.master[k]))
                        .max(training_audit::max_abs_diff(&got_m2[k], &s2.m[k]));
                    max_diff_from_base = max_diff_from_base
                        .max(training_audit::max_abs_diff(
                            &got_masters[k],
                            &base_masters[k],
                        ))
                        .max(training_audit::max_abs_diff(&got_m2[k], &base_m2[k]));
                }
                assert!(
                    max_err < 1e-4,
                    "MLX Glimmer config sensitivity `{name}` disagreed with independent f64 AdamW: {max_err}"
                );
                assert!(
                    max_diff_from_base > 1e-5,
                    "MLX Glimmer config `{name}` was silently clamped or ignored (diff={max_diff_from_base})"
                );
            }
        }

        // ---------------------------------------------------------------------
        // AC2: KL beta=0 vs nonzero gradient difference & defect rejection
        // ---------------------------------------------------------------------
        {
            let mut init_params = grpo_session.targets.init_params(Dtype::Float32).unwrap();
            for (k, arr) in init_params.iter_mut() {
                let (shape, vals) = &fixture.initial_adapter[k.as_ref()];
                let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                *arr = Array::from_slice(vals, &shape_i32);
            }
            MlxExecPolicy::new()
                .materialize_all(init_params.values())
                .unwrap();
            let eval_grpo_g0_grads = |kl_beta: f64, adv_scale: f64| -> BTreeMap<String, Vec<f32>> {
                let grp0 = &fixture.manifest.grpo.groups[0];
                let denom: usize = grp0
                    .episodes
                    .iter()
                    .map(|ep| {
                        ep.action_mask[ep.prompt_token_ids.len()..]
                            .iter()
                            .filter(|&&m| m > 0)
                            .count()
                    })
                    .sum();
                let mut accum: BTreeMap<String, Vec<f32>> = active_keys
                    .iter()
                    .map(|k| (k.clone(), vec![0.0f32; init_master[k].len()]))
                    .collect();
                for (ep, &adv) in grp0.episodes.iter().zip(grp0.advantages.iter()) {
                    let mut input_ids: Vec<i32> =
                        ep.prompt_token_ids.iter().map(|&t| t as i32).collect();
                    input_ids.extend(
                        ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]
                            .iter()
                            .map(|&t| t as i32),
                    );
                    let sampled_ids_i32: Vec<i32> =
                        ep.sampled_token_ids.iter().map(|&t| t as i32).collect();
                    let sampled_mask: Vec<f32> = ep.action_mask[ep.prompt_token_ids.len()..]
                        .iter()
                        .map(|&m| f32::from(m))
                        .collect();
                    let sup = ep.sampling_support.to_core();
                    let mut turn_in = vec![super::MlxGrpoTurnInput {
                        input_ids: &input_ids,
                        prompt_len: ep.prompt_token_ids.len(),
                        sampled_ids: &sampled_ids_i32,
                        behavior_logprobs: &ep.behavior_logprobs,
                        ref_logprobs: None,
                        sampled_action_mask: &sampled_mask,
                        sampling_support: &sup,
                        advantage: (adv * adv_scale) as f32,
                        clip_eps_low: grpo_spec.clip_eps_low as f32,
                        clip_eps_high: grpo_spec.clip_eps_high as f32,
                        kl_beta,
                        group_token_denom: denom as f32,
                    }];
                    let (_outs, grads) = super::NativeSession::grpo_history_value_and_grad(
                        &grpo_session,
                        &mut turn_in,
                        &init_params,
                    )
                    .unwrap();
                    for (k, g) in grads {
                        let gf = contiguous(&g.as_dtype(Dtype::Float32).unwrap()).unwrap();
                        MlxExecPolicy::new().materialize(&gf).unwrap();
                        for (dst, &src) in accum
                            .get_mut(k.as_ref())
                            .unwrap()
                            .iter_mut()
                            .zip(gf.as_slice::<f32>())
                        {
                            *dst += src;
                        }
                    }
                }
                accum
            };
            let grads_beta0 = eval_grpo_g0_grads(0.0, 1.0);
            let grads_beta_pos = eval_grpo_g0_grads(grpo_spec.kl_beta, 1.0);
            let kl_only_grads = eval_grpo_g0_grads(1.0, 0.0);

            // Shared forward-only evaluator for GRPO group-0 (total_loss, mean_kl) under arbitrary
            // adapter perturbations. Used for both AC1 GRPO central differences and AC2 non-circular
            // KL directional derivatives.
            {
                let grp0 = &fixture.manifest.grpo.groups[0];
                let v = grpo_session.cfg.vocab_size as usize;
                let mut ref_all = Vec::with_capacity(grp0.episodes.len());
                let mut old_all = Vec::with_capacity(grp0.episodes.len());
                let mut mask_all = Vec::with_capacity(grp0.episodes.len());
                let mut input_ids_all = Vec::with_capacity(grp0.episodes.len());
                let mut plans_all = Vec::with_capacity(grp0.episodes.len());
                for ep in &grp0.episodes {
                    let mut input_ids: Vec<i32> =
                        ep.prompt_token_ids.iter().map(|&t| t as i32).collect();
                    input_ids.extend(
                        ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]
                            .iter()
                            .map(|&t| t as i32),
                    );
                    let sup = ep.sampling_support.to_core();
                    let p_len = ep.prompt_token_ids.len();
                    let tape =
                        super::NativeSession::stash(&grpo_session, &input_ids, None).unwrap();
                    let h_ref = tape.saved.last().unwrap();
                    let logits = super::NativeSession::logits(&grpo_session, h_ref).unwrap();
                    let lf = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&lf).unwrap();
                    let flat = lf.as_slice::<f32>();
                    let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                        .map(|j| &flat[(p_len - 1 + j) * v..(p_len + j) * v])
                        .collect();
                    ref_all.push(
                        compute_grpo_reference_token_logprobs_f64(
                            &rows,
                            &ep.sampled_token_ids,
                            &sup,
                        )
                        .unwrap(),
                    );
                    let tape0 =
                        super::NativeSession::stash(&grpo_session, &input_ids, Some(&init_params))
                            .unwrap();
                    let h0 = tape0.saved.last().unwrap();
                    let logits0 = super::NativeSession::logits(&grpo_session, h0).unwrap();
                    let lf0 = contiguous(&logits0.as_dtype(Dtype::Float32).unwrap()).unwrap();
                    MlxExecPolicy::new().materialize(&lf0).unwrap();
                    let flat0 = lf0.as_slice::<f32>();
                    let rows0: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                        .map(|j| &flat0[(p_len - 1 + j) * v..(p_len + j) * v])
                        .collect();
                    plans_all.push(build_fixed_support_plan(
                        &rows0,
                        &ep.sampled_token_ids,
                        &sup,
                    ));
                    old_all.push(
                        ep.behavior_logprobs
                            .iter()
                            .map(|&x| f64::from(x))
                            .collect::<Vec<_>>(),
                    );
                    mask_all.push(ep.action_mask[p_len..].to_vec());
                    input_ids_all.push(input_ids);
                }
                let eval_grpo_g0_loss_and_kl =
                    |perturb: &BTreeMap<String, Vec<f32>>| -> (f64, f64) {
                        let mut p = init_params.clone();
                        for (key_str, delta) in perturb {
                            let key_rc = init_params
                                .keys()
                                .find(|k| k.as_ref() == key_str.as_str())
                                .cloned()
                                .unwrap();
                            let (shape, base_vals) = &fixture.initial_adapter[key_str];
                            let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                            let vals: Vec<f32> = base_vals
                                .iter()
                                .zip(delta.iter())
                                .map(|(&b, &d)| b + d)
                                .collect();
                            p.insert(Rc::clone(&key_rc), Array::from_slice(&vals, &shape_i32));
                        }
                        MlxExecPolicy::new().materialize_all(p.values()).unwrap();
                        let mut cur_all = Vec::with_capacity(grp0.episodes.len());
                        for (idx, (ep, input_ids)) in
                            grp0.episodes.iter().zip(input_ids_all.iter()).enumerate()
                        {
                            let sup = ep.sampling_support.to_core();
                            let p_len = ep.prompt_token_ids.len();
                            let tape =
                                super::NativeSession::stash(&grpo_session, input_ids, Some(&p))
                                    .unwrap();
                            let h = tape.saved.last().unwrap();
                            let logits = super::NativeSession::logits(&grpo_session, h).unwrap();
                            let lf = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                            MlxExecPolicy::new().materialize(&lf).unwrap();
                            let flat = lf.as_slice::<f32>();
                            let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                                .map(|j| &flat[(p_len - 1 + j) * v..(p_len + j) * v])
                                .collect();
                            cur_all.push(logprobs_with_fixed_support_f64(
                                &rows,
                                &ep.sampled_token_ids,
                                &sup,
                                plans_all[idx].as_ref(),
                            ));
                        }
                        let inputs: Vec<GrpoTurnReferenceInput<'_>> = (0..cur_all.len())
                            .map(|i| GrpoTurnReferenceInput {
                                advantage: grp0.advantages[i],
                                current_logprobs: &cur_all[i],
                                behavior_logprobs: &old_all[i],
                                ref_logprobs: Some(&ref_all[i]),
                                sampled_action_mask: &mask_all[i],
                            })
                            .collect();
                        let out = grpo_reference_group_loss_f64(&inputs, &grpo_spec).unwrap();
                        (out.total_loss, out.mean_kl)
                    };

                // AC1: GRPO directional derivatives across all manifest central_differences.grpo probes.
                // The Glimmer manifest GRPO probes evaluate smooth-point episode 0 of group 0 with its
                // single-episode action-token denominator.
                {
                    let ep_idx = 0usize;
                    let ep = &grp0.episodes[ep_idx];
                    let ep_adv = grp0.advantages[ep_idx];
                    let ep_input_ids = &input_ids_all[ep_idx];
                    let ep_sup = ep.sampling_support.to_core();
                    let ep_p_len = ep.prompt_token_ids.len();
                    let ep_mask = &mask_all[ep_idx];
                    let ep_mask_f32: Vec<f32> = ep_mask.iter().map(|&m| f32::from(m)).collect();
                    let ep_denom = ep_mask.iter().filter(|&&m| m > 0).count();
                    let ep_sampled_i32: Vec<i32> =
                        ep.sampled_token_ids.iter().map(|&t| t as i32).collect();
                    let mut turn_in = vec![super::MlxGrpoTurnInput {
                        input_ids: ep_input_ids,
                        prompt_len: ep_p_len,
                        sampled_ids: &ep_sampled_i32,
                        behavior_logprobs: &ep.behavior_logprobs,
                        ref_logprobs: None,
                        sampled_action_mask: &ep_mask_f32,
                        sampling_support: &ep_sup,
                        advantage: ep_adv as f32,
                        clip_eps_low: grpo_spec.clip_eps_low as f32,
                        clip_eps_high: grpo_spec.clip_eps_high as f32,
                        kl_beta: grpo_spec.kl_beta,
                        group_token_denom: ep_denom as f32,
                    }];
                    let (_outs, raw_grads) = super::NativeSession::grpo_history_value_and_grad(
                        &grpo_session,
                        &mut turn_in,
                        &init_params,
                    )
                    .unwrap();
                    let mut ep_grads: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                    for (k, g) in raw_grads {
                        let gf = contiguous(&g.as_dtype(Dtype::Float32).unwrap()).unwrap();
                        MlxExecPolicy::new().materialize(&gf).unwrap();
                        ep_grads.insert(k.to_string(), gf.as_slice::<f32>().to_vec());
                    }
                    let eval_ep_loss = |param_key: &str, flat_idx: usize, delta: f32| -> f64 {
                        let key_rc = init_params
                            .keys()
                            .find(|k| k.as_ref() == param_key)
                            .cloned()
                            .unwrap();
                        let (shape, base_vals) = &fixture.initial_adapter[param_key];
                        let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                        let mut vals = base_vals.clone();
                        vals[flat_idx] += delta;
                        let mut p = init_params.clone();
                        p.insert(Rc::clone(&key_rc), Array::from_slice(&vals, &shape_i32));
                        MlxExecPolicy::new().materialize(&p[&key_rc]).unwrap();
                        let tape =
                            super::NativeSession::stash(&grpo_session, ep_input_ids, Some(&p))
                                .unwrap();
                        let h = tape.saved.last().unwrap();
                        let logits = super::NativeSession::logits(&grpo_session, h).unwrap();
                        let lf = contiguous(&logits.as_dtype(Dtype::Float32).unwrap()).unwrap();
                        MlxExecPolicy::new().materialize(&lf).unwrap();
                        let flat = lf.as_slice::<f32>();
                        let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                            .map(|j| &flat[(ep_p_len - 1 + j) * v..(ep_p_len + j) * v])
                            .collect();
                        let cur_lps = logprobs_with_fixed_support_f64(
                            &rows,
                            &ep.sampled_token_ids,
                            &ep_sup,
                            plans_all[ep_idx].as_ref(),
                        );
                        let inputs = [GrpoTurnReferenceInput {
                            advantage: ep_adv,
                            current_logprobs: &cur_lps,
                            behavior_logprobs: &old_all[ep_idx],
                            ref_logprobs: Some(&ref_all[ep_idx]),
                            sampled_action_mask: ep_mask,
                        }];
                        grpo_reference_group_loss_f64(&inputs, &grpo_spec)
                            .unwrap()
                            .total_loss
                    };
                    for probe in &fixture.manifest.central_differences.grpo {
                        let (shape, _) = &fixture.initial_adapter[&probe.param_key];
                        let flat_idx = probe.coord[0] * shape[1] + probe.coord[1];
                        let h = (probe.step_size as f32).max(1e-3);
                        let lp = eval_ep_loss(&probe.param_key, flat_idx, h);
                        let lm = eval_ep_loss(&probe.param_key, flat_idx, -h);
                        let native_fd = (lp - lm) / (2.0 * f64::from(h));
                        let native_grad = f64::from(ep_grads[&probe.param_key][flat_idx]);
                        check_scalar(
                            native_fd,
                            probe.central_diff,
                            tol.fd_abs,
                            tol.fd_rel,
                            &format!("mlx.glimmer.grpo.fd_vs_manifest.{}", probe.param_key),
                        )
                        .unwrap();
                        check_scalar(
                            native_grad,
                            native_fd,
                            tol.fd_abs,
                            tol.fd_rel,
                            &format!("mlx.glimmer.grpo.grad_vs_fd.{}", probe.param_key),
                        )
                        .unwrap();
                        check_scalar(
                            native_grad,
                            probe.central_diff,
                            tol.fd_abs,
                            tol.fd_rel,
                            &format!("mlx.glimmer.grpo.grad_vs_manifest.{}", probe.param_key),
                        )
                        .unwrap();
                    }
                }

                // AC2: Non-circular KL directional FD along u = measured_kl_g / ||measured_kl_g||.
                verify_kl_directional_fd(
                    &grads_beta0,
                    &grads_beta_pos,
                    grpo_spec.kl_beta,
                    1e-3f32,
                    |delta| eval_grpo_g0_loss_and_kl(delta).1,
                    &tol,
                    "mlx.glimmer.grpo",
                );
            }
            verify_kl_gradient_sensitivity_and_defects(
                &grads_beta0,
                &grads_beta_pos,
                &kl_only_grads,
                grpo_spec.kl_beta,
                &tol,
                "mlx.glimmer.grpo",
            );
            kl_grad_diff_pair = Some(training_audit::extract_kl_grad_diff_pair(
                &grads_beta0,
                &grads_beta_pos,
                &kl_only_grads,
                grpo_spec.kl_beta,
            ));
        }

        // ---------------------------------------------------------------------
        // AC3: Mutation rejections (all 7 required defects + healthy controls)
        // ---------------------------------------------------------------------
        {
            let sft_u1 = &fixture.manifest.supervised.updates[0];
            verify_ac3_mutation_rejections(
                sft_obs_step1.as_ref().unwrap(),
                &init_master,
                &zero_moments,
                &zero_moments,
                1,
                &sft_job.optimizer,
                sft_u1.loss,
                None,
                None,
                None,
                sft_u1.grad_norm,
                sft_u1.clipped_grad_norm,
                &extract_expected(&fixture.expected_sft, "u1.grad"),
                &extract_expected(&fixture.expected_sft, "u1.m"),
                &extract_expected(&fixture.expected_sft, "u1.v"),
                &extract_expected(&fixture.expected_sft, "u1.master"),
                &tol,
                "mlx.glimmer.sft.ac3",
            );
            let grpo_g0 = &fixture.manifest.grpo.groups[0];
            verify_ac3_mutation_rejections(
                grpo_obs_step1.as_ref().unwrap(),
                &init_master,
                &zero_moments,
                &zero_moments,
                1,
                &grpo_job.optimizer,
                grpo_g0.total_loss.unwrap(),
                grpo_g0.policy_loss,
                grpo_g0.mean_kl,
                grpo_g0.clipped_fraction,
                grpo_g0.grad_norm.unwrap(),
                grpo_g0.clipped_grad_norm.unwrap(),
                &extract_expected(&fixture.expected_grpo, "g0.grad"),
                &extract_expected(&fixture.expected_grpo, "g0.m"),
                &extract_expected(&fixture.expected_grpo, "g0.v"),
                &extract_expected(&fixture.expected_grpo, "g0.master"),
                &tol,
                "mlx.glimmer.grpo.ac3",
            );

            // Live mutation 6: Deliberate shifted labels.
            let mut shifted_ds = sft_dataset.clone();
            for ex in &mut shifted_ds.examples {
                ex.token_ids.rotate_left(1);
            }
            let mut shifted_job = sft_job.clone();
            shifted_job.dataset_digest =
                shifted_ds.validate(Some(&template)).unwrap().dataset_digest;
            shifted_job.max_steps = 1;
            let shifted_plan = SupervisedJobPlan::build_authorized(
                &shifted_job,
                &shifted_ds,
                &audit_permission_authority(),
            )
            .unwrap();
            let shifted_peft_dir = tmp.path().join("sft-shifted-peft");
            let shifted_resume_dir = tmp.path().join("sft-shifted-resume");
            let shifted_grads: RefCell<BTreeMap<String, Vec<f32>>> = RefCell::new(BTreeMap::new());
            let shifted_rep = super::supervised::run_session_for_audit(
                &sft_session,
                &shifted_job,
                shifted_plan,
                &SupervisedJobOptions {
                    peft_output_dir: shifted_peft_dir.clone(),
                    resume_output_dir: shifted_resume_dir.clone(),
                    resume_from: None,
                    checkpoint_every_steps: 1,
                    export_dtype: SafetensorsDType::F32,
                    cancel: TrainingCancelFlag::new(),
                },
                &fixture.initial_adapter,
                &mut |_step, g| {
                    *shifted_grads.borrow_mut() = g.clone();
                },
            )
            .unwrap();
            let (_, shifted_rdir) =
                checkpoint_artifact_dirs(&shifted_peft_dir, &shifted_resume_dir, 1, 1).unwrap();
            let shifted_opt_bytes = fs::read(shifted_rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
            let shifted_decoded =
                decode_adamw_state_safetensors(&shifted_opt_bytes, &expected_shapes, Some(1))
                    .unwrap();
            let shifted_obs = ObservedUpdate {
                loss: shifted_rep.step_records[0].loss,
                policy_loss: None,
                mean_kl: None,
                clipped_fraction: None,
                grad_norm: shifted_rep.step_records[0].grad_norm,
                clipped_grad_norm: shifted_rep.step_records[0].clipped_grad_norm,
                grads: shifted_grads.into_inner(),
                m: shifted_decoded
                    .moments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.m.clone()))
                    .collect(),
                v: shifted_decoded
                    .moments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.v.clone()))
                    .collect(),
                master: shifted_decoded.master_params.clone().unwrap(),
            };
            let shifted_err = grade_observed_update(
                &shifted_obs,
                &init_master,
                &zero_moments,
                &zero_moments,
                1,
                &sft_job.optimizer,
                sft_u1.loss,
                None,
                None,
                None,
                sft_u1.grad_norm,
                sft_u1.clipped_grad_norm,
                &extract_expected(&fixture.expected_sft, "u1.grad"),
                &extract_expected(&fixture.expected_sft, "u1.m"),
                &extract_expected(&fixture.expected_sft, "u1.v"),
                &extract_expected(&fixture.expected_sft, "u1.master"),
                &tol,
                "mlx.glimmer.sft.shifted_labels",
            )
            .expect_err("deliberate shifted labels must fail audit grader");
            assert!(
                shifted_err.contains(".loss")
                    || shifted_err.contains(".grad_norm")
                    || shifted_err.contains(".grad."),
                "deliberate shifted labels should fail at .loss, .grad_norm, or .grad., got: {shifted_err}"
            );

            // Live mutation 7: Wrong LoRA scale (use_rslora = false).
            let mut bad_scale_job = sft_job.clone();
            bad_scale_job.max_steps = 1;
            bad_scale_job.lora.use_rslora = false;
            let bad_scale_session = TinyGlimmerSession::open(
                &fixture.tiny_dir,
                &bad_scale_job,
                &fixture,
                Some(false),
                false,
            );
            let bad_scale_plan = SupervisedJobPlan::build_authorized(
                &bad_scale_job,
                &sft_dataset,
                &audit_permission_authority(),
            )
            .unwrap();
            let bad_scale_peft_dir = tmp.path().join("sft-badscale-peft");
            let bad_scale_resume_dir = tmp.path().join("sft-badscale-resume");
            let bad_scale_grads: RefCell<BTreeMap<String, Vec<f32>>> =
                RefCell::new(BTreeMap::new());
            let bad_scale_rep = super::supervised::run_session_for_audit(
                &bad_scale_session,
                &bad_scale_job,
                bad_scale_plan,
                &SupervisedJobOptions {
                    peft_output_dir: bad_scale_peft_dir.clone(),
                    resume_output_dir: bad_scale_resume_dir.clone(),
                    resume_from: None,
                    checkpoint_every_steps: 1,
                    export_dtype: SafetensorsDType::F32,
                    cancel: TrainingCancelFlag::new(),
                },
                &fixture.initial_adapter,
                &mut |_step, g| {
                    *bad_scale_grads.borrow_mut() = g.clone();
                },
            )
            .unwrap();
            let (_, bad_scale_rdir) =
                checkpoint_artifact_dirs(&bad_scale_peft_dir, &bad_scale_resume_dir, 1, 1).unwrap();
            let bad_scale_opt_bytes =
                fs::read(bad_scale_rdir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
            let bad_scale_decoded =
                decode_adamw_state_safetensors(&bad_scale_opt_bytes, &expected_shapes, Some(1))
                    .unwrap();
            let bad_scale_obs = ObservedUpdate {
                loss: bad_scale_rep.step_records[0].loss,
                policy_loss: None,
                mean_kl: None,
                clipped_fraction: None,
                grad_norm: bad_scale_rep.step_records[0].grad_norm,
                clipped_grad_norm: bad_scale_rep.step_records[0].clipped_grad_norm,
                grads: bad_scale_grads.into_inner(),
                m: bad_scale_decoded
                    .moments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.m.clone()))
                    .collect(),
                v: bad_scale_decoded
                    .moments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.v.clone()))
                    .collect(),
                master: bad_scale_decoded.master_params.clone().unwrap(),
            };
            let bad_scale_err = grade_observed_update(
                &bad_scale_obs,
                &init_master,
                &zero_moments,
                &zero_moments,
                1,
                &sft_job.optimizer,
                sft_u1.loss,
                None,
                None,
                None,
                sft_u1.grad_norm,
                sft_u1.clipped_grad_norm,
                &extract_expected(&fixture.expected_sft, "u1.grad"),
                &extract_expected(&fixture.expected_sft, "u1.m"),
                &extract_expected(&fixture.expected_sft, "u1.v"),
                &extract_expected(&fixture.expected_sft, "u1.master"),
                &tol,
                "mlx.glimmer.sft.wrong_lora_scale",
            )
            .expect_err("wrong LoRA scale (use_rslora=false) must fail audit grader");
            assert!(
                bad_scale_err.contains(".loss")
                    || bad_scale_err.contains(".grad_norm")
                    || bad_scale_err.contains(".grad."),
                "wrong LoRA scale should fail at .loss, .grad_norm, or .grad., got: {bad_scale_err}"
            );
        }

        {
            use training_audit::qualification_evidence as qe;
            let obs = sft_obs_step1.as_ref().unwrap();
            let sft_u1 = &fixture.manifest.supervised.updates[0];
            let (cd_analytic, cd_finite) = first_cd_pair.unwrap();
            let (kl_obs, kl_exp) = kl_grad_diff_pair.unwrap();
            let ref_grads = extract_expected(&fixture.expected_sft, "u1.grad");
            let ref_m = extract_expected(&fixture.expected_sft, "u1.m");
            let ref_v = extract_expected(&fixture.expected_sft, "u1.v");
            let ref_master = extract_expected(&fixture.expected_sft, "u1.master");
            let actual_dev = match mlx_rs::Stream::task_local_or_default()
                .get_device()
                .and_then(|d| d.get_type())
            {
                Ok(mlx_rs::DeviceType::Gpu) => "mlx-metal",
                Ok(mlx_rs::DeviceType::Cpu) => "mlx-cpu",
                Err(_) => "mlx-unknown",
            };
            let meta = qe::ProofBindingMeta {
                family: "glimmer",
                backend: "mlx",
                objective: "numerical",
                package: "mlx-llm",
                target: "mlx_llm",
                fqn: "models::qwen35::training::glimmer::tests::mlx_glimmer_tiny_independent_two_step_audit_proof",
                actual_device: actual_dev,
                cargo_features: qe::default_cargo_features(),
            };
            let half = qe::NumericalHalfParams {
                step: 1,
                obs_loss_terms: BTreeMap::from([("total_loss".to_string(), obs.loss)]),
                ref_loss_terms: BTreeMap::from([("total_loss".to_string(), sft_u1.loss)]),
                obs_gradients: &obs.grads,
                ref_gradients: &ref_grads,
                obs_m: &obs.m,
                ref_m: &ref_m,
                obs_v: &obs.v,
                ref_v: &ref_v,
                prev_master: &init_master,
                obs_master: &obs.master,
                ref_master: &ref_master,
                central_diff_analytic: cd_analytic,
                central_diff_finite: cd_finite,
                kl_grad_diff_observed: &kl_obs,
                kl_grad_diff_expected: &kl_exp,
            };
            let manifest_bytes = std::fs::read(fixture.dir.join("manifest.json")).unwrap();
            training_audit::emit_numerical_qualification_evidence_if_requested(
                &meta,
                "fp32",
                &[
                    qe::LoadedFileRecord::from_path(
                        "config",
                        &fixture.tiny_dir.join("config.json"),
                    ),
                    qe::LoadedFileRecord::from_path(
                        "base_weights",
                        &fixture.tiny_dir.join("model.safetensors"),
                    ),
                ],
                &[qe::ReplayInputFile {
                    name: "audit_manifest".to_string(),
                    relpath: "audit/manifest.json".to_string(),
                    bytes: manifest_bytes,
                }],
                &half,
                &[
                    ("sign_flip", 1.0, 0.12),
                    ("dropped_kl", 1.0, 0.08),
                    ("shifted_labels", 1.0, 0.12),
                    ("wrong_lora_scale", 1.0, 0.12),
                ],
            );
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::glimmer::tests::mlx_glimmer_tiny_independent_two_step_audit_proof"
        );
    }
}
