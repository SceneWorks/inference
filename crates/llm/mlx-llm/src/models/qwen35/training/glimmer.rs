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
}
