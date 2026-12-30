//! The public job boundary owns admission, committed progress and release of
//! device resources. The differentiable Trainer is never exposed to callers.
use super::super::{Ffn, GateUp, Projection, QkvWeights, TokenEmbedding};
use super::*;
use sha2::{Digest, Sha256};

/// Execute an authorized native masked supervised LoRA job. Intermediate and
/// final exports obey the shared checkpoint cadence and committed resume rules.
pub fn supervised_job(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    authority: &TrustedRolloutPermissionAuthority,
    options: &SupervisedJobOptions,
    available_bytes: u64,
) -> core_llm::Result<SupervisedJobReport> {
    g::qualification::require_training(core_llm::DecodeBackend::CandleCuda)?;
    run_supervised_job(
        dir,
        job,
        dataset,
        authority,
        options,
        available_bytes,
        |_| {},
    )
}

/// Obtain fresh current-policy authorized groups before allocating a trainer,
/// then perform at most one committed GRPO update. Call again from the returned
/// committed resume after sampling on the new serving policy. The group cap
/// bounds flat attempts. No model is retained when this function returns.
pub fn grpo_update(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    available_bytes: u64,
    max_groups: u32,
    next_group: impl FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> core_llm::Result<Option<RolloutInterchangeBundle>>,
) -> core_llm::Result<GlimmerGrpoUpdateReport> {
    g::qualification::require_training(core_llm::DecodeBackend::CandleCuda)?;
    run_grpo_update(dir, job, options, available_bytes, max_groups, next_group)
}

// Private entry points are shared with the dedicated ignored native proof.
// There is no public proof-feature admission shortcut.
pub(super) fn run_supervised_job(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    authority: &TrustedRolloutPermissionAuthority,
    options: &SupervisedJobOptions,
    available_bytes: u64,
    mut before_step: impl FnMut(&mut Trainer),
) -> core_llm::Result<SupervisedJobReport> {
    options.validate()?;
    job.validate()?;
    let mut last = options
        .resume_from
        .as_ref()
        .map(|src| resume_receipts(job, src))
        .transpose()?;
    let mut trainer = Trainer::supervised(
        dir,
        job,
        dataset,
        authority,
        options.cancel.clone(),
        options.resume_from.as_ref(),
        available_bytes,
    )
    .map_err(|error| job_error(error, job.max_seq_len))?;
    let outcome = (|| {
        let before = frozen_digest(&trainer).map_err(to_core)?;
        let mut step_records = Vec::new();
        let mut cancelled = false;
        while trainer.optimizer.step_count() < job.max_steps {
            if options.cancel.is_cancelled() {
                cancelled = true;
                break;
            }
            let next_step = trainer.optimizer.step_count() + 1;
            let due = next_step == job.max_steps
                || (options.checkpoint_every_steps > 0
                    && next_step.is_multiple_of(options.checkpoint_every_steps));
            let checkpoint = if due {
                let pair = checkpoint_artifact_dirs(
                    &options.peft_output_dir,
                    &options.resume_output_dir,
                    next_step,
                    job.max_steps,
                )?;
                ensure_new_checkpoint_dirs(&pair.0, &pair.1)?;
                Some(pair)
            } else {
                None
            };
            before_step(&mut trainer);
            let previous_tokens = trainer.metrics.as_ref().map_or(0, |m| m.tokens_processed);
            let result = trainer.supervised_step().map_err(to_core);
            let metrics = match result {
                Ok(metrics) => metrics,
                Err(core_llm::Error::Canceled) => {
                    cancelled = true;
                    break;
                }
                Err(error) => return Err(error),
            };
            let step = trainer.optimizer.step_count();
            step_records.push(SupervisedStepRecord {
                step,
                loss: metrics.loss,
                grad_norm: metrics.grad_norm,
                clipped_grad_norm: trainer.last_clipped_grad_norm,
                tokens: metrics.tokens_processed - previous_tokens,
                rng_draw_counter: trainer.progress.rng.draw_counter(),
            });
            if let Some((peft, resume)) = checkpoint {
                match trainer
                    .commit(&peft, &resume, options.export_dtype)
                    .map_err(to_core)
                {
                    Ok(receipts) => last = Some(receipts),
                    Err(core_llm::Error::Canceled) => {
                        cancelled = true;
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        let after = unchanged(&trainer, &before)?;
        let peak_memory_bytes = shared::CudaMemorySnapshot::query(&trainer.model.device)
            .map_err(to_core)?
            .map(|s| s.pool_high_water_bytes.unwrap_or(s.driver_used_bytes));
        let last_step = last.as_ref().map_or(0, |(_, receipt)| receipt.step);
        let status = if cancelled {
            let cancelled_resume_dir = last
                .as_ref()
                .map(|(peft, receipt)| {
                    cancelled_marker(job, &options.resume_output_dir, peft, receipt)
                })
                .transpose()?;
            SupervisedJobStatus::Cancelled {
                last_committed_step: last_step,
                cancelled_resume_dir,
            }
        } else {
            if last_step != job.max_steps {
                return Err(to_core(invalid(
                    "Glimmer supervised job lacks its final committed checkpoint",
                )));
            }
            SupervisedJobStatus::Completed
        };
        let (peft_receipt, resume_receipt) =
            last.map_or((None, None), |(peft, resume)| (Some(peft), Some(resume)));
        Ok(SupervisedJobReport {
            status,
            job_identity_digest: job.identity_digest()?,
            steps_completed: trainer.optimizer.step_count(),
            optimizer_steps_completed: trainer.optimizer.step_count(),
            tokens_processed: trainer.metrics.as_ref().map_or(0, |m| m.tokens_processed),
            step_records,
            frozen_base_digest_before: before,
            frozen_base_digest_after: after,
            peft_receipt,
            resume_receipt,
            memory_estimate_device_bytes: trainer.memory_estimate_device_bytes,
            peak_memory_bytes,
        })
    })();
    released(trainer, outcome)
}

pub(super) fn run_grpo_update(
    dir: &Path,
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    available_bytes: u64,
    max_groups: u32,
    next_group: impl FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> core_llm::Result<Option<RolloutInterchangeBundle>>,
) -> core_llm::Result<GlimmerGrpoUpdateReport> {
    // No base weights are loaded during external draws. The local authority
    // and the exact committed resume gates are checked before consuming them.
    options.validate()?;
    validate_grpo_job_spec(job)?;
    let targets = resolve(job).map_err(to_core)?;
    if max_groups == 0 {
        return Err(to_core(invalid(
            "Glimmer GRPO requires a positive group cap",
        )));
    }
    if !options.cancel.is_cancelled() {
        ensure_new_checkpoint_dirs(&options.peft_output_dir, &options.resume_output_dir)?;
        let spec = training_spec(dir, &options.cancel);
        let _guard = core_llm::install_load_cancel(spec.cancel.clone());
        match admit_training(dir, &spec, job, &targets, available_bytes)
            .map_err(|error| job_error(error, job.max_seq_len))
        {
            Ok(_) => {}
            Err(core_llm::Error::Canceled) => options.cancel.cancel(),
            Err(error) => return Err(error),
        }
    }
    let mut stage = stage_glimmer_grpo_update(job, options, max_groups, next_group)?;
    let mut report = GlimmerGrpoUpdateReport {
        status: if stage.is_cancelled() {
            GlimmerGrpoUpdateStatus::Cancelled
        } else {
            GlimmerGrpoUpdateStatus::NoEligibleGroups
        },
        job_identity_digest: job.identity_digest()?,
        last_committed_step: stage.prior_step(),
        groups_drawn: stage.groups_drawn(),
        flat_groups: stage.flat_groups(),
        commit: None,
    };
    if options.cancel.is_cancelled() {
        report.status = GlimmerGrpoUpdateStatus::Cancelled;
        return Ok(report);
    }
    if !stage.has_eligible_group() {
        return Ok(report);
    }
    let mut trainer = match Trainer::grpo(dir, job, options, available_bytes)
        .map_err(|error| job_error(error, job.max_seq_len))
    {
        Ok(trainer) => trainer,
        Err(core_llm::Error::Canceled) => {
            report.status = GlimmerGrpoUpdateStatus::Cancelled;
            return Ok(report);
        }
        Err(error) => return Err(error),
    };
    let outcome = (|| {
        let before = frozen_digest(&trainer).map_err(to_core)?;
        while !stage.is_empty() {
            let step = trainer
                .grpo_step(|policy, rng, ordinal| {
                    stage
                        .next(policy, rng, ordinal)
                        .map_err(source_error)?
                        .ok_or_else(|| invalid("missing Glimmer staged rollout"))
                })
                .map_err(to_core);
            match step {
                Err(core_llm::Error::Canceled) => {
                    report.status = GlimmerGrpoUpdateStatus::Cancelled;
                    return Ok(report);
                }
                Err(error) => return Err(error),
                Ok(update) if update.is_some() != stage.is_empty() => {
                    return Err(to_core(invalid(
                        "Glimmer staged rollout eligibility changed",
                    )))
                }
                Ok(_) => {}
            }
        }
        let after = unchanged(&trainer, &before)?;
        let step = trainer.optimizer.step_count();
        if step != report.last_committed_step + 1 {
            return Err(to_core(invalid(
                "Glimmer stage did not produce exactly one update",
            )));
        }
        let metrics = trainer
            .metrics
            .clone()
            .ok_or_else(|| to_core(invalid("missing Glimmer stage metrics")))?;
        // Match the existing per-step bridge options: each invocation owns a
        // new, disjoint pair of directories even before the final job step.
        let receipts = trainer
            .commit(
                &options.peft_output_dir,
                &options.resume_output_dir,
                options.export_dtype,
            )
            .map_err(to_core);
        let (peft, resume) = match receipts {
            Ok(receipts) => receipts,
            Err(core_llm::Error::Canceled) => {
                report.status = GlimmerGrpoUpdateStatus::Cancelled;
                return Ok(report);
            }
            Err(error) => return Err(error),
        };
        report.last_committed_step = step;
        report.status = GlimmerGrpoUpdateStatus::Committed;
        report.commit = Some(GlimmerGrpoCommit {
            peft,
            resume,
            metrics,
            policy: trainer.progress.policy.clone(),
            rng: trainer.progress.rng.state(),
            frozen_base_digest_before: before,
            frozen_base_digest_after: after,
            numerical_guard_activations: trainer.last_numerical_guard_activations,
        });
        Ok(report)
    })();
    released(trainer, outcome)
}

fn resume_receipts(
    job: &NativeTrainingJobSpec,
    src: &ResumeSource,
) -> core_llm::Result<(PeftExportReceipt, CommittedResumeReceipt)> {
    let bundle = read_and_validate_resume(&src.resume_dir, job)?;
    let peft = verify_resume_peft_binding(&src.peft_dir, &bundle)?;
    let resume = CommittedResumeReceipt {
        resume_dir: bundle.resume_dir,
        checkpoint_digest: bundle.manifest.checkpoint_digest,
        job_identity_digest: bundle.state.job_identity_digest,
        adapter_digest: bundle.state.adapter_digest,
        step: bundle.state.step,
        optimizer_step: bundle.state.optimizer_step,
    };
    Ok((peft, resume))
}

fn cancelled_marker(
    job: &NativeTrainingJobSpec,
    output: &Path,
    peft: &PeftExportReceipt,
    receipt: &CommittedResumeReceipt,
) -> core_llm::Result<std::path::PathBuf> {
    let saved = read_and_validate_resume(&receipt.resume_dir, job)?;
    if saved.manifest.checkpoint_digest != receipt.checkpoint_digest
        || verify_resume_peft_binding(&peft.peft_dir, &saved)? != *peft
    {
        return Err(to_core(invalid(
            "Glimmer committed checkpoint changed before cancellation",
        )));
    }
    let entry = &saved.manifest.files[RESUME_OPTIMIZER_FILENAME];
    let optimizer = checkpoint::read_sealed(
        &saved.resume_dir.join(RESUME_OPTIMIZER_FILENAME),
        entry.size_bytes,
        &entry.sha256,
    )
    .map_err(to_core)?;
    let input = ResumeWriteInput {
        step: saved.state.step,
        optimizer_step: saved.state.optimizer_step,
        policy_state: saved.policy_state,
        rng_state: saved.state.rng_state,
        metrics: saved.state.metrics,
        optimizer_state_safetensors: optimizer,
    };
    Ok(write_cancelled_resume_unique(output, receipt.step, job, peft, &input)?.resume_dir)
}

fn released<T>(trainer: Trainer, result: core_llm::Result<T>) -> core_llm::Result<T> {
    let device = trainer.model.device.clone();
    let before = crate::provider::sync_device(&device).map_err(|e| to_core(Failure::from(e)));
    drop(trainer);
    shared::trim_cuda_mem_pool(&device);
    let after = crate::provider::sync_device(&device).map_err(|e| to_core(Failure::from(e)));
    result.and_then(|value| before.and(after).map(|_| value))
}

fn unchanged(trainer: &Trainer, before: &str) -> core_llm::Result<String> {
    let after = frozen_digest(trainer).map_err(to_core)?;
    if after != before {
        return Err(to_core(invalid(
            "Glimmer frozen tensors changed during native training",
        )));
    }
    Ok(after)
}

// Same bounded head/tail audit as the numerical proof, covering embedding,
// LM head, every layer's norms, and all eight frozen projections. The base
// seal also checks the original source each time.
pub(super) fn frozen_digest(trainer: &Trainer) -> Result<String> {
    if let Some(base) = &trainer.base {
        base.ensure_unchanged().map_err(source_error)?;
    }
    let mut hash = Sha256::new();
    let mut add = |tensor: &Tensor| shared::hash_tensor_bytes(&mut hash, tensor, Some(4096));
    let weight = |projection: &Projection| match projection {
        Projection::Dense(linear) => Ok(linear.weight().clone()),
        _ => Err(invalid("expected dense frozen Glimmer weight")),
    };
    let TokenEmbedding::Dense(embed) = &trainer.model.embed_tokens else {
        return Err(invalid("expected frozen Glimmer embedding"));
    };
    add(embed)?;
    add(trainer
        .model
        .norm
        .as_ref()
        .ok_or_else(|| invalid("missing Glimmer norm"))?)?;
    add(&weight(
        &trainer
            .model
            .lm_head
            .as_ref()
            .ok_or_else(|| invalid("missing Glimmer head"))?
            .projection,
    )?)?;
    for layer in trainer
        .model
        .stack
        .resident_layers()
        .ok_or_else(|| invalid("expected resident Glimmer layers"))?
    {
        add(&layer.input_ln)?;
        add(&layer.post_ln)?;
        add(layer
            .pre_ff_ln
            .as_ref()
            .ok_or_else(|| invalid("missing Glimmer FFN norm"))?)?;
        add(layer
            .post_ff_ln
            .as_ref()
            .ok_or_else(|| invalid("missing Glimmer FFN norm"))?)?;
        let (Attention::Gqa(attention), Ffn::Dense(mlp)) = (&layer.attn, &layer.ffn) else {
            return Err(invalid("expected dense Glimmer attention and FFN"));
        };
        match &attention.qkv {
            QkvWeights::Separate(query, Some(kv)) => {
                add(&weight(query)?)?;
                add(&weight(kv.key())?)?;
                add(&weight(
                    kv.value().ok_or_else(|| invalid("missing Glimmer value"))?,
                )?)?;
            }
            QkvWeights::Fused(projection) => add(&weight(projection)?)?,
            _ => return Err(invalid("missing Glimmer K/V")),
        }
        add(&weight(attention.glimmer_gate.as_ref().ok_or_else(
            || invalid("missing Glimmer attention gate"),
        )?)?)?;
        add(&weight(&attention.o)?)?;
        match &mlp.gate_up {
            GateUp::Separate(gate, up) => {
                add(&weight(gate)?)?;
                add(&weight(up)?)?;
            }
            GateUp::Fused(projection) => add(&weight(projection)?)?,
        }
        add(&weight(&mlp.down)?)?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_grpo_refuses_packed_source_before_device_or_draw() {
        let job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        let geometry: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/geometry.json"
        ))
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("config.json"),
            geometry["publisher"]["int4"]["config"].to_string(),
        )
        .unwrap();
        let options = GrpoJobOptions {
            permission_authority: TrustedRolloutPermissionAuthority::new(|_, _| Ok(None)),
            peft_output_dir: root.path().join("unused-peft"),
            resume_output_dir: root.path().join("unused-resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "base".into(),
        };
        let error = run_grpo_update(root.path(), &job, &options, u64::MAX, 1, |_, _, _| {
            panic!("non-BF16 source must not reach a draw")
        })
        .unwrap_err();
        assert!(
            matches!(&error, core_llm::Error::Unsupported(reason) if reason.contains("invalid Glimmer Bf16 for Int4")),
            "{error}"
        );
        std::fs::create_dir(&options.resume_output_dir).unwrap();
        let error = run_grpo_update(root.path(), &job, &options, u64::MAX, 1, |_, _, _| {
            panic!("an occupied checkpoint destination must not reach a draw")
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("refusing to overwrite"),
            "{error}"
        );
        assert!(!options.peft_output_dir.exists());
    }

    #[test]
    fn native_glimmer_public_jobs_validate_before_loading_or_drawing() {
        let mut job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/supervised_job.json"
        ))
        .unwrap();
        let dataset: SupervisedDatasetBundle = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/supervised.json"
        ))
        .unwrap();
        let authority = TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
        let options = SupervisedJobOptions {
            peft_output_dir: "unused-peft".into(),
            resume_output_dir: "unused-resume".into(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        };
        let absent = Path::new("unused-glimmer-weights");
        job.max_steps = 0;
        assert!(matches!(
            run_supervised_job(absent, &job, &dataset, &authority, &options, 0, |_| panic!(
                "training not admitted"
            )),
            Err(core_llm::Error::InvalidRequest(_))
        ));
        if g::qualification::require_training(core_llm::DecodeBackend::CandleCuda).is_err() {
            assert!(matches!(
                supervised_job(absent, &job, &dataset, &authority, &options, 0),
                Err(core_llm::Error::Unsupported(_))
            ));
        }
        let mut job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        let options = GrpoJobOptions {
            permission_authority: authority,
            peft_output_dir: "unused-peft".into(),
            resume_output_dir: "unused-resume".into(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
            initial_policy_version: "base".into(),
        };
        job.max_steps = 0;
        assert!(matches!(
            run_grpo_update(absent, &job, &options, 0, 1, |_, _, _| panic!(
                "draw not admitted"
            )),
            Err(core_llm::Error::InvalidRequest(_))
        ));
        if g::qualification::require_training(core_llm::DecodeBackend::CandleCuda).is_err() {
            assert!(matches!(
                grpo_update(absent, &job, &options, 0, 1, |_, _, _| panic!(
                    "draw not admitted"
                )),
                Err(core_llm::Error::Unsupported(_))
            ));
        }
    }
}
