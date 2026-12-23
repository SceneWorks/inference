//! Manual, device-attested qualification of the real frozen BF16 training path.
//! The arithmetic fixture grants no permission to consume a live rollout.
use super::*;
use core_llm::training::{
    decode_adamw_state_safetensors, read_and_validate_resume, verify_resume_peft_binding,
    GrpoJobStatus, ResumeSource, SupervisedJobStatus, RESUME_OPTIMIZER_FILENAME,
};
use core_llm::{LlmAdapterSpec, LoadSpec, Message, Sampling, Speculative, TextLlm, TextLlmRequest};
use std::collections::BTreeMap;
use std::fs;

#[path = "../../../../../../../test-support/glimmer_training.rs"]
mod shared;

type Rows = BTreeMap<String, Vec<f32>>;
type ProofResult<T> = Result<T, QwenTrainingError>;

fn metal() {
    let kind = mlx_rs::Stream::task_local_or_default()
        .get_device()
        .and_then(|device| device.get_type())
        .unwrap();
    assert!(
        matches!(kind, mlx_rs::DeviceType::Gpu),
        "proof requires selected MLX Metal stream"
    );
}

fn release(available: u64) {
    use crate::primitives::weights::{footprint, MATERIALIZE_PACE_SLACK_BYTES};
    mlx_rs::memory::clear_cache();
    MlxExecPolicy::new().synchronize().unwrap();
    mlx_rs::memory::clear_cache();
    metal();
    let peak = mlx_rs::memory::get_peak_memory() as u64;
    let active = mlx_rs::memory::get_active_memory() as u64;
    println!("MLX training peak={peak} active_after_release={active} budget={available}");
    assert!(peak > 0 && peak <= available);
    // No decoder or trainer can overlap the next sampler process.
    assert!(active <= MATERIALIZE_PACE_SLACK_BYTES);
    // Driver releases can lag MLX buffer disposal. Require the process to
    // fit the existing non-model reserve before allowing another draw.
    let limit = *POST_DROP_LIMIT.get().unwrap();
    footprint::wait_until_at_most(&mut footprint::current, limit);
    let current = footprint::current();
    println!("MLX post-drop process footprint={current} limit={limit}");
    assert!(current > 0 && current <= limit);
}

fn primals(session: &Session, initial: &Rows) -> QwenLoraParams {
    let mut params = QwenLoraParams::new();
    for entry in session.targets.entries() {
        for (key, shape) in [
            (&entry.lora_a_key, entry.lora_a_shape()),
            (&entry.lora_b_key, entry.lora_b_shape()),
        ] {
            let values = &initial[key.as_ref()];
            assert_eq!(values.len(), (shape[0] * shape[1]) as usize);
            assert!(values.iter().all(|x| x.is_finite()) && values.iter().any(|x| *x != 0.));
            assert!(params
                .insert(key.clone(), Array::from_slice(values, &shape))
                .is_none());
        }
    }
    assert_eq!((params.len(), initial.len()), (16, 16));
    session.targets.validate_params(&params).unwrap();
    params
}

fn optimizer_rows(
    session: &Session,
    job: &NativeTrainingJobSpec,
    mut params: QwenLoraParams,
    grads: QwenLoraParams,
    name: &str,
    rows: &mut Rows,
) -> ProofResult<()> {
    let plan = &session.targets;
    let mut opt = MlxAdamW::new(plan, job.optimizer.clone())?;
    let outcome = opt.apply_step(plan, &mut params, &grads)?;
    assert_eq!(outcome.optimizer_step, 1);
    assert!(outcome.grad_norm > outcome.clipped_grad_norm);
    rows.insert(format!("{name}.norm"), vec![outcome.grad_norm as f32]);
    rows.insert(
        format!("{name}.clip_scale"),
        vec![(outcome.clipped_grad_norm / outcome.grad_norm) as f32],
    );
    let bytes = opt.to_safetensors_bytes_with_master_params(plan, &params)?;
    let shapes = params
        .iter()
        .map(|(key, p)| {
            (
                key.to_string(),
                p.shape().iter().map(|n| *n as usize).collect(),
            )
        })
        .collect();
    let state = decode_adamw_state_safetensors(&bytes, &shapes, Some(1))?;
    let master = state.master_params.unwrap();
    for (key, grad) in grads {
        assert_eq!(grad.dtype(), Dtype::Float32);
        let moments = &state.moments[key.as_ref()];
        let weight = &master[key.as_ref()];
        assert_eq!(&to_f32_host(&params[&key])?, weight);
        rows.insert(format!("{name}.gradient.{key}"), to_f32_host(&grad)?);
        rows.insert(format!("{name}.m.{key}"), moments.m.clone());
        rows.insert(format!("{name}.v.{key}"), moments.v.clone());
        rows.insert(format!("{name}.updated.{key}"), weight.clone());
    }
    Ok(())
}

fn supervised_rows(
    session: &Session,
    inputs: &shared::Inputs,
    probe: &shared::Probe,
    rows: &mut Rows,
) -> ProofResult<()> {
    let params = primals(session, &probe.initial);
    let plan = SupervisedJobPlan::build_authorized(&probe.sft, &inputs.data, &inputs.authority)?;
    let [example] = plan.sequences.as_slice() else {
        panic!("one disposable supervised sequence required")
    };
    let batch = supervised::sequence_to_mlx_batch(example)?;
    assert_eq!(batch.loss_mask[0], [vec![0.; 154], vec![1.; 15]].concat());
    let valid = batch.validate(g::VOCAB_SIZE, session.max_seq_len)?;
    let mut tape = session.stash(&batch.input_ids[0], Some(&params))?;
    let h = tape.saved.pop().unwrap();
    // Preserve the exact classifier GEMM shape from the masked CE tail.
    let chunk = session.tail_chunk_tokens() as i32;
    let start = 154 / chunk * chunk;
    let selected = session
        .logits(&h.try_index((.., start..169, ..))?)?
        .try_index((.., 154 - start.., ..))?;
    assert_eq!(selected.shape(), [1, 15, g::VOCAB_SIZE as i32]);
    rows.insert("sft.logits".into(), to_f32_host(&selected)?);
    let (loss, cotangent) = session.tail_loss_and_vjp(&h, &valid)?;
    rows.insert("sft.loss".into(), vec![loss]);
    let grads = session.backward(tape, &params, cotangent)?;
    optimizer_rows(session, &probe.sft, params, grads, "sft", rows)
}

/// The four one-token turns share one prefix. As in the oracle, add the
/// differentiable losses before taking the BF16 cotangent of the shared row.
fn group_rows(session: &Session, probe: &shared::Probe, rows: &mut Rows) -> ProofResult<()> {
    let job = &probe.grpo;
    let cfg = job.grpo.as_ref().unwrap();
    let params = primals(session, &probe.initial);
    let ids: Vec<_> = probe
        .prompt
        .iter()
        .map(|&token| i32::try_from(token).unwrap())
        .collect();
    let n = ids.len() as i32;
    let last = |hidden: &Array| -> MlxResult<Array> { hidden.try_index((.., n - 1..n, ..)) };
    let base = session.stash(&ids, None)?;
    let frozen = session.logits(&last(&base.saved[0])?)?;
    rows.insert("grpo.base".into(), to_f32_host(&frozen)?);
    let mut tape = session.stash(&ids, Some(&params))?;
    let h = last(&tape.saved.pop().unwrap())?;
    let current = session.logits(&h)?;
    rows.insert("grpo.logits".into(), to_f32_host(&current)?);
    let mut actions = vec![];
    for &sampled in &probe.sampled {
        let action = Array::from_slice(&[sampled as i32], &[1, 1]);
        let support = |logits: &Array| {
            MlxGrpoFilteredSupport::from_logits_and_support(logits, &[sampled], &probe.support)
        };
        let frozen_support = support(&frozen)?.expect("filtered frozen support");
        let inv_temp = Array::from_f32(1. / grpo_logprob_temperature(&probe.support) as f32);
        let reference = mlx_processed_selected_logprobs(
            &multiply(&frozen.as_dtype(Dtype::Float32)?, &inv_temp)?,
            &action,
            Some(&frozen_support),
        )?;
        rows.entry("grpo.reference".into())
            .or_default()
            .extend(to_f32_host(&reference)?);
        actions.push((
            action,
            support(&current)?.expect("filtered current support"),
            reference,
        ));
    }
    assert_eq!(actions.len(), 4);
    let fields = ["logprob", "ratio", "clamped", "surrogate", "kl"];
    let mut seeds = vec![Array::from_f32(0.); 1 + fields.len() * actions.len()];
    seeds[0] = Array::from_f32(1.);
    let (outputs, cotangents) = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            let logits = session.logits(&xs[0]).map_err(mlx_err)?;
            let mut out = vec![Array::from_f32(0.)];
            for (i, (action, filter, reference)) in actions.iter().enumerate() {
                let result = mlx_grpo_surrogate_and_kl_loss_tensors(
                    &logits,
                    action,
                    &Array::from_slice(&[probe.behavior[i]], &[1, 1]),
                    Some(reference),
                    &Array::from_slice(&[1f32], &[1, 1]),
                    &probe.support,
                    Some(filter),
                    probe.advantages[i] as f32,
                    cfg.clip_eps_low as f32,
                    cfg.clip_eps_high as f32,
                    cfg.kl_beta as f32,
                    actions.len() as f32,
                )
                .map_err(mlx_err)?;
                out[0] = add(&out[0], &result.total_loss)?;
                let (lp, ratio, clamped) = result.probe;
                out.extend([
                    lp.reshape(&[])?,
                    ratio.reshape(&[])?,
                    clamped.reshape(&[])?,
                    negative(&result.policy_loss_sum)?,
                    result.kl_sum,
                ]);
            }
            Ok(out)
        },
        &[h],
        &seeds,
    )?;
    MlxExecPolicy::new()
        .materialize_all(outputs.iter().chain(cotangents.iter()))
        .map_err(Error::from)?;
    rows.insert("grpo.loss".into(), vec![outputs[0].item::<f32>()]);
    for action in outputs[1..].chunks_exact(fields.len()) {
        for (field, output) in fields.iter().zip(action) {
            rows.entry(format!("grpo.{field}"))
                .or_default()
                .push(output.item::<f32>());
        }
    }
    let zero = zeros_dtype(&[1, n - 1, g::HIDDEN_SIZE as i32], cotangents[0].dtype())?;
    let cotangent = concatenate_axis(&[&zero, &cotangents[0]], 1)?;
    let grads = session.backward(tape, &params, cotangent)?;
    optimizer_rows(session, job, params, grads, "grpo", rows)
}

fn numerical(inputs: &shared::Inputs) -> ProofResult<()> {
    let probe = inputs.numerical();
    for job in [&probe.sft, &probe.grpo] {
        admit(estimate_training_memory(job, inputs.available_bytes)?)?;
    }
    assert_eq!(probe.sft.lora, probe.grpo.lora);
    let session = Session::open(&inputs.root, &probe.sft, &TrainingCancelFlag::new())?;
    let before = session.digest()?;
    let mut rows = Rows::new();
    with_op_mode(OpMode::Composable, || -> ProofResult<()> {
        supervised_rows(&session, inputs, &probe, &mut rows)?;
        assert_eq!(before, session.digest()?);
        group_rows(&session, &probe, &mut rows)
    })?;
    assert_eq!(before, session.digest()?);
    println!("Glimmer numerical immutable BF16 {before}");
    inputs.write_numerical(rows);
    Ok(())
}

fn check_committed(
    job: &NativeTrainingJobSpec,
    peft: &PeftExportReceipt,
    receipt: &core_llm::training::CommittedResumeReceipt,
) -> String {
    use core_llm::training::{read_and_validate_resume_with_pins, sha256_bytes_hex};
    assert_eq!(peft.adapter_digest, receipt.adapter_digest);
    let committed = read_and_validate_resume_with_pins(
        &receipt.resume_dir,
        job,
        Some(&receipt.checkpoint_digest),
        Some(&receipt.adapter_digest),
    )
    .unwrap();
    assert_eq!(committed.state.step, receipt.step);
    assert_eq!(committed.state.optimizer_step, receipt.step);
    assert_eq!(
        committed.state.rng_state.step_cursor,
        u64::from(receipt.step)
    );
    assert_eq!(committed.state.rng_state.seed, job.seed);
    assert_eq!(
        &verify_resume_peft_binding(&peft.peft_dir, &committed).unwrap(),
        peft
    );
    let bytes = fs::read(receipt.resume_dir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
    assert_eq!(
        sha256_bytes_hex(&bytes),
        committed.manifest.files[RESUME_OPTIMIZER_FILENAME].sha256
    );
    let targets = validated_targets(job).unwrap();
    let shapes = targets
        .iter()
        .flat_map(|t| {
            [
                (t.lora_a_key.clone(), vec![t.packed_rank, t.in_features]),
                (t.lora_b_key.clone(), vec![t.out_features, t.packed_rank]),
            ]
        })
        .collect();
    let state = decode_adamw_state_safetensors(&bytes, &shapes, Some(receipt.step)).unwrap();
    let master = state.master_params.unwrap();
    // B is initialized to zero, so a changed B and nonzero moments are
    // independent evidence of a real update even for the first step.
    for t in targets {
        let b = &t.lora_b_key;
        assert!(master[b].iter().any(|&x| x != 0.));
        assert!(state.moments[b].m.iter().any(|&x| x != 0.));
        assert!(state.moments[b].v.iter().any(|&x| x > 0.));
    }
    committed.state.policy_version
}

fn serve(root: &Path, job: &NativeTrainingJobSpec, peft: &PeftExportReceipt, version: &str) {
    let adapter = LlmAdapterSpec::from_source(peft.peft_dir.to_string_lossy())
        .with_expected_digest(&peft.adapter_digest)
        .with_expected_base_model(&job.base.repo_id)
        .with_expected_base_config_sha256(&job.base.config_sha256);
    let mut load = LoadSpec::dense(root.to_string_lossy())
        .with_adapter_spec(adapter)
        .with_layer_residency(core_llm::LayerResidency::Sequential)
        .with_offload_policy(core_llm::OffloadPolicy::Sequential);
    load.prefix_cache_bytes = Some(1 << 30);
    let provider = crate::LlamaProvider::load(&load).unwrap();
    assert_eq!(
        provider.adapter_identity().unwrap().adapter_digest,
        peft.adapter_digest
    );
    assert_eq!(provider.vision_encoder_loaded(), Some(false));
    let stream = provider.stream_observation().unwrap();
    let mut request = TextLlmRequest::new(vec![Message::user("Return the integer 42.")], 4);
    request.capture_policy_trace = true;
    request.policy_trace_context = Some(core_llm::PolicyTraceContext {
        template: Some(job.template.clone()),
        policy_version: Some(version.to_owned()),
        ..Default::default()
    });
    request.speculative = Some(Speculative::Off);
    request.sampling = Sampling::greedy();
    request.seed = Some(job.seed);
    let response = provider.generate(&request, &mut |_| {}).unwrap();
    let trace = response.policy_trace.unwrap();
    let policy = trace.policy_identity.as_ref().unwrap();
    assert_eq!(policy.adapter_digest.as_ref(), Some(&peft.adapter_digest));
    assert_eq!(policy.policy_version, version);
    assert_eq!(policy.base_family, job.base.family);
    assert_eq!(policy.base_model_repo, job.base.repo_id);
    assert_eq!(policy.base_model_revision, job.base.revision);
    assert_eq!(policy.base_config_sha256, job.base.config_sha256);
    assert_eq!(policy.template, job.template);
    assert!(!trace.sampled_token_ids.is_empty());
    assert_eq!(
        trace.sampled_token_ids.len(),
        response.usage.generated_tokens as usize
    );
    assert!(stream.passes() > 0);
    assert_eq!(
        stream.layers_materialized(),
        stream.passes() * g::NUM_LAYERS
    );
    assert_eq!(stream.layers_materialized(), stream.view_drains());
    provider.glimmer_base().unwrap().ensure_unchanged().unwrap();
    println!(
        "MLX served {} on {} staged passes",
        peft.adapter_digest,
        stream.passes()
    );
}

fn sft_options(root: &Path, name: &str) -> SupervisedJobOptions {
    let target = root.join(name);
    SupervisedJobOptions {
        peft_output_dir: target.join("peft"),
        resume_output_dir: target.join("resume"),
        resume_from: None,
        checkpoint_every_steps: 1,
        export_dtype: SafetensorsDType::F32,
        cancel: TrainingCancelFlag::new(),
    }
}

fn supervised_training(inputs: &shared::Inputs) -> ProofResult<()> {
    let job = &inputs.sft;
    let interrupted = sft_options(&inputs.out, "interrupted");
    interrupted.validate()?;
    let data = SupervisedJobPlan::build_authorized(job, &inputs.data, &inputs.authority)?;
    let memory = admit(estimate_training_memory(job, inputs.available_bytes)?)?;
    assert_eq!(job.max_steps, 2);
    let stopped = {
        let session = Session::open(&inputs.root, job, &interrupted.cancel)?;
        supervised::run_session(
            &session,
            job,
            data,
            &interrupted,
            memory.total_required_bytes,
            Some(&mut |step, _| {
                if step == 2 {
                    interrupted.cancel.cancel();
                }
            }),
        )?
    };
    release(inputs.available_bytes);
    let SupervisedJobStatus::Cancelled {
        last_committed_step: 1,
        cancelled_resume_dir: Some(marker),
    } = &stopped.status
    else {
        panic!("expected cancellation before the second optimizer step")
    };
    assert_eq!(stopped.optimizer_steps_completed, 1);
    assert_eq!(stopped.step_records.len(), 1);
    assert!(matches!(
        read_and_validate_resume(marker, job),
        Err(TrainingContractError::NonResumableCheckpointStatus {
            status: core_llm::training::CheckpointStatus::Cancelled,
            ..
        })
    ));
    let first = stopped.resume_receipt.as_ref().unwrap();
    let adapter = stopped.peft_receipt.as_ref().unwrap();
    let initial_version = check_committed(job, adapter, first);
    assert!(!interrupted.peft_output_dir.exists() && !interrupted.resume_output_dir.exists());
    let mut resumed = sft_options(&inputs.out, "resumed");
    resumed.resume_from = Some(ResumeSource {
        peft_dir: adapter.peft_dir.clone(),
        resume_dir: first.resume_dir.clone(),
    });
    let train = |options: &SupervisedJobOptions| -> ProofResult<(SupervisedJobReport, String)> {
        let r = supervised_job(
            &inputs.root,
            job,
            &inputs.data,
            &inputs.authority,
            options,
            inputs.available_bytes,
        )?;
        release(inputs.available_bytes);
        assert_eq!(r.status, SupervisedJobStatus::Completed);
        assert_eq!(r.optimizer_steps_completed, 2);
        assert_eq!(
            r.frozen_base_digest_before,
            stopped.frozen_base_digest_before
        );
        assert_eq!(r.frozen_base_digest_before, r.frozen_base_digest_after);
        assert!(r
            .step_records
            .iter()
            .all(|s| s.loss.is_finite() && s.grad_norm > 0.));
        let version = check_committed(
            job,
            r.peft_receipt.as_ref().unwrap(),
            r.resume_receipt.as_ref().unwrap(),
        );
        Ok((r, version))
    };
    let (result, version) = train(&resumed)?;
    let (control, control_version) = train(&sft_options(&inputs.out, "control"))?;
    assert_eq!(version, control_version);
    assert_ne!(initial_version, version);
    assert_eq!(
        stopped.frozen_base_digest_after,
        stopped.frozen_base_digest_before
    );
    assert_eq!(result.tokens_processed, control.tokens_processed);
    assert_eq!(result.step_records, control.step_records[1..]);
    let final_receipt = result.resume_receipt.as_ref().unwrap();
    assert_ne!(first.adapter_digest, final_receipt.adapter_digest);
    serve(
        &inputs.root,
        job,
        result.peft_receipt.as_ref().unwrap(),
        &version,
    );
    release(inputs.available_bytes);
    inputs.write_supervised(
        first,
        final_receipt,
        control.resume_receipt.as_ref().unwrap(),
        &stopped.frozen_base_digest_before,
        &result.frozen_base_digest_after,
    );
    Ok(())
}

fn valid_step(
    records: &[core_llm::training::GrpoGroupStepRecord],
    step: u32,
    previous: &str,
    current: &str,
) -> bool {
    let Some((update, flat)) = records.split_last() else {
        return false;
    };
    step > 0
        && current != previous
        && records.iter().enumerate().all(|(i, r)| {
            r.group_index as usize == i + 1
                && r.behavior_policy_version == previous
                && r.trainable_tokens > 0
        })
        && flat.iter().all(|r| {
            r.skipped_flat_reward
                && r.step == step - 1
                && r.grad_norm == 0.
                && r.post_step_policy_version == previous
        })
        && !update.skipped_flat_reward
        && update.step == step
        && update.post_step_policy_version == current
        && update.grad_norm.is_finite()
        && update.grad_norm > 0.
        && update.total_loss.is_finite()
}

#[test]
fn glimmer_training_only_accepts_one_live_update_after_optional_flat_groups() {
    let update = core_llm::training::GrpoGroupStepRecord {
        step: 2,
        group_index: 1,
        group_id: "fresh".into(),
        episode_ids: vec!["a".into(), "b".into()],
        behavior_policy_version: "p1".into(),
        post_step_policy_version: "p2".into(),
        skipped_flat_reward: false,
        rewards: vec![1., 0.],
        advantages: vec![1., -1.],
        mean_reward: 0.5,
        std_reward: 0.5,
        total_loss: 0.2,
        policy_loss: 0.2,
        mean_kl: 0.,
        clipped_fraction: 0.,
        grad_norm: 1.,
        clipped_grad_norm: 1.,
        trainable_tokens: 10,
        rng_draw_counter: 4,
    };
    let valid = |records: &[_]| valid_step(records, 2, "p1", "p2");
    assert!(valid(std::slice::from_ref(&update)));
    assert!(!valid(&[]));
    let mut records = [update.clone(), update];
    records[1].group_index = 2;
    assert!(!valid(&records));
    let flat = &mut records[0];
    flat.step = 1;
    flat.skipped_flat_reward = true;
    flat.post_step_policy_version = "p1".into();
    flat.grad_norm = 0.;
    assert!(valid(&records));
    assert!(!valid(&records[..1]));
    records[1].behavior_policy_version = "base".into();
    assert!(!valid(&records));
    records[1].behavior_policy_version = "p1".into();
    records[1].grad_norm = 0.;
    assert!(!valid(&records));
}

#[test]
fn glimmer_training_controller_budget_matches_the_exact_staged_jobs() {
    let mut job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
        "../../../../../../../testdata/glimmer/training/grpo_job.json"
    ))
    .unwrap();
    for (n, limit) in [(512, 15_057_157_120u64), (4096, 45_555_205_120)] {
        job.max_seq_len = n;
        let estimate = admit(estimate_training_memory(&job, limit).unwrap()).unwrap();
        assert_eq!(estimate.total_required_bytes, limit);
        assert!(admit(estimate_training_memory(&job, limit - 1).unwrap()).is_err());
    }
}

fn fresh_training(inputs: &shared::Inputs) {
    let mut committed = 0u32;
    inputs.closed_loop(|job, options, batch| {
        metal();
        assert_eq!(options.resume_from.is_some(), committed != 0);
        // The trusted parent has finished scoring the current policy before
        // loading the trainer. Exhausting this batch returns None, never a
        // nested sampler launch with the decoder still resident.
        let result = grpo_job(
            &inputs.root,
            job,
            options,
            inputs.available_bytes,
            |policy, rng, index| Ok(batch.next(policy, rng, index)),
        )
        .unwrap();
        release(inputs.available_bytes);
        committed += 1;
        assert_eq!(result.status, GrpoJobStatus::Completed);
        assert_eq!(result.optimizer_steps_completed, committed);
        assert_eq!(result.policy_state.accepted_groups, u64::from(committed));
        assert_eq!(
            result.frozen_base_digest_before,
            result.frozen_base_digest_after
        );
        let previous = core_llm::training::next_grpo_policy_version(
            &options.initial_policy_version,
            committed - 1,
        );
        let current = core_llm::training::next_grpo_policy_version(
            &options.initial_policy_version,
            committed,
        );
        assert_eq!(result.policy_state.policy_version, current);
        assert!(valid_step(
            &result.step_records,
            committed,
            &previous,
            &current
        ));
        assert!(result.provenance.reward.all_reproducible);
        assert_eq!(result.provenance.reward.task_ids.len(), 1);
        assert!(result.provenance.sampling.total_sampled_tokens > 0);
        let peft = result.peft_receipt.unwrap();
        let receipt = result.resume_receipt.unwrap();
        assert_eq!(check_committed(job, &peft, &receipt), current);
        if committed == job.max_steps {
            serve(&inputs.root, job, &peft, &current);
            release(inputs.available_bytes);
        }
        (
            peft,
            receipt,
            result.frozen_base_digest_before,
            result.frozen_base_digest_after,
        )
    });
    assert_eq!(committed, 2);
}

static POST_DROP_LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
const CASE: &str =
    "models::qwen35::training::glimmer::qualification::proof::native_glimmer_training";

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn native_glimmer_training() {
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok(CASE)
    );
    let inputs = shared::Inputs::load();
    metal();
    let baseline = crate::primitives::weights::footprint::current();
    assert!(baseline > 0);
    let memory = estimate_training_memory(&inputs.sft, inputs.available_bytes).unwrap();
    POST_DROP_LIMIT
        .set(baseline + memory.runtime_reserve_bytes)
        .unwrap();
    mlx_rs::memory::reset_peak_memory();
    match inputs.mode.as_str() {
        "numerical" => numerical(&inputs).unwrap(),
        "supervised" => supervised_training(&inputs).unwrap(),
        "grpo" => fresh_training(&inputs),
        _ => panic!("unknown MLX training proof mode"),
    }
    release(inputs.available_bytes);
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::glimmer::qualification::proof::native_glimmer_training");
}
