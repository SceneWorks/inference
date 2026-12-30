//! Manual, device-attested qualification of the real frozen BF16 training path.
//! The arithmetic fixture grants no permission to consume a live rollout.
use super::super::super::tests::verify_glimmer_boundary_marker;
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

// Only the ignored RMS experiment emits progress. A closed output pipe
// must not replace the original assertion or transform failure.
fn rms_stage(enabled: bool, stage: &'static str) {
    if enabled {
        use std::io::Write;
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "\nGLIMMER_MLX_RMS_STAGE {stage}").and_then(|_| out.flush());
    }
}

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
    let rms = inputs.rms_diagnostic();
    rms_stage(rms, "sft-plan");
    let params = primals(session, &probe.initial);
    let plan = SupervisedJobPlan::build_authorized(&probe.sft, &inputs.data, &inputs.authority)?;
    let [example] = plan.sequences.as_slice() else {
        panic!("one disposable supervised sequence required")
    };
    let batch = supervised::sequence_to_mlx_batch(example)?;
    assert_eq!(batch.loss_mask[0], [vec![0.; 154], vec![1.; 15]].concat());
    // Capture the active logits with the same classifier shape as the CE
    // tail. Only the real microbatch supplies the loss and gradients.
    let logits = with_op_mode(OpMode::Composable, || -> ProofResult<Vec<f32>> {
        rms_stage(rms, "sft-stash");
        let mut tape = session.stash(&batch.input_ids[0], Some(&params))?;
        let h = tape.saved.pop().unwrap();
        let span = core_llm::training::glimmer_objective::active_span(&batch.loss_mask[0]).unwrap();
        assert_eq!(span, 154..169);
        assert!(span.len() <= session.tail_chunk_tokens());
        rms_stage(rms, "sft-head");
        let selected =
            session.logits(&h.try_index((.., span.start as i32..span.end as i32, ..))?)?;
        assert_eq!(selected.shape(), [1, 15, g::VOCAB_SIZE as i32]);
        Ok(to_f32_host(&selected)?)
    })?;
    rows.insert("sft.logits".into(), logits);
    rms_stage(rms, "sft-backward");
    let output = session.microbatch(&batch, &params)?;
    assert_eq!(output.mask_weight_sum, 15.);
    rows.insert("sft.loss".into(), vec![output.loss]);
    rms_stage(rms, "sft-optimizer");
    optimizer_rows(session, &probe.sft, params, output.grads, "sft", rows)
}

/// Collect only the support diagnostics absent from the public turn result.
/// Check these use the same loss as the turn that produced the gradients.
fn turn_diagnostics(
    logits: &Array,
    turn: &MlxGrpoTurnInput<'_>,
    output: &MlxGrpoTurnOutput,
    rows: &mut Rows,
) -> ProofResult<()> {
    let filter = MlxGrpoFilteredSupport::from_logits_and_support(
        logits,
        &[turn.sampled_ids[0] as u32],
        turn.sampling_support,
    )?
    .expect("filtered current support");
    let single = |values: &[f32]| Array::from_slice(values, &[1, 1]);
    let result = mlx_grpo_surrogate_and_kl_loss_tensors(
        logits,
        &Array::from_slice(turn.sampled_ids, &[1, 1]),
        &single(turn.behavior_logprobs),
        Some(&single(turn.ref_logprobs.as_deref().unwrap())),
        &single(turn.sampled_action_mask),
        turn.sampling_support,
        Some(&filter),
        turn.advantage,
        turn.clip_eps_low,
        turn.clip_eps_high,
        turn.kl_beta as f32,
        turn.group_token_denom,
    )?;
    let (lp, ratio, clamped) = result.probe;
    MlxExecPolicy::new()
        .materialize_all([
            &result.total_loss,
            &result.policy_loss_sum,
            &result.kl_sum,
            &result.clipped_count,
            &lp,
            &ratio,
            &clamped,
        ])
        .map_err(Error::from)?;
    assert_eq!(
        f64::from(result.total_loss.item::<f32>()),
        output.total_loss_contrib
    );
    assert_eq!(
        f64::from(result.policy_loss_sum.item::<f32>()),
        output.policy_loss_sum
    );
    assert_eq!(f64::from(result.kl_sum.item::<f32>()), output.kl_sum);
    assert_eq!(
        result.clipped_count.item::<f32>() as usize,
        output.clipped_tokens
    );
    for (key, x) in [
        ("logprob", lp.item::<f32>()),
        ("ratio", ratio.item::<f32>()),
        ("clamped", clamped.item::<f32>()),
        ("surrogate", -output.policy_loss_sum as f32),
        ("kl", output.kl_sum as f32),
    ] {
        rows.entry(format!("grpo.{key}")).or_default().push(x);
    }
    Ok(())
}

/// Keep each one-token action distinct at the common prompt. All four
/// losses contribute to one projection and decoder backward.
fn group_rows(
    session: &Session,
    probe: &shared::Probe,
    rows: &mut Rows,
    rms: bool,
) -> ProofResult<()> {
    rms_stage(rms, "grpo-base");
    let job = &probe.grpo;
    let cfg = job.grpo.as_ref().unwrap();
    let params = primals(session, &probe.initial);
    let ids: Vec<_> = probe
        .prompt
        .iter()
        .map(|&token| i32::try_from(token).unwrap())
        .collect();
    let n = ids.len() as i32;
    let current = with_op_mode(OpMode::Composable, || -> ProofResult<Array> {
        let last_logits = |factors| -> ProofResult<Array> {
            let mut tape = session.stash(&ids, factors)?;
            let h = tape.saved.pop().unwrap();
            let logits = session.logits(&h.try_index((.., n - 1..n, ..))?)?;
            assert_eq!(logits.shape(), [1, 1, g::VOCAB_SIZE as i32]);
            Ok(logits)
        };
        rows.insert("grpo.base".into(), to_f32_host(&last_logits(None)?)?);
        rms_stage(rms, "grpo-adapted");
        let logits = last_logits(Some(&params))?;
        rows.insert("grpo.logits".into(), to_f32_host(&logits)?);
        Ok(logits)
    })?;
    assert_eq!(probe.sampled.len(), 4);
    let actions: Vec<_> = probe
        .sampled
        .iter()
        .map(|&id| i32::try_from(id).unwrap())
        .collect();
    let mut turns = actions
        .iter()
        .enumerate()
        .map(|(index, action)| MlxGrpoTurnInput {
            input_ids: &ids,
            prompt_len: ids.len(),
            sampled_ids: std::slice::from_ref(action),
            behavior_logprobs: &probe.behavior[index..=index],
            ref_logprobs: None,
            sampled_action_mask: &[1.0],
            sampling_support: &probe.support,
            advantage: probe.advantages[index] as f32,
            clip_eps_low: cfg.clip_eps_low as f32,
            clip_eps_high: cfg.clip_eps_high as f32,
            kl_beta: cfg.kl_beta,
            group_token_denom: probe.sampled.len() as f32,
        })
        .collect::<Vec<_>>();
    rms_stage(rms, "grpo-backward");
    let (outputs, grads) = session.grpo_history_value_and_grad(&mut turns, &params)?;
    rms_stage(rms, "grpo-consistency");
    assert_eq!(outputs.len(), 4);
    let mut loss = 0.0f64;
    for (turn, output) in turns.iter().zip(&outputs) {
        let reference = turn.ref_logprobs.as_deref().unwrap();
        assert_eq!(reference.len(), 1);
        rows.entry("grpo.reference".into())
            .or_default()
            .push(reference[0]);
        with_op_mode(OpMode::Composable, || {
            turn_diagnostics(&current, turn, output, rows)
        })?;
        loss += output.total_loss_contrib;
    }
    rows.insert("grpo.loss".into(), vec![loss as f32]);
    rms_stage(rms, "grpo-optimizer");
    optimizer_rows(session, job, params, grads, "grpo", rows)
}

/// Match the sealed FP32 shadow: the streamed weights stay BF16 and every
/// activation and cotangent is FP32.
fn widen_activations(session: &mut Session, inputs: &shared::Inputs) -> ProofResult<()> {
    use crate::models::llama::resolve_mlx_dtypes;
    use crate::primitives::Projection;
    let (weights, compute) = resolve_mlx_dtypes(core_llm::ComputePrecision::F32);
    // The BF16 path never asks Metal for an FP32 GEMM. On NAX that kernel
    // reads TF32 operands unless the process disabled it at launch. A product
    // with 20 significant bits must survive both projection forms in use.
    assert_eq!(std::env::var("MLX_ENABLE_TF32").as_deref(), Ok("0"));
    const N: usize = 64;
    let (w, x) = (1. + 1. / 128., 1. + 1. / 4096.);
    let diagonal = |v: f32| {
        let values: Vec<f32> = (0..N * N)
            .map(|i| if i % (N + 1) == 0 { v } else { 0. })
            .collect();
        Array::from_slice(&values, &[N as i32, N as i32])
    };
    let dense = Projection::Dense {
        weight: diagonal(w).as_dtype(weights)?,
        bias: None,
    };
    let adapted = Projection::Adapted(Box::new(dense.to_adaptable_linear()?));
    let expected = to_f32_host(&diagonal(w * x))?;
    for projection in [&dense, &adapted] {
        let y = projection.forward_upcast(&diagonal(x))?;
        assert_eq!(y.dtype(), compute);
        assert_eq!(to_f32_host(&y)?, expected);
    }
    session.decoder.widen_glimmer_activations();
    session.layers = LayerPlan::new(
        &session.cfg,
        "model.language_model".into(),
        weights,
        compute,
        compute != weights,
    );
    let tape = with_op_mode(OpMode::Composable, || session.stash(&[0, 1], None))?;
    assert!(!tape.saved.is_empty() && tape.saved.iter().all(|h| h.dtype() == compute));
    fs::write(
        inputs.out.join("fp32.json"),
        serde_json::to_vec(&serde_json::json!({
            "activations": format!("{compute:?}"), "weights": format!("{weights:?}"),
        }))
        .unwrap(),
    )
    .unwrap();
    Ok(())
}

/// The fused kernel sums in FP32. Its math record is only true while this holds.
fn verify_norm_accumulator() -> ProofResult<()> {
    use core_llm::{
        glimmer::{HEAD_DIM, HIDDEN_SIZE},
        math_record::{accumulates_f32, rms_probe},
    };
    for width in [HEAD_DIM, HIDDEN_SIZE] {
        let x = Array::from_slice(&rms_probe(width), &[1, width as i32]);
        let x = x.as_dtype(Dtype::Bfloat16)?;
        let y = crate::primitives::nn::rms_norm_unscaled(&x, 1e-6)?;
        assert!(accumulates_f32(crate::primitives::nn::to_f32_host(&y)?[0]));
    }
    Ok(())
}

fn numerical(inputs: &shared::Inputs) -> ProofResult<()> {
    let rms = inputs.rms_diagnostic();
    rms_stage(rms, "numerical");
    let probe = inputs.numerical();
    for job in [&probe.sft, &probe.grpo] {
        admit(estimate_training_memory(job, inputs.available_bytes)?)?;
    }
    assert_eq!(probe.sft.lora, probe.grpo.lora);
    rms_stage(rms, "session");
    let mut session = Session::open(&inputs.root, &probe.sft, &TrainingCancelFlag::new())?;
    if inputs.fp32_diagnostic() {
        widen_activations(&mut session, inputs)?;
    }
    let before = session.digest()?;
    if inputs.pass_rules() {
        verify_norm_accumulator()?;
        core_llm::math_record::begin();
    }
    let mut rows = Rows::new();
    supervised_rows(&session, inputs, &probe, &mut rows)?;
    rms_stage(rms, "sft-digest");
    assert_eq!(before, session.digest()?);
    group_rows(&session, &probe, &mut rows, rms)?;
    rms_stage(rms, "grpo-digest");
    assert_eq!(before, session.digest()?);
    rms_stage(rms, "write");
    println!("Glimmer numerical immutable BF16 {before}");
    if inputs.pass_rules() {
        inputs.write_math_record(core_llm::math_record::finish());
    }
    inputs.write_numerical(rows);
    Ok(())
}

fn rms_diagnostic(mut inputs: shared::Inputs) {
    use mlx_layers::strict_training::diagnostic_rms;
    let root = inputs.out.clone();
    let mut controls = Vec::new();
    for (name, saved) in [("vector", false), ("saved", true)] {
        rms_stage(true, name);
        inputs.out = root.join(name);
        fs::create_dir(&inputs.out).unwrap();
        let (counts, changed) =
            diagnostic_rms::measure(saved, || numerical(&inputs).unwrap()).unwrap();
        // No previous weights, activations, audit graphs or allocator pool may
        // remain live at the next pass. Use the proof's existing release gate.
        rms_stage(true, "arm-release");
        release(inputs.available_bytes);
        controls.push(counts);
        if !changed {
            break;
        }
    }
    rms_stage(true, "controls");
    fs::write(
        root.join("controls.json"),
        serde_json::to_vec(&controls).unwrap(),
    )
    .unwrap();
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
    let first = stopped.resume_receipt.as_ref().unwrap();
    verify_glimmer_boundary_marker(marker, job, first);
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
        numerical_guard_activations: Default::default(),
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
    for (n, limit) in [(512, 15_107_488_768u64), (4096, 45_957_858_304)] {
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
        // Stop at the first post-commit draw boundary. No additional draw,
        // cursor advance or grant consumption occurs until committed resume.
        let mut boundary = None;
        let (public, result) = {
            let mut observe =
                |policy: &core_llm::training::PolicyIdentity,
                 rng: &core_llm::training::TrainingRngCursor| {
                    assert_eq!(committed, 0);
                    assert!(boundary.replace((policy.clone(), rng.state())).is_none());
                    options.cancel.cancel();
                };
            let observer: Option<grpo::CommitObserver<'_>> = if committed == 0 {
                Some(&mut observe)
            } else {
                None
            };
            run_grpo_update(
                &inputs.root,
                job,
                options,
                inputs.available_bytes,
                8,
                observer,
                |policy, rng, index| Ok(batch.next(policy, rng, index)),
            )
            .unwrap()
        };
        assert_eq!(
            public.status,
            core_llm::training::GlimmerGrpoUpdateStatus::Committed
        );
        assert_eq!(public.last_committed_step, committed + 1);
        let stage_commit = public.commit.unwrap();
        let result = result.expect("staged trainer returned its actual native report");
        assert_eq!(u64::from(public.groups_drawn), result.groups_processed);
        assert_eq!(
            u64::from(public.flat_groups),
            result
                .step_records
                .iter()
                .filter(|row| row.skipped_flat_reward)
                .count() as u64
        );
        assert_eq!(stage_commit.policy, result.policy_state);
        assert_eq!(
            stage_commit.frozen_base_digest_before,
            result.frozen_base_digest_before
        );
        assert_eq!(
            stage_commit.frozen_base_digest_after,
            result.frozen_base_digest_after
        );
        release(inputs.available_bytes);
        committed += 1;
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
        assert_eq!(stage_commit.peft, peft);
        assert_eq!(stage_commit.resume, receipt);
        assert_eq!(check_committed(job, &peft, &receipt), current);
        let saved = read_and_validate_resume(&receipt.resume_dir, job).unwrap();
        assert_eq!(stage_commit.rng, saved.state.rng_state);
        assert_eq!(stage_commit.metrics, saved.state.metrics);
        if committed == 1 {
            let GrpoJobStatus::Cancelled {
                last_committed_step: 1,
                cancelled_resume_dir: Some(marker),
            } = &result.status
            else {
                panic!("expected GRPO cancellation after first commit")
            };
            let (policy, cursor) = boundary.unwrap();
            assert_eq!(policy.policy_version, current);
            assert_eq!(policy.adapter_digest, Some(peft.adapter_digest.clone()));
            let saved = read_and_validate_resume(&receipt.resume_dir, job).unwrap();
            assert_eq!(saved.state.rng_state, cursor);
            assert_eq!(saved.policy_state, result.policy_state);
            verify_glimmer_boundary_marker(marker, job, &receipt);
            println!(
                "MLX GRPO cancelled at {} draw={} checkpoint={}",
                current, cursor.draw_counter, receipt.checkpoint_digest
            );
        } else {
            assert_eq!(committed, job.max_steps);
            assert_eq!(result.status, GrpoJobStatus::Completed);
            assert!(boundary.is_none());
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
    // The FP32 half turns MLX's reduced FP32 products off, which the app never does.
    if std::env::var_os("MLX_ENABLE_TF32").is_none() {
        crate::glimmer_app_build::require();
    }
    let mut inputs = shared::Inputs::load();
    let rms_experiment = inputs.rms_diagnostic();
    rms_stage(rms_experiment, "metal");
    metal();
    rms_stage(rms_experiment, "precision");
    crate::models::llama::glimmer_training_attention::verify_precision().unwrap();
    rms_stage(rms_experiment, "allocation");
    let baseline = crate::primitives::weights::footprint::current();
    assert!(baseline > 0);
    let memory = estimate_training_memory(&inputs.sft, inputs.available_bytes).unwrap();
    POST_DROP_LIMIT
        .set(baseline + memory.runtime_reserve_bytes)
        .unwrap();
    if inputs.staged() {
        assert_eq!(inputs.mode, "grpo");
        assert_eq!(memory.runtime_reserve_bytes, 4_299_161_600);
        inputs.measure_parent = Some(|| {
            use crate::primitives::weights::footprint;
            let limit = *POST_DROP_LIMIT.get().unwrap();
            MlxExecPolicy::new().synchronize().unwrap();
            mlx_rs::memory::clear_cache();
            footprint::wait_until_at_most(&mut footprint::current, limit);
            (
                limit - 4_299_161_600,
                footprint::current(),
                mlx_rs::memory::get_active_memory() as u64,
            )
        });
    }
    mlx_rs::memory::reset_peak_memory();
    let available = inputs.available_bytes;
    match inputs.mode.as_str() {
        "numerical" if rms_experiment => rms_diagnostic(inputs),
        "numerical" => numerical(&inputs).unwrap(),
        "supervised" => supervised_training(&inputs).unwrap(),
        "grpo" => fresh_training(&inputs),
        _ => panic!("unknown MLX training proof mode"),
    }
    rms_stage(rms_experiment, "final-release");
    release(available);
    rms_stage(rms_experiment, "device-witness");
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::training::glimmer::qualification::proof::native_glimmer_training");
}
