#[path = "../../../../../test-support/glimmer_training.rs"]
mod inputs;
use super::*;
use core_llm::{Message, TextLlm, TextLlmRequest};
use inputs::{Inputs, Probe};

type Rows = BTreeMap<String, Vec<f32>>;
pub(super) struct Audit {
    case: &'static str,
    rows: Rows,
    projected: usize,
}

fn values(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.detach().flatten_all()?.to_dtype(DType::F32)?.to_vec1()?)
}

impl Audit {
    // Observe the exact chunk used for differentiation. The SFT mask has
    // 15 active targets in the final projection. All four GRPO actions
    // share the same prefix and one pair of projected rows.
    pub(super) fn projection(&mut self, logits: &Tensor) -> Result<()> {
        let (field, n) = match self.case {
            "sft" => ("sft.logits", 15),
            _ if self.projected.is_multiple_of(2) => ("grpo.base", 1),
            _ => ("grpo.logits", 1),
        };
        let flat = logits.reshape(((), g::VOCAB_SIZE))?;
        assert_eq!(flat.dim(0)?, n);
        assert!(self.rows.insert(field.into(), values(&flat)?).is_none());
        self.projected += 1;
        Ok(())
    }

    pub(super) fn turn(
        &mut self,
        turn: &RolloutTurn,
        advantage: f64,
        config: &GrpoSpec,
        reference: &[f32],
        head: &shared::CandleGrpoLossBreakdown,
    ) -> Result<()> {
        let current = f64::from(head.processed[0]);
        let reference = f64::from(reference[0]);
        let token = clipped_surrogate_token_objective(
            current,
            f64::from(turn.processed_logprobs[0]),
            advantage,
            config.clip_eps_low,
            config.clip_eps_high,
        )?;
        assert_eq!(token.was_clipped, head.clipped_tokens == 1);
        assert_eq!(token.surrogate, -head.policy_loss_sum);
        for (k, v) in [
            ("logprob", current),
            ("reference", reference),
            ("ratio", token.ratio),
            ("clamped", token.clipped_ratio),
            ("surrogate", -head.policy_loss_sum),
            ("kl", head.kl_sum),
        ] {
            self.rows
                .entry(format!("grpo.{k}"))
                .or_default()
                .push(v as f32);
        }
        Ok(())
    }

    pub(super) fn update(
        &mut self,
        grads: &Gradients,
        outcome: &shared::CandleAdamWStepOutcome,
    ) -> Result<()> {
        assert_eq!(grads.len(), 16);
        for (k, v) in grads {
            self.rows
                .insert(format!("{}.gradient.{k}", self.case), values(v)?);
        }
        assert!(outcome.grad_norm > outcome.clipped_grad_norm && outcome.clipped_grad_norm > 0.);
        self.rows.insert(
            format!("{}.norm", self.case),
            vec![outcome.grad_norm as f32],
        );
        self.rows.insert(
            format!("{}.clip_scale", self.case),
            vec![(outcome.clipped_grad_norm / outcome.grad_norm) as f32],
        );
        Ok(())
    }
}

fn fingerprint(t: &Trainer) -> String {
    jobs::frozen_digest(t).unwrap()
}

fn release(t: Trainer) {
    let dev = t.model.device.clone();
    dev.synchronize().unwrap();
    drop(t);
    shared::trim_cuda_mem_pool(&dev);
    dev.synchronize().unwrap();
}

/// Match the sealed FP32 shadow: the resident weights stay BF16 and every
/// activation and cotangent is FP32. This is what ComputePrecision::F32
/// resolves to, applied after the trainer admitted its ordinary BF16 decoder.
#[cfg(all(feature = "model-inference-proof", feature = "cuda"))]
fn widen_activations(t: &mut Trainer, i: &Inputs) {
    use super::super::{resolve_candle_dtypes, ComputePrecision, Ffn, Projection};
    let (weights, compute) = resolve_candle_dtypes(t.model.dtype, ComputePrecision::F32);
    let Stack::Resident(layers) = &mut t.model.stack else {
        panic!("resident Glimmer layers required")
    };
    for layer in layers {
        let (Attention::Gqa(attn), Ffn::Dense(mlp)) = (&mut layer.attn, &mut layer.ffn) else {
            panic!("expected Glimmer attention and MLP")
        };
        attn.upcast = true;
        mlp.upcast = true;
    }
    t.model.dtype = compute;
    t.model.upcast_projections = true;
    let Projection::Dense(head) = &t.model.lm_head.as_ref().unwrap().projection else {
        panic!("expected a dense Glimmer head")
    };
    assert_eq!(head.weight().dtype(), weights);
    // Section 4.2 compares the tables of both halves, and only this half makes this pass.
    let states = core_llm::math_record::unrecorded(|| {
        with_op_mode(OpMode::Composable, || t.stash(&[0, 1], false))
    })
    .unwrap();
    assert_eq!(states.inputs.len(), g::NUM_LAYERS);
    for x in states.inputs.iter().chain([&states.output]) {
        assert_eq!(x.dtype(), compute);
    }
    std::fs::write(
        i.out.join("fp32.json"),
        serde_json::to_vec(&serde_json::json!({
            "activations": format!("{compute:?}"), "weights": format!("{weights:?}"),
        }))
        .unwrap(),
    )
    .unwrap();
}

fn start(mut t: Trainer, probe: &Probe, case: &'static str, i: &Inputs) -> Trainer {
    #[cfg(all(feature = "model-inference-proof", feature = "cuda"))]
    if i.fp32_diagnostic() {
        widen_activations(&mut t, i);
    }
    #[cfg(not(all(feature = "model-inference-proof", feature = "cuda")))]
    assert!(!i.fp32_diagnostic());
    assert_eq!(t.params.len(), 16);
    for (k, v) in &t.params {
        v.set(&Tensor::from_slice(&probe.initial[k], v.dims(), v.device()).unwrap())
            .unwrap();
    }
    t.audit = Some(
        Audit {
            case,
            rows: Rows::new(),
            projected: 0,
        }
        .into(),
    );
    t
}

fn finish(mut t: Trainer, before: &str, rows: &mut Rows) {
    let audit = t.audit.take().unwrap().into_inner();
    let tag = audit.case;
    assert_eq!(audit.projected, if tag == "sft" { 1 } else { 2 });
    if tag == "grpo" {
        assert_eq!(audit.rows["grpo.logprob"].len(), 4);
    }
    rows.extend(audit.rows);
    rows.insert(
        format!("{tag}.loss"),
        vec![t.metrics.as_ref().unwrap().loss as f32],
    );
    let masters = t
        .params
        .iter()
        .map(|(k, v)| (k.clone(), values(v).unwrap()))
        .collect();
    let bytes = t.optimizer.encode_with_master_map(&masters, None).unwrap();
    let state = decode_adamw_state_safetensors(&bytes, &shapes(&t.targets), Some(1)).unwrap();
    for (k, m) in state.moments {
        rows.insert(format!("{tag}.m.{k}"), m.m);
        rows.insert(format!("{tag}.v.{k}"), m.v);
        rows.insert(
            format!("{tag}.updated.{k}"),
            state.master_params.as_ref().unwrap()[&k].clone(),
        );
    }
    assert_eq!(before, fingerprint(&t));
    release(t);
}

/// The fused kernel sums in FP32. Its math record is only true while this holds.
#[cfg(feature = "model-inference-proof")]
fn verify_norm_accumulator() -> Result<()> {
    use core_llm::math_record::{accumulates_f32, rms_probe};
    let device = crate::device::select_glimmer_device()?;
    for width in [g::HEAD_DIM, g::HIDDEN_SIZE] {
        let x = Tensor::from_vec(rms_probe(width), (1, width), &device)?.to_dtype(DType::BF16)?;
        let unit = Tensor::ones(width, DType::F32, &device)?;
        let y = super::super::glimmer_rms::apply(&x, &unit, 1e-6)?;
        assert!(accumulates_f32(values(&y)?[0]));
    }
    Ok(())
}

fn numerical(i: &Inputs) {
    {
        let device = crate::device::select_glimmer_device().unwrap();
        assert!(device.is_cuda());
        super::super::glimmer_sigmoid::verify_vjp(&device).unwrap();
        super::super::glimmer_sigmoid::verify_unchanged(&device).unwrap();
        println!("Glimmer BF16 sigmoid saved-output VJP and unchanged arithmetic verified");
        graph::verify_attention_witnesses(&device).unwrap();
        println!("Glimmer training attention tile grouping, mask and BF16 adjoints verified");
    }
    let p = i.numerical();
    #[cfg(feature = "model-inference-proof")]
    if i.pass_rules() {
        verify_norm_accumulator().unwrap();
        core_llm::math_record::begin();
    }
    let mut rows = Rows::new();
    let t = Trainer::supervised(
        &i.root,
        &p.sft,
        &i.data,
        &i.authority,
        TrainingCancelFlag::new(),
        None,
        i.available_bytes,
    )
    .unwrap();
    let mut t = start(t, &p, "sft", i);
    let frozen = fingerprint(&t);
    t.supervised_step().unwrap();
    finish(t, &frozen, &mut rows);

    // These are synthetic off-policy arithmetic inputs, never a granted
    // rollout or a commit. Enter the same differentiable step after the
    // group validation/advantage stage exercised separately by closed_loop.
    let mut t = start(
        Trainer::grpo(
            &i.root,
            &p.grpo,
            &GrpoJobOptions {
                checkpoint_every_steps: 1,
                initial_policy_version: "base".into(),
                permission_authority: i.authority.clone(),
                peft_output_dir: i.out.join("peft"),
                resume_output_dir: i.out.join("resume"),
                resume_from: None,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            },
            i.available_bytes,
        )
        .unwrap(),
        &p,
        "grpo",
        i,
    );
    let mut mask = vec![0; p.prompt.len()];
    mask.push(1);
    let turns: Vec<_> = (0..4)
        .map(|idx| RolloutTurn {
            turn_index: 0,
            context_epoch: 0,
            attempt_id: format!("synthetic-{idx}"),
            policy_version: "synthetic".into(),
            prompt_token_ids: p.prompt.clone(),
            sampled_token_ids: vec![p.sampled[idx]],
            processed_logprobs: vec![p.behavior[idx]],
            sampling_support: p.support.clone(),
            action_mask: mask.clone(),
            tool_receipts: vec![],
            finish_reason: core_llm::FinishReason::Length,
        })
        .collect();
    let mut staged = t.progress.clone();
    staged.rng.set_step_cursor(1);
    t.optimize_group(staged, 4, 0.5, turns.iter().zip(p.advantages))
        .unwrap();
    finish(t, &frozen, &mut rows);
    #[cfg(feature = "model-inference-proof")]
    if i.pass_rules() {
        i.write_math_record(core_llm::math_record::finish());
    }
    i.write_numerical(rows);
}

#[cfg(all(feature = "model-inference-proof", feature = "cuda"))]
fn rms_diagnostic(mut i: Inputs) {
    use super::super::glimmer_rms::diagnostic;
    let root = i.out.clone();
    let mut controls = Vec::new();
    for (name, saved) in [("vector", false), ("saved", true)] {
        i.out = root.join(name);
        std::fs::create_dir(&i.out).unwrap();
        // Each numerical pass synchronizes, drops its trainer and trims the
        // device pool before the next load. No grant, export or live draw.
        let (counts, changed) = diagnostic::measure(saved, || numerical(&i));
        controls.push(counts);
        if !changed {
            break;
        }
    }
    std::fs::write(
        root.join("controls.json"),
        serde_json::to_vec(&controls).unwrap(),
    )
    .unwrap();
}

fn serve(i: &Inputs, peft: &PeftExportReceipt) {
    let adapter = core_llm::LlmAdapterSpec::from_source(peft.peft_dir.to_str().unwrap())
        .with_expected_digest(&peft.adapter_digest)
        .with_expected_base_model(&i.sft.base.repo_id)
        .with_expected_base_config_sha256(&i.sft.base.config_sha256);
    let mut load =
        LoadSpec::from_weights_source(WeightsSource::from_path(&i.root)).with_adapter_spec(adapter);
    load.prefix_cache_bytes = Some(1 << 30);
    let provider = crate::LlamaProvider::load_glimmer(&load, g::source::Mode::Bf16).unwrap();
    let mut req = TextLlmRequest::new(vec![Message::user("What is 7 + 5?")], 16);
    req.sampling.temperature = 0.;
    req.capture_policy_trace = true;
    req.policy_trace_context = Some(core_llm::PolicyTraceContext {
        template: Some(i.sft.template.clone()),
        ..Default::default()
    });
    let trace = provider
        .generate(&req, &mut |_| {})
        .unwrap()
        .policy_trace
        .unwrap();
    assert!(!trace.sampled_token_ids.is_empty());
    let policy = trace.policy_identity.unwrap();
    assert_eq!(policy.template, i.sft.template);
    assert_eq!(policy.adapter_digest.as_ref(), Some(&peft.adapter_digest));
    provider.synchronize_before_release().unwrap();
}

fn supervised(i: &Inputs) {
    let options = |name: &str, resume| {
        let dir = i.out.join(name);
        std::fs::create_dir(&dir).unwrap();
        SupervisedJobOptions {
            peft_output_dir: dir.join("peft"),
            resume_output_dir: dir.join("resume"),
            resume_from: resume,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        }
    };
    let run = |options: &SupervisedJobOptions, interrupt| {
        jobs::run_supervised_job(
            &i.root,
            &i.sft,
            &i.data,
            &i.authority,
            options,
            i.available_bytes,
            |trainer| trainer.cancel_after_head = interrupt && trainer.optimizer.step_count() == 1,
        )
        .unwrap()
    };
    let interrupted = run(&options("interrupted", None), true);
    let SupervisedJobStatus::Cancelled {
        last_committed_step: 1,
        cancelled_resume_dir: Some(marker),
    } = &interrupted.status
    else {
        panic!("expected actual cancellation after first checkpoint");
    };
    assert!(marker.is_dir());
    assert_eq!(interrupted.optimizer_steps_completed, 1);
    assert_eq!(
        interrupted.frozen_base_digest_before,
        interrupted.frozen_base_digest_after
    );
    let first = interrupted.resume_receipt.unwrap();
    let resume = ResumeSource {
        peft_dir: interrupted.peft_receipt.unwrap().peft_dir,
        resume_dir: first.resume_dir.clone(),
    };
    let resumed = run(&options("resumed", Some(resume)), false);
    let control = run(&options("control", None), false);
    assert_eq!(resumed.status, SupervisedJobStatus::Completed);
    assert_eq!(control.status, SupervisedJobStatus::Completed);
    assert_eq!(
        resumed.frozen_base_digest_before,
        interrupted.frozen_base_digest_before
    );
    assert_eq!(
        control.frozen_base_digest_after,
        interrupted.frozen_base_digest_before
    );
    serve(i, &resumed.peft_receipt.unwrap());
    i.write_supervised(
        &first,
        &resumed.resume_receipt.unwrap(),
        &control.resume_receipt.unwrap(),
        &interrupted.frozen_base_digest_before,
        &resumed.frozen_base_digest_after,
    );
}

fn grpo(i: &Inputs) {
    i.closed_loop(|job, options, batch| {
        // Existing closed-loop authority stages the direct-child grants. The
        // same public job implementation consumes them before the trainer load.
        let report = jobs::run_grpo_update(
            &i.root,
            job,
            options,
            i.available_bytes,
            8,
            |policy, rng, n| Ok(batch.next(policy, rng, n)),
        )
        .unwrap();
        assert!(batch.is_empty());
        assert_eq!(report.status, GlimmerGrpoUpdateStatus::Committed);
        let commit = report.commit.unwrap();
        if commit.resume.step == 2 {
            serve(i, &commit.peft);
        }
        (
            commit.peft,
            commit.resume,
            commit.frozen_base_digest_before,
            commit.frozen_base_digest_after,
        )
    });
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn native_glimmer_training() {
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").unwrap(),
        "models::llama::glimmer_training::proof::native_glimmer_training"
    );
    assert!(crate::select_device().unwrap().is_cuda());
    let i = Inputs::load();
    let max = if i.mode == "grpo" {
        4096
    } else {
        i.sft.max_seq_len
    };
    let mut load = LoadSpec::from_weights_source(WeightsSource::from_path(&i.root));
    load.prefix_cache_bytes = Some(0);
    load.cuda_graphs = Some(false);
    let price =
        crate::LlamaProvider::glimmer_load_memory_estimate(&load, g::source::Mode::Bf16, true)
            .unwrap();
    let estimate = estimate(&resolve(&i.sft).unwrap(), max, &price).unwrap();
    assert!(estimate.total_device_bytes <= i.available_bytes);
    #[cfg(not(all(feature = "model-inference-proof", feature = "cuda")))]
    assert!(!i.rms_diagnostic());
    match i.mode.as_str() {
        #[cfg(all(feature = "model-inference-proof", feature = "cuda"))]
        "numerical" if i.rms_diagnostic() => rms_diagnostic(i),
        #[cfg(all(feature = "model-inference-proof", feature = "cuda"))]
        "numerical" if i.context["forward_diagnostic"].as_bool() == Some(true) => {
            forward::capture(&i.out, || numerical(&i));
        }
        "numerical" => numerical(&i),
        "supervised" => supervised(&i),
        "grpo" => grpo(&i),
        _ => unreachable!(),
    }
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_training::proof::native_glimmer_training");
}
