#[path = "../../../../../test-support/glimmer_training.rs"]
mod inputs;
use super::super::{Ffn, GateUp, Projection, QkvWeights, TokenEmbedding};
use super::*;
use core_llm::{Message, TextLlm, TextLlmRequest};
use inputs::{Inputs, Probe};
use sha2::{Digest, Sha256};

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
    // Same bounded head + tail audit as resident Qwen training, including
    // embeddings, LM head, all norms and all eight frozen projections.
    t.base.ensure_unchanged().unwrap();
    let mut hash = Sha256::new();
    let mut add = |x: &Tensor| shared::hash_tensor_bytes(&mut hash, x, Some(4096)).unwrap();
    let weight = |p: &Projection| match p {
        Projection::Dense(linear) => linear.weight().clone(),
        _ => panic!("expected dense frozen weight"),
    };
    let TokenEmbedding::Dense(embed) = &t.model.embed_tokens else {
        panic!("expected BF16 embedding")
    };
    add(embed);
    add(t.model.norm.as_ref().unwrap());
    add(&weight(&t.model.lm_head.as_ref().unwrap().projection));
    for layer in t.model.stack.resident_layers().unwrap() {
        add(&layer.input_ln);
        add(&layer.post_ln);
        add(layer.pre_ff_ln.as_ref().unwrap());
        add(layer.post_ff_ln.as_ref().unwrap());
        let (Attention::Gqa(a), Ffn::Dense(m)) = (&layer.attn, &layer.ffn) else {
            panic!("expected dense GQA")
        };
        match &a.qkv {
            QkvWeights::Separate(q, Some(kv)) => {
                add(&weight(q));
                add(&weight(kv.key()));
                add(&weight(kv.value().unwrap()));
            }
            QkvWeights::Fused(p) => add(&weight(p)),
            _ => panic!("missing K/V"),
        }
        add(&weight(a.glimmer_gate.as_ref().unwrap()));
        add(&weight(&a.o));
        match &m.gate_up {
            GateUp::Separate(g, u) => {
                add(&weight(g));
                add(&weight(u));
            }
            GateUp::Fused(p) => add(&weight(p)),
        }
        add(&weight(&m.down));
    }
    format!("{:x}", hash.finalize())
}

fn release(t: Trainer) {
    let dev = t.model.device.clone();
    dev.synchronize().unwrap();
    drop(t);
    shared::trim_cuda_mem_pool(&dev);
    dev.synchronize().unwrap();
}

fn start(mut t: Trainer, probe: &Probe, case: &'static str) -> Trainer {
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

fn numerical(i: &Inputs) {
    {
        let device = crate::select_device().unwrap();
        assert!(device.is_cuda());
        super::super::glimmer_sigmoid::verify_vjp(&device).unwrap();
        super::super::glimmer_sigmoid::verify_unchanged(&device).unwrap();
        println!("Glimmer BF16 sigmoid saved-output VJP and unchanged arithmetic verified");
    }
    let p = i.numerical();
    let mut rows = Rows::new();
    let t = Trainer::supervised(
        &i.root,
        &p.sft,
        &i.data,
        &i.authority,
        TrainingCancelFlag::new(),
        None,
    )
    .unwrap();
    let mut t = start(t, &p, "sft");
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
        )
        .unwrap(),
        &p,
        "grpo",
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
    let provider = crate::LlamaProvider::load(&load).unwrap();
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
    let open = |r: Option<&ResumeSource>| {
        Trainer::supervised(
            &i.root,
            &i.sft,
            &i.data,
            &i.authority,
            TrainingCancelFlag::new(),
            r,
        )
        .unwrap()
    };
    let save = |t: &mut Trainer, name: &str| {
        let dir = i.out.join(name);
        std::fs::create_dir(&dir).unwrap();
        t.commit(
            &dir.join("peft"),
            &dir.join("resume"),
            SafetensorsDType::F32,
        )
        .unwrap()
    };
    let mut t = open(None);
    let before = fingerprint(&t);
    t.supervised_step().unwrap();
    let (peft, first) = save(&mut t, "interrupted");
    let resume = ResumeSource {
        peft_dir: peft.peft_dir,
        resume_dir: first.resume_dir.clone(),
    };
    t.cancel_after_head = true;
    let error = t.supervised_step().unwrap_err();
    assert!(matches!(to_core(error), core_llm::Error::Canceled));
    assert_eq!(t.optimizer.step_count(), 1);
    assert_eq!(fingerprint(&t), before);
    release(t);
    let mut t = open(Some(&resume));
    t.supervised_step().unwrap();
    let (peft, resumed) = save(&mut t, "resumed");
    let after = fingerprint(&t);
    release(t);
    let mut t = open(None);
    t.supervised_step().unwrap();
    t.supervised_step().unwrap();
    let (_, control) = save(&mut t, "control");
    assert_eq!(fingerprint(&t), before);
    release(t);
    serve(i, &peft);
    i.write_supervised(&first, &resumed, &control, &before, &after);
}

fn grpo(i: &Inputs) {
    i.closed_loop(|job, options, batch| {
        let mut t = Trainer::grpo(&i.root, job, options).unwrap();
        let before = fingerprint(&t);
        while !batch.is_empty() {
            let update = t
                .grpo_step(|policy, rng, n| Ok(batch.next(policy, rng, n).unwrap()))
                .unwrap();
            assert_eq!(update.is_some(), batch.is_empty());
        }
        let (peft, resume) = t
            .commit(
                &options.peft_output_dir,
                &options.resume_output_dir,
                options.export_dtype,
            )
            .unwrap();
        let after = fingerprint(&t);
        release(t);
        if resume.step == 2 {
            serve(i, &peft);
        }
        (peft, resume, before, after)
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
    let price = crate::LlamaProvider::load_memory_estimate(&load, true).unwrap();
    let estimate = estimate(&resolve(&i.sft).unwrap(), max, &price).unwrap();
    assert!(estimate.total_device_bytes <= i.available_bytes);
    match i.mode.as_str() {
        #[cfg(all(feature = "model-inference-proof", feature = "cuda"))]
        "numerical"
            if serde_json::from_str::<serde_json::Value>(
                &std::env::var("GLIMMER_TRAINING_CONTEXT").unwrap(),
            )
            .unwrap()["rms_diagnostic"]
                .as_bool()
                == Some(true) =>
        {
            rms_diagnostic(i)
        }
        "numerical" => numerical(&i),
        "supervised" => supervised(&i),
        "grpo" => grpo(&i),
        _ => unreachable!(),
    }
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_training::proof::native_glimmer_training");
}
