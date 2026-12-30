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

#[allow(clippy::duplicate_mod)]
#[path = "../../../../../test-support/training_audit.rs"]
mod training_audit;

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

fn build_tiny_glimmer_targets(
    fixture: &training_audit::AuditFixture,
    use_rslora_override: Option<bool>,
) -> Vec<Pair> {
    fixture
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
            Pair {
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
        .collect()
}

fn load_tiny_glimmer_config(tiny_dir: &Path) -> crate::ModelConfig {
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny_dir.join("config.json")).unwrap()).unwrap();
    let v = &raw["text_config"];
    let num_layers = v["num_hidden_layers"].as_u64().unwrap() as usize;
    let uniform_sliding = core_llm::model_config::UniformSlidingAttention::from_json(
        v,
        Architecture::Glimmer,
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
        architecture: Architecture::Glimmer,
        max_position_embeddings: v["max_position_embeddings"].as_i64().unwrap() as i32,
        quantization: None,
        stored_overrides: BTreeMap::new(),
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
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tiny_glimmer_trainer(
    tiny_dir: &Path,
    device: &Device,
    dtype: DType,
    job: NativeTrainingJobSpec,
    objective: Objective,
    targets: Vec<Pair>,
    initial_adapter: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    initial_policy_version: String,
) -> Trainer {
    let cfg = load_tiny_glimmer_config(tiny_dir);
    let weights = crate::primitives::Weights::from_dir(tiny_dir, device).unwrap();
    let model =
        CausalLm::from_weights_dtype(&weights, "model.language_model", cfg, None, dtype).unwrap();
    let mut params = Params::new();
    for t in &targets {
        for key in [&t.lora_a_key, &t.lora_b_key] {
            let (shape, vals) = &initial_adapter[key];
            let tensor = Tensor::from_slice(vals, shape.as_slice(), device).unwrap();
            params.insert(key.clone(), Var::from_tensor(&tensor).unwrap());
        }
    }
    let shapes_map = shapes(&targets);
    let optimizer = CandleAdamW::from_shapes(&shapes_map, job.optimizer.clone(), device).unwrap();
    let rng = TrainingRngCursor::new(job.seed);
    let policy = PolicyResumeState {
        policy_version: initial_policy_version,
        accepted_groups: 0,
        rejected_groups: 0,
        flat_reward_groups: 0,
        last_committed_group_ids: vec![],
        last_committed_episode_ids: vec![],
    };
    Trainer {
        model,
        base: None,
        job,
        objective,
        cancel: TrainingCancelFlag::new(),
        targets,
        params,
        optimizer,
        progress: Progress::new(rng, policy),
        adapter_digest: None,
        metrics: None,
        last_clipped_grad_norm: 0.0,
        last_numerical_guard_activations: GrpoNumericalGuardActivations::default(),
        memory_estimate_device_bytes: 0,
        usable: true,
        audit: None,
        cancel_after_head: false,
        last_grads: None,
    }
}

/// SW-7706 (Glimmer Candle): Independent two-update SFT & GRPO audit against SW-7705 fixtures,
/// directional derivatives, per-target gradients, AdamW moments & FP32 masters, config sensitivity
/// without silent clamps, KL beta=0 vs nonzero gradient sensitivity & defect rejection, and all
/// AC3 mutation rejections on the real production Candle Glimmer `Trainer`.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn candle_glimmer_tiny_independent_two_step_audit_proof() {
    use core_llm::training::{
        compute_grpo_reference_token_logprobs_f64, decode_adamw_state_safetensors,
        grpo_reference_group_loss_f64, GrpoTurnReferenceInput,
    };
    use shared::TrainingHead;
    use training_audit::{
        audit_glimmer_template, audit_permission_authority, audit_permissions,
        build_fixed_support_plan, check_scalar, grade_observed_update, independent_adamw_step_f64,
        logprobs_with_fixed_support_f64, verify_ac3_mutation_rejections, verify_kl_directional_fd,
        verify_kl_gradient_sensitivity_and_defects, AuditFixture, AuditTolerances, ObservedUpdate,
    };

    let fixture = AuditFixture::load("glimmer");
    let device = crate::select_device().unwrap_or(Device::Cpu);
    let (dtype, tol) = if device.is_cuda() {
        (DType::BF16, AuditTolerances::bf16_strict())
    } else {
        (DType::F32, AuditTolerances::f32_strict())
    };

    let template = audit_glimmer_template();
    let permissions = audit_permissions();
    let lora_spec = fixture.lora_spec();
    let active_keys = fixture.active_keys();
    let targets = build_tiny_glimmer_targets(&fixture, None);
    let target_shapes = shapes(&targets);
    let init_master: BTreeMap<String, Vec<f32>> = fixture
        .initial_adapter
        .iter()
        .map(|(k, (_, v))| (k.clone(), v.clone()))
        .collect();
    let zero_moments: BTreeMap<String, Vec<f32>> = init_master
        .iter()
        .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
        .collect();

    let extract_expected = |map: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                            prefix: &str|
     -> BTreeMap<String, Vec<f32>> {
        active_keys
            .iter()
            .map(|k| (k.clone(), map[&format!("{prefix}.{k}")].1.clone()))
            .collect()
    };

    let base_spec = TrainingBaseSpec::official_glimmer();

    #[allow(clippy::type_complexity)]
    let snapshot_state = |t: &Trainer,
                          step: u32|
     -> (
        BTreeMap<String, Vec<f32>>,
        BTreeMap<String, Vec<f32>>,
        BTreeMap<String, Vec<f32>>,
    ) {
        let masters: BTreeMap<String, Vec<f32>> = t
            .params
            .iter()
            .map(|(k, v)| (k.clone(), values(v).unwrap()))
            .collect();
        let bytes = t.optimizer.encode_with_master_map(&masters, None).unwrap();
        let decoded = decode_adamw_state_safetensors(&bytes, &target_shapes, Some(step)).unwrap();
        let m = decoded
            .moments
            .iter()
            .map(|(k, v)| (k.clone(), v.m.clone()))
            .collect();
        let v = decoded
            .moments
            .iter()
            .map(|(k, v)| (k.clone(), v.v.clone()))
            .collect();
        (m, v, decoded.master_params.unwrap())
    };

    // -------------------------------------------------------------------------
    // AC1 (Supervised): Two production updates via Trainer::supervised_step()
    // -------------------------------------------------------------------------
    let sft_dataset = fixture.supervised_dataset(&template, &permissions);
    let sft_dataset_digest = sft_dataset
        .validate(Some(&template))
        .unwrap()
        .dataset_digest;
    let sft_job = NativeTrainingJobSpec {
        schema_version: "sceneworks.llm_lora_job.v1".to_string(),
        job_id: "sw-7706-glimmer-sft".to_string(),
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
    let sft_plan =
        SupervisedJobPlan::build_authorized(&sft_job, &sft_dataset, &audit_permission_authority())
            .unwrap();
    let mut sft_trainer = build_tiny_glimmer_trainer(
        &fixture.tiny_dir,
        &device,
        dtype,
        sft_job.clone(),
        Objective::Supervised(sft_plan),
        targets.clone(),
        &fixture.initial_adapter,
        "supervised-step-0".to_string(),
    );
    let frozen_before = fingerprint(&sft_trainer);
    let mut sft_prev_master = init_master.clone();
    let mut sft_prev_m = zero_moments.clone();
    let mut sft_prev_v = zero_moments.clone();
    let mut sft_obs_step1: Option<ObservedUpdate> = None;
    let mut sft_step_grads: BTreeMap<u32, BTreeMap<String, Vec<f32>>> = BTreeMap::new();

    for exp_upd in &fixture.manifest.supervised.updates {
        let step = exp_upd.update;
        let metrics = sft_trainer.supervised_step().unwrap();
        assert_eq!(
            sft_trainer.optimizer.step_count(),
            exp_upd.counters.optimizer_step
        );
        assert_eq!(
            sft_trainer.progress.rng.draw_counter(),
            exp_upd.counters.rng_draw_counter
        );
        assert_eq!(metrics.tokens_processed, exp_upd.counters.tokens_processed);
        let grads = sft_trainer.last_grads.clone().unwrap();
        sft_step_grads.insert(step, grads.clone());
        let (m_map, v_map, master_map) = snapshot_state(&sft_trainer, step);
        let obs = ObservedUpdate {
            loss: metrics.loss,
            policy_loss: None,
            mean_kl: None,
            clipped_fraction: None,
            grad_norm: metrics.grad_norm,
            clipped_grad_norm: sft_trainer.last_clipped_grad_norm,
            grads,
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
            &format!("candle.glimmer.sft.u{step}"),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        if step == 1 {
            sft_obs_step1 = Some(obs);
        }
        sft_prev_master = master_map;
        sft_prev_m = m_map;
        sft_prev_v = v_map;
    }
    assert_eq!(
        frozen_before,
        fingerprint(&sft_trainer),
        "Glimmer Candle SFT mutated frozen base weights"
    );

    let mut first_cd_pair: Option<(f64, f64)> = None;
    let kl_grad_diff_pair: Option<(Vec<f32>, Vec<f32>)>;

    // AC1: Directional derivatives on native Glimmer SFT forward pass vs manifest central_differences.
    {
        let sft_plan_fd = SupervisedJobPlan::build_authorized(
            &sft_job,
            &sft_dataset,
            &audit_permission_authority(),
        )
        .unwrap();
        let fd_trainer = build_tiny_glimmer_trainer(
            &fixture.tiny_dir,
            &device,
            dtype,
            sft_job.clone(),
            Objective::Supervised(sft_plan_fd),
            targets.clone(),
            &fixture.initial_adapter,
            "supervised-step-0".to_string(),
        );
        let ex0 = &fixture.manifest.supervised.examples[0];
        let batch0 = shared::TrainingBatch {
            input_ids: vec![ex0.token_ids[..ex0.token_ids.len() - 1].to_vec()],
            target_ids: vec![ex0.token_ids[1..].to_vec()],
            loss_mask: vec![ex0.loss_mask[1..].iter().map(|&m| f32::from(m)).collect()],
        };
        let (_, mask_sum) = batch0
            .validate_for_model(fd_trainer.vocab(), Some(sft_job.max_seq_len))
            .unwrap();
        let eval_loss = || -> f64 {
            with_op_mode(OpMode::Composable, || {
                let states = fd_trainer.stash(&batch0.input_ids[0], false).unwrap();
                let (loss, _) = fd_trainer
                    .supervised_head(&states.output, &batch0, mask_sum)
                    .unwrap();
                f64::from(loss)
            })
        };
        let mut analytic_grads = Gradients::new();
        with_op_mode(OpMode::Composable, || {
            let states = fd_trainer.stash(&batch0.input_ids[0], false).unwrap();
            let (_, cot) = fd_trainer
                .supervised_head(&states.output, &batch0, mask_sum)
                .unwrap();
            fd_trainer
                .backward(states, cot, &mut analytic_grads, 1.0)
                .unwrap();
        });
        for probe in &fixture.manifest.central_differences.supervised {
            let var = &fd_trainer.params[&probe.param_key];
            let (shape, orig) = &fixture.initial_adapter[&probe.param_key];
            let flat_idx = probe.coord[0] * shape[1] + probe.coord[1];
            let h = if device.is_cuda() {
                (probe.step_size as f32).max(1e-2)
            } else {
                (probe.step_size as f32).max(1e-3)
            };
            let mut plus = orig.clone();
            plus[flat_idx] += h;
            var.set(&Tensor::from_slice(&plus, shape.as_slice(), &device).unwrap())
                .unwrap();
            let lp = eval_loss();
            let mut minus = orig.clone();
            minus[flat_idx] -= h;
            var.set(&Tensor::from_slice(&minus, shape.as_slice(), &device).unwrap())
                .unwrap();
            let lm = eval_loss();
            var.set(&Tensor::from_slice(orig, shape.as_slice(), &device).unwrap())
                .unwrap();
            let native_fd = (lp - lm) / (2.0 * f64::from(h));
            let native_grad =
                f64::from(values(&analytic_grads[&probe.param_key]).unwrap()[flat_idx]);
            if first_cd_pair.is_none() {
                first_cd_pair = Some((native_grad, native_fd));
            }
            check_scalar(
                native_grad,
                probe.central_diff,
                tol.fd_abs,
                tol.fd_rel,
                &format!("candle.glimmer.sft.grad_vs_manifest.{}", probe.param_key),
            )
            .unwrap();
            check_scalar(
                native_fd,
                probe.central_diff,
                tol.fd_abs,
                tol.fd_rel,
                &format!("candle.glimmer.sft.fd_vs_manifest.{}", probe.param_key),
            )
            .unwrap();
        }
    }

    // AC1: Inactive target invariance — omit one target and verify it is absent & base unchanged.
    {
        let mut subset_targets = targets.clone();
        let omitted = subset_targets.pop().unwrap();
        let mut subset_job = sft_job.clone();
        subset_job.max_steps = 1;
        let subset_plan = SupervisedJobPlan::build_authorized(
            &subset_job,
            &sft_dataset,
            &audit_permission_authority(),
        )
        .unwrap();
        let mut subset_trainer = build_tiny_glimmer_trainer(
            &fixture.tiny_dir,
            &device,
            dtype,
            subset_job,
            Objective::Supervised(subset_plan),
            subset_targets,
            &fixture.initial_adapter,
            "supervised-step-0".to_string(),
        );
        let before = fingerprint(&subset_trainer);
        subset_trainer.supervised_step().unwrap();
        assert_eq!(before, fingerprint(&subset_trainer));
        assert!(!subset_trainer.params.contains_key(&omitted.lora_a_key));
        assert!(!subset_trainer.params.contains_key(&omitted.lora_b_key));
    }

    // -------------------------------------------------------------------------
    // AC1 (GRPO): Two production updates + flat-reward skip via Trainer::grpo_step()
    // -------------------------------------------------------------------------
    let grpo_spec = fixture.manifest.grpo.config.to_spec();
    let grpo_job = NativeTrainingJobSpec {
        schema_version: "sceneworks.llm_lora_job.v1".to_string(),
        job_id: "sw-7706-glimmer-grpo".to_string(),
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
    let mut grpo_trainer = build_tiny_glimmer_trainer(
        &fixture.tiny_dir,
        &device,
        dtype,
        grpo_job.clone(),
        Objective::Grpo {
            initial: fixture.manifest.grpo.initial_policy_version.clone(),
            authority: audit_permission_authority(),
        },
        targets.clone(),
        &fixture.initial_adapter,
        fixture.manifest.grpo.initial_policy_version.clone(),
    );
    let grpo_frozen_before = fingerprint(&grpo_trainer);
    let mut grpo_prev_master = init_master.clone();
    let mut grpo_prev_m = zero_moments.clone();
    let mut grpo_prev_v = zero_moments.clone();
    let mut grpo_obs_step1: Option<ObservedUpdate> = None;

    for (g_idx, exp_grp) in fixture.manifest.grpo.groups.iter().enumerate() {
        if grpo_trainer.optimizer.step_count() > 0 {
            grpo_trainer.adapter_digest = Some(format!(
                "sha256:{:064x}",
                grpo_trainer.optimizer.step_count()
            ));
        }
        let step_out = grpo_trainer
            .grpo_step(|pol, rng, _ordinal| {
                let _ = rng.next_u64();
                Ok(fixture.grpo_bundle(g_idx, pol, &permissions))
            })
            .unwrap();
        if exp_grp.skipped_flat_reward {
            assert!(
                step_out.is_none(),
                "flat reward group {g_idx} must return None without mutating weights"
            );
            assert_eq!(
                grpo_trainer.progress.policy.flat_reward_groups,
                u64::from(exp_grp.counters.flat_reward_groups)
            );
            assert_eq!(
                grpo_trainer.optimizer.step_count(),
                exp_grp.counters.optimizer_step
            );
            // Verify moments & masters remained bit-for-bit unchanged across flat group.
            let (m_cur, v_cur, master_cur) =
                snapshot_state(&grpo_trainer, exp_grp.counters.optimizer_step);
            assert_eq!(m_cur, grpo_prev_m);
            assert_eq!(v_cur, grpo_prev_v);
            assert_eq!(master_cur, grpo_prev_master);
            continue;
        }
        let metrics = step_out.expect("eligible GRPO group must produce metrics");
        let opt_step = exp_grp.counters.optimizer_step;
        assert_eq!(grpo_trainer.optimizer.step_count(), opt_step);
        assert_eq!(
            grpo_trainer.progress.policy.accepted_groups,
            u64::from(exp_grp.counters.accepted_groups)
        );
        let grads = grpo_trainer.last_grads.clone().unwrap();
        let (m_map, v_map, master_map) = snapshot_state(&grpo_trainer, opt_step);
        let obs = ObservedUpdate {
            loss: metrics.loss,
            policy_loss: None,
            mean_kl: metrics.kl_divergence,
            clipped_fraction: None,
            grad_norm: metrics.grad_norm,
            clipped_grad_norm: grpo_trainer.last_clipped_grad_norm,
            grads,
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
            None,
            exp_grp.mean_kl,
            None,
            exp_grp.grad_norm.unwrap(),
            exp_grp.clipped_grad_norm.unwrap(),
            &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.grad")),
            &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.m")),
            &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.v")),
            &extract_expected(&fixture.expected_grpo, &format!("g{g_idx}.master")),
            &tol,
            &format!("candle.glimmer.grpo.g{g_idx}"),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        if opt_step == 1 {
            grpo_obs_step1 = Some(obs);
        }
        grpo_prev_master = master_map;
        grpo_prev_m = m_map;
        grpo_prev_v = v_map;
    }
    assert_eq!(
        grpo_frozen_before,
        fingerprint(&grpo_trainer),
        "Glimmer Candle GRPO mutated frozen base weights"
    );

    // -------------------------------------------------------------------------
    // AC1: Optimizer config sensitivity (LR, beta1, beta2, eps, decay, clip)
    //      & rejection of silent configuration clamps
    // -------------------------------------------------------------------------
    {
        let base_opt = fixture.manifest.supervised.optimizer.to_spec();
        let sft_g1 = &sft_step_grads[&1];
        let sft_g2 = &sft_step_grads[&2];
        let run_opt_two_steps =
            |opt_cfg: &OptimizerSpec| -> (BTreeMap<String, Vec<f32>>, BTreeMap<String, Vec<f32>>) {
                let mut vars = BTreeMap::new();
                let mut g1_t = BTreeMap::new();
                let mut g2_t = BTreeMap::new();
                for (k, (shape, vals)) in &fixture.initial_adapter {
                    vars.insert(
                        k.clone(),
                        Var::from_slice(vals, shape.as_slice(), &device).unwrap(),
                    );
                    g1_t.insert(
                        k.clone(),
                        Tensor::from_slice(&sft_g1[k], shape.as_slice(), &device).unwrap(),
                    );
                    g2_t.insert(
                        k.clone(),
                        Tensor::from_slice(&sft_g2[k], shape.as_slice(), &device).unwrap(),
                    );
                }
                let mut opt =
                    CandleAdamW::from_shapes(&target_shapes, opt_cfg.clone(), &device).unwrap();
                opt.apply_step_to_vars(&vars, &g1_t).unwrap();
                opt.apply_step_to_vars(&vars, &g2_t).unwrap();
                let bytes = opt.to_safetensors_bytes().unwrap();
                let decoded =
                    decode_adamw_state_safetensors(&bytes, &target_shapes, Some(2)).unwrap();
                let masters = vars
                    .iter()
                    .map(|(k, v)| (k.clone(), values(v).unwrap()))
                    .collect();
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
                "Candle Glimmer config sensitivity `{name}` disagreed with independent f64 AdamW: {max_err}"
            );
            assert!(
                max_diff_from_base > 1e-5,
                "Candle Glimmer config `{name}` was silently clamped or ignored (diff={max_diff_from_base})"
            );
        }
    }

    // -------------------------------------------------------------------------
    // AC2: KL beta=0 vs nonzero gradient difference & defect rejection
    // -------------------------------------------------------------------------
    {
        let eval_grpo_g0_grads = |kl_beta: f64, adv_scale: f64| -> BTreeMap<String, Vec<f32>> {
            let mut cfg = grpo_spec.clone();
            cfg.kl_beta = kl_beta;
            let mut job = grpo_job.clone();
            job.grpo = Some(cfg.clone());
            let trainer = build_tiny_glimmer_trainer(
                &fixture.tiny_dir,
                &device,
                dtype,
                job,
                Objective::Grpo {
                    initial: fixture.manifest.grpo.initial_policy_version.clone(),
                    authority: audit_permission_authority(),
                },
                targets.clone(),
                &fixture.initial_adapter,
                fixture.manifest.grpo.initial_policy_version.clone(),
            );
            let pol = trainer.behavior_policy().unwrap();
            let bundle = fixture.grpo_bundle(0, &pol, &permissions);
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
            let mut grads = Gradients::new();
            let mut totals = objective::Totals::default();
            let turns: Vec<_> = bundle
                .episodes
                .iter()
                .zip(grp0.advantages.iter())
                .flat_map(|(ep, &adv)| ep.turns.iter().map(move |t| (t, adv * adv_scale)))
                .collect();
            with_op_mode(OpMode::Composable, || {
                for group in glimmer_objective::histories(turns.into_iter()).unwrap() {
                    let (ids, _) = shared::grpo::build_turn_inputs(group[0].0);
                    let reference = if cfg.kl_beta > 0.0 {
                        Some(trainer.stash(&ids, true).unwrap().output)
                    } else {
                        None
                    };
                    let states = trainer.stash(&ids, false).unwrap();
                    let cot = trainer
                        .group_head(
                            &states.output,
                            reference.as_ref(),
                            &group,
                            &cfg,
                            denom as f64,
                            &mut totals,
                        )
                        .unwrap();
                    trainer.backward(states, cot, &mut grads, 1.0).unwrap();
                }
            });
            active_keys
                .iter()
                .map(|k| (k.clone(), values(&grads[k]).unwrap()))
                .collect()
        };

        let grads_beta0 = eval_grpo_g0_grads(0.0, 1.0);
        let grads_beta_pos = eval_grpo_g0_grads(grpo_spec.kl_beta, 1.0);
        let kl_only_grads = eval_grpo_g0_grads(1.0, 0.0);

        // Shared forward-only evaluator for GRPO group-0 (total_loss, mean_kl) under arbitrary
        // adapter perturbations. Used for both AC1 GRPO central differences and AC2 non-circular
        // KL directional derivatives.
        {
            let trainer = build_tiny_glimmer_trainer(
                &fixture.tiny_dir,
                &device,
                dtype,
                grpo_job.clone(),
                Objective::Grpo {
                    initial: fixture.manifest.grpo.initial_policy_version.clone(),
                    authority: audit_permission_authority(),
                },
                targets.clone(),
                &fixture.initial_adapter,
                fixture.manifest.grpo.initial_policy_version.clone(),
            );
            let grp0 = &fixture.manifest.grpo.groups[0];
            let v = trainer.vocab();
            let mut ref_all = Vec::with_capacity(grp0.episodes.len());
            let mut old_all = Vec::with_capacity(grp0.episodes.len());
            let mut mask_all = Vec::with_capacity(grp0.episodes.len());
            let mut input_ids_all = Vec::with_capacity(grp0.episodes.len());
            let mut plans_all = Vec::with_capacity(grp0.episodes.len());
            with_op_mode(OpMode::Composable, || {
                for ep in &grp0.episodes {
                    let mut input_ids = Vec::new();
                    input_ids.extend_from_slice(&ep.prompt_token_ids);
                    input_ids
                        .extend_from_slice(&ep.sampled_token_ids[..ep.sampled_token_ids.len() - 1]);
                    let sup = ep.sampling_support.to_core();
                    let p_len = ep.prompt_token_ids.len();
                    let h_ref = trainer.stash(&input_ids, true).unwrap().output;
                    let logits_ref = trainer.project(&h_ref).unwrap();
                    let flat_ref = values(&logits_ref).unwrap();
                    let rows_ref: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                        .map(|j| &flat_ref[(p_len - 1 + j) * v..(p_len + j) * v])
                        .collect();
                    ref_all.push(
                        compute_grpo_reference_token_logprobs_f64(
                            &rows_ref,
                            &ep.sampled_token_ids,
                            &sup,
                        )
                        .unwrap(),
                    );
                    let h0 = trainer.stash(&input_ids, false).unwrap().output;
                    let logits0 = trainer.project(&h0).unwrap();
                    let flat0 = values(&logits0).unwrap();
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
            });
            let eval_grpo_g0_loss_and_kl = |perturb: &BTreeMap<String, Vec<f32>>| -> (f64, f64) {
                for (key, var) in &trainer.params {
                    let (shape, mut vals) = fixture.initial_adapter[key].clone();
                    if let Some(delta) = perturb.get(key) {
                        for (dst, &d) in vals.iter_mut().zip(delta.iter()) {
                            *dst += d;
                        }
                    }
                    var.set(&Tensor::from_slice(&vals, shape.as_slice(), &device).unwrap())
                        .unwrap();
                }
                let mut cur_all = Vec::with_capacity(grp0.episodes.len());
                with_op_mode(OpMode::Composable, || {
                    for (idx, (ep, input_ids)) in
                        grp0.episodes.iter().zip(input_ids_all.iter()).enumerate()
                    {
                        let sup = ep.sampling_support.to_core();
                        let p_len = ep.prompt_token_ids.len();
                        let h_cur = trainer.stash(input_ids, false).unwrap().output;
                        let logits = trainer.project(&h_cur).unwrap();
                        let flat = values(&logits).unwrap();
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
                });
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
                let ep_denom = ep_mask.iter().filter(|&&m| m > 0).count();

                let pol = trainer.behavior_policy().unwrap();
                let bundle = fixture.grpo_bundle(0, &pol, &permissions);
                let ep_turns: Vec<_> = bundle.episodes[ep_idx]
                    .turns
                    .iter()
                    .map(|t| (t, ep_adv))
                    .collect();
                let mut ep_grads_raw = Gradients::new();
                let mut ep_totals = objective::Totals::default();
                with_op_mode(OpMode::Composable, || {
                    for group in glimmer_objective::histories(ep_turns.into_iter()).unwrap() {
                        let (ids, _) = shared::grpo::build_turn_inputs(group[0].0);
                        let reference = Some(trainer.stash(&ids, true).unwrap().output);
                        let states = trainer.stash(&ids, false).unwrap();
                        let cot = trainer
                            .group_head(
                                &states.output,
                                reference.as_ref(),
                                &group,
                                &grpo_spec,
                                ep_denom as f64,
                                &mut ep_totals,
                            )
                            .unwrap();
                        trainer
                            .backward(states, cot, &mut ep_grads_raw, 1.0)
                            .unwrap();
                    }
                });
                let ep_grads: BTreeMap<String, Vec<f32>> = active_keys
                    .iter()
                    .map(|k| (k.clone(), values(&ep_grads_raw[k]).unwrap()))
                    .collect();

                let eval_ep_loss = |param_key: &str, flat_idx: usize, delta: f32| -> f64 {
                    for (key, var) in &trainer.params {
                        let (shape, mut vals) = fixture.initial_adapter[key].clone();
                        if key == param_key {
                            vals[flat_idx] += delta;
                        }
                        var.set(&Tensor::from_slice(&vals, shape.as_slice(), &device).unwrap())
                            .unwrap();
                    }
                    let cur_lps = with_op_mode(OpMode::Composable, || {
                        let h_cur = trainer.stash(ep_input_ids, false).unwrap().output;
                        let logits = trainer.project(&h_cur).unwrap();
                        let flat = values(&logits).unwrap();
                        let rows: Vec<&[f32]> = (0..ep.sampled_token_ids.len())
                            .map(|j| &flat[(ep_p_len - 1 + j) * v..(ep_p_len + j) * v])
                            .collect();
                        logprobs_with_fixed_support_f64(
                            &rows,
                            &ep.sampled_token_ids,
                            &ep_sup,
                            plans_all[ep_idx].as_ref(),
                        )
                    });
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
                    let h = if device.is_cuda() {
                        (probe.step_size as f32).max(1e-2)
                    } else {
                        (probe.step_size as f32).max(1e-3)
                    };
                    let lp = eval_ep_loss(&probe.param_key, flat_idx, h);
                    let lm = eval_ep_loss(&probe.param_key, flat_idx, -h);
                    let native_fd = (lp - lm) / (2.0 * f64::from(h));
                    let native_grad = f64::from(ep_grads[&probe.param_key][flat_idx]);
                    check_scalar(
                        native_fd,
                        probe.central_diff,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("candle.glimmer.grpo.fd_vs_manifest.{}", probe.param_key),
                    )
                    .unwrap();
                    check_scalar(
                        native_grad,
                        native_fd,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("candle.glimmer.grpo.grad_vs_fd.{}", probe.param_key),
                    )
                    .unwrap();
                    check_scalar(
                        native_grad,
                        probe.central_diff,
                        tol.fd_abs,
                        tol.fd_rel,
                        &format!("candle.glimmer.grpo.grad_vs_manifest.{}", probe.param_key),
                    )
                    .unwrap();
                }
            }

            // AC2: Non-circular KL directional FD along u = measured_kl_g / ||measured_kl_g||.
            let kl_dir_h = if device.is_cuda() { 1e-2f32 } else { 1e-3f32 };
            verify_kl_directional_fd(
                &grads_beta0,
                &grads_beta_pos,
                grpo_spec.kl_beta,
                kl_dir_h,
                |delta| eval_grpo_g0_loss_and_kl(delta).1,
                &tol,
                "candle.glimmer.grpo",
            );
        }
        verify_kl_gradient_sensitivity_and_defects(
            &grads_beta0,
            &grads_beta_pos,
            &kl_only_grads,
            grpo_spec.kl_beta,
            &tol,
            "candle.glimmer.grpo",
        );
        kl_grad_diff_pair = Some(training_audit::extract_kl_grad_diff_pair(
            &grads_beta0,
            &grads_beta_pos,
            &kl_only_grads,
            grpo_spec.kl_beta,
        ));
    }

    // -------------------------------------------------------------------------
    // AC3: Mutation rejections (all 7 required defects + healthy controls)
    // -------------------------------------------------------------------------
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
            "candle.glimmer.sft.ac3",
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
            None,
            grpo_g0.mean_kl,
            None,
            grpo_g0.grad_norm.unwrap(),
            grpo_g0.clipped_grad_norm.unwrap(),
            &extract_expected(&fixture.expected_grpo, "g0.grad"),
            &extract_expected(&fixture.expected_grpo, "g0.m"),
            &extract_expected(&fixture.expected_grpo, "g0.v"),
            &extract_expected(&fixture.expected_grpo, "g0.master"),
            &tol,
            "candle.glimmer.grpo.ac3",
        );

        // Live mutation 6: Deliberate shifted labels.
        let mut shifted_ds = sft_dataset.clone();
        for ex in &mut shifted_ds.examples {
            ex.token_ids.rotate_left(1);
        }
        let mut shifted_job = sft_job.clone();
        shifted_job.dataset_digest = shifted_ds.validate(Some(&template)).unwrap().dataset_digest;
        shifted_job.max_steps = 1;
        let shifted_plan = SupervisedJobPlan::build_authorized(
            &shifted_job,
            &shifted_ds,
            &audit_permission_authority(),
        )
        .unwrap();
        let mut shifted_trainer = build_tiny_glimmer_trainer(
            &fixture.tiny_dir,
            &device,
            dtype,
            shifted_job,
            Objective::Supervised(shifted_plan),
            targets.clone(),
            &fixture.initial_adapter,
            "supervised-step-0".to_string(),
        );
        let shifted_metrics = shifted_trainer.supervised_step().unwrap();
        let (shifted_m, shifted_v, shifted_master) = snapshot_state(&shifted_trainer, 1);
        let shifted_obs = ObservedUpdate {
            loss: shifted_metrics.loss,
            policy_loss: None,
            mean_kl: None,
            clipped_fraction: None,
            grad_norm: shifted_metrics.grad_norm,
            clipped_grad_norm: shifted_trainer.last_clipped_grad_norm,
            grads: shifted_trainer.last_grads.clone().unwrap(),
            m: shifted_m,
            v: shifted_v,
            master: shifted_master,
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
            "candle.glimmer.sft.shifted_labels",
        )
        .expect_err("deliberate shifted labels must fail audit grader");
        assert!(
            shifted_err.contains(".loss")
                || shifted_err.contains(".grad_norm")
                || shifted_err.contains(".grad."),
            "deliberate shifted labels should fail at .loss, .grad_norm, or .grad., got: {shifted_err}"
        );

        // Live mutation 7: Wrong LoRA scale (use_rslora = false).
        let bad_scale_targets = build_tiny_glimmer_targets(&fixture, Some(false));
        let mut bad_scale_job = sft_job.clone();
        bad_scale_job.max_steps = 1;
        bad_scale_job.lora.use_rslora = false;
        let bad_scale_plan = SupervisedJobPlan::build_authorized(
            &bad_scale_job,
            &sft_dataset,
            &audit_permission_authority(),
        )
        .unwrap();
        let mut bad_scale_trainer = build_tiny_glimmer_trainer(
            &fixture.tiny_dir,
            &device,
            dtype,
            bad_scale_job,
            Objective::Supervised(bad_scale_plan),
            bad_scale_targets,
            &fixture.initial_adapter,
            "supervised-step-0".to_string(),
        );
        let bad_scale_metrics = bad_scale_trainer.supervised_step().unwrap();
        let (bad_scale_m, bad_scale_v, bad_scale_master) = snapshot_state(&bad_scale_trainer, 1);
        let bad_scale_obs = ObservedUpdate {
            loss: bad_scale_metrics.loss,
            policy_loss: None,
            mean_kl: None,
            clipped_fraction: None,
            grad_norm: bad_scale_metrics.grad_norm,
            clipped_grad_norm: bad_scale_trainer.last_clipped_grad_norm,
            grads: bad_scale_trainer.last_grads.clone().unwrap(),
            m: bad_scale_m,
            v: bad_scale_v,
            master: bad_scale_master,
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
            "candle.glimmer.sft.wrong_lora_scale",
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
        let actual_dev = if device.is_cuda() {
            "candle-cuda"
        } else if device.is_metal() {
            "candle-metal"
        } else {
            "candle-cpu"
        };
        let precision_mode = if device.is_cuda() { "bf16" } else { "fp32" };
        let meta = qe::ProofBindingMeta {
            family: "glimmer",
            backend: "candle-cuda",
            objective: "numerical",
            package: "candle-llm",
            target: "candle_llm",
            fqn: "models::llama::glimmer_training::proof::candle_glimmer_tiny_independent_two_step_audit_proof",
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
            precision_mode,
            &[
                qe::LoadedFileRecord::from_path("config", &fixture.tiny_dir.join("config.json")),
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

    #[cfg(feature = "model-inference-proof")]
    {
        if let Some(scope) = crate::model_proof::requested_scope() {
            let backend = if device.is_cuda() {
                "candle-cuda"
            } else if device.is_metal() {
                "candle-metal"
            } else if device.is_cpu() {
                "candle-cpu"
            } else {
                "unknown"
            };
            crate::model_proof::emit_observed_tensor_backend(&scope, backend);
        }
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_training::proof::candle_glimmer_tiny_independent_two_step_audit_proof"
        );
    }
}
