//! CPU scalar receipts for endpoint authors. The logits and tangents are given
//! numbers. No model, tensor, training loop or backend participates.
use super::*;
use nano::tokenizer::{BOS, END_THINK, EOS, THINK};
use serde::Deserialize;

#[derive(Deserialize)]
struct Oracle {
    factors: [f64; 2],
    scale: f64,
    supervised: Supervised,
    grpo: Group,
}

#[derive(Deserialize)]
struct Step {
    loss: f64,
    inputs: Vec<f64>,
    gradient: [f64; 2],
    norm: f64,
    clip: f64,
    m: [f64; 2],
    v: [f64; 2],
    after: [f64; 2],
}

#[derive(Deserialize)]
struct Supervised {
    #[serde(flatten)]
    step: Step,
    mask: Vec<u8>,
    scores: Vec<f32>,
    probabilities: Vec<f64>,
}

#[derive(Deserialize)]
struct Group {
    #[serde(flatten)]
    step: Step,
    advantages: [f64; 2],
    mean: f64,
    std: f64,
    policy: f64,
    kl: f64,
    clipped: [bool; 4],
    current: [f32; 4],
    behavior: [f32; 4],
    reference: [f32; 4],
    processed: [[f64; 4]; 3],
}

fn fixtures() -> (Oracle, NativeTrainingJobSpec, RolloutInterchangeBundle) {
    let oracle = include_str!("../../../../../llm/testdata/nemochonk/optimizer/expected.json");
    let job = include_str!("../../../../../llm/testdata/nemochonk/training/job.json");
    let group = include_str!("../../../../../llm/testdata/nemochonk/training/rollout.json");
    (
        serde_json::from_str(oracle).unwrap(),
        serde_json::from_str(job).unwrap(),
        serde_json::from_str(group).unwrap(),
    )
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
}

// Change one fixed target score without rerunning sampling or a projection.
// P'(target) = P(target) * exp(delta) / (1 + P(target) * expm1(delta)).
fn shift(lp: f64, delta: f64) -> f64 {
    lp + delta - (lp.exp() * delta.exp_m1()).ln_1p()
}

// Difference the shared loss on each side of the fixture. Use the physical
// layer-5 pilot geometry for the two sparse first-step moment records.
fn check_step(
    job: &NativeTrainingJobSpec,
    oracle: &Oracle,
    step: &Step,
    loss: impl Fn(&[f64]) -> f64,
) {
    let targets = job.lora.resolve_nemo_chonk_target_specs().unwrap();
    let q = targets
        .iter()
        .find(|t| t.layer == 5 && t.lora_a_key.contains(".wq."))
        .unwrap();
    assert_eq!(targets.len(), 16);
    assert_eq!(
        (q.in_features, q.out_features, q.packed_rank),
        (3072, 4096, 16)
    );
    close(q.scale, oracle.scale);
    let opt = &job.optimizer;
    let directional = |other: f64, h: f64| {
        let evaluate = |sign: f64| {
            let shifts: Vec<_> = step
                .inputs
                .iter()
                .map(|x| x * q.scale * other * h * sign)
                .collect();
            loss(&shifts)
        };
        (evaluate(1.) - evaluate(-1.)) / (2. * h)
    };
    let gradient = [oracle.factors[1], oracle.factors[0]].map(|other| {
        let h = 1. / 4096.;
        (4. * directional(other, h / 2.) - directional(other, h)) / 3.
    });
    let norm = gradient[0].hypot(gradient[1]);
    let clip = (opt.max_grad_norm / norm).min(1.);
    assert!((norm - step.norm).abs() < 1e-9 && (clip - step.clip).abs() < 1e-9);
    let shapes = factor_shapes(&job.lora).unwrap();
    let mut expected_shapes = BTreeMap::new();
    let mut entries = Vec::new();
    let mut masters = BTreeMap::new();
    for (i, key) in [&q.lora_a_key, &q.lora_b_key].into_iter().enumerate() {
        assert!((gradient[i] - step.gradient[i]).abs() < 1e-9);
        assert!(step.gradient[i].abs() > 0.);
        let g = clip * gradient[i];
        let m = (1. - opt.beta1) * g;
        let v = (1. - opt.beta2) * g * g;
        let direction = (m / (1. - opt.beta1)) / ((v / (1. - opt.beta2)).sqrt() + opt.eps);
        let after = oracle.factors[i] * (1. - opt.weight_decay * opt.lr) - opt.lr * direction;
        close(m, step.m[i]);
        close(v, step.v[i]);
        close(after, step.after[i]);
        assert_ne!(after as f32, oracle.factors[i] as f32);
        let shape = shapes[key].clone();
        let mut sparse = vec![0f32; shape.iter().product()];
        sparse[0] = after as f32;
        masters.insert(key.clone(), sparse.clone());
        expected_shapes.insert(key.clone(), shape.clone());
        sparse[0] = m as f32;
        let mut second = vec![0f32; sparse.len()];
        second[0] = v as f32;
        entries.push(AdamWMomentEntry {
            param_key: key.clone(),
            shape,
            m: sparse,
            v: second,
        });
    }
    let bytes =
        encode_adamw_state_with_master_params_safetensors(1, &entries, Some(&masters)).unwrap();
    let saved = decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(1)).unwrap();
    assert_eq!(saved.master_params.as_ref(), Some(&masters));
    for entry in entries {
        assert_eq!(saved.moments[&entry.param_key], entry);
    }
    assert!(decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(2)).is_err());
    // A two-factor arithmetic witness cannot stand in for a complete pilot.
    assert!(decode_adamw_state_safetensors(&bytes, &shapes, Some(1)).is_err());

    // Cancellation after an uncommitted draw: reject the next commit and
    // restore the draw cursor beside the first step's saved moments.
    let mut cursor = TrainingRngCursor::new(job.seed);
    for _ in 0..4 {
        cursor.next_u64();
    }
    cursor.set_step_cursor(u64::from(saved.optimizer_step));
    let committed = cursor.state();
    let cancel = TrainingCancelFlag::new();
    cancel.check("first step").unwrap();
    let discarded = cursor.next_u64();
    cancel.clone().cancel();
    assert!(matches!(
        cancel.check("before commit"),
        Err(TrainingContractError::Cancelled { .. })
    ));
    let mut resumed = TrainingRngCursor::from_resume(&committed).unwrap();
    assert_eq!(resumed.next_u64(), discarded);
    assert_eq!(resumed.state(), cursor.state());
}

#[test]
fn masked_causal_ce_and_first_adamw_step_match_publisher_controls() {
    let (oracle, job, group) = fixtures();
    let ce = &oracle.supervised;
    let turn = &group.episodes[0].turns[0];
    let mut tokens = turn.prompt_token_ids.clone();
    tokens.extend([THINK, 1700, END_THINK, 1701, EOS]);
    assert_eq!(tokens[0], BOS);
    let sample = SupervisedExample {
        example_id: "synthetic-masked-controls".into(),
        task: group.episodes[0].task.clone(),
        token_ids: tokens,
        loss_mask: ce.mask.clone(),
        template: job.template.clone(),
    };
    validate_example(&sample).unwrap();
    let count = sample.validate().unwrap();
    assert_eq!(count, 3);
    let mask: Vec<_> = sample.loss_mask[1..]
        .iter()
        .copied()
        .map(f32::from)
        .collect();
    assert_eq!(glimmer_objective::active_span(&mask).unwrap(), 4..8);
    let mut sample_lps = Vec::new();
    for (i, &id) in sample.token_ids[1..].iter().enumerate() {
        let mut row = vec![-128f32; nano::VOCAB_SIZE];
        row[6..9].copy_from_slice(&[-2., -1., 0.]);
        row[id as usize] = ce.scores[i];
        let lp = compute_grpo_reference_token_logprobs_f64(&[&row], &[id], &turn.sampling_support)
            .unwrap()[0];
        close(lp.exp(), ce.probabilities[i]);
        sample_lps.push(lp);
    }
    let loss = |shifts: &[f64]| {
        mask.iter()
            .enumerate()
            .map(|(i, &m)| -f64::from(m) * shift(sample_lps[i], shifts[i]))
            .sum::<f64>()
            / count as f64
    };
    close(loss(&[0.; 8]), ce.step.loss);
    check_step(&job, &oracle, &ce.step, loss);
}

#[test]
fn sampled_support_clipped_group_and_first_adamw_step_agree_with_scalar_oracle() {
    let (oracle, job, group) = fixtures();
    let law = &oracle.grpo;
    let cfg = job.grpo.as_ref().unwrap();
    let rewards: Vec<_> = group.episodes.iter().map(|ep| ep.reward.score).collect();
    let (advantages, mean, std) = compute_group_advantages(&rewards, cfg.reward_std_eps)
        .unwrap()
        .unwrap();
    close(mean, law.mean);
    close(std, law.std);
    for (&a, &b) in advantages.iter().zip(&law.advantages) {
        close(a, b)
    }
    assert!(compute_group_advantages(&[mean, mean], cfg.reward_std_eps)
        .unwrap()
        .is_none());

    let sampling = crate::Sampling {
        temperature: 0.5,
        top_k: 3,
        top_p: 0.875,
        repetition_penalty: 1.,
        repetition_context: 0,
        presence_penalty: 0.,
        presence_penalty_generated_only: false,
    };
    let support = SamplingSupport::from_sampling(&sampling, None);
    let mut targets = Vec::new();
    let mut masks = Vec::new();
    for ep in &group.episodes {
        let turn = &ep.turns[0];
        let prompt = turn.prompt_token_ids.len();
        assert_eq!(turn.action_mask, build_action_mask(prompt, 2));
        assert_eq!(turn.sampled_token_ids.last(), Some(&EOS));
        targets.extend_from_slice(&turn.sampled_token_ids);
        masks.push(&turn.action_mask[prompt..]);
    }
    let mut table = Vec::new();
    for (j, scores) in [&law.current, &law.behavior, &law.reference]
        .iter()
        .enumerate()
    {
        let mut values = Vec::new();
        for (i, &id) in targets.iter().enumerate() {
            let mut row = vec![-128f32; nano::VOCAB_SIZE];
            row[0] = 0.;
            row[8] = -1.;
            row[9] = -1.125;
            row[id as usize] = scores[i];
            let lp = processed_token_logprob_f64(&row, id, &[], &sampling, 0, None).unwrap();
            close(lp, law.processed[j][i]);
            let input = &[row.as_slice()];
            let plan = build_grpo_filtered_support_plan(input, &[id], &support)
                .unwrap()
                .unwrap();
            assert_eq!(plan.indices_u32, [0, id]);
            assert_eq!(plan.target_slots_u32, [1]);
            close(
                compute_grpo_reference_token_logprobs_f64(input, &[id], &support).unwrap()[0],
                lp,
            );
            values.push(lp);
        }
        table.push(values);
    }
    let eval = |shifts: &[f64]| {
        let current: Vec<_> = table[0]
            .iter()
            .zip(shifts)
            .map(|(&lp, &d)| shift(lp, d / f64::from(sampling.temperature)))
            .collect();
        let turns: Vec<_> = advantages
            .iter()
            .enumerate()
            .map(|(episode, &advantage)| {
                let range = episode * 2..episode * 2 + 2;
                GrpoTurnReferenceInput {
                    advantage,
                    current_logprobs: &current[range.clone()],
                    behavior_logprobs: &table[1][range.clone()],
                    ref_logprobs: Some(&table[2][range]),
                    sampled_action_mask: masks[episode],
                }
            })
            .collect();
        grpo_reference_group_loss_f64(&turns, cfg).unwrap()
    };
    let result = eval(&[0.; 4]);
    close(result.total_loss, law.step.loss);
    close(result.policy_loss, law.policy);
    close(result.mean_kl, law.kl);
    close(result.clipped_fraction, 0.5);
    assert_eq!(result.trainable_tokens, 4);
    for i in 0..4 {
        let token = clipped_surrogate_token_objective(
            table[0][i],
            table[1][i],
            advantages[i / 2],
            cfg.clip_eps_low,
            cfg.clip_eps_high,
        )
        .unwrap();
        assert_eq!(token.was_clipped, law.clipped[i]);
    }
    check_step(&job, &oracle, &law.step, |shifts| eval(shifts).total_loss);
}
