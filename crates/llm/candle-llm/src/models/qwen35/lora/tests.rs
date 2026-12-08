//! Dedicated CUDA proof. The fixture receipt binds the independent PEFT reference to
//! the original BF16 weights, both adapters, prompt lengths, and numerical tolerance.
#![cfg(test)]

use super::*;
use crate::decode::{generate_step, GenerationConfig, GraphRunner};
use crate::LlamaProvider;
use core_llm::{
    CancelFlag, LlmAdapterSpec, LoadSpec, Message, PrefixCheckpointPolicy, PrefixDocumentSpan,
    PrepareSpec, Quantize, Sampling, Speculative, SpeculativeProposer, StreamEvent, TextLlm,
    TextLlmRequest, ThinkingMode,
};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::Path};

fn spec(source: &Path, tier: &Path, adapter: Option<&Path>) -> LoadSpec {
    let mut spec = LoadSpec::dense(tier.to_string_lossy().into_owned());
    spec.prefix_cache_bytes = Some(64 << 20);
    spec.cuda_graphs = Some(true);
    if let Some(dir) = adapter {
        let digest = Sha256::digest(fs::read(tier.join("config.json")).unwrap());
        let marker: Value =
            serde_json::from_slice(&fs::read(source.join("QWEN4_PROOF_BASE.json")).unwrap())
                .unwrap();
        spec = spec.with_adapter_spec(
            LlmAdapterSpec::from_source(dir.to_string_lossy().into_owned())
                .with_expected_base_config_sha256(format!("{digest:x}"))
                .with_expected_base_model(marker["source"].as_str().unwrap()),
        );
    }
    spec
}

fn max_abs(t: Tensor) -> f32 {
    t.to_dtype(DType::F32)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar()
        .unwrap()
}

fn logits(model: &Qwen35Model, reference: &HashMap<String, Tensor>, case: &str) -> Tensor {
    let ids = reference[&format!("{case}.input_ids")]
        .to_dtype(DType::U32)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
        .to_device(model.device())
        .unwrap();
    __model_proof_output!(model.forward(&ids, &mut model.new_cache(), 0))
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
}

fn peft_reference(
    base: &Path,
    root: &Path,
    reference: &HashMap<String, Tensor>,
    tol: f32,
    device: &Device,
) {
    let cfg: Value = serde_json::from_slice(&fs::read(base.join("config.json")).unwrap()).unwrap();
    let weights = Weights::from_dir(base, device).unwrap();
    let mut model = Qwen35Model::from_weights_dtype(
        &weights,
        "model.language_model",
        Qwen35Config::from_json(&cfg).unwrap(),
        None,
        DType::F32,
    )
    .unwrap();
    let mut baseline = Vec::new();
    for name in ["base", "adapter", "alternate", "base"] {
        if name != "base" {
            let v = core_llm::adapter::validate_qwen_adapter_load(&spec(
                base,
                base,
                Some(&root.join(name)),
            ))
            .unwrap()
            .unwrap();
            let a = Weights::from_file(&v.weights_path, device).unwrap();
            let stale = model.new_cache();
            let prefix = stale.prefix_snapshot().unwrap();
            model.apply_qwen_lora_adapter(&v, &a).unwrap();
            assert!(model.validate_cache(&stale).is_err());
            assert!(model.new_cache().restore_prefix(&prefix).is_err());
        }
        let mut current = Vec::new();
        for (i, case) in ["short", "long"].into_iter().enumerate() {
            let got = logits(&model, reference, case);
            let expected = reference[&format!("bf16.{name}.{case}.logits")]
                .to_device(device)
                .unwrap();
            let gap = max_abs((&got - &expected).unwrap());
            assert!(
                gap <= tol,
                "{name} {case}: independent PEFT max abs {gap} > {tol}"
            );
            if let Some(base) = baseline.get(i) {
                let delta = max_abs((&got - base).unwrap());
                eprintln!("{name} {case}: PEFT maximum error {gap}, maximum base delta {delta}");
                if name == "base" {
                    assert_eq!(delta, 0.);
                } else {
                    assert!(delta > tol * 10.);
                }
            }
            current.push(got);
        }
        if baseline.is_empty() {
            baseline = current;
        }
        let old = model.new_cache();
        model.clear_qwen_lora_adapter().unwrap();
        if name != "base" {
            assert!(model.validate_cache(&old).is_err());
        }
    }
}

fn request(text: &str) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::user(text)],
        sampling: Sampling::greedy(),
        max_new_tokens: 24,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        prefix_checkpoints: Some(PrefixCheckpointPolicy::with_document(
            PrefixDocumentSpan::Messages { count: 1 },
        )),
        ..Default::default()
    }
}

fn run(provider: &LlamaProvider, request: &TextLlmRequest) -> (Vec<u32>, core_llm::DecodeReport) {
    let mut ids = Vec::new();
    let output = provider
        .generate_with_execution_report(request, &mut |event| {
            if let StreamEvent::Token { id, .. } = event {
                ids.push(id);
            }
        })
        .unwrap();
    assert_eq!(
        output
            .execution
            .resolved()
            .unwrap()
            .adapter_digest
            .as_deref(),
        provider
            .adapter_identity()
            .map(|a| a.adapter_digest.as_str())
    );
    assert!(!ids.is_empty(), "generation emitted no tokens");
    (ids, output.output.decode.unwrap())
}

fn compare_draws(
    label: &str,
    cold: &[crate::primitives::sampler::proof_rows::Draw],
    batched: &[crate::primitives::sampler::proof_rows::Draw],
) {
    assert!(!cold.is_empty() && !batched.is_empty());
    let top = |logits: &[f32]| {
        let mut ids = (0..logits.len()).collect::<Vec<_>>();
        ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        (
            ids[0],
            logits[ids[0]],
            ids[1],
            logits[ids[1]],
            logits[ids[0]] - logits[ids[1]],
        )
    };
    let mut compared = 0;
    let mut max_gap = 0f32;
    for (step, alone) in cold.iter().enumerate() {
        let Some(other) = batched.iter().find(|b| b.history == alone.history) else {
            continue;
        };
        let gap = alone
            .logits
            .iter()
            .zip(&other.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        compared += 1;
        max_gap = max_gap.max(gap);
        if alone.chosen != other.chosen || step == 16 {
            eprintln!("{label} generated position {}: same history {:?}, cold chose {} top-two (id,score,id,score,margin) {:?}; batched chose {} top-two {:?}; max logit difference {gap}", step + 1, alone.history, alone.chosen, top(&alone.logits), other.chosen, top(&other.logits));
        }
        if alone.chosen != other.chosen {
            break;
        }
    }
    assert!(compared > 0, "{label} had no common greedy draw histories");
    eprintln!("{label}: {compared} matched histories, max logit difference {max_gap}");
}

fn runtime(
    provider: &LlamaProvider,
    tier: &str,
    identity: Option<&str>,
    throughput_control: bool,
) -> Vec<Vec<u32>> {
    use crate::primitives::sampler::proof_rows::capture;
    let requests = [
        request("one two three four five six seven eight nine"),
        request("four five three"),
    ];
    let (cold, cold_draws): (Vec<_>, Vec<_>) = requests
        .iter()
        .map(|req| {
            provider.clear_prefix_cache();
            capture(|| run(provider, req).0)
        })
        .unzip();
    let before = provider.prefix_cache_stats();
    assert_eq!(run(provider, &requests[1]).0, cold[1]);
    assert!(provider.prefix_cache_stats().reused_prefix_tokens > before.reused_prefix_tokens);
    provider.clear_prefix_cache();
    let mut batched = [Vec::new(), Vec::new()];
    let (outputs, batch_draws) = capture(|| {
        provider.generate_batch_with_execution_report(&requests, &mut |i, event| {
            if let StreamEvent::Token { id, .. } = event {
                batched[i].push(id);
            }
        })
    });
    let label = format!("{tier} {}", identity.unwrap_or("base"));
    for (i, draws) in cold_draws.iter().enumerate() {
        compare_draws(&format!("{label} exact lane {i}"), draws, &batch_draws);
    }
    if throughput_control {
        provider.clear_prefix_cache();
        let (_, rows) = capture(|| provider.proof_qwen4_throughput(&requests));
        for (i, draws) in cold_draws.iter().enumerate() {
            compare_draws(
                &format!("{label} throughput control lane {i}"),
                draws,
                &rows,
            );
        }
    }
    for (i, out) in outputs.into_iter().enumerate() {
        let out = out.unwrap();
        assert_eq!(out.output.decode.unwrap().path, "continuous");
        assert_eq!(
            out.execution.resolved().unwrap().adapter_digest.as_deref(),
            provider
                .adapter_identity()
                .map(|a| a.adapter_digest.as_str())
        );
        assert_eq!(batched[i], cold[i], "{label} continuous lane {i}");
    }
    let mut accepted = 0;
    for (i, mut req) in requests.into_iter().enumerate() {
        req.speculative = Some(Speculative::proposer(SpeculativeProposer::Mtp, 2));
        provider.clear_prefix_cache();
        let (tokens, record) = run(provider, &req);
        assert_eq!(tokens, cold[i], "{label} MTP lane {i}");
        assert_eq!(record.proposer, core_llm::ProposerKind::Mtp);
        assert!(record.proposed_tokens > 0);
        if provider.adapter_identity().is_some() {
            assert!(
                record.target_forwards
                    >= record.prefill_forwards + record.verify_steps + record.proposed_tokens,
                "{label} MTP lane {i}: adapted Qwen4 must serialize target verify rows"
            );
        } else {
            assert!(
                record.target_forwards
                    < record.prefill_forwards + record.verify_steps + record.proposed_tokens,
                "{label} MTP lane {i}: unadapted Qwen4 must verify batched"
            );
        }
        eprintln!("{label} MTP lane {i}: {} target forwards, {} verify steps, {} proposed, {} accepted, {} replay forwards",
            record.target_forwards, record.verify_steps, record.proposed_tokens, record.accepted_tokens, record.replay_forwards);
        accepted += record.accepted_tokens;
    }
    assert!(
        accepted > 0,
        "native MTP never accepted an adapted-target draft"
    );
    cold
}

/// Compare the actual target verifier with ordinary one-token forwards, including the
/// first step after keeping zero, one, or both drafts and a warm cut inside the prompt.
fn cache_continuations(model: &Qwen35Model, prompt: &[i32]) {
    let [anchor, draft1, draft2, next] = [17i32, 29, 41, 53];
    let candidates = [anchor, draft1, draft2];
    let ids = crate::primitives::input_ids(&candidates, model.device()).unwrap();
    let runner = GraphRunner::new(model);
    let capacity = prompt.len() + candidates.len() + 4;
    let equal = |a: &Tensor, b: &Tensor, what| {
        assert_eq!(a.dims(), b.dims());
        assert_eq!(max_abs((a - b).unwrap()), 0., "{what}");
    };
    // This exact BF16 tie occurred on the original adapter's second request. Compare
    // the actual speculative decision primitive to ordinary device argmax directly.
    let mut tied = vec![0f32; model.vocab_size()];
    tied[205] = 1.;
    tied[210] = 1.;
    let row = Tensor::from_vec(tied, model.vocab_size(), model.device())
        .unwrap()
        .to_dtype(model.compute_dtype())
        .unwrap();
    let tie_rows = Tensor::stack(&[&row, &row, &row], 0)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let selected = crate::primitives::sampler::ordinary_target_argmaxes(&tie_rows)
        .unwrap()
        .to_vec1::<u32>()
        .unwrap();
    assert_eq!(
        selected,
        vec![crate::primitives::sampler::argmax_device(&row).unwrap() as u32; 3]
    );
    let prefill = StepRequest::last(prompt).as_prefill();
    let mut cold = model.new_cache_for(capacity, 0).unwrap();
    let initial = model
        .forward_step(&mut cold, prefill.clone())
        .unwrap()
        .logits;
    let reference = model
        .forward_step(&mut cold, StepRequest::all(&[anchor]))
        .unwrap()
        .logits;
    for cut in [3, prompt.len() - 1] {
        let mut saved = model.new_cache_for(capacity, 0).unwrap();
        model
            .forward_step(&mut saved, prefill.clone().with_snapshot_at(cut))
            .unwrap();
        let state = saved.prefix_snapshot_at(cut).unwrap();
        let mut restored = model.new_cache_for(capacity, 0).unwrap();
        restored.restore_prefix(&state).unwrap();
        assert_eq!(restored.offset() as usize, cut);
        let suffix = model
            .forward_step(
                &mut restored,
                StepRequest::last(&prompt[cut..]).as_prefill(),
            )
            .unwrap();
        equal(
            &suffix.logits,
            &initial,
            "restored suffix versus cold prefill",
        );
        let next = model
            .forward_step(&mut restored, StepRequest::all(&[anchor]))
            .unwrap();
        equal(
            &next.logits,
            &reference,
            "continuation after restored suffix",
        );
    }
    for accepted in 0..=2 {
        let mut trial = runner.new_cache_for(capacity, 2).unwrap();
        let mut serial = model.new_cache_for(capacity, 0).unwrap();
        runner
            .forward_step(&mut trial, prefill.clone().with_hidden(true))
            .unwrap();
        model.forward_step(&mut serial, prefill.clone()).unwrap();
        let start = trial.offset();
        let tally = crate::decode::graph::graph_tally();
        runner
            .verify_tokens(&mut trial, StepRequest::all(&candidates).with_hidden(true))
            .unwrap();
        let captured = crate::decode::graph::graph_tally().since(&tally);
        assert!(
            captured.captured > 0 && captured.replayed > 0,
            "hidden verify graph: {}",
            captured.describe()
        );
        assert_eq!(runner.refusal(), None);
        trial.rollback_to(start).unwrap();
        let host_sync = crate::primitives::host_sync::host_sync_count;
        let before = host_sync();
        runner
            .verify_tokens(&mut trial, StepRequest::all(&candidates).with_hidden(true))
            .unwrap();
        let host_transfers = host_sync() - before;
        trial.rollback_to(start).unwrap();
        let tally = crate::decode::graph::graph_tally();
        let before = host_sync();
        let (candidate, count) = runner
            .verify_tokens(&mut trial, StepRequest::all_ids(&ids).with_hidden(true))
            .unwrap();
        let device_transfers = host_sync() - before;
        let replay = crate::decode::graph::graph_tally().since(&tally);
        assert_eq!(
            replay.replayed,
            candidates.len() as u64,
            "{}",
            replay.describe()
        );
        assert_eq!(replay.eager, 0);
        assert_eq!(runner.refusal(), None);
        assert_eq!(
            device_transfers,
            host_transfers + 1,
            "verify candidate ID reads: device={device_transfers}, host={host_transfers}"
        );
        eprintln!("hidden graph, accepted prefix {accepted}: {}; host-ID syncs={host_transfers}, device-ID syncs={device_transfers}", replay.describe());
        assert_eq!(count, candidates.len());
        let hidden = candidate.hidden.unwrap();
        assert_eq!(hidden.dim(1).unwrap(), candidates.len());
        for (i, id) in candidates[..=accepted].iter().enumerate() {
            let one = model
                .forward_step(&mut serial, StepRequest::all(&[*id]).with_hidden(true))
                .unwrap();
            equal(
                &candidate.logits.narrow(1, i, 1).unwrap(),
                &one.logits,
                "verify versus ordinary target row",
            );
            equal(
                &hidden.narrow(1, i, 1).unwrap(),
                &one.hidden.unwrap(),
                "retained hidden versus ordinary target row",
            );
        }
        trial.rollback_to(serial.offset()).unwrap();
        let after = runner
            .forward_step(&mut trial, StepRequest::all(&[next]))
            .unwrap();
        let expected = model
            .forward_step(&mut serial, StepRequest::all(&[next]))
            .unwrap();
        equal(
            &after.logits,
            &expected.logits,
            "target continuation after speculative rollback",
        );
    }
}

fn graph(provider: &LlamaProvider, ids: &[i32]) {
    let model = provider.qwen35_model().unwrap();
    let config = GenerationConfig {
        max_new_tokens: 16,
        seed: Some(0),
        stop_tokens: Vec::new(),
        ..Default::default()
    };
    let eager = generate_step(model, ids, &config, &CancelFlag::new(), &mut |_| {}, None)
        .unwrap()
        .0;
    let runner = GraphRunner::new(model);
    let before = crate::primitives::moe::moe_indexed_dispatch_count();
    let (wrapped, record) =
        generate_step(&runner, ids, &config, &CancelFlag::new(), &mut |_| {}, None).unwrap();
    assert_eq!(wrapped.tokens, eager.tokens);
    assert!(crate::primitives::moe::moe_indexed_dispatch_count() > before);
    assert!(record.cuda_graphs.captured > 0 && record.cuda_graphs.replayed > 0);
    assert_eq!(runner.refusal(), None);
    let census = runner.last_census().unwrap();
    assert!(census.kernels > 0);
    assert_eq!(census.refusal(), None, "{}", census.describe());
    eprintln!(
        "CUDA graph {}, {}",
        record.cuda_graphs.describe(),
        census.describe()
    );
}

/// Form the independent logical delta in output-by-input order. PEFT stores a fused
/// parameter's B columns as [rank, expert], the converse of A's [expert, rank] rows.
fn delta_weight(
    a: &Tensor,
    b: &Tensor,
    rank: usize,
    experts: usize,
    e: usize,
    scale: f64,
) -> Tensor {
    let rows = a
        .narrow(0, e * rank, rank)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let cols = Tensor::from_vec(
        (0..rank)
            .map(|j| (j * experts + e) as u32)
            .collect::<Vec<_>>(),
        rank,
        b.device(),
    )
    .unwrap();
    (b.to_dtype(DType::F32)
        .unwrap()
        .index_select(&cols, 1)
        .unwrap()
        .matmul(&rows)
        .unwrap()
        * scale)
        .unwrap()
}

/// Form an independent selected-expert SwiGLU from the effective base and PEFT B@A.
/// The controls measure how far swapping or omitting a residual moves this exact output.
fn routed_parity(
    moe: &SparseMoe,
    weights: &Weights,
    gate: &core_llm::adapter::ResolvedLoraProjection,
    down: &core_llm::adapter::ResolvedLoraProjection,
    model: &Qwen35Model,
    tier: &str,
) {
    let experts = moe.num_experts();
    let device = model.device();
    let dtype = model.compute_dtype();
    let hidden = gate.in_features;
    let inter = down.in_features;
    assert_eq!(experts, 4, "four-expert fixture");
    let expert_deltas = |p: &core_llm::adapter::ResolvedLoraProjection| {
        (0..experts)
            .map(|e| {
                delta_weight(
                    weights.require(&p.lora_a_key).unwrap(),
                    weights.require(&p.lora_b_key).unwrap(),
                    p.rank as usize,
                    experts,
                    e,
                    p.scale,
                )
            })
            .collect::<Vec<_>>()
    };
    let gates = expert_deltas(gate);
    let downs = expert_deltas(down);
    let values = (0..experts * hidden)
        .map(|i| ((37 * i + 11) % 101) as f32 / 50. - 1.)
        .collect::<Vec<_>>();
    let x = Tensor::from_vec(values, (experts, hidden), device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let pairs = [[3usize, 0], [1, 3], [2, 1], [0, 2]];
    let mixing = [0.25f32, 0.75];
    let ids = Tensor::from_vec(
        pairs.into_iter().flatten().map(|i| i as u32).collect(),
        (experts, 2),
        device,
    )
    .unwrap();
    let mix = Tensor::from_vec(mixing.repeat(experts), (experts, 2), device).unwrap();
    let mut references: [Vec<Tensor>; 5] = Default::default();
    for (i, pair) in pairs.iter().enumerate() {
        let row = x.narrow(0, i, 1).unwrap();
        let mut sums = (0..5)
            .map(|_| Tensor::zeros((1, hidden), dtype, device).unwrap())
            .collect::<Vec<_>>();
        for (&e, fraction) in pair.iter().zip(mixing) {
            let apply = |x: &Tensor, weight: &Tensor| {
                x.to_dtype(DType::F32)
                    .unwrap()
                    .matmul(&weight.t().unwrap())
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let base_g = moe.expert_projection(e, ExpertPart::Gate, &row).unwrap();
            let base_u = moe.expert_projection(e, ExpertPart::Up, &row).unwrap();
            let gate_up = apply(&row, &gates[e]);
            let dg = gate_up.narrow(1, 0, inter).unwrap();
            let du = gate_up.narrow(1, inter, inter).unwrap();
            let g = (&base_g + &dg).unwrap();
            let u = (&base_u + &du).unwrap();
            let swapped_g = (&base_g + &du).unwrap();
            let swapped_u = (&base_u + &dg).unwrap();
            let cases = [
                (&g, &u, true),
                (&base_g, &u, true),
                (&g, &base_u, true),
                (&g, &u, false),
                (&swapped_g, &swapped_u, true),
            ];
            for (sum, (g, u, use_down)) in sums.iter_mut().zip(cases) {
                let activated = candle_nn::ops::silu(&g.to_dtype(DType::F32).unwrap())
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let z = (&activated * u).unwrap();
                let base = moe.expert_projection(e, ExpertPart::Down, &z).unwrap();
                let y = if use_down {
                    (&base + apply(&z, &downs[e])).unwrap()
                } else {
                    base
                };
                *sum = (&*sum + (y * f64::from(fraction)).unwrap()).unwrap();
            }
        }
        for (rows, sum) in references.iter_mut().zip(sums) {
            rows.push(sum);
        }
    }
    let [expected, no_gate, no_up, no_down, swapped] =
        references.map(|rows| Tensor::cat(&rows, 0).unwrap());
    let separation = [no_gate, no_up, no_down, swapped]
        .iter()
        .map(|other| max_abs((&expected - other).unwrap()))
        .fold(f32::INFINITY, f32::min);
    let bound = (max_abs(expected.clone()) * 0.03)
        .max(1e-5)
        .min(separation * 0.5);
    let actual = moe.proof_routed_outputs(&x, &ids, &mix).unwrap();
    assert_eq!(
        actual.iter().any(|(path, _)| *path == "gathered"),
        tier == "bf16"
    );
    for (path, result) in actual {
        let error = max_abs((&expected - result).unwrap());
        eprintln!(
            "{tier} layer {} {path}: routed error {error}, weakest control separation {separation}",
            gate.layer
        );
        assert!(separation > 0. && error <= bound,
            "{tier} layer {} {path}: routed error {error} exceeds {bound}, control separation {separation}", gate.layer);
    }
}

fn projection_parity(provider: &LlamaProvider, v: &ValidatedLlmAdapter, tier: &str) {
    let m = provider.qwen35_model().unwrap();
    let weights = Weights::from_file(&v.weights_path, m.device()).unwrap();
    let mut max_gap = 0f32;
    let mut weakest_signal = f32::INFINITY;
    let Qwen35Stack::Resident(layers) = &m.stack else {
        panic!("expected resident decoder stack");
    };
    for p in &v.projections {
        let layer = &layers[p.layer];
        let a = weights.require(&p.lora_a_key).unwrap();
        let b = weights.require(&p.lora_b_key).unwrap();
        let (slot, _) = layer.qwen4_adapter_slot(p.projection).unwrap();
        let Ffn::Moe(moe) = &layer.ffn else {
            panic!("expected experts")
        };
        if matches!(slot, Slot::GateUp) {
            let down = v
                .projections
                .iter()
                .find(|q| q.layer == p.layer && q.projection == MlpExpertsDownProj)
                .expect("fixture has both routed targets");
            routed_parity(moe, &weights, p, down, m, tier);
        }
        if matches!(slot, Slot::GateUp | Slot::Down) {
            continue;
        }
        let values = (0..p.in_features)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 50. - 1.)
            .collect::<Vec<_>>();
        let row = Tensor::from_vec(values, (1, p.in_features), m.device())
            .unwrap()
            .to_dtype(m.compute_dtype())
            .unwrap();
        let base_and_sum = |base: Tensor, adapter: &LinearAdapters<3>, idx| {
            let sum = adapter.add(idx, &row, base.clone()).unwrap();
            (base, sum)
        };
        let (base, actual) = match (&layer.mixer, &slot) {
            (Mixer::Attn(att), Slot::Attention(i)) => {
                let base = if *i == 3 {
                    att.o_proj.forward(&row).unwrap()
                } else {
                    att.qkv.forward_split(&row).unwrap()[*i].clone()
                };
                let sum = att.adapters.add(*i, &row, base.clone()).unwrap();
                (base, sum)
            }
            (Mixer::Delta(delta), Slot::Delta(i)) => {
                let base = if *i == 4 {
                    delta.out_proj.forward(&row).unwrap()
                } else {
                    delta.in_proj.forward_split(&row).unwrap()[*i].clone()
                };
                let sum = delta.adapters.add(*i, &row, base.clone()).unwrap();
                (base, sum)
            }
            (_, Slot::Shared(i)) => base_and_sum(
                moe.shared_projection(
                    [ExpertPart::Gate, ExpertPart::Up, ExpertPart::Down][*i],
                    &row,
                )
                .unwrap(),
                &moe.adapters.shared,
                *i,
            ),
            _ => unreachable!(),
        };
        let delta = delta_weight(a, b, p.rank as usize, 1, 0, p.scale);
        let residual = row
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&delta.t().unwrap())
            .unwrap()
            .to_dtype(base.dtype())
            .unwrap();
        let expected = (&base + &residual).unwrap();
        let gap = max_abs((&actual - &expected).unwrap());
        let signal = max_abs((&expected - &base).unwrap());
        max_gap = max_gap.max(gap);
        weakest_signal = weakest_signal.min(signal);
        let bound = (max_abs(expected) * 0.01).max(1e-5);
        assert!(
            gap < signal && gap <= bound,
            "{} {} effective-base residual error {gap} > {bound} (signal {signal})",
            p.layer,
            p.projection.peft_suffix()
        );
    }
    eprintln!("{tier} effective-base projection maximum error {max_gap}, weakest observable residual {weakest_signal}");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_lora_peft_and_runtime_candle_cuda() {
    let root = std::path::PathBuf::from(
        std::env::var_os("SCENEWORKS_QWEN4_LORA_FIXTURE")
            .expect("independent PEFT fixture required"),
    );
    let dir = std::path::PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory required"),
    );
    fs::create_dir_all(&dir).unwrap();
    fs::copy(
        root.join("receipt.json"),
        dir.join("qwen4-candle-peft-fixture.json"),
    )
    .unwrap();
    let receipt: Value =
        serde_json::from_slice(&fs::read(root.join("receipt.json")).unwrap()).unwrap();
    let ref_data =
        candle_core::safetensors::load(root.join("reference.safetensors"), &Device::Cpu).unwrap();
    let base = root.join("base");
    let _scope = crate::decode::graph::cuda_graphs_policy_guard(Some(true));
    let device = crate::device::select_device().unwrap();
    assert!(device.is_cuda(), "this proof requires a CUDA device");
    peft_reference(
        &base,
        &root,
        &ref_data,
        receipt["parity_max_abs_tolerance"].as_f64().unwrap() as f32,
        &device,
    );
    let short = ref_data["short.input_ids"]
        .to_vec1::<i64>()
        .unwrap()
        .into_iter()
        .map(|id| id as i32)
        .collect::<Vec<_>>();
    let temp = tempfile::tempdir().unwrap();
    for (name, quant) in [
        ("bf16", None),
        ("q4", Some(Quantize::Q4)),
        ("q8", Some(Quantize::Q8)),
    ] {
        let tier = match quant {
            None => base.clone(),
            Some(q) => {
                let tier = temp.path().join(name);
                crate::prepare::prepare(&PrepareSpec {
                    quantize: Some(q),
                    ..PrepareSpec::dense(&base, &tier)
                })
                .unwrap();
                core_llm::adapter::write_qwen4_proof_base(&base, &tier).unwrap();
                tier
            }
        };
        let mut identities = BTreeSet::new();
        let mut original = None;
        let mut previous: Option<([Tensor; 2], Vec<Vec<u32>>)> = None;
        for identity in [None, Some("adapter"), Some("alternate"), None] {
            let spec = spec(&base, &tier, identity.map(|n| root.join(n)).as_deref());
            let provider = LlamaProvider::load(&spec).unwrap();
            let model = provider.qwen35_model().unwrap();
            let c = model.weight_census().projections;
            match quant {
                Some(Quantize::Q4) => assert!(c.ggml_4bit > 0),
                Some(Quantize::Q8) => assert!(c.ggml_8bit > 0),
                None => assert_eq!(c.ggml.count, 0),
                _ => unreachable!(),
            }
            let current = ["short", "long"].map(|case| logits(model, &ref_data, case));
            let tokens = runtime(
                &provider,
                name,
                identity,
                quant.is_none() && original.is_none(),
            );
            if identity.is_some() {
                assert!(
                    identities.insert(provider.adapter_identity().unwrap().adapter_digest.clone())
                );
                let validated = core_llm::adapter::validate_qwen_adapter_load(&spec)
                    .unwrap()
                    .unwrap();
                projection_parity(&provider, &validated, name);
                cache_continuations(model, &short);
                graph(&provider, &short);
                let (baseline, base_tokens): &([Tensor; 2], Vec<Vec<u32>>) =
                    original.as_ref().unwrap();
                assert_ne!(
                    base_tokens, &tokens,
                    "{name}: adapter did not change either generated token stream"
                );
                for (i, logit) in current.iter().enumerate() {
                    let delta = max_abs((logit - &baseline[i]).unwrap());
                    eprintln!("{name} {identity:?} case {i}: max logit delta {delta}");
                    assert!(delta > 0.);
                    if let Some((p, prior_tokens)) = &previous {
                        assert_ne!(prior_tokens, &tokens);
                        assert!(max_abs((logit - &p[i]).unwrap()) > 0.);
                    }
                }
                previous = Some((current, tokens));
            } else if let Some((baseline, prior)) = &original {
                assert_eq!(prior, &tokens);
                for (i, logit) in current.iter().enumerate() {
                    assert_eq!(max_abs((logit - &baseline[i]).unwrap()), 0.);
                }
            } else {
                original = Some((current, tokens));
            }
        }
    }
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::lora::tests::qwen4_lora_peft_and_runtime_candle_cuda");
}
