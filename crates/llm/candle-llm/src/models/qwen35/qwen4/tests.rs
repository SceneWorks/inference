use std::collections::HashMap;
use std::path::PathBuf;

use super::*;
use crate::decode::engine::tests::timed_run_from;
use crate::decode::engine::tree_tests::{chi_square, dense};
use crate::decode::engine::{DraftSampler, Drafts, Proposal, ProposeContext, Proposer};
use crate::decode::graph::GraphRunner;
use crate::decode::step::{generate_step, StepTokens};
use crate::decode::{
    generate_speculative, CancelFlag, GenerationConfig, MtpProposer, SpeculativePrompt,
    SpeculativeRun, StepModel, StepRequest,
};
use crate::models::block_draft::tests::proof_device;
use crate::primitives::input_ids;
use crate::primitives::sampler::{shaped_candidates, SamplingParams};

#[path = "tests/dflash2.rs"]
mod dflash2;

fn fixtures() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/qwen4"))
}

fn tiny_config() -> Qwen35Config {
    let config = std::fs::read_to_string(fixtures().join("tiny/config.json")).unwrap();
    Qwen35Config::from_json(&serde_json::from_str(&config).unwrap()).unwrap()
}

/// The tiny checkpoint on `device`. The reference ran in f32, which a GPU would not choose.
fn tiny(device: &Device, dtype: DType) -> Qwen35Model {
    let weights = Weights::from_dir(fixtures().join("tiny"), device).unwrap();
    model(&weights, dtype)
}

fn model(weights: &Weights, dtype: DType) -> Qwen35Model {
    let prefix = "model.language_model";
    Qwen35Model::from_weights_dtype(weights, prefix, tiny_config(), None, dtype).unwrap()
}

fn reference() -> HashMap<String, Tensor> {
    candle_core::safetensors::load(fixtures().join("tiny_reference.safetensors"), &Device::Cpu)
        .unwrap()
}

fn ids_of(reference: &HashMap<String, Tensor>, case: &str) -> Vec<u32> {
    reference[&format!("{case}.input_ids")]
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn ids(model: &Qwen35Model, tokens: &[u32]) -> Tensor {
    Tensor::from_slice(tokens, (1, tokens.len()), model.device()).unwrap()
}

/// How far `[1, S, n]` on any device is from the reference's unbatched `[S, n]`.
fn differences(ours: &Tensor, theirs: &Tensor) -> Tensor {
    let ours = ours.squeeze(0).unwrap().to_dtype(DType::F32).unwrap();
    assert_eq!(ours.dims(), theirs.dims());
    (ours.to_device(&Device::Cpu).unwrap() - theirs)
        .unwrap()
        .abs()
        .unwrap()
}

/// The largest of them.
fn gap(ours: &Tensor, theirs: &Tensor) -> f32 {
    let largest = differences(ours, theirs).max_all().unwrap();
    largest.to_scalar().unwrap()
}

/// Every position's logits when the tokens run in forwards of the given sizes.
fn run(model: &Qwen35Model, cache: &mut Qwen35Cache, tokens: &[u32], sizes: &[usize]) -> Tensor {
    let mut logits = Vec::new();
    let mut rest = tokens;
    for &size in sizes {
        let (now, later) = rest.split_at(size);
        let at = cache.offset();
        logits.push(model.forward(&ids(model, now), cache, at).unwrap());
        rest = later;
    }
    assert!(rest.is_empty());
    Tensor::cat(&logits, 1).unwrap()
}

/// What the suite accepts between two f32 implementations, for outputs of about 2 in size.
/// Transformers' own one-pass and token-by-token logits of `long` differ by 7e-5, and leaving out
/// any one part of the model moves a logit by more than 0.1.
const TOLERANCE: f32 = 5e-4;

/// Below the attention budget (`text`) and above it (`long`, which also has an end of text in the
/// middle), however the prompt is divided: the sizes put forward boundaries on every place in a
/// group of four tokens, inside the convolution's nine, and around the end of text at 37.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_logits_match_transformers_in_every_division_of_the_prompt() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut model = tiny(&device, DType::F32);
    let divisions: &[(&str, &[usize])] = &[
        ("text", &[12]),
        ("text", &[5, 7]),
        ("text", &[1; 12]),
        ("long", &[64]),
        ("long", &[1; 64]),
        ("long", &[16, 16, 16, 16]),
        ("long", &[13, 1, 2, 7, 14, 27]),
        ("long", &[38, 26]),
        ("long", &[15, 1, 1, 1, 46]),
        ("long", &[3, 37, 5, 19]),
    ];
    for &(case, sizes) in divisions {
        let tokens = ids_of(&reference, case);
        let expected = &reference[&format!("{case}.logits")];
        model.set_device_positions(false);
        let mut caches = vec![
            ("growing", model.new_cache()),
            ("static", model.new_static_cache(tokens.len(), 0).unwrap()),
        ];
        // Forwards of up to 16 tokens after the first are steps at fixed addresses on these.
        model.set_device_positions(true);
        for (kind, keep) in [("fixed", 0), ("fixed, with a ring", 3)] {
            caches.push((kind, model.new_static_cache(tokens.len(), keep).unwrap()));
        }
        for (kind, mut cache) in caches {
            let gap = gap(&run(&model, &mut cache, &tokens, sizes), expected);
            println!("{case} {kind} {sizes:?}: {gap:e}");
            assert!(gap < TOLERANCE, "{case}, {kind} cache, {sizes:?}: {gap}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::tiny_logits_match_transformers_in_every_division_of_the_prompt");
}

/// The compute type of a GPU. In bf16 on the CPU (with a widened matrix product) the logits were
/// 0.014 (`text`) and 0.022 (`long`) from the f32 reference on average, and transformers' own bf16
/// is 0.011 and 0.024 from it; a lookup that adds nothing moves them by 0.35. The CPU has no bf16
/// matrix product of its own, so there f16 stands in and every mix of types runs.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn half_precision_logits_stay_near_the_reference() {
    let (_guard, device) = proof_device();
    let dtype = match device {
        Device::Cpu => DType::F16,
        _ => DType::BF16,
    };
    let reference = reference();
    let mut weights = Weights::from_dir(fixtures().join("tiny"), &device).unwrap();
    let model = model(&weights, dtype);
    let head = Qwen35Mtp::from_weights_format_consuming(&mut weights, &model, None).unwrap();
    for (case, sizes) in [
        ("text", vec![12]),
        ("text", vec![1; 12]),
        ("long", vec![64]),
        ("long", vec![1; 64]),
        ("long", vec![13, 1, 2, 7, 14, 27]),
    ] {
        let tokens = ids_of(&reference, case);
        let mut cache = model.new_static_cache(tokens.len(), 0).unwrap();
        let logits = run(&model, &mut cache, &tokens, &sizes);
        let mean = differences(&logits, &reference[&format!("{case}.logits")]);
        let mean: f32 = mean.mean_all().unwrap().to_scalar().unwrap();
        println!("{case} {dtype:?} {sizes:?}: {mean:e} on average");
        assert!(mean < 0.045, "{case}, {sizes:?}: {mean}");
    }

    // And the head's, after the target's own streams.
    let tokens = ids_of(&reference, "long");
    let next: Vec<i32> = tokens[1..].iter().map(|&id| id as i32).collect();
    let (_, rows) = model
        .forward_with_hidden(&ids(&model, &tokens), &mut model.new_cache(), 0)
        .unwrap();
    let rows = rows.narrow(1, 0, 63).unwrap();
    let (logits, _) = head
        .forward_sequence(&next, &rows, 1, &mut head.new_cache())
        .unwrap();
    let mean = differences(&logits, &reference["long.mtp_logits"]);
    let mean: f32 = mean.mean_all().unwrap().to_scalar().unwrap();
    println!("head {dtype:?}: {mean:e} on average");
    assert!(mean < 0.045, "head: {mean}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::half_precision_logits_stay_near_the_reference");
}

/// Every gate that transformers applies in the compute dtype has the bf16 value nearest to the exact
/// one, because PyTorch computes it in f32 and rounds once. Candle's own bf16 kernels do not.
#[test]
fn gates_are_computed_in_f32_and_rounded_once() {
    use crate::primitives::moe::{activated, combine};
    let (_guard, device) = proof_device();
    // Every bf16 value from 1/64 up to 16, and its negative.
    let inputs: Vec<half::bf16> = (0x3c80..0x4180u16)
        .flat_map(|bits| [bits, bits | 0x8000])
        .map(half::bf16::from_bits)
        .collect();
    let n = inputs.len();
    let x = Tensor::from_slice(&inputs, (1, 1, n), &device).unwrap();
    let scaled = (&x * 4.0).unwrap();
    let filled = |value: f32, dims: &[usize]| {
        let t = Tensor::full(value, dims, &device).unwrap();
        t.to_dtype(DType::BF16).unwrap()
    };
    let one = filled(1.0, &[1, 1, n]);

    let sigmoid_of = |x: f64| 1.0 / (1.0 + (-x).exp());
    let silu_of = |x: f64| x * sigmoid_of(x);
    let double_of = |x: f64| 2.0 * sigmoid_of(x);
    // The largest distance from the exact value, in steps between bf16 values.
    let error = |ours: &Tensor, exact: &dyn Fn(f64) -> f64| {
        let ours = ours.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        let ours: Vec<f32> = ours.to_vec1().unwrap();
        assert_eq!(ours.len(), n);
        let errors = ours.iter().zip(&inputs).map(|(&ours, x)| {
            let exact = exact(x.to_f64());
            (f64::from(ours) - exact).abs() / (exact.abs().log2().floor() - 7.0).exp2()
        });
        errors.fold(0.0, f64::max)
    };
    // Half a step, and what f32 itself is off by.
    const ROUNDED_ONCE: f64 = 0.51;
    for (name, ours, exact) in [
        (
            "silu",
            crate::primitives::nn::silu(&x).unwrap(),
            &silu_of as &dyn Fn(f64) -> f64,
        ),
        ("sigmoid", sigmoid(&x).unwrap(), &sigmoid_of),
    ] {
        let error = error(&ours, exact);
        println!("Candle's own {name}: {error:.3} steps");
        assert!(error > ROUNDED_ONCE, "{name}: {error}");
    }

    let check = |name: &str, ours: Tensor, exact: &dyn Fn(f64) -> f64| {
        assert_eq!(ours.dtype(), DType::BF16, "{name}");
        let error = error(&ours, exact);
        println!("{name}: {error:.3} steps");
        assert!(error < ROUNDED_ONCE, "{name}: {error}");
    };
    check("stream gate", stream_gate(&scaled, 4).unwrap(), &silu_of);
    let gates = x.unsqueeze(2).unwrap().repeat((1, 1, 4, 1)).unwrap();
    let mixed = stream_mix(&gates, &filled(1.0, &[1, 1, 4, n])).unwrap();
    check("stream read gate", mixed, &sigmoid_of);
    let written = stream_inject(
        &filled(0.0, &[1, n / 4, 4]),
        &filled(1.0, &[1, n / 4, 1]),
        &scaled.reshape((1, n / 4, 4)).unwrap(),
    );
    check("stream write weight", written.unwrap(), &double_of);

    // The decoder's layers, by what they were loaded with.
    let mut model = tiny(&device, DType::BF16);
    let (mut attentions, mut deltas, mut lookups) = (0, 0, 0);
    for layer in model.resident_layers_mut() {
        match &layer.mixer {
            Mixer::Attn(attention) => {
                attentions += 1;
                let gate = gate_sigmoid(&x, attention.round_once).unwrap();
                check("attention output gate", gate, &sigmoid_of);
            }
            Mixer::Delta(delta) => {
                deltas += 1;
                let (heads, dt) = (delta.num_v_heads, DType::BF16);
                let s = n / heads;
                let b_in = x.reshape((1, s, heads)).unwrap();
                let conv = filled(1.0, &[1, s, delta.conv_dim]);
                let a_in = filled(0.0, &[1, s, heads]);
                let (_, _, _, _, beta) = delta
                    .prepare_recurrence_inputs(&conv, &a_in, &b_in, 1, s, dt)
                    .unwrap();
                // In f32 for the recurrence, with bf16 values.
                let rounded = beta.to_dtype(dt).unwrap();
                let same = beta.eq(&rounded.to_dtype(beta.dtype()).unwrap()).unwrap();
                assert_eq!(same.min_all().unwrap().to_scalar::<u8>().unwrap(), 1);
                check("DeltaNet write strength", rounded, &sigmoid_of);
            }
        }
        let Ffn::Moe(moe) = &layer.ffn else {
            panic!("a Qwen4 layer has experts")
        };
        let expert = activated(&x, &one, moe.round_once).unwrap();
        check("expert", expert, &silu_of);
        let shared = combine(
            &filled(0.0, &[n, 1]),
            &filled(0.0, &[n, 1]),
            &filled(1.0, &[n, 1]),
            Some(&x.reshape((n, 1)).unwrap()),
            moe.round_once,
        );
        check("shared expert gate", shared.unwrap(), &sigmoid_of);
        let Residual::Streams(streams) = &mut layer.residual else {
            panic!("a Qwen4 layer has streams")
        };
        if let Some(lookup) = &mut streams.lookup {
            lookups += 1;
            // Only the first tap, so that the convolution returns its input.
            let reach = lookup.reach();
            for (tap, weight) in lookup.conv.iter_mut().enumerate() {
                let value = if tap == 0 { 1f32 } else { 0.0 };
                *weight = Tensor::full(value, 1, &device).unwrap();
            }
            let window = x.reshape((1, n, 1)).unwrap().to_dtype(DType::F32).unwrap();
            let window = window.pad_with_zeros(1, 0, reach).unwrap();
            let out = lookup.convolve(&filled(0.0, &[1, n, 1]), &window).unwrap();
            check("lookup convolution", out, &silu_of);
        }
    }
    assert!(attentions > 0 && deltas > 0 && lookups > 0);
}

/// The parts of a step that are one launch on CUDA, with the bits of their op chains, at the
/// published widths and the row counts of a step, of MTP verification and of a prompt.
#[cfg(feature = "cuda")]
#[test]
fn fused_kernels_match_the_op_chains() {
    use crate::primitives::fused::assert_fused_is_the_chain as check;
    let device = crate::device::new_cuda_for_test().unwrap();
    let (count, hidden, eps) = (4, 2048, 1e-6);
    let mut seed = 0x2545_f491u32;
    let mut sample = |dims: &[usize], scale: f32, dtype: DType| {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 20001) as f32 / 10000.0 - 1.0
        };
        let values: Vec<f32> = (0..dims.iter().product()).map(|_| next() * scale).collect();
        let values = Tensor::from_vec(values, dims, &device).unwrap();
        values.to_dtype(dtype).unwrap()
    };
    // Every stream count the mix takes, so every shape of its sum.
    for (count, dtype) in (1..=candle_quant_kernels::fused_decode::FUSED_MAX_STREAMS)
        .flat_map(|count| [(count, DType::F32), (count, DType::BF16)])
    {
        let gate = sample(&[1, 3, count, 256], 12.0, dtype);
        let x = sample(&[1, 3, count, 256], 3.0, dtype);
        check(&format!("stream mix, {count} streams, {dtype:?}"), || {
            Ok(vec![stream_mix(&gate, &x)?])
        });
    }
    for (s, dtype) in [1, 4, 9]
        .into_iter()
        .flat_map(|s| [(s, DType::F32), (s, DType::BF16)])
    {
        let what = |part: &str| format!("{part}, {s} tokens, {dtype:?}");
        let per_stream = [1, s, count, hidden];
        // The checkpoint's norm weights stay f32.
        let weight = sample(&[count, hidden], 1.5, DType::F32);
        let x = sample(&per_stream, 3.0, dtype);
        check(&what("stream norm"), || {
            Ok(vec![rms_norm(&x, &weight, eps)?])
        });
        let low = sample(&[1, s, 512], 30.0, dtype);
        check(&what("stream gate"), || Ok(vec![stream_gate(&low, count)?]));
        let gate = sample(&per_stream, 12.0, dtype);
        check(&what("stream mix"), || Ok(vec![stream_mix(&gate, &x)?]));
        let streams = sample(&[1, s, count * hidden], 3.0, dtype);
        let block = sample(&[1, s, hidden], 2.0, dtype);
        let inject = sample(&[1, s, count], 30.0, dtype);
        check(&what("stream write-back"), || {
            Ok(vec![stream_inject(&streams, &block, &inject)?])
        });

        // The experts' width, for the eight routed ones.
        let gate = sample(&[8 * s, 512], 12.0, dtype);
        let up = sample(&[8 * s, 512], 4.0, dtype);
        check(&what("expert SwiGLU"), || {
            Ok(vec![crate::primitives::nn::swiglu_round_once(&gate, &up)?])
        });

        let heads = sample(&[1, s, 16, 128], 3.0, dtype);
        let weight = sample(&[128], 1.5, DType::F32);
        let angles = sample(&[1, s, 64], 6.0, DType::F32);
        let cos = angles.cos().unwrap().to_dtype(dtype).unwrap();
        let sin = angles.sin().unwrap().to_dtype(dtype).unwrap();
        check(&what("norm and rotary embedding"), || {
            Ok(vec![rms_norm_rope(
                &heads, &weight, eps, &cos, &sin, false,
            )?])
        });

        let y = sample(&[1, s, 32, 128], 3.0, DType::F32);
        let z = sample(&[1, s, 32, 128], 12.0, dtype);
        let weight = sample(&[128], 1.5, dtype);
        for gate in [OutputGate::Sigmoid, OutputGate::Silu] {
            check(&what("DeltaNet output"), || {
                Ok(vec![f32_gated_norm(&y, &weight, &z, gate, eps)?])
            });
        }
    }
}

/// Every kernel that replaces an op chain of a decode step leaves the model's bf16 output as it
/// was: the kernels one by one at the published widths, then the tiny model with all of them on and
/// off, in a prompt, steps of one token and steps of several.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn fused_kernels_do_not_change_the_model() {
    use crate::primitives::fused::{fused_policy_guard, fused_tally};
    use crate::primitives::gated_delta::with_unfused_prep;
    let (_guard, device) = proof_device();
    fused_kernels_match_the_op_chains();
    crate::models::qwen35::tests::fused_gdn_prep_matches_the_op_chains_bit_for_bit();
    crate::primitives::moe::cuda_tests::fused_routing_and_sum_match_the_op_chains();

    let reference = reference();
    let model = tiny(&device, DType::BF16);
    let tokens = ids_of(&reference, "long");
    for sizes in [vec![64], vec![1; 64], vec![13, 1, 2, 7, 14, 27]] {
        let decode = |fused: bool| {
            let _guard = fused_policy_guard(Some(fused));
            let start = fused_tally();
            let mut cache = model.new_static_cache(tokens.len(), 0).unwrap();
            let logits = run(&model, &mut cache, &tokens, &sizes).squeeze(0).unwrap();
            println!("{sizes:?}: {:?}", fused_tally().since(&start));
            logits.to_device(&Device::Cpu).unwrap()
        };
        let (fused, chain) = (decode(true), with_unfused_prep(|| decode(false)));
        let gap = gap(
            &fused.unsqueeze(0).unwrap(),
            &chain.to_dtype(DType::F32).unwrap(),
        );
        assert_eq!(gap, 0.0, "{sizes:?}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::fused_kernels_do_not_change_the_model");
}

/// The residual streams after every layer, so a difference names the layer it starts in.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn tiny_streams_match_transformers_after_every_layer() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let model = tiny(&device, DType::F32);
    let mut seen = Vec::new();
    let mixed = model
        .forward_hidden_checked(
            &ids(&model, &ids_of(&reference, "long")),
            &mut model.new_cache(),
            0,
            &mut |h| {
                seen.push(h.clone());
                Ok(())
            },
        )
        .unwrap();
    // The callback also sees the ids, every layer's input, and the final mix twice.
    for layer in 0..8 {
        let gap = gap(
            &seen[2 + 2 * layer],
            &reference[&format!("long.streams.{layer}")],
        );
        println!("layer {layer}: {gap:e}");
        assert!(gap < TOLERANCE, "layer {layer}: {gap}");
    }
    let gap = gap(&mixed, &reference["long.last_hidden"]);
    assert!(gap < TOLERANCE, "final mix: {gap}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::tiny_streams_match_transformers_after_every_layer");
}

/// Against picking by a stable sort, with many ties, rows that may select fewer groups than the
/// budget, and more groups than one device sort takes.
#[test]
fn the_best_groups_are_selected_and_the_earliest_wins_a_tie() {
    let (_guard, device) = proof_device();
    for (groups, k, values) in [
        (3, 3, 4),
        (4, 3, 2),
        (9, 3, 1),
        (40, 12, 5),
        (4097, 512, 3),
        (9000, 2048, 1000),
        // Whole pieces, in the first round of sorting and in the second.
        (8191, 512, 900),
        (8192, 512, 900),
        (8193, 512, 900),
        (20_000, 512, 20_000),
        (65_535, 512, 900),
        (65_536, 512, 900),
        (65_537, 512, 900),
        // Budgets above half a piece, which the pieces' winners would not shrink.
        (8192, 2049, 900),
        (8192, 4096, 900),
        (8192, 8191, 900),
        (12_289, 6000, 12_289),
    ] {
        // A fixed linear congruence: scores repeat about `groups / values` times.
        let rows = 4;
        let mut seed = 12345u64;
        let scores: Vec<f32> = (0..rows * groups)
            .map(|i| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let open = (i / groups + 1) * groups / rows;
                if i % groups < open {
                    ((seed >> 33) % values) as f32 / 8.0
                } else {
                    -1.0
                }
            })
            .collect();
        let mut expected = vec![0f32; scores.len()];
        for (row, expected) in scores.chunks(groups).zip(expected.chunks_mut(groups)) {
            let mut order: Vec<usize> = (0..groups).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            for &group in order.iter().take(k).filter(|&&g| row[g] >= 0.0) {
                expected[group] = 1.0;
            }
        }
        let scores = Tensor::from_vec(scores, (rows, groups), &device).unwrap();
        let order = Ordinals::default().descending(groups, &device).unwrap();
        let selected = select_groups(&scores, k, &order).unwrap();
        let selected: Vec<f32> = selected.flatten_all().unwrap().to_vec1().unwrap();
        assert!(selected == expected, "{k} of {groups} groups");
        if groups == k {
            continue;
        }
        // No rank is negative: positions are cast from them to unsigned numbers.
        let ranks = ranks(&scores, k, &order).unwrap().flatten_all().unwrap();
        assert!(ranks.min(0).unwrap().to_scalar::<f32>().unwrap() >= 0.0);
        // The same groups as a step's tokens, of which it has none of its own here.
        let offsets = Tensor::arange(0f32, 4f32, &device).unwrap();
        let none = Tensor::zeros((rows, 1), DType::F32, &device).unwrap();
        let own = Own::new(&offsets, &none, &none).unwrap();
        let reads = Reads::new(&scores, k, &order, &own, DType::F32).unwrap();
        for (tokens, selected) in read_by(&reads).iter().zip(expected.chunks(groups)) {
            let expected = (0..4 * groups as u32).filter(|&t| selected[t as usize / 4] == 1.0);
            assert!(tokens.iter().copied().eq(expected), "{k} of {groups}");
        }
    }
}

/// `largest` keeps the `k` largest of a row, as a full sort does, for every `k` against rows wider
/// than one device sort: those a piece's winners shrink, and those only merging pairs of pieces does.
#[test]
fn the_largest_values_are_those_of_a_full_sort() {
    let (_guard, device) = proof_device();
    for (n, k) in [
        (8192, 2048),
        (8192, 2049),
        (8192, 4096),
        (8192, 8191),
        (8193, 4096),
        (12_289, 4097),
        (20_000, 9000),
        (20_000, 19_999),
    ] {
        let rows = 3;
        let mut seed = 777u64;
        let values: Vec<f32> = (0..rows * n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) % 5000) as f32 / 64.0 - 1.0
            })
            .collect();
        let mut expected = Vec::with_capacity(rows * k);
        for row in values.chunks(n) {
            let mut row = row.to_vec();
            row.sort_by(|a, b| b.total_cmp(a));
            expected.extend_from_slice(&row[..k]);
        }
        let values = Tensor::from_vec(values, (rows, n), &device).unwrap();
        let top = largest(&values, k).unwrap();
        assert_eq!(top.dims(), [rows, k], "{k} of {n}");
        let top: Vec<f32> = top.flatten_all().unwrap().to_vec1().unwrap();
        assert!(top == expected, "{k} of {n}");
    }
}

/// The tokens each query reads, in order.
fn read_by(reads: &Reads) -> Vec<Vec<u32>> {
    let mask: Vec<Vec<f32>> = reads.mask.to_vec2().unwrap();
    let positions: Vec<u32> = reads.positions.to_vec1().unwrap();
    let rows = positions.chunks(mask[0].len()).zip(&mask);
    rows.map(|(positions, mask)| {
        let open = positions.iter().zip(mask).filter(|(_, &m)| m == 0.0);
        let mut tokens: Vec<u32> = open.map(|(&p, _)| p).collect();
        tokens.sort_unstable();
        tokens
    })
    .collect()
}

/// A step's queries take the tokens they read out of the cache, the same number of them wherever the
/// step is, and attend to them as a prompt's queries do through a mask over the whole cache. Every
/// other token of the cache is NaN here, and one read would be in the result.
#[test]
fn a_step_attends_to_the_tokens_it_reads_and_to_no_others() {
    let (_guard, device) = proof_device();
    let (heads, kv_heads, d, group, budget) = (4, 2, 8, 4, 3);
    let mut seed = 99u64;
    let mut noise = |dims: &[usize]| {
        let values: Vec<f32> = (0..dims.iter().product::<usize>())
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        Tensor::from_vec(values, dims, &device).unwrap()
    };
    // The first queries at every place in a group, the shortest cache that has a group too many
    // only at its last query, and a long one.
    for n in [1, 4, 16] {
        for first in (group * (budget + 1) - n.min(4)..24).chain(1000..1004) {
            let (len, groups) = (first + n, (first + n) / group);
            let selection = Selection {
                queries: noise(&[n, 2, d]),
                keys: noise(&[groups, d]),
                first,
                group,
                budget,
                dtype: DType::F32,
            };
            let q = noise(&[1, heads, n, d]);
            let (k, v) = (
                noise(&[1, kv_heads, len + 8, d]),
                noise(&[1, kv_heads, len + 8, d]),
            );
            let mut ordinals = Ordinals::default();
            let mask = selection.mask(0, n, &mut ordinals).unwrap();
            let held = |t: &Tensor| t.narrow(2, 0, len).unwrap();
            let masked = AttnMask::Additive(&mask);
            let expected = sdpa_gqa(&q, &held(&k), &held(&v), 0.5, masked).unwrap();

            let reads = selection.reads(&mut ordinals).unwrap().unwrap();
            assert_eq!(reads.mask.dims(), [n, (budget + 1) * group]);
            let tokens = read_by(&reads);
            let mask: Vec<Vec<f32>> = mask
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_vec2()
                .unwrap();
            for (tokens, mask) in tokens.iter().zip(&mask) {
                let expected = (0..len as u32).filter(|&t| mask[t as usize] == 0.0);
                assert!(tokens.iter().copied().eq(expected), "{n} at {first}");
            }
            // Token 0 is what stands in the places without one.
            let read = |t| t == 0 || tokens.iter().any(|tokens| tokens.contains(&t));
            let other = (0..len as u32 + 8)
                .map(|t| if read(t) { 0.0 } else { f32::NAN })
                .collect::<Vec<_>>();
            let other = Tensor::from_vec(other, (1, 1, len + 8, 1), &device).unwrap();
            let k = k.broadcast_add(&other).unwrap();
            let v = v.broadcast_add(&other).unwrap();
            // A growing cache is as long as what it holds, a static one is not.
            for copy in [false, true] {
                let held = |t: &Tensor| match copy {
                    true => held(t).force_contiguous().unwrap(),
                    false => held(t),
                };
                let out = selection
                    .attend(&q, &held(&k), &held(&v), 0.5, &mut ordinals)
                    .unwrap();
                let gap = (out - &expected)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .flatten_all()
                    .unwrap();
                let gap: Vec<f32> = gap.to_vec1().unwrap();
                assert!(gap.iter().all(|&g| g < 1e-5), "{n} at {first}: {gap:?}");
            }
        }
    }
}

/// The tiny checkpoint with its tensors changed by `edit`, in one file, as weights read from disk.
fn rewritten(
    device: &Device,
    edit: impl FnOnce(&mut HashMap<String, Tensor>),
) -> (tempfile::TempDir, Weights) {
    let mut tensors = HashMap::new();
    for part in 1..=3 {
        let file = fixtures().join(format!("tiny/model-{part:05}-of-00003.safetensors"));
        tensors.extend(candle_core::safetensors::load(file, &Device::Cpu).unwrap());
    }
    edit(&mut tensors);
    let dir = tempfile::tempdir().unwrap();
    candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
    let weights = Weights::from_dir(dir.path(), device).unwrap();
    (dir, weights)
}

/// What transformers saves of a fine-tuned model: one tensor per expert and projection.
fn one_tensor_per_expert(tensors: &mut HashMap<String, Tensor>) {
    let fused: Vec<String> = tensors
        .keys()
        .filter(|name| name.contains(".mlp.experts."))
        .cloned()
        .collect();
    assert_eq!(fused.len(), 2 * 9);
    for name in fused {
        let tensor = tensors.remove(&name).unwrap();
        let (stem, projection) = name.rsplit_once('.').unwrap();
        for expert in 0..4 {
            let one = tensor.get(expert).unwrap();
            let mut put = |projection: &str, t: Tensor| {
                let name = format!("{stem}.{expert}.{projection}.weight");
                tensors.insert(name, t.force_contiguous().unwrap());
            };
            match projection {
                "down_proj" => put("down_proj", one),
                _ => {
                    put("gate_proj", one.narrow(0, 0, 16).unwrap());
                    put("up_proj", one.narrow(0, 16, 16).unwrap());
                }
            }
        }
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_checkpoint_with_one_tensor_per_expert_is_the_same_model() {
    let (_guard, device) = proof_device();
    let (_dir, weights) = rewritten(&device, one_tensor_per_expert);
    let model = model(&weights, DType::F32);
    let reference = reference();
    let tokens = ids_of(&reference, "long");
    let logits = run(&model, &mut model.new_cache(), &tokens, &[64]);
    let gap = gap(&logits, &reference["long.logits"]);
    println!("one tensor per expert: {gap:e}");
    assert!(gap < TOLERANCE, "{gap}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_checkpoint_with_one_tensor_per_expert_is_the_same_model");
}

/// A token embedding in system memory, as a GPU load of Qwen4 keeps it, gives the rows it gives from
/// the device, bit for bit.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_embedding_gives_the_same_rows_from_system_memory() {
    let (_guard, device) = proof_device();
    let weights = Weights::from_dir(fixtures().join("tiny"), &Device::Cpu).unwrap();
    let table = weights
        .require("model.language_model.embed_tokens.weight")
        .unwrap();
    let blocks = candle_core::quantized::QTensor::quantize(
        &table.to_dtype(DType::F32).unwrap(),
        crate::prepare::REMAINING_MATRIX_SPEC.dtype,
    )
    .unwrap();
    let blocks = crate::primitives::quant::to_ggml_block_tensor(&blocks).unwrap();
    let q8 = |device: &Device| {
        let table = crate::primitives::quant::Q8RowEmbedding::from_stored("t", &blocks, device);
        QwenEmbedding::Q8(std::sync::Arc::new(table.unwrap()))
    };
    let dense = |device: &Device| QwenEmbedding::Dense(table.to_device(device).unwrap());
    let ids = Tensor::from_iter(0..256u32, &device).unwrap();
    let ids = ids.reshape((2, 128)).unwrap();
    let mut seen = Vec::new();
    for make in [&q8 as &dyn Fn(&Device) -> QwenEmbedding, &dense] {
        let [here, there] = [&device, &Device::Cpu].map(|at| {
            let syncs = crate::primitives::host_sync::host_sync_count();
            let rows = make(at).forward(&ids).unwrap();
            let read_back = at.is_cpu() && !device.is_cpu();
            let syncs = crate::primitives::host_sync::host_sync_count() - syncs;
            assert_eq!(syncs, u64::from(read_back));
            assert!(rows.device().same_device(&device));
            let rows = rows.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
            rows.to_vec1::<f32>().unwrap()
        });
        assert!(here == there && here.iter().any(|&x| x != 0.0));
        seen.push(here);
    }
    assert!(seen[0] != seen[1]);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::the_embedding_gives_the_same_rows_from_system_memory");
}

/// The experts are nine tenths of the published checkpoint and the model holds copies of them, so a
/// load frees each layer's once the layer is built.
#[test]
fn a_load_frees_the_expert_tensors_it_copied() {
    let sources = |weights: &Weights| {
        let decoder =
            |name: &&str| name.contains("language_model") && name.contains(".mlp.experts.");
        weights.keys().filter(decoder).count()
    };
    let fused = |_: &mut HashMap<String, Tensor>| {};
    for (per_layer, edit) in [
        (2, &fused as &dyn Fn(&mut HashMap<String, Tensor>)),
        (3 * 4, &one_tensor_per_expert),
    ] {
        let (_dir, mut weights) = rewritten(&Device::Cpu, edit);
        assert_eq!(sources(&weights), 8 * per_layer);
        let prefix = "model.language_model";
        let cfg = tiny_config();
        Qwen35Model::from_weights_format_consuming(&mut weights, prefix, cfg, None).unwrap();
        assert_eq!(sources(&weights), 0);
    }
}

/// Returning to an earlier position restores everything a draft changed: the n-gram history, the
/// convolution's rows, the group a rejected token completed, and the KV and recurrent states.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_rolled_back_or_copied_cache_continues_exactly() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut model = tiny(&device, DType::F32);
    model.set_device_positions(false);
    let mut stepping = tiny(&device, DType::F32);
    stepping.set_device_positions(true);
    let tokens = ids_of(&reference, "long");
    let expected = &reference["long.logits"];
    let rest = |model: &Qwen35Model, cache: &mut Qwen35Cache, at: usize| {
        let logits = run(model, cache, &tokens[at..], &vec![1; 64 - at]);
        gap(&logits, &expected.narrow(0, at, 64 - at).unwrap())
    };
    let drafted = 6;
    let end_of_text = tokens[37];
    for (kind, model) in [
        ("growing", &model),
        ("static", &model),
        ("fixed", &stepping),
    ] {
        // Every place in a group, before and after the budget fills, and around the end of text.
        for at in (1..=18).chain(35..=42).chain([57]) {
            let mut cache = match kind {
                "growing" => model.new_cache_with_checkpoints(drafted),
                _ => model.new_static_cache(80, drafted).unwrap(),
            };
            run(model, &mut cache, &tokens[..at], &[at]);
            let mut copy = cache.try_clone().unwrap();
            for kept in [0, 1, 2, 3, drafted] {
                // The draft's first `kept` tokens are the true ones, and an end of text follows
                // them, which starts the n-grams after it over.
                let mut draft = vec![end_of_text, 7, 7, 7, 7, 7];
                draft.rotate_right(kept % drafted);
                let accepted = kept.min(64 - at);
                draft[..accepted].copy_from_slice(&tokens[at..at + accepted]);
                let mut trial = cache.try_clone().unwrap();
                run(model, &mut trial, &draft, &[drafted]);
                trial.rollback_to((at + accepted) as i32).unwrap();
                // A copy of steps at fixed addresses goes back as far as the steps themselves.
                let mut trial = match kept {
                    1 => trial.try_clone().unwrap(),
                    _ => trial,
                };
                let gap = rest(model, &mut trial, at + accepted);
                assert!(gap < TOLERANCE, "{kind}, {accepted} kept at {at}: {gap}");
            }
            // The clones above did not touch what they were made from.
            run(model, &mut copy, &[9, 9, 9, 9, 9], &[5]);
            let gap = rest(model, &mut cache, at);
            assert!(gap < TOLERANCE, "{kind}, copied at {at}: {gap}");
        }
    }
    // Further back than the cache keeps is refused, and a reset starts over.
    let mut cache = model.new_cache_with_checkpoints(2);
    run(&model, &mut cache, &tokens, &[60, 1, 1, 1, 1]);
    assert!(matches!(
        cache.rollback_to(40),
        Err(Error::RollbackUnavailable { .. })
    ));
    cache.reset();
    assert!(rest(&model, &mut cache, 0) < TOLERANCE);
    // Which steps can be taken back is known before them.
    for (kept, step) in (1..4).flat_map(|kept| (1..=4).map(move |step| (kept, step))) {
        let mut cache = stepping.new_static_cache(80, kept).unwrap();
        run(&stepping, &mut cache, &tokens[..44], &[40, 4]);
        let said = DecodeCache::can_take_back(&cache, step);
        run(&stepping, &mut cache, &tokens[44..44 + step], &[step]);
        assert_eq!(cache.rollback_to(44).is_ok(), said, "{step} of {kept}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_rolled_back_or_copied_cache_continues_exactly");
}

/// A prompt longer than two pieces, as tokens and as embeddings: the pieces run as forwards of their
/// own would, which the divisions above compare with the reference. Every token is a group here, so
/// the second piece ends on exactly two device sorts of groups, as a published model's prompt does
/// at 32,768 tokens.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_long_prompt_runs_in_pieces() {
    let (_guard, device) = proof_device();
    let weights = Weights::from_dir(fixtures().join("tiny"), &device).unwrap();
    let mut config = tiny_config();
    let sparse = &mut config.qwen4.as_mut().unwrap().sparse_attention;
    sparse.group_size = 1;
    assert_eq!(2 * PREFILL_CHUNK, 2 * SORT_WIDTH);
    let prefix = "model.language_model";
    let model = Qwen35Model::from_weights_dtype(&weights, prefix, config, None, DType::F32);
    let model = model.unwrap();
    let length = 2 * PREFILL_CHUNK + 301;
    let tokens: Vec<u32> = (0..length as u32).map(|i| (i * i + 7 * i) % 249).collect();
    let pieces = run(
        &model,
        &mut model.new_cache(),
        &tokens,
        &[PREFILL_CHUNK, PREFILL_CHUNK, 301],
    );
    let pieces = pieces
        .narrow(1, length - 301, 301)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    let last = |logits: Tensor| gap(&logits.narrow(1, length - 301, 301).unwrap(), &pieces);
    let whole = run(&model, &mut model.new_cache(), &tokens, &[length]);
    assert_eq!(last(whole), 0.0);
    // The smaller pieces of a request short of memory.
    let small = {
        let _small = SmallPieces::begin();
        run(&model, &mut model.new_cache(), &tokens, &[length])
    };
    let small = last(small);
    println!("in pieces of {SMALL_PREFILL_CHUNK}: {small:e}");
    assert!(small < TOLERANCE && !SmallPieces::active());

    let embeds = model.embed_input_ids(&ids(&model, &tokens)).unwrap();
    let positions: Vec<i32> = (0..length as i32).collect();
    let mut cache = model.new_cache();
    let mut from_embeds = |staged: &[u32]| {
        let staged: Vec<i32> = staged.iter().map(|&id| id as i32).collect();
        cache.set_prompt_ids(&staged);
        model.forward_from_embeds_deepstack_with_hidden(
            &embeds,
            [&positions, &positions, &positions],
            &mut cache,
            &vec![false; length],
            &[],
        )
    };
    // Embeddings without the ids they stand for are refused before anything runs.
    assert!(from_embeds(&tokens[1..]).is_err());
    assert_eq!(last(from_embeds(&tokens).unwrap().0), 0.0);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_long_prompt_runs_in_pieces");
}

/// The head gets the streams before the final mix and the next token, and has its own index and
/// cache, whose first row is the token at position 1.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_mtp_head_matches_transformers_however_its_rows_arrive() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut weights = Weights::from_dir(fixtures().join("tiny"), &device).unwrap();
    let model = model(&weights, DType::F32);
    assert!(Qwen35Mtp::complete_in(&weights, model.config()));
    let head = Qwen35Mtp::from_weights_format_consuming(&mut weights, &model, None).unwrap();
    let tokens = ids_of(&reference, "long");
    let next: Vec<i32> = tokens[1..].iter().map(|&id| id as i32).collect();
    let expected = &reference["long.mtp_logits"];
    let (_, streams) = model
        .forward_with_hidden(&ids(&model, &tokens), &mut model.new_cache(), 0)
        .unwrap();
    assert!(gap(&streams, &reference["long.streams.7"]) < TOLERANCE);

    let divisions: [&[usize]; 4] = [&[63], &[1; 63], &[2, 11, 25, 1, 24], &[35, 28]];
    for sizes in divisions {
        let mut cache = head.new_cache();
        let (mut logits, mut at) = (Vec::new(), 0);
        for &n in sizes {
            let rows = streams.narrow(1, at, n).unwrap();
            let (some, _) = head
                .forward_sequence(&next[at..at + n], &rows, at as i32 + 1, &mut cache)
                .unwrap();
            logits.push(some);
            at += n;
        }
        let gap = gap(&Tensor::cat(&logits, 1).unwrap(), expected);
        println!("head in {sizes:?}: {gap:e}");
        assert!(gap < TOLERANCE, "{sizes:?}: {gap}");
    }

    // A further draft continues the streams the head's own layer left, as one more row of the same
    // sequence. After a rejected one, the copy taken before it is as it was.
    for at in [5usize, 14, 15, 16, 17, 40, 62] {
        let warm = |cache: &mut Qwen35MtpCache, n: usize| {
            let rows = streams.narrow(1, 0, n).unwrap();
            head.warm_sequence(&next[..n], &rows, 1, cache).unwrap();
        };
        let mut cache = head.new_cache();
        warm(&mut cache, at);
        let row = streams.narrow(1, at, 1).unwrap();
        let (_, first) = head
            .step(next[at], &row, 0, at as i32 + 1, &mut cache)
            .unwrap();
        let kept = cache.clone();
        let (second, _) = head.step(9, &first, 1, at as i32 + 2, &mut cache).unwrap();
        let (third, _) = head
            .step(9, &first, 2, at as i32 + 2, &mut kept.clone())
            .unwrap();
        let mut whole = next[..at + 1].to_vec();
        whole.push(9);
        let rows = Tensor::cat(&[&streams.narrow(1, 0, at + 1).unwrap(), &first], 1).unwrap();
        let (all, _) = head
            .forward_sequence(&whole, &rows, 1, &mut head.new_cache())
            .unwrap();
        let all = all.narrow(1, at + 1, 1).unwrap().squeeze(0).unwrap();
        let all = all.to_device(&Device::Cpu).unwrap();
        for draft in [second, third] {
            let gap = gap(&draft.unsqueeze(0).unwrap(), &all);
            assert!(gap < TOLERANCE, "second draft at {at}: {gap}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::the_mtp_head_matches_transformers_however_its_rows_arrive");
}

/// A copy of the state at any position, taken where the cache is or inside the prefill that passed
/// it, continues as the whole run does. A continuation starts its own pieces and tiles there, at
/// every place in a group, and inside and at the ends of the pieces a long prompt runs in.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_restored_prefix_continues_as_the_whole_prompt_does() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut model = tiny(&device, DType::F32);
    model.set_device_positions(false);
    let mut stepping = tiny(&device, DType::F32);
    stepping.set_device_positions(true);
    let tokens = ids_of(&reference, "long");
    let expected = &reference["long.logits"];
    // A request is admitted for at least what the state of its tokens holds.
    let assert_priced = |cache: &Qwen35Cache, tokens: usize| {
        let held = cache.qwen4.as_ref().unwrap().bytes() as u64;
        let priced = model.qwen4_state_bytes(tokens, 3);
        assert!(held <= priced, "{tokens}: {held}, {priced}");
        (held, priced)
    };
    let inside: Vec<i32> = (1..64).collect();
    let mut whole = model.new_static_cache(64, 3).unwrap();
    whole.capture_boundaries(&inside);
    {
        let _prefill = crate::primitives::prefill_scope(true);
        run(&model, &mut whole, &tokens, &[64]);
    }
    for at in 1..64 {
        let mut stopped = model.new_cache_with_checkpoints(3);
        run(&model, &mut stopped, &tokens[..at], &[at]);
        let captured = whole.prefix_snapshot_at(at).unwrap();
        for state in [&stopped.prefix_snapshot().unwrap(), &captured] {
            assert_eq!(state.len(), at);
            for (model, mut cache) in [
                (&model, model.new_cache_with_checkpoints(3)),
                (&model, model.new_static_cache(72, 3).unwrap()),
                (&stepping, stepping.new_static_cache(72, 3).unwrap()),
            ] {
                // A prefix belongs to the decoder that made it.
                cache.owner = state.owner.clone();
                cache.restore_prefix(state).unwrap();
                cache.owner = model.visits.clone();
                // A rejected draft right after the restore returns to the restored position.
                run(model, &mut cache, &[7, 7, 7], &[3]);
                cache.rollback_to(at as i32).unwrap();
                let logits = run(model, &mut cache, &tokens[at..], &[64 - at]);
                let gap = gap(&logits, &expected.narrow(0, at, 64 - at).unwrap());
                assert!(gap < TOLERANCE, "resumed at {at}: {gap}");
            }
        }
        assert_eq!(captured.bytes(), stopped.prefix_snapshot().unwrap().bytes());
        assert_priced(&stopped, at);
    }

    // The same of a state that steps at fixed addresses left, at every place a step may end and a
    // rollback return to.
    for at in (1..40).chain([61]) {
        let mut steps = stepping.new_static_cache(72, 3).unwrap();
        run(&stepping, &mut steps, &tokens[..at + 2], &[1, at, 1]);
        for at in [at + 2, at + 1] {
            steps.rollback_to(at as i32).unwrap();
            let state = steps.prefix_snapshot().unwrap();
            let mut cache = stepping.new_static_cache(72, 3).unwrap();
            cache.restore_prefix(&state).unwrap();
            let rest = 64 - at;
            let logits = run(&stepping, &mut cache, &tokens[at..], &vec![1; rest]);
            if rest > 0 {
                let gap = gap(&logits, &expected.narrow(0, at, rest).unwrap());
                assert!(gap < TOLERANCE, "resumed at {at}: {gap}");
            }
        }
    }

    let length = 2 * PREFILL_CHUNK + 133;
    let tokens: Vec<u32> = (0..length as u32).map(|i| (i * i + 7 * i) % 249).collect();
    let places = [1, 1000, PREFILL_CHUNK - 1, PREFILL_CHUNK, PREFILL_CHUNK + 2];
    let places = [&places[..], &[2 * PREFILL_CHUNK, length - 5]].concat();
    let marks: Vec<i32> = places.iter().map(|&at| at as i32).collect();
    let mut whole = model.new_cache_with_checkpoints(3);
    whole.capture_boundaries(&marks);
    let logits = {
        let _prefill = crate::primitives::prefill_scope(true);
        run(&model, &mut whole, &tokens, &[length])
    };
    let (held, priced) = assert_priced(&whole, length);
    assert!(priced < 2 * held, "{held}, {priced}");
    let tail = logits.narrow(1, length - 5, 5).unwrap();
    let tail = tail.squeeze(0).unwrap().to_device(&Device::Cpu).unwrap();
    for at in places {
        let mut cache = model.new_cache();
        cache
            .restore_prefix(&whole.prefix_snapshot_at(at).unwrap())
            .unwrap();
        let logits = run(&model, &mut cache, &tokens[at..], &[length - at]);
        let rest = length - at;
        let gap = gap(&logits.narrow(1, rest - 5, 5).unwrap(), &tail);
        println!("resumed at {at} of {length}: {gap:e}");
        assert!(gap < TOLERANCE, "resumed at {at} of {length}: {gap}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_restored_prefix_continues_as_the_whole_prompt_does");
}

/// What a graph replay relies on: the device data of a step is where the last one's was, whatever
/// the cache went through, and a step whose device work is done already needs only its host side.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_step_replays_at_the_same_addresses() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut model = tiny(&device, DType::F32);
    model.set_device_positions(true);
    let tokens = ids_of(&reference, "long");
    let expected = &reference["long.logits"];
    for steps in [1, 4] {
        let mut cache = model.new_cache_for(72, 3).unwrap();
        let identity = DecodeCache::graph_identity(&cache);
        run(&model, &mut cache, &tokens[..17], &[17]);
        let mut at = 17;
        while at + 2 * steps <= 64 {
            let step: Vec<i32> = tokens[at..at + steps].iter().map(|&id| id as i32).collect();
            run(&model, &mut cache, &tokens[at..at + steps], &[steps]);
            let state = cache.qwen4.as_mut().unwrap();
            state.rollback_to(at).unwrap();
            assert!(state.advance(steps).is_err());
            let ids = ids(&model, &tokens[at..at + steps]);
            let staged = match at % 2 {
                0 => StepTokens::Host(&step),
                _ => StepTokens::Device(&ids),
            };
            model.stage_step(&mut cache, &staged).unwrap();
            cache.qwen4.as_mut().unwrap().advance(steps).unwrap();
            at += steps;
            // The step after it, which is then taken back.
            let logits = run(&model, &mut cache, &tokens[at..at + steps], &[steps]);
            cache.rollback_to(at as i32).unwrap();
            let gap = gap(&logits, &expected.narrow(0, at, steps).unwrap());
            assert!(gap < TOLERANCE, "{steps} tokens at {at}: {gap}");
            assert_eq!(DecodeCache::graph_identity(&cache), identity);
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_step_replays_at_the_same_addresses");
}

/// A step that fails between two layers leaves the layers before them one step ahead, the first
/// attention layer perhaps not among them. Going back to where the step began makes them level, and
/// the step runs again as if it had not failed.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_step_that_failed_part_way_is_taken_back() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut model = tiny(&device, DType::F32);
    model.set_device_positions(true);
    let tokens = ids_of(&reference, "long");
    let expected = &reference["long.logits"];
    for steps in [1, 4] {
        let mut cache = model.new_cache_for(72, 4).unwrap();
        run(&model, &mut cache, &tokens[..17], &[17]);
        let mut behind = 0;
        for (failing, at) in (17..64 - steps).step_by(steps).enumerate() {
            // Before every layer in turn.
            let mut left = failing % 8;
            let step = &tokens[at..at + steps];
            let failed = model.hidden_checked(
                &ids(&model, step),
                &mut cache,
                at as i32,
                &mut |h| {
                    if h.rank() < 3 {
                        return Ok(());
                    }
                    left = left
                        .checked_sub(1)
                        .ok_or_else(|| Error::Msg("failed".into()))?;
                    Ok(())
                },
                &mut |_, _| Ok(()),
            );
            assert!(failed.is_err());
            let ahead = cache.layers.iter().any(
                |l| matches!(l, Qwen35LayerCache::Delta(c) if c.offset() as usize == at + steps),
            );
            behind += usize::from(ahead && cache.offset() as usize == at);
            cache.rollback_to(at as i32).unwrap();
            let logits = run(&model, &mut cache, step, &[steps]);
            let gap = gap(&logits, &expected.narrow(0, at, steps).unwrap());
            assert!(gap < TOLERANCE, "{steps} tokens at {at}, {failing}: {gap}");
        }
        assert!(behind > 0, "no failure before the first attention layer");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_step_that_failed_part_way_is_taken_back");
}

/// A graph replay repeats the device work of a step and nothing the host did beside it, and the token
/// embedding of a GPU model is in system memory: a step takes its embeddings from what was staged,
/// whatever the ids it is given say.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_prepared_step_does_not_look_its_tokens_up() {
    let reference = reference();
    let (_guard, device) = proof_device();
    let mut model = tiny(&device, DType::F32);
    model.set_device_positions(true);
    let tokens = ids_of(&reference, "long");
    let expected = &reference["long.logits"];
    for steps in [1, 4] {
        let mut cache = model.new_cache_for(72, 3).unwrap();
        run(&model, &mut cache, &tokens[..16], &[16]);
        for at in (16..64).step_by(steps) {
            let step = &tokens[at..at + steps];
            let others: Vec<u32> = step.iter().map(|&id| (id + 1) % 249).collect();
            let staged: Vec<i32> = step.iter().map(|&id| id as i32).collect();
            let staged = StepTokens::Host(&staged);
            model.stage_step(&mut cache, &staged).unwrap();
            let logits = run(&model, &mut cache, &others, &[steps]);
            let gap = gap(&logits, &expected.narrow(0, at, steps).unwrap());
            assert!(gap < TOLERANCE, "{steps} tokens at {at}: {gap}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_prepared_step_does_not_look_its_tokens_up");
}

/// The buffers of those steps are priced exactly, below the attention budget and above it.
#[test]
fn the_fixed_buffers_hold_what_they_are_priced_at() {
    let mut model = tiny(&Device::Cpu, DType::F32);
    for (stepping, tokens, keep) in [(true, 8, 0), (true, 64, 1), (true, 900, 4), (false, 64, 1)] {
        model.set_device_positions(stepping);
        let cache = model.new_static_cache(tokens, keep).unwrap();
        let held = cache.qwen4.as_ref().unwrap().bytes() as u64;
        assert_eq!(held, model.qwen4_fixed_bytes(tokens, keep));
        assert_eq!(held > 0, stepping);
    }
}

/// How many positions a step works over depends on where it is and not on the longest reply its
/// request may give. The number covers the step, is little more than it needs, and does not change
/// often.
#[test]
fn a_step_works_over_its_position_and_not_over_the_capacity() {
    let cfg = tiny_config();
    let qwen4 = cfg.qwen4.as_ref().unwrap();
    let size = |tokens| Size::new(qwen4, &cfg, DType::F32, 2, tokens, 4);
    let context = 1 << 20;
    let span = |at| size(context).up_to(at).tokens();
    let mut changes = 0;
    for at in 0..context - 16 {
        let (now, needed) = (span(at), at + 16);
        assert!(now >= needed, "{at}: {now}");
        assert!(now < needed + 1024.max(needed / 8), "{at}: {now}");
        assert!(now >= span(at.saturating_sub(1)), "{at}");
        changes += usize::from(now != span(at.saturating_sub(1)));
    }
    assert_eq!(changes, 15 + 6 * 8);
    // What the profile of SW-F394 asked for, and the last step of a request.
    assert_eq!([2_062, 2_158, 37_005].map(span), [3_072, 3_072, 40_960]);
    assert_eq!(size(2_158).up_to(2_062).tokens(), 2_158);

    // The groups its attention layers choose from.
    let mut model = model_of(4 * context);
    model.set_device_positions(true);
    for capacity in [2_000, 400_000] {
        let cache = model.new_static_cache(capacity, 0).unwrap();
        let fixed = cache.qwen4.as_ref().unwrap().fixed.as_ref().unwrap();
        let groups = fixed.visible(4).unwrap().unwrap().complete;
        assert_eq!(groups.dims(), [4, 256]);
    }
}

/// A step reads nothing after the positions it works over, whatever the cache has room for: all of it
/// is NaN here, and one read would be in every logit. The logits stay those of a decoder that works
/// out on the host what it reads, through the place where the number grows, after a rejected draft
/// that reached past it, and after a prefix restored on either side of it.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_step_reads_only_the_span_of_its_position() {
    let (_guard, device) = proof_device();
    let tokens = long_tokens(1_080);
    // The first step that works over 2,048 positions starts here.
    let grows = 1_009;
    // The last two read all before them, the first of these up to that place.
    for budget in [12, 1_024, 2_048] {
        let (mut host, _) = with_head(&device, DType::F32, budget);
        host.set_device_positions(false);
        let expected = run(&host, &mut host.new_cache(), &tokens, &[tokens.len()]);
        let expected = expected
            .squeeze(0)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let (mut model, _) = with_head(&device, DType::F32, budget);
        model.set_device_positions(true);
        // One step of `n` tokens, of which `kept` are the reply's and the rest are taken back.
        let step = |cache: &mut Qwen35Cache, n: usize, kept: usize| {
            let at = cache.len() as usize;
            let state = cache.qwen4.as_ref().unwrap();
            let span = if at < grows { 1_024 } else { 2_048 };
            let recorded = *state.recorded().unwrap().last().unwrap();
            assert_eq!(recorded, if span > budget { span } else { 0 });
            for (from, value) in [(at, 0.0), (span, f32::NAN)] {
                state.fill_keys_from(from, value).unwrap();
                for layer in &cache.layers {
                    if let Qwen35LayerCache::StaticAttn(kv) = layer {
                        kv.fill_from(from, value).unwrap();
                    }
                }
            }
            let mut ids = tokens[at..at + n].to_vec();
            ids[kept..].fill(7);
            let logits = run(&model, cache, &ids, &[n]);
            let gap = gap(
                &logits.narrow(1, 0, kept).unwrap(),
                &expected.narrow(0, at, kept).unwrap(),
            );
            assert!(
                gap < TOLERANCE,
                "{budget}, {kept} of {n} tokens at {at}: {gap}"
            );
            if kept < n {
                cache.rollback_to((at + kept) as i32).unwrap();
            }
        };
        for (n, kept) in [(1, 1), (4, 4), (4, 1), (4, 3), (16, 16), (16, 2)] {
            let mut cache = model.new_static_cache(8_192, 64).unwrap();
            run(&model, &mut cache, &tokens[..990], &[990]);
            while (cache.len() as usize) < grows + 2 * n {
                step(&mut cache, n, kept);
            }
            cache.rollback_to(1_000).unwrap();
            while (cache.len() as usize) < grows + 2 {
                step(&mut cache, n, kept);
            }
        }
        for at in [1_000, grows - 1, grows, 1_030] {
            let mut whole = model.new_static_cache(8_192, 16).unwrap();
            run(&model, &mut whole, &tokens[..at], &[at]);
            let mut cache = model.new_static_cache(4_096, 16).unwrap();
            cache
                .restore_prefix(&whole.prefix_snapshot().unwrap())
                .unwrap();
            for (n, kept) in [(4, 1), (1, 1), (4, 4), (16, 9), (1, 1)] {
                step(&mut cache, n, kept);
            }
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_step_reads_only_the_span_of_its_position");
}

/// `n` tokens without an end of text.
fn long_tokens(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * i + 7 * i) % 249).collect()
}

/// The tiny checkpoint on the CPU with room for `context` positions.
fn model_of(context: usize) -> Qwen35Model {
    let weights = Weights::from_dir(fixtures().join("tiny"), &Device::Cpu).unwrap();
    let mut config = tiny_config();
    config.max_position_embeddings = context as i32;
    let prefix = "model.language_model";
    Qwen35Model::from_weights_dtype(&weights, prefix, config, None, DType::F32).unwrap()
}

/// The tiny checkpoint and its head, with the attention budget `budget` tokens instead of 12 and a
/// context of 8,192.
pub(crate) fn with_head(device: &Device, dtype: DType, budget: usize) -> (Qwen35Model, Qwen35Mtp) {
    let mut weights = Weights::from_dir(fixtures().join("tiny"), device).unwrap();
    let mut config = tiny_config();
    let sparse = &mut config.qwen4.as_mut().unwrap().sparse_attention;
    sparse.budget_tokens = budget;
    config.max_position_embeddings = 8_192;
    let prefix = "model.language_model";
    let model = Qwen35Model::from_weights_dtype(&weights, prefix, config, None, dtype);
    let model = model.unwrap();
    assert!(model.embed_tokens.device(device).is_cpu());
    let head = Qwen35Mtp::from_weights_format_consuming(&mut weights, &model, None).unwrap();
    (model, head)
}

fn config(max_new_tokens: usize, sampling: SamplingParams, seed: u64) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        sampling,
        seed: Some(seed),
        stop_tokens: Vec::new(),
    }
}

/// A proposer whose drafts are exchanged for ones that are right for a known number of tokens: for
/// none, for one, and so on in turn, and from token `right_from` of `truth` on for all of them. What
/// it proposed itself is kept.
struct Corrected<'a, P> {
    proposer: P,
    /// The prompt and the reply.
    truth: &'a [i32],
    wrong: i32,
    right_from: usize,
    proposed: Vec<(usize, Vec<i32>)>,
}

impl<P: Proposer> Proposer for Corrected<'_, P> {
    fn kind(&self) -> core_llm::ProposerKind {
        self.proposer.kind()
    }
    fn wants_hidden(&self) -> bool {
        true
    }
    fn warm(&mut self, prompt: &[i32], hidden: Option<&Tensor>) -> Result<()> {
        self.proposer.warm(prompt, hidden)
    }
    fn propose(
        &mut self,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        let reads = crate::primitives::host_sync_count();
        let Some(Drafts::Device(drafted)) = self.proposer.propose(ctx, sampler)?.drafts else {
            panic!("greedy drafts stay on the device");
        };
        let reads = crate::primitives::host_sync_count() - reads;
        let at = ctx.history.len();
        if self.kind() == core_llm::ProposerKind::BlockDraft {
            // On CUDA the draft records its step as a graph the second time it runs a block of some
            // length in a request, and compares the graph's result with the eager one then and the
            // next time. Each comparison reads one number. After that no proposal waits.
            let of_this_length = |(_, ids): &&(usize, Vec<i32>)| ids.len() == drafted.elem_count();
            let before = self.proposed.iter().filter(of_this_length).count();
            let compares = drafted.device().is_cuda() && (1..=2).contains(&before);
            assert!(
                reads <= u64::from(compares),
                "a block draft waits for the device: {reads} reads at {at}, after {before} \
                 proposals of {} tokens",
                drafted.elem_count()
            );
        }
        let ids: Vec<u32> = drafted.flatten_all()?.to_vec1()?;
        let kept = match at {
            _ if at >= self.right_from => ids.len(),
            _ => self.proposed.len() % (ids.len() + 1),
        };
        let drafts = (0..ids.len())
            .map(|i| match self.truth.get(at + i) {
                Some(&token) if i < kept => token,
                Some(&token) if token == self.wrong => token - 1,
                _ => self.wrong,
            })
            .collect();
        let ids = ids.into_iter().map(|id| id as i32).collect();
        self.proposed.push((at, ids));
        Ok(Proposal {
            drafts: Some(Drafts::Host(drafts)),
            ..Proposal::default()
        })
    }
    fn commit(&mut self, cur: i32, accepted: &[i32], kept: Option<&Tensor>, at: i32) -> Result<()> {
        self.proposer.commit(cur, accepted, kept, at)
    }
    fn catch_up(&mut self, tokens: &[i32], rows: Option<&Tensor>, at: i32) -> Result<()> {
        self.proposer.catch_up(tokens, rows, at)
    }
}

/// What `head` proposed at each of `proposed` is what a head proposes that saw nothing but the tokens
/// of `truth` before it.
fn assert_head_saw_only(
    truth: &[i32],
    model: &Qwen35Model,
    head: &Qwen35Mtp,
    proposed: &[(usize, Vec<i32>)],
    what: &str,
) {
    // `truth[..at]` is committed, and its last token is the first that is fed. The target's hidden
    // rows for all of it but that one warm the head.
    let all = input_ids(truth, model.device()).unwrap();
    let mut cache = model.new_cache();
    let (_, rows) = model.forward_with_hidden(&all, &mut cache, 0).unwrap();
    for (at, proposed) in proposed {
        let mut cache = head.new_cache();
        let seen = rows.narrow(1, 0, at - 1).unwrap();
        let (logits, streams) = head
            .forward_sequence(&truth[1..*at], &seen, 1, &mut cache)
            .unwrap_or_else(|e| panic!("{at}: {e}"));
        let last = |t: Tensor| t.narrow(1, at - 2, 1).unwrap();
        let (mut logits, mut row) = (last(logits), last(streams));
        for (depth, &draft) in proposed.iter().enumerate() {
            let scores: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
            let best = scores.iter().copied().fold(f32::MIN, f32::max);
            assert!(
                scores[draft as usize] > best - 2.0 * TOLERANCE,
                "{what}: draft {depth} at {at}"
            );
            let next = (at + depth) as i32;
            (logits, row) = head.step(draft, &row, depth + 1, next, &mut cache).unwrap();
        }
    }
}

/// Every draft length from none to all of it is accepted at every place in a group, around an end of
/// text in the prompt and in a rejected draft, below the attention budget and above it. The reply
/// stays the plain one, and what the head proposes after each rejection is what a head proposes that
/// saw nothing but the accepted tokens.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn rejected_drafts_leave_no_trace_in_the_model_or_its_head() {
    let (_guard, device) = proof_device();
    let tokens: Vec<i32> = ids_of(&reference(), "long")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let end_of_text = tokens[37];
    // With this prompt the steps outgrow the 1,024 positions they work over.
    let longest = 1_003;
    let more = long_tokens(longest - 64).into_iter().map(|id| id as i32);
    let tokens: Vec<i32> = tokens.into_iter().chain(more).collect();
    let mut replies = HashMap::new();
    for (budget, stepping) in [(12, false), (2048, false), (12, true), (2048, true)] {
        let (mut model, head) = with_head(&device, DType::F32, budget);
        model.set_device_positions(stepping);
        let mut rejected_after = std::collections::BTreeSet::new();
        for length in [1, 9, 10, 11, 12, 36, 37, 38, 39, 40, 64, longest as usize] {
            let prompt = &tokens[..length];
            let greedy = config(24, SamplingParams::default(), 0);
            let cancel = CancelFlag::new();
            let (plain, record) =
                generate_step(&model, prompt, &greedy, &cancel, &mut |_| {}, None).unwrap();
            let reply = replies.entry((budget, length));
            assert_eq!(*reply.or_insert_with(|| plain.tokens.clone()), plain.tokens);
            // One token read per step, like any model's, beside what the experts' dispatch reads
            // (on a GPU that of the prompt alone): the lookup gets its ids from the host. Drafts
            // made on the device are read once more, and all but the last already for the head's
            // embeddings, which are in system memory.
            let forwards = if device.is_cpu() { 24 } else { 1 };
            assert!(
                record.host_syncs <= 24 + 8 * forwards,
                "{}",
                record.host_syncs
            );
            let run = generate_speculative(
                &model,
                &mut MtpProposer::new(&head),
                SpeculativePrompt::Tokens(prompt),
                &greedy,
                3,
                &cancel,
                &mut |_| {},
                None,
            )
            .unwrap();
            let syncs = run.record.host_syncs_per_verify_step().unwrap();
            let others = if device.is_cpu() { 8.0 + 3.0 } else { 2.0 };
            assert!(syncs <= 2.0 + others, "{syncs}");
            assert_eq!(run.output.tokens, plain.tokens, "{budget}, {length} tokens");
            let truth = [prompt, &plain.tokens].concat();
            let mut proposer = Corrected {
                proposer: MtpProposer::new(&head),
                truth: &truth,
                wrong: end_of_text,
                right_from: usize::MAX,
                proposed: Vec::new(),
            };
            let run = generate_speculative(
                &model,
                &mut proposer,
                SpeculativePrompt::Tokens(prompt),
                &greedy,
                3,
                &cancel,
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(run.output.tokens, plain.tokens, "{budget}, {length} tokens");
            assert!(run.record.accepted_tokens > 0);
            for (step, (at, proposed)) in proposer.proposed.iter().enumerate() {
                rejected_after.insert((at + step % (proposed.len() + 1)) % 4);
            }
            let what = format!("{budget}, {length} tokens");
            assert_head_saw_only(&truth, &model, &head, &proposer.proposed, &what);
        }
        assert_eq!(rejected_after.len(), 4, "{rejected_after:?}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::rejected_drafts_leave_no_trace_in_the_model_or_its_head");
}

/// SW-7386: `auto` pauses a head that loses. The plain steps of the pause ask for the rows the head
/// needs, which are the residual streams before the final mix, and the head gets them before it drafts
/// again: it then proposes what a head proposes that drafted all along, and the reply is the plain one.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_pause_loses_none_of_the_rows_its_head_needs() {
    let (_guard, device) = proof_device();
    let tokens: Vec<i32> = ids_of(&reference(), "long")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    // In the second reply the steps of the pause outgrow the 1,024 positions they work over.
    let longer = long_tokens(970).into_iter().map(|id| id as i32);
    let longer: Vec<i32> = longer.chain(tokens[..38].iter().copied()).collect();
    let greedy = config(160, SamplingParams::default(), 0);
    for (budget, prompt) in [12, 2048]
        .into_iter()
        .flat_map(|budget| [(budget, &tokens[..38]), (budget, &longer[78..])])
    {
        let what = format!("{budget} tokens attended, prompt of {}", prompt.len());
        let (mut model, head) = with_head(&device, DType::F32, budget);
        model.set_device_positions(true);
        let cancel = CancelFlag::new();
        let (plain, _) =
            generate_step(&model, prompt, &greedy, &cancel, &mut |_| {}, None).unwrap();
        let truth = [prompt, &plain.tokens].concat();
        let mut proposer = Corrected {
            proposer: MtpProposer::new(&head),
            truth: &truth,
            wrong: tokens[37],
            right_from: prompt.len() + 60,
            proposed: Vec::new(),
        };
        // A step over drafts costs 3.5 plain ones: the first ones lose, and the right ones gain.
        let runner = GraphRunner::new(&model);
        let run = timed_run_from(&runner, &mut proposer, prompt, &greedy, 3, 3.5);
        assert_eq!(run.output.tokens, plain.tokens, "{what}");
        assert_eq!(run.record.speculative_demoted_at, None, "{what}");
        let at: Vec<usize> = proposer.proposed.iter().map(|(at, _)| *at).collect();
        assert!(
            at.windows(2)
                .any(|w| w[1] > w[0] + 40 && (prompt.len() < 100 || (w[0]..w[1]).contains(&1_009))),
            "{what}: no pause in {at:?}"
        );
        assert_head_saw_only(&truth, &model, &head, &proposer.proposed, &what);
        if device.is_cuda() {
            // One graph per number of tokens: a step of the pause replays the plain probe's. The one
            // forward too long for a graph is the prompt's.
            let graphs = run.record.cuda_graphs;
            assert_eq!(
                graphs.fallback_reason,
                Some(crate::decode::graph::REASON_SHAPE),
                "{what}"
            );
            assert!(
                (1..=4).contains(&graphs.captured) && graphs.replayed > 48,
                "{what}: {}",
                graphs.describe()
            );
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_pause_loses_none_of_the_rows_its_head_needs");
}

/// The first three tokens of many replies follow the product of the model's own probabilities when
/// `speculate` drafts them for a prompt, a request and the most drafts per step.
fn sampled_drafts_keep_the_distribution(
    model: &Qwen35Model,
    speculate: impl Fn(&[i32], &GenerationConfig, usize) -> Result<SpeculativeRun>,
) {
    // Above the budget, with an end of text four tokens back.
    let prompt: Vec<i32> = ids_of(&reference(), "long")[..42]
        .iter()
        .map(|&id| id as i32)
        .collect();
    let sampling = SamplingParams {
        temperature: 1.0,
        top_k: 3,
        top_p: 1.0,
        ..SamplingParams::default()
    };
    let distribution = |history: &[i32]| {
        let mut cache = StepModel::new_cache(model);
        let step = model.forward_step(&mut cache, StepRequest::last(history));
        let some = shaped_candidates(&step.unwrap().logits, history, &sampling, None).unwrap();
        let p = dense(&some, 256);
        p.into_iter().enumerate().filter(|&(_, p)| p > 0.0)
    };
    let mut cells = HashMap::new();
    let mut p = Vec::new();
    for (a, pa) in distribution(&prompt) {
        let one = [&prompt[..], &[a as i32]].concat();
        for (b, pb) in distribution(&one) {
            let two = [&one[..], &[b as i32]].concat();
            for (c, pc) in distribution(&two) {
                cells.insert([a as i32, b as i32, c as i32], p.len());
                p.push(pa * pb * pc);
            }
        }
    }
    let mut counts = vec![0u64; p.len()];
    let (mut proposed, mut accepted) = (0, 0);
    for seed in 0..3000 {
        let run = speculate(&prompt, &config(4, sampling, seed), 2).unwrap();
        counts[cells[&run.output.tokens[..3]]] += 1;
        proposed += run.record.proposed_tokens;
        accepted += run.record.accepted_tokens;
    }
    let (chi2, critical) = chi_square(&counts, &p);
    println!("{accepted} of {proposed} accepted, chi-square {chi2:.1} (critical {critical:.1})");
    assert!(accepted > 0 && chi2 < critical, "{chi2:.1}");
}

/// Sampled tokens follow the model's own distribution when the head drafts them.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sampled_mtp_drafts_keep_the_target_distribution() {
    let (_guard, device) = proof_device();
    let (model, head) = with_head(&device, DType::F32, 12);
    sampled_drafts_keep_the_distribution(&model, |prompt, config, depth| {
        generate_speculative(
            &model,
            &mut MtpProposer::new(&head),
            SpeculativePrompt::Tokens(prompt),
            config,
            depth,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
    });

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::sampled_mtp_drafts_keep_the_target_distribution");
}

/// Prompts of different lengths decode together as they do alone, in either way to run a batch:
/// three at a time, so that the others join while the first ones are somewhere in their replies.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn requests_join_and_leave_a_batch_unchanged() {
    use crate::decode::continuous::{generate_continuous_qwen35, BatchExactness};
    use crate::decode::{BatchRequest, ContinuousConfig};
    let (_guard, device) = proof_device();
    let tokens: Vec<i32> = ids_of(&reference(), "long")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let more = long_tokens(1_005 - 64).into_iter().map(|id| id as i32);
    let tokens: Vec<i32> = tokens.into_iter().chain(more).collect();
    let sampled = SamplingParams {
        temperature: 0.9,
        top_p: 0.95,
        ..SamplingParams::default()
    };
    for budget in [12, 2048] {
        let (mut model, _) = with_head(&device, DType::F32, budget);
        model.set_device_positions(true);
        // The last one's steps outgrow the 1,024 positions they work over when it runs alone.
        let requests: Vec<BatchRequest> = [1, 9, 64, 38, 12, 39, 3, 50, 1_003, 1_005]
            .into_iter()
            .enumerate()
            .map(|(i, length)| BatchRequest {
                prompt_ids: tokens[..length].to_vec(),
                sampling: if i % 3 == 0 {
                    sampled
                } else {
                    SamplingParams::default()
                },
                seed: Some(i as u64),
                max_new_tokens: 2 + 5 * (i % 4),
                stop_tokens: Vec::new(),
            })
            .collect();
        for exactness in [BatchExactness::Exact, BatchExactness::Throughput] {
            let batch = ContinuousConfig {
                max_batch: 3,
                block_size: 4,
                exactness,
            };
            let cancel = CancelFlag::new();
            let replies =
                generate_continuous_qwen35(&model, &requests, &batch, &cancel, &mut |_, _| {});
            for (request, together) in requests.iter().zip(replies.unwrap()) {
                let (sampling, seed) = (request.sampling, request.seed.unwrap());
                let same = config(request.max_new_tokens, sampling, seed);
                let prompt = &request.prompt_ids;
                let (alone, _) =
                    generate_step(&model, prompt, &same, &cancel, &mut |_| {}, None).unwrap();
                let length = prompt.len();
                assert_eq!(
                    together.tokens, alone.tokens,
                    "{budget}, {exactness:?}, {length}"
                );
            }
        }
    }

    // The second sequence's caller staged its ids, the first one's did not. The second one's are
    // used up all the same, and its next token is read from what it is given.
    let (model, _) = with_head(&device, DType::F32, 12);
    let alone = |next: u32| {
        let mut cache = model.new_cache();
        run(&model, &mut cache, &[5, 6, 7, next], &[3, 1])
            .narrow(1, 3, 1)
            .unwrap()
    };
    let pool = crate::primitives::BlockPool::new(4);
    let mut caches = [0, 1].map(|_| model.new_paged_cache(pool.clone()));
    for cache in &mut caches {
        run(&model, cache, &[5, 6], &[2]);
    }
    caches[1].set_prompt_ids(&[7]);
    let [first, second] = &mut caches;
    let both = Tensor::new(&[[7u32], [7]], &device).unwrap();
    model
        .decode_logits_per_seq(&both, &mut [first, second], &[2, 2])
        .unwrap();
    let next = run(&model, &mut caches[1], &[9], &[1]);
    let expected = alone(9)
        .squeeze(0)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    assert!(gap(&next, &expected) < TOLERANCE);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::requests_join_and_leave_a_batch_unchanged");
}

/// The published config's request price at 2k, 16k and 100k prompt tokens, from the config alone:
/// more than what a request keeps, linear in the context, and far below the memory a card has left
/// beside the weights.
#[test]
fn a_published_request_is_priced_by_what_the_decoder_allocates() {
    let config = std::fs::read_to_string(fixtures().join("config.json")).unwrap();
    let cfg = Qwen35Config::from_json(&serde_json::from_str(&config).unwrap()).unwrap();
    let qwen4 = cfg.qwen4.as_ref().unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    let (slots, inter, hidden) = (
        moe.experts_per_tok,
        moe.moe_intermediate_size as usize,
        cfg.hidden_size as usize,
    );
    // The dense bank on a GPU, where the rows of a decode step may copy their experts.
    let copied =
        crate::primitives::moe::gathered_bytes_per_token(slots, inter, hidden, DType::BF16);
    assert!(copied > 50_000_000);
    let experts = |rows: usize| {
        let grouped = slots * (3 * inter + 2 * hidden) * 2 * rows;
        (grouped as u64).max(copied * rows.min(8) as u64)
    };
    // 30 linear layers, each with the newest state and the one before it: the last 3 rows of the
    // convolution's 8192 channels in bf16, and 32 heads of 128 x 128 in f32.
    let recurrent = 30 * 2 * (3 * 8192 * 2 + 32 * 128 * 128 * 4);
    let parts = |prompt: usize, new: usize, head: bool| {
        let shape = [prompt, prompt + new, 1];
        qwen4::request_bytes(&cfg, qwen4, DType::BF16, shape, recurrent, head, experts).unwrap()
    };
    let price = |prompt: usize, new: usize| parts(prompt, new, false).into_iter().sum::<u64>();
    // A step of 16 tokens, the longest, copies less out of a layer's cache than the price has for a
    // tile of the prompt, which is never in memory at the same time.
    let copied = 16 * qwen4::read_bytes(&cfg, qwen4, DType::BF16, 2_052);
    assert_eq!(copied, 16 * 2_052 * (2 * 2 * 256 * 2 + 32));
    assert!(parts(1, 2_051, false)[1] > copied);
    // K and V of the 10 attention layers: 2 heads of 256 values in bf16.
    let kv = |positions: u64| positions * 10 * 2 * 2 * 256 * 2;

    // However short the prompt, one linear layer's recurrence step runs. A counting allocator saw
    // it hold 4.1 states of 2 MiB for three tokens and 4.4 for 16, beside the logits.
    let logits = 2 * 2 * 4 * cfg.vocab_size as u64;
    for (prompt, states) in [(3, 4.1), (16, 4.4)] {
        let grouped = |rows: usize| (slots * (3 * inter + 2 * hidden) * 2 * rows) as u64;
        let shape = [prompt, prompt + 8, 1];
        let [_, working] =
            qwen4::request_bytes(&cfg, qwen4, DType::BF16, shape, recurrent, false, grouped)
                .unwrap();
        let held = (states * (32 * 128 * 128 * 4) as f64) as u64;
        assert!(working > held + logits, "{prompt}: {working}");
    }

    let gib = |n: u64| n << 30;
    for (prompt, most) in [(2_048, gib(2)), (16_384, gib(3)), (100_000, gib(9))] {
        let priced = price(prompt, 256);
        let kept = kv(prompt as u64 + 256) + recurrent;
        assert!(priced > kept && priced < most, "{prompt}: {priced}");
        // A token of the prompt is never charged the experts it would copy in a decode step.
        assert!(priced < copied * prompt as u64 / 50, "{prompt}: {priced}");
    }
    // The most the replies of acceptance run 47399643783 held over the loaded model, in GiB. Two of
    // them continued a cached prefix.
    for (prompt, held) in [(25_950, 1.77), (26_061, 0.86), (26_229, 1.46)] {
        let priced = price(prompt, 8_192) as f64 / gib(1) as f64;
        println!("{prompt}: priced {priced:.2} GiB, held {held}");
        assert!(priced > held, "{prompt}: {priced}");
    }
    // Linear once a prompt fills whole pieces, up to the rounding of the tie-break buffers.
    let step =
        |from: usize, to: usize| (price(to, 256) - price(from, 256)) as f64 / (to - from) as f64;
    let (near, far) = (step(16_384, 100_000), step(100_000, 1_000_000));
    assert!(
        (far / near - 1.0).abs() < 0.01,
        "{near} and {far} per token"
    );
    // A longer reply is paid for too.
    assert!(price(100_000, 8_192) - price(100_000, 256) >= kv(8_192 - 256));

    // An MTP route adds the head's own K and V and index twice, which the decoder's do not include,
    // and twice the four streams of every prompt row.
    let ([kept, working], [with_head, warming]) =
        (parts(100_000, 256, false), parts(100_000, 256, true));
    let positions = 100_256;
    let index = qwen4::index_bytes(qwen4, &cfg, DType::BF16, positions, 0);
    assert_eq!(with_head - kept, 2 * (kv(positions as u64) / 10 + index));
    assert_eq!(warming - working, 2 * 100_000 * 4 * 2048 * 2);
}
