//! The tiny random checkpoint and its reference outputs come from
//! `crates/llm/testdata/qwen4/generate_tiny_checkpoint.py`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::super::{
    with_compute_dtype, with_unfused_projections, HorizGroup, Mlp, MtpCache, Qwen35Cache,
    Qwen35Config, Qwen35LayerCache, Qwen35Model,
};
use super::*;
use crate::decode::cancel::watch_prefill;
use crate::decode::continuous::{generate_continuous_qwen35, BatchExactness};
use crate::decode::engine::tests::{timed_run_as, TimedHead};
use crate::decode::engine::tree_tests::{chi_square, dense};
use crate::decode::engine::{
    generate_speculative, DraftSampler, Drafts, EngineOptions, Pipelining, Proposal,
    ProposeContext, Proposer, SpeculativePrompt, SpeculativeRun, SpeculativeTarget,
};
use crate::decode::{
    generate, BatchRequest, CancelFlag, ContinuousConfig, GenerationConfig, MtpProposer,
};
use crate::primitives::gated_delta::with_unfused_prep;
use crate::primitives::input_ids;
use crate::primitives::kv_cache::testing::{host, on_cpu};
use crate::primitives::moe::{MoeRouting, SparseMoe, SwiGlu, SwitchLinear};
use crate::primitives::nn::rounding;
use crate::primitives::projection::QuantSpec;
use crate::primitives::sampler::{shaped_candidates, SamplingParams};
use crate::provider::qwen4_tests::snapshot_with_budget;
use core_llm::qwen4::OutputGate;

#[path = "tests/dflash2.rs"]
mod dflash2;

/// Largest logit difference allowed. The reference's own logits move by up to 1.3e-4 when its
/// embeddings change by one unit in the last place.
pub(crate) const TOLERANCE: f32 = 3e-4;
const PREFIX: &str = "model.language_model";

pub(crate) fn testdata() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/qwen4")
}

pub(crate) struct Reference(pub HashMap<String, Array>);

impl Reference {
    pub(crate) fn open() -> Self {
        Self(Array::load_safetensors(testdata().join("tiny_reference.safetensors")).unwrap())
    }

    pub(crate) fn floats(&self, name: &str) -> Vec<f32> {
        host(&self.0[name])
    }

    pub(crate) fn ids(&self, name: &str) -> Vec<i32> {
        let ids = self.0[name].as_dtype(Dtype::Int32).unwrap();
        let ids = crate::primitives::nn::contiguous(&ids).unwrap();
        ids.eval().unwrap();
        ids.as_slice().to_vec()
    }
}

fn tiny_config() -> serde_json::Value {
    let config = std::fs::read_to_string(testdata().join("tiny/config.json")).unwrap();
    serde_json::from_str(&config).unwrap()
}

fn tiny_weights() -> Weights {
    Weights::from_lookup_dir(&testdata().join("tiny")).unwrap()
}

/// The tiny checkpoint in the current compute dtype.
fn build(weights: &Weights, quant: Option<QuantSpec>) -> Qwen35Model {
    let cfg = Qwen35Config::from_json(&tiny_config()).unwrap();
    Qwen35Model::build_lazy(weights, PREFIX, cfg, quant).unwrap()
}

/// The tiny checkpoint in fp32, as the reference ran it.
fn tiny() -> Qwen35Model {
    with_compute_dtype(Dtype::Float32, || build(&tiny_weights(), None))
}

/// [`tiny`] with an attention budget of `budget` tokens instead of 12.
fn tiny_with_budget(budget: usize) -> Qwen35Model {
    let mut config = tiny_config();
    config["text_config"]["indexer_budget"] = budget.into();
    let cfg = Qwen35Config::from_json(&config).unwrap();
    with_compute_dtype(Dtype::Float32, || {
        Qwen35Model::build_lazy(&tiny_weights(), PREFIX, cfg, None).unwrap()
    })
}

/// The tiny checkpoint with zeros added to its experts, which are 16 wide and MLX quantizes groups
/// of 32 or more. It computes the same function.
fn tiny_with_wide_experts() -> (Weights, Qwen35Config) {
    let mut config = tiny_config();
    for field in ["moe_intermediate_size", "shared_expert_intermediate_size"] {
        config["text_config"][field] = 32.into();
    }
    let narrow = tiny_weights();
    let mut tensors = HashMap::new();
    for key in narrow.keys() {
        let value = narrow.require(key).unwrap();
        let pad = |value: &Array, axis: i32| {
            let zeros = zeros_dtype(value.shape(), value.dtype()).unwrap();
            concatenate_axis(&[value, &zeros], axis).unwrap()
        };
        let value = if key.ends_with("experts.gate_up_proj") {
            let halves = split_sections(value, &[16], 1).unwrap();
            concatenate_axis(&[pad(&halves[0], 1), pad(&halves[1], 1)], 1).unwrap()
        } else if key.ends_with("experts.down_proj") {
            pad(value, 2)
        } else if key.ends_with("shared_expert.down_proj.weight") {
            pad(value, 1)
        } else if key.contains(".shared_expert.") {
            pad(value, 0)
        } else {
            value.clone()
        };
        tensors.insert(key.to_string(), value);
    }
    let mut wide = Weights::from_map(tensors);
    wide.lookup_dir = Some(testdata().join("tiny"));
    (wide, Qwen35Config::from_json(&config).unwrap())
}

/// Logits of every token, the sequence running in pieces that end at `ends`.
fn logits_in_pieces(model: &Qwen35Model, ids: &[i32], ends: &[usize]) -> Vec<f32> {
    let mut cache = model.new_cache();
    let (mut logits, mut start) = (Vec::new(), 0);
    for &end in ends.iter().chain([&ids.len()]) {
        let piece = input_ids(&ids[start..end]);
        logits.extend(host(
            &model.forward(&piece, &mut cache, start as i32).unwrap(),
        ));
        start = end;
    }
    logits
}

pub(crate) fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn assert_close(got: &[f32], expected: &[f32], what: &str) {
    let difference = max_difference(got, expected);
    assert!(
        difference <= TOLERANCE,
        "{what}: logits differ by {difference}"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn logits_equal_the_reference_however_the_prompt_is_split() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let reference = Reference::open();
            for (case, full) in [("text", "text.logits"), ("long", "long.logits")] {
                let ids = reference.ids(&format!("{case}.input_ids"));
                let expected = reference.floats(full);
                let check = |ends: &[usize], what: &str| {
                    let got = logits_in_pieces(&model, &ids, ends);
                    assert_close(&got, &expected, &format!("{case} {what}"));
                };
                check(&[], "in one pass");
                for size in 1..=9 {
                    let ends: Vec<usize> = (size..ids.len()).step_by(size).collect();
                    check(&ends, &format!("{size} tokens at a time"));
                }
                for end in 1..ids.len() {
                    check(&[end], &format!("split after {end}"));
                }
            }
            let ids = reference.ids("long.input_ids");
            let ends: Vec<usize> = (1..ids.len()).collect();
            assert_close(
                &logits_in_pieces(&model, &ids, &ends),
                &reference.floats("long.cached_logits"),
                "token by token against the reference's cached logits",
            );
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::logits_equal_the_reference_however_the_prompt_is_split");
    });
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_prompt_longer_than_one_piece_gives_the_logits_of_one_pass() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let long = Reference::open().ids("long.input_ids");
            let ids: Vec<i32> = long
                .iter()
                .cycle()
                .take(PREFILL_TOKENS as usize + 37)
                .copied()
                .collect();
            let (prompt, next) = ids.split_at(ids.len() - 1);
            let mut pieces = model.new_cache();
            let first = model
                .decode_logits(&input_ids(prompt), &mut pieces, 0)
                .unwrap();
            let mut whole = model.new_cache();
            let all = model.forward(&input_ids(prompt), &mut whole, 0).unwrap();
            let all = host(&all);
            assert_close(&host(&first), &all[all.len() - 256..], "after the prompt");

            let offset = prompt.len() as i32;
            let step = |cache| {
                host(
                    &model
                        .decode_logits(&input_ids(next), cache, offset)
                        .unwrap(),
                )
            };
            assert_close(&step(&mut pieces), &step(&mut whole), "one token on");
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_prompt_longer_than_one_piece_gives_the_logits_of_one_pass");
    });
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_rejected_draft_leaves_no_trace() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let reference = Reference::open();
            let ids = reference.ids("long.input_ids");
            let expected = reference.floats("long.logits");
            // Drafts that differ from the prompt in every token, before and after the sparse attention
            // starts dropping groups, across group boundaries and around the end of text at 37. The
            // first rejected token is an end of text, which starts the n-grams after it over.
            let draft: Vec<i32> = (0..7).map(|i| 200 + i).collect();
            let end_of_text = ids[37];
            for start in [9usize, 14, 21, 35, 40] {
                for kept in 0..=draft.len() {
                    let mut cache = model.new_cache();
                    model
                        .forward(&input_ids(&ids[..start]), &mut cache, 0)
                        .unwrap();
                    let saved = cache.clone();
                    cache.arm_checkpoints(draft.len() as i32);
                    let mut trial = ids[start..start + kept].to_vec();
                    trial.extend(&draft[kept..]);
                    if let Some(rejected) = trial.get_mut(kept) {
                        *rejected = end_of_text;
                    }
                    model
                        .forward(&input_ids(&trial), &mut cache, start as i32)
                        .unwrap();
                    let at = start + kept;
                    cache.truncate(at as i32).unwrap();
                    for (cache, from) in [(&mut cache, at), (&mut saved.clone(), start)] {
                        let rest = model
                            .forward(&input_ids(&ids[from..]), cache, from as i32)
                            .unwrap();
                        let what =
                            format!("{kept} of a draft kept at {start}, continued from {from}");
                        assert_close(&host(&rest), &expected[from * 256..], &what);
                    }
                }
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_rejected_draft_leaves_no_trace");
    });
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn one_tensor_per_expert_loads_as_the_fused_bank_does() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            // What Transformers writes when it saves a model it did not load from the fused form.
            let fused = tiny_weights();
            let mut tensors = HashMap::new();
            for key in fused.keys() {
                let value = fused.require(key).unwrap();
                let Some((stem, bank)) = key.split_once(".experts.") else {
                    tensors.insert(key.to_string(), value.clone());
                    continue;
                };
                for expert in 0..value.shape()[0] {
                    let one = value.try_index((expert, .., ..)).unwrap();
                    let half = one.shape()[0] / 2;
                    let parts = match bank {
                        "gate_up_proj" => vec![
                            ("gate_proj", one.try_index((..half, ..)).unwrap()),
                            ("up_proj", one.try_index((half.., ..)).unwrap()),
                        ],
                        _ => vec![("down_proj", one)],
                    };
                    for (name, part) in parts {
                        tensors.insert(format!("{stem}.experts.{expert}.{name}.weight"), part);
                    }
                }
            }
            let mut split = Weights::from_map(tensors);
            split.lookup_dir = Some(testdata().join("tiny"));
            let reference = Reference::open();
            let ids = reference.ids("long.input_ids");
            assert_close(
                &logits_in_pieces(&build(&split, None), &ids, &[]),
                &reference.floats("long.logits"),
                "one tensor per expert",
            );
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::one_tensor_per_expert_loads_as_the_fused_bank_does");
    });
}

/// On the GPU, because MLX multiplies by a chosen expert in bf16 there only. An fp32 product of two
/// or more rows is off by 1e-3 of its largest value on an M5, so whole pieces are held to what the
/// most sensitive tokens make of that. One token at a time the products are exact, and a wrongly
/// chosen group (0.07 and more) shows. The quantized loads also round the embedding, the head and
/// the lookup table: an M5 measured 0.9997 for 8 bits and 0.9086 for 4.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_runs_every_precision_the_loader_offers() {
    let reference = Reference::open();
    let (ids, expected) = (
        reference.ids("long.input_ids"),
        reference.floats("long.logits"),
    );
    with_compute_dtype(Dtype::Float32, || {
        let model = build(&tiny_weights(), None);
        for (size, limit) in [(1, 5e-3), (7, 0.2), (ids.len(), 0.2)] {
            let ends: Vec<usize> = (size..ids.len()).step_by(size).collect();
            let logits = logits_in_pieces(&model, &ids, &ends);
            let difference = max_difference(&logits, &expected);
            println!("fp32, {size} tokens at a time: {difference}");
            assert!(difference < limit, "{size} tokens: {difference}");
        }
    });

    let (ids, expected) = (
        reference.ids("text.input_ids"),
        reference.floats("text.logits"),
    );
    let (wide, wide_cfg) = tiny_with_wide_experts();
    let quantized = |bits| {
        Some(QuantSpec {
            group_size: 32,
            bits,
            ..QuantSpec::q8()
        })
    };
    // Every similarity is printed before the first one is judged.
    let measured = [
        ("bf16", None, 0.999),
        ("q8", quantized(8), 0.999),
        ("q4", quantized(4), 0.9),
    ]
    .map(|(what, quant, closest)| {
        let model = Qwen35Model::build_lazy(&wide, PREFIX, wide_cfg.clone(), quant).unwrap();
        let logits = model
            .forward(&input_ids(&ids), &mut model.new_cache(), 0)
            .unwrap();
        let similarity = cosine(&host(&logits), &expected);
        println!(
            "{what}: similarity {similarity}, limit {closest}, {:?}",
            logits.dtype()
        );
        (what, similarity, closest, logits.dtype())
    });
    for (what, similarity, closest, dtype) in measured {
        assert!(similarity > closest, "{what}: {similarity}");
        assert_eq!(dtype, Dtype::Bfloat16);
    }
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::metal_runs_every_precision_the_loader_offers");
}

/// Pseudorandom whole numbers from `-most` to `most`.
fn whole_numbers(seed: u32, most: u32, shape: &[i32]) -> Array {
    let mut state = seed;
    let values: Vec<f32> = (0..shape.iter().product())
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 12) % (2 * most + 1)) as f32 - most as f32
        })
        .collect();
    Array::from_slice(&values, shape)
}

/// Values from -2 to 2 in steps of 1/64, some of them equal.
fn varied(seed: u32, shape: &[i32], dtype: Dtype) -> Array {
    divide(whole_numbers(seed, 128, shape), Array::from_f32(64.0))
        .unwrap()
        .as_dtype(dtype)
        .unwrap()
}

const MOE_WIDTH: i32 = 64;

/// A block of `experts`, of which a token takes `chosen`, as a checkpoint with a fused bank has it.
fn tiny_moe(experts: i32, chosen: usize, dtype: Dtype) -> SparseMoe {
    let (width, inner) = (MOE_WIDTH, 32);
    let scaled = |seed, shape: &[i32]| {
        let scale = Array::from_f32(1.0 / (shape[shape.len() - 1] as f32).sqrt());
        let weight = multiply(varied(seed, shape, Dtype::Float32), scale).unwrap();
        weight.as_dtype(dtype).unwrap()
    };
    let linear =
        |seed, rows, columns| Projection::load(scaled(seed, &[rows, columns]), None).unwrap();
    let bank = |seed, rows, columns| {
        SwitchLinear::load(varied(seed, &[experts, rows, columns], dtype), None).unwrap()
    };
    SparseMoe::fused(
        varied(5, &[experts, width], dtype),
        bank(6, 2 * inner, width),
        bank(7, width, inner),
        SwiGlu {
            gate: linear(8, inner, width),
            up: linear(9, inner, width),
            down: linear(10, width, inner),
        },
        Some(varied(11, &[1, width], dtype)),
        MoeRouting {
            experts_per_tok: chosen,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        },
    )
    .unwrap()
}

/// `PrecisionProfile::{Native, SenseNovaFrozenHf, Qwen4}` dispatch through `decode_kernels`
/// while `MossFrozenHf` keeps its unfused op-by-op reference path, and `MLX_LLM_GDN_KERNEL=0` /
/// off-GPU streams fall back cleanly without running any Metal kernel. Nothing is evaluated here.
#[test]
fn decode_kernels_dispatch_matches_precision_profiles_and_switch_fallback() {
    let asked = |what: &str, f: &dyn Fn() -> Result<()>| {
        let before = decode_kernels::testing::asked();
        f().unwrap_or_else(|e| panic!("{what}: {e}"));
        decode_kernels::testing::asked() - before
    };
    let qwen4 = PrecisionProfile::Qwen4 {
        gate: OutputGate::Sigmoid,
    };
    assert!(PrecisionProfile::Native.uses_decode_kernels());
    assert!(PrecisionProfile::SenseNovaFrozenHf.uses_decode_kernels());
    assert!(qwen4.uses_decode_kernels());
    assert!(!PrecisionProfile::MossFrozenHf.uses_decode_kernels());

    let runs_before = decode_kernels::testing::runs();
    on_cpu(|| {
        let dtype = Dtype::Bfloat16;
        let x = varied(1, &[1, 3, 4, 32], dtype);
        let weight = varied(2, &[32], dtype);
        let weight_f32 = varied(2, &[32], Dtype::Float32);
        let linear = Projection::load(varied(3, &[8, 32], dtype), None).unwrap();
        let (taps, past) = (varied(4, &[32, 4], dtype), varied(5, &[1, 3, 32], dtype));
        let tokens = varied(6, &[1, 3, 32], dtype);
        let fused_mlp = Mlp {
            gate_up: HorizGroup::from_parts([
                Projection::load(varied(14, &[64, 32], dtype), None).unwrap(),
                Projection::load(varied(15, &[64, 32], dtype), None).unwrap(),
            ])
            .unwrap(),
            down: Projection::load(varied(16, &[32, 64], dtype), None).unwrap(),
        };
        let separate_mlp = with_unfused_projections(|| Mlp {
            gate_up: HorizGroup::from_parts([
                Projection::load(varied(14, &[64, 32], dtype), None).unwrap(),
                Projection::load(varied(15, &[64, 32], dtype), None).unwrap(),
            ])
            .unwrap(),
            down: Projection::load(varied(16, &[32, 64], dtype), None).unwrap(),
        });

        for precision in [
            PrecisionProfile::Native,
            PrecisionProfile::MossFrozenHf,
            PrecisionProfile::SenseNovaFrozenHf,
            qwen4,
        ] {
            let norm_w = if precision == PrecisionProfile::Native {
                &weight
            } else {
                &weight_f32
            };
            let fused = precision.uses_decode_kernels();
            let norm_kernels = usize::from(fused && precision != PrecisionProfile::Native);
            type KernelAskCase<'a> = (&'a str, usize, &'a dyn Fn() -> Result<()>);
            let parts: [KernelAskCase<'_>; 6] = [
                ("norm", norm_kernels, &|| {
                    precision.norm(&x, norm_w, 1e-6).map(drop)
                }),
                ("gated norm", usize::from(fused), &|| {
                    precision.gated_norm(&x, &weight, &x, 1e-6).map(drop)
                }),
                ("projection", usize::from(fused), &|| {
                    precision.project(&linear, &tokens).map(drop)
                }),
                ("convolution", usize::from(fused), &|| {
                    precision.convolve(&tokens, &taps, &past).map(drop)
                }),
                (
                    "dense mlp (fused gate_up)",
                    if fused { 3 } else { 0 },
                    &|| fused_mlp.forward(&tokens, precision).map(drop),
                ),
                (
                    "dense mlp (separate gate/up)",
                    if fused { 4 } else { 0 },
                    &|| separate_mlp.forward(&tokens, precision).map(drop),
                ),
            ];
            for (what, expected, part) in parts {
                assert_eq!(asked(what, part), expected, "{precision:?}: {what}");
            }
        }

        let x_moe = varied(7, &[1, 3, MOE_WIDTH], dtype);
        let other = tiny_moe(8, 2, dtype);
        assert_eq!(asked("experts", &|| other.forward(&x_moe).map(drop)), 0);
        let qwen4_moe = tiny_moe(8, 2, dtype).for_qwen4();
        // Routing, two SwiGLUs, joining, and five projections. The bank's SwiGLU asks twice where the
        // kernel does not run.
        assert_eq!(
            asked("experts", &|| qwen4_moe.forward(&x_moe).map(drop)),
            10
        );

        // With `MLX_LLM_GDN_KERNEL=0`, fallback engages even on a GPU stream: zero kernels run.
        crate::switches::GDN_KERNEL.scoped(false, || {
            mlx_rs::with_new_default_stream(mlx_rs::Stream::gpu(), || {
                let runs = decode_kernels::testing::runs();
                for precision in [
                    PrecisionProfile::Native,
                    PrecisionProfile::SenseNovaFrozenHf,
                    qwen4,
                ] {
                    let norm_w = if precision == PrecisionProfile::Native {
                        &weight
                    } else {
                        &weight_f32
                    };
                    let _ = precision.norm(&x, norm_w, 1e-6).unwrap();
                    let _ = precision.gated_norm(&x, &weight, &x, 1e-6).unwrap();
                    let _ = precision.project(&linear, &tokens).unwrap();
                    let _ = precision.convolve(&tokens, &taps, &past).unwrap();
                    let _ = fused_mlp.forward(&tokens, precision).unwrap();
                }
                assert_eq!(
                    decode_kernels::testing::runs() - runs,
                    0,
                    "MLX_LLM_GDN_KERNEL=0 must fall back without launching any fused kernel"
                );
            });
        });
    });
    assert_eq!(
        decode_kernels::testing::runs() - runs_before,
        0,
        "CPU-only dispatch test must launch zero Metal kernels"
    );
}

/// Sequences and tokens of each: a decode step, verify steps, a batch of either, and a prompt, whose
/// tokens are too many for the kernels that only take a few.
const FORWARDS: [(i32, i32); 6] = [(1, 1), (1, 3), (1, 8), (1, 64), (2, 1), (2, 5)];

/// Each kernel of `decode_kernels` against the operations it replaces, on the GPU and from the same
/// inputs: at the published widths, and at widths and expert counts that no SIMD group divides.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_fused_kernels_compute_what_the_operations_do() {
    const HIDDEN: i32 = 2048;
    const STREAMS: i32 = 4;
    let precision = PrecisionProfile::Qwen4 {
        gate: OutputGate::Sigmoid,
    };
    let linear = |seed, rows: i32, columns: i32, dtype| {
        let scale = Array::from_f32(1.0 / (columns as f32).sqrt());
        let weight = multiply(varied(seed, &[rows, columns], Dtype::Float32), scale).unwrap();
        Projection::load(weight.as_dtype(dtype).unwrap(), None).unwrap()
    };
    // Runs `f` with the kernels, `kernels` of them, and without.
    let compare_with_limit =
        |what: String, dtype, kernels, bf16_limit: f32, f: &dyn Fn() -> Result<Vec<Array>>| {
            let before = decode_kernels::testing::runs();
            let fused: Vec<_> = f().unwrap().iter().map(host).collect();
            assert_eq!(
                decode_kernels::testing::runs() - before,
                kernels,
                "{what}: kernels"
            );
            let plain = with_unfused_prep(|| f().unwrap().iter().map(host).collect::<Vec<_>>());
            for (at, (fused, plain)) in fused.iter().zip(&plain).enumerate() {
                let largest = plain.iter().fold(0f32, |most, v| most.max(v.abs()));
                let difference = max_difference(fused, plain) / largest;
                println!("{what}, output {at}, {dtype:?}: {difference:e}");
                let limit = if dtype == Dtype::Float32 {
                    1e-5
                } else {
                    bf16_limit
                };
                assert!(largest > 0.0 && difference < limit, "{what}: {difference}");
            }
        };
    let compare = |what: String, dtype, kernels, f: &dyn Fn() -> Result<Vec<Array>>| {
        compare_with_limit(what, dtype, kernels, 8e-3, f);
    };
    mlx_rs::with_new_default_stream(mlx_rs::Stream::gpu(), || {
        for dtype in [Dtype::Bfloat16, Dtype::Float32] {
            let mixer = StreamMixer {
                streams: STREAMS,
                norm: add(
                    varied(1, &[STREAMS * HIDDEN], Dtype::Float32),
                    Array::from_f32(3.0),
                )
                .unwrap(),
                down: linear(2, 256, STREAMS * HIDDEN, dtype),
                up: linear(3, STREAMS * HIDDEN, 256, dtype),
                inject: Some(linear(4, STREAMS, STREAMS * HIDDEN, dtype)),
            };
            let moes = [(256, 8), (60, 4)].map(|(experts, chosen)| {
                let moe = tiny_moe(experts, chosen, dtype).for_qwen4();
                (experts, moe)
            });
            // The layer's dense projections at their published widths, and one that ends in an
            // unfinished run of columns.
            for (columns, width) in [(4, 8192), (256, 8192), (8192, 256), (2048, 512), (258, 64)] {
                let projection = linear(12, columns, width, dtype);
                for s in [1, 2, 3, 4, 8, 9] {
                    let x = varied(13, &[1, s, width], dtype);
                    let what = format!("{columns} of {width}, {s} rows");
                    let kernels = usize::from((2..=8).contains(&s));
                    compare(what, dtype, kernels, &|| {
                        Ok(vec![
                            projection.forward_with_dense(&x, decode_kernels::linear)?
                        ])
                    });
                }
            }
            for (b, s) in FORWARDS {
                let rows = b * s;
                let forward = format!("{b} of {s}");
                // Each dense projection of a few rows is a kernel too.
                let few = (2..=8).contains(&rows);
                let dense = |projections| if few { projections } else { 0 };
                let x = varied(20, &[b, s, STREAMS * HIDDEN], dtype);
                let normed = varied(21, &[b, s, STREAMS * HIDDEN], dtype);
                let output = varied(22, &[b, s, HIDDEN], dtype);
                compare(
                    format!("streams read, {forward}"),
                    dtype,
                    3 + dense(2),
                    &|| mixer.read(&x, 1e-6).map(|(input, flat)| vec![input, flat]),
                );
                compare(
                    format!("streams written, {forward}"),
                    dtype,
                    1 + dense(1),
                    &|| Ok(vec![mixer.write(&x, &normed, &output)?]),
                );

                for width in [128, 100] {
                    let (heads, gate) = (
                        varied(23, &[b, s, 32, width], Dtype::Float32),
                        varied(24, &[b, s, 32, width], dtype),
                    );
                    let norm = varied(25, &[width], dtype);
                    for profile in [precision, PrecisionProfile::SenseNovaFrozenHf] {
                        let what = format!("norm of {width}, {forward}, {profile:?}");
                        compare(what, dtype, 1, &|| {
                            let weight = norm.as_dtype(Dtype::Float32)?;
                            Ok(vec![profile.norm(&gate, &weight, 1e-6)?])
                        });
                    }
                    for profile in [
                        PrecisionProfile::Native,
                        PrecisionProfile::SenseNovaFrozenHf,
                        PrecisionProfile::Qwen4 {
                            gate: OutputGate::Sigmoid,
                        },
                        PrecisionProfile::Qwen4 {
                            gate: OutputGate::Silu,
                        },
                    ] {
                        let what = format!("gated norm of {width}, {forward}, {profile:?}");
                        // `Native` keeps `GDN_RMS_NORM_GATED_SOURCE`'s f32 sigmoid (matching
                        // `gated_delta::tests` 2e-2 bf16 tolerance vs unfused bf16 `silu`).
                        let bf16_limit = if profile == PrecisionProfile::Native {
                            2e-2
                        } else {
                            8e-3
                        };
                        compare_with_limit(what, dtype, 1, bf16_limit, &|| {
                            Ok(vec![profile.gated_norm(&heads, &norm, &gate, 1e-6)?])
                        });
                    }
                }

                let (weight, past) = (
                    varied(26, &[8192, 4], dtype),
                    varied(27, &[b, 3, 8192], dtype),
                );
                let tokens = varied(28, &[b, s, 8192], dtype);
                let kernels = usize::from(b == 1 && s <= 16);
                for profile in [
                    PrecisionProfile::Native,
                    PrecisionProfile::SenseNovaFrozenHf,
                    precision,
                ] {
                    compare(
                        format!("convolution, {forward}, {profile:?}"),
                        dtype,
                        kernels,
                        &|| Ok(vec![profile.convolve(&tokens, &weight, &past)?.0]),
                    );
                }

                let mlp_in = varied(30, &[b, s, MOE_WIDTH], dtype);
                let fused_mlp = Mlp {
                    gate_up: HorizGroup::from_parts([
                        linear(31, 128, MOE_WIDTH, dtype),
                        linear(32, 128, MOE_WIDTH, dtype),
                    ])
                    .unwrap(),
                    down: linear(33, MOE_WIDTH, 128, dtype),
                };
                let separate_mlp = with_unfused_projections(|| Mlp {
                    gate_up: HorizGroup::from_parts([
                        linear(31, 128, MOE_WIDTH, dtype),
                        linear(32, 128, MOE_WIDTH, dtype),
                    ])
                    .unwrap(),
                    down: linear(33, MOE_WIDTH, 128, dtype),
                });
                for profile in [
                    PrecisionProfile::Native,
                    PrecisionProfile::SenseNovaFrozenHf,
                ] {
                    compare(
                        format!("dense mlp fused, {forward}, {profile:?}"),
                        dtype,
                        1 + dense(2),
                        &|| Ok(vec![fused_mlp.forward(&mlp_in, profile)?]),
                    );
                    compare(
                        format!("dense mlp separate, {forward}, {profile:?}"),
                        dtype,
                        1 + dense(3),
                        &|| Ok(vec![separate_mlp.forward(&mlp_in, profile)?]),
                    );
                }

                for (experts, moe) in &moes {
                    let x = varied(29, &[b, s, MOE_WIDTH], dtype);
                    let what = format!("{experts} experts, {forward}");
                    compare(what, dtype, 4 + dense(5), &|| Ok(vec![moe.forward(&x)?]));
                    // The same experts in the same order, the first of equals first.
                    let flat = x.reshape(&[rows, MOE_WIDTH]).unwrap();
                    let chosen = || -> Vec<f32> { host(&moe.route(&flat).unwrap().0) };
                    assert_eq!(chosen(), with_unfused_prep(chosen));
                    let tied = zeros_dtype(&[rows, MOE_WIDTH], dtype).unwrap();
                    let chosen = || -> Vec<f32> { host(&moe.route(&tied).unwrap().0) };
                    assert_eq!(chosen(), with_unfused_prep(chosen));
                }
            }
        }
        // Every sigmoid and SiLU is computed in f32 and rounded once. What the kernels do besides is
        // exact here: they multiply by one or two and add zero.
        let x = rounding::inputs();
        let n = x.shape()[1];
        let ones = |shape: &[i32]| mlx_rs::ops::ones_dtype(shape, x.dtype()).unwrap();
        let zeros = |shape: &[i32], dtype| zeros_dtype(shape, dtype).unwrap();
        let rounded_once = |what: &str, got: Result<Option<Array>>, exact: fn(f64) -> f64| {
            let furthest = rounding::steps(&got.unwrap().unwrap(), &x, exact);
            println!("{what}: {furthest} bf16 steps");
            assert!(furthest < 0.51, "{what}: {furthest} steps");
        };
        let sigmoid: fn(f64) -> f64 = rounding::sigmoid;
        let silu: fn(f64) -> f64 = |x| x * rounding::sigmoid(x);
        let row = ones(&[1, n]);
        let pairs = concatenate_axis(&[&x, &row], 1).unwrap();
        rounded_once(
            "silu_times",
            decode_kernels::silu_times(&x, Some(&row)),
            silu,
        );
        rounded_once(
            "silu_times, joined",
            decode_kernels::silu_times(&pairs, None),
            silu,
        );
        rounded_once("divided_silu", decode_kernels::divided_silu(&x, 1), silu);
        rounded_once(
            "mix_streams",
            decode_kernels::mix_streams(&x, &row, 1),
            sigmoid,
        );
        let column = x.reshape(&[n, 1]).unwrap();
        rounded_once(
            "write_streams",
            decode_kernels::write_streams(&zeros(&[n, 1], x.dtype()), &ones(&[n, 1]), &column),
            |x| 2.0 * rounding::sigmoid(x),
        );
        rounded_once(
            "join_experts",
            decode_kernels::join_experts(
                &zeros(&[n, 1, 1], x.dtype()),
                &zeros(&[n, 1], Dtype::Float32),
                &ones(&[n, 1]),
                &column,
            ),
            sigmoid,
        );
        for (is_silu, exact) in [(false, sigmoid), (true, silu)] {
            rounded_once(
                "rms_norm_gated_f32",
                decode_kernels::rms_norm_gated_f32(&row, &ones(&[n]), &x, 0.0, is_silu),
                exact,
            );
        }
        crate::model_inference_device::record_model_inference_device();
    });
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::metal_fused_kernels_compute_what_the_operations_do");
}

/// Tiny synthetic `Qwen35Model` end-to-end equivalence proof for `PrecisionProfile::Native`
/// (Qwen3.8-27B / MiniMax-H3-Image-PE) and `PrecisionProfile::SenseNovaFrozenHf` (SenseNova-Loop)
/// on an MLX GPU stream: prefill (`s=4`), plain decode (`s=1`), and multi-token verify (`s=3`)
/// with `GDN_KERNEL` enabled vs `MLX_LLM_GDN_KERNEL=0` fallback must match within bf16 tolerance.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn metal_native_and_sensenova_decode_match_unfused() {
    let cfg = Qwen35Config::from_json(&super::super::tests::cfg_json()).unwrap();
    let weights = super::super::tests::synthetic_weights(&cfg);
    mlx_rs::with_new_default_stream(mlx_rs::Stream::gpu(), || {
        for profile in [
            PrecisionProfile::Native,
            PrecisionProfile::SenseNovaFrozenHf,
        ] {
            let model = Qwen35Model::from_weights_layout(
                &weights,
                PREFIX,
                cfg.clone(),
                None,
                None,
                true,
                profile,
            )
            .unwrap();
            let steps: [(&str, &[i32], i32); 3] = [
                ("prefill", &[1, 7, 3, 12], 0),
                ("decode", &[5], 4),
                ("verify", &[9, 2, 11], 5),
            ];
            let run_sequence = |enabled: bool| -> Vec<(&'static str, Vec<f32>, usize)> {
                crate::switches::GDN_KERNEL.scoped(enabled, || {
                    let mut cache = model.new_cache();
                    steps
                        .iter()
                        .map(|&(label, ids, offset)| {
                            let before = decode_kernels::testing::runs();
                            let logits =
                                model.forward(&input_ids(ids), &mut cache, offset).unwrap();
                            let values = host(&logits);
                            (label, values, decode_kernels::testing::runs() - before)
                        })
                        .collect()
                })
            };
            let fused = run_sequence(true);
            let eager = run_sequence(false);
            for ((label, fused_logits, fused_runs), (_, eager_logits, eager_runs)) in
                fused.iter().zip(&eager)
            {
                assert!(
                    *fused_runs > 0,
                    "{profile:?}/{label}: expected fused decode_kernels to run on GPU stream"
                );
                assert_eq!(
                    *eager_runs, 0,
                    "{profile:?}/{label}: MLX_LLM_GDN_KERNEL=0 must run zero fused kernels"
                );
                let largest = eager_logits.iter().fold(0f32, |most, v| most.max(v.abs()));
                let diff = max_difference(fused_logits, eager_logits);
                let rel = if largest > 0.0 { diff / largest } else { diff };
                println!("{profile:?}/{label}: runs={fused_runs}, max_abs={diff:e}, rel={rel:e}");
                assert!(
                    largest > 0.0 && rel < 2e-2,
                    "{profile:?}/{label}: max_abs={diff:e}, rel={rel:e} exceeds bf16 tolerance"
                );
            }
        }
        crate::model_inference_device::record_model_inference_device();
    });
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::metal_native_and_sensenova_decode_match_unfused");
}

const HEADS: i32 = 2;
const HEAD_DIM: i32 = 4;

/// An index with the published group size and budget over a four-wide input.
fn published_index() -> (SparseIndex, SparseAttention) {
    let config = std::fs::read_to_string(testdata().join("config.json")).unwrap();
    let config = serde_json::from_str(&config).unwrap();
    let cfg = Qwen4Moe::from_config(&config).unwrap().unwrap();
    let sparse = cfg.sparse_attention;
    let index = SparseIndex {
        projection: Projection::load(
            whole_numbers(1, 2, &[(HEADS + 1) * HEAD_DIM, HEAD_DIM]),
            None,
        )
        .unwrap(),
        query_norm: Array::from_slice(&[1f32; HEAD_DIM as usize], &[HEAD_DIM]),
        key_norm: Array::from_slice(&[1f32; HEAD_DIM as usize], &[HEAD_DIM]),
        heads: HEADS,
        head_dim: HEAD_DIM,
        group: sparse.group_size as i32,
        budget: sparse.budget_groups() as i32,
        eps: 1e-6,
        precision: PrecisionProfile::Qwen4 {
            gate: cfg.output_gate,
        },
    };
    (index, sparse)
}

/// Contexts far longer than the tiny checkpoint's: each query gets the best groups, the earliest of
/// equals, at counts on both sides of every size a sort or buffer is cut at. The scores are small
/// whole numbers, so they are exact and most of them are tied.
#[test]
fn the_best_groups_are_selected_at_any_context_length() {
    let (index, _) = published_index();
    assert_eq!(index.budget, 512);
    let budget = index.budget as usize;
    let check = || {
        for count in [
            513, 1024, 8191, 8192, 8193, 32_767, 32_768, 32_769, 65_535, 65_536, 65_537,
        ] {
            let keys = whole_numbers(count as u32, 2, &[1, count, HEAD_DIM]);
            let host_keys = host(&keys);
            for (queries, tail) in [(1, 0), (1, 3), (SPARSE_TILE as i32, 0), (3, 1)] {
                // As `attend` groups them: one group apart, the last having seen `count` groups.
                if count - queries < index.budget {
                    continue;
                }
                let rows: Vec<i32> = (0..queries).map(|query| query * index.group).collect();
                let offset = (count - queries + 1) * index.group + tail - 1;
                let s = rows[rows.len() - 1] + 1;
                let query = whole_numbers(7, 2, &[1, s, HEADS, HEAD_DIM]);
                let host_query = host(&query);
                let selected = index.select(&query, &keys, &rows, offset, tail).unwrap();
                let width = budget * index.group as usize + tail as usize;
                assert_eq!(selected.shape(), [queries, width as i32]);

                let selected = host(&selected);
                for (at, &row) in rows.iter().enumerate() {
                    let complete = (offset + row + 1) / index.group;
                    let heads = &host_query[(row * HEADS * HEAD_DIM) as usize..];
                    let score = |group: i32| -> f32 {
                        let key = &host_keys[(group * HEAD_DIM) as usize..][..HEAD_DIM as usize];
                        heads[..(HEADS * HEAD_DIM) as usize]
                            .chunks(HEAD_DIM as usize)
                            .map(|head| head.iter().zip(key).map(|(a, b)| a * b).sum::<f32>())
                            .map(|product| product.max(0.0))
                            .sum()
                    };
                    let scores: Vec<f32> = (0..complete).map(score).collect();
                    let mut best: Vec<i32> = (0..complete).collect();
                    best.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
                    let expected: Vec<f32> = best[..budget]
                        .iter()
                        .flat_map(|group| (0..index.group).map(move |i| group * index.group + i))
                        .chain(complete * index.group..complete * index.group + tail)
                        .map(|position| position as f32)
                        .collect();
                    assert!(
                        selected[at * width..(at + 1) * width] == expected,
                        "{count} groups, query {at} of {queries}, {tail} tokens unfinished"
                    );
                }
            }
        }
    };
    check();
    on_cpu(check);
}

/// The index holds the same keys however its tokens arrive: single tokens that complete no group,
/// pieces that end with one, and pieces that end where its buffer does.
#[test]
fn the_index_does_not_depend_on_how_its_tokens_arrive() {
    let (index, sparse) = published_index();
    let group = index.group;
    let total = (2 * GROUP_BLOCK + 3) * group + 2;
    let keys = whole_numbers(3, 2, &[1, total, HEAD_DIM]);
    let angles = whole_numbers(4, 2, &[1, total, HEAD_DIM]);
    let (cos, sin) = (angles.cos().unwrap(), angles.sin().unwrap());
    let extend = |state: &mut IndexState, start: i32, end: i32| {
        let piece = |x: &Array| x.try_index((.., start..end, ..)).unwrap();
        let (keys, cos, sin) = (piece(&keys), piece(&cos), piece(&sin));
        index.extend(&keys, &cos, &sin, state).unwrap();
        assert_eq!(state.groups.len, end / group);
        assert_eq!(state.tail.end(), end);
        // Only the unfinished group's tokens are kept.
        assert_eq!(state.tail.start, end / group * group);
    };
    let live = |state: &IndexState| {
        let keys = state.groups.keys.as_ref().unwrap();
        host(&keys.try_index((.., ..state.groups.len, ..)).unwrap())
    };

    let mut whole = IndexState::new(sparse);
    extend(&mut whole, 0, total);
    let block = GROUP_BLOCK * group;
    let single = 2 * group;
    let ends: [Vec<i32>; 3] = [
        // No complete group, one that ends a piece, then nothing but unfinished tokens.
        vec![1, group - 1, group, group + 1, 2 * group, total],
        (1..=single)
            .chain([block - 1, block, block + 1, total])
            .collect(),
        vec![block, 2 * block, 2 * block + group, total - 1, total],
    ];
    for ends in ends {
        let mut state = IndexState::new(sparse);
        let mut start = 0;
        for &end in &ends {
            extend(&mut state, start, end);
            start = end;
        }
        let difference = max_difference(&live(&state), &live(&whole));
        assert!(difference < 1e-5, "{ends:?}: {difference}");
    }
}

/// A piece of a long sequence attends as its tokens do one at a time, also where a token completes
/// the group that passes a size a sort is cut at.
#[test]
fn long_sparse_attention_does_not_depend_on_the_piece_size() {
    let (index, sparse) = published_index();
    // On the CPU: Metal's products depend on how many rows are multiplied together, by enough to
    // choose between groups that score almost the same.
    on_cpu(|| {
        for groups in [513, 8192, 65_536] {
            let start = groups * index.group - 2;
            let s = 2 * index.group + 1;
            let total = start + s;
            let x = whole_numbers(5, 1000, &[1, total, HEAD_DIM]);
            let ones = Array::from_slice(&[1f32], &[1, 1, 1]);
            let cos = mlx_rs::ops::broadcast_to(&ones, &[1, total, HEAD_DIM]).unwrap();
            let sin = zeros_dtype(&[1, total, HEAD_DIM], Dtype::Float32).unwrap();
            let heads = |seed| whole_numbers(seed, 2, &[1, 2, total, HEAD_DIM]);
            let (queries, keys, values) = (heads(8), heads(9), heads(10));

            // The index as the earlier tokens left it.
            let mut before = IndexState::new(sparse);
            let projected = index.project(&x).unwrap();
            let index_keys = projected.try_index((.., .., HEADS * HEAD_DIM..)).unwrap();
            let earlier = |x: &Array| x.try_index((.., ..start, ..)).unwrap();
            index
                .extend(
                    &earlier(&index_keys),
                    &earlier(&cos),
                    &earlier(&sin),
                    &mut before,
                )
                .unwrap();

            let attend = |state: &mut IndexState, from: i32, to: i32| {
                let rows = |x: &Array| x.try_index((.., from..to, ..)).unwrap();
                let past = |x: &Array| x.try_index((.., .., ..to, ..)).unwrap();
                let out = index
                    .attend(
                        &rows(&projected),
                        &queries.try_index((.., .., from..to, ..)).unwrap(),
                        &past(&keys),
                        &past(&values),
                        (&rows(&cos), &rows(&sin)),
                        0.5,
                        state,
                    )
                    .unwrap();
                host(&out.transpose_axes(&[0, 2, 1, 3]).unwrap())
            };
            let piece = attend(&mut before.clone(), start, total);
            let mut state = before;
            let single: Vec<f32> = (start..total)
                .flat_map(|at| attend(&mut state, at, at + 1))
                .collect();
            let difference = max_difference(&piece, &single);
            println!("{groups} groups: {difference}");
            assert!(difference < 1e-4, "{groups} groups: {difference}");
        }
    });
}

/// How many queries of a sparse attention layer gathered their keys and values without being
/// evaluated yet, and the most at once, on this thread.
pub(super) mod held {
    use std::cell::Cell;

    thread_local! {
        static NOW: Cell<usize> = const { Cell::new(0) };
        static MOST: Cell<usize> = const { Cell::new(0) };
    }

    pub(in super::super) fn add(queries: usize) {
        NOW.set(NOW.get() + queries);
        MOST.set(MOST.get().max(NOW.get()));
    }

    pub(in super::super) fn evaluated() {
        NOW.set(0);
    }

    /// The most held while `f` ran.
    pub(super) fn most(f: impl FnOnce()) -> usize {
        NOW.set(0);
        MOST.set(0);
        f();
        MOST.get()
    }
}

/// A prompt's queries are evaluated before more than 128 of them hold their keys and values, which is
/// what admission charges a request for. A verify step's are not evaluated apart from the step.
#[test]
fn sparse_attention_holds_few_unevaluated_queries() {
    let (index, sparse) = published_index();
    let held = |sparse_queries: i32| {
        let s = (index.budget + 1) * index.group - 1 + sparse_queries;
        let projected = whole_numbers(5, 4, &[1, s, (HEADS + 1) * HEAD_DIM]);
        let heads = |seed| whole_numbers(seed, 2, &[1, 2, s, HEAD_DIM]);
        let (queries, keys, values) = (heads(8), heads(9), heads(10));
        let rotary = whole_numbers(11, 2, &[1, s, HEAD_DIM]);
        held::most(|| {
            index
                .attend(
                    &projected,
                    &queries,
                    &keys,
                    &values,
                    (&rotary, &rotary),
                    0.5,
                    &mut IndexState::new(sparse),
                )
                .unwrap();
        })
    };
    on_cpu(|| {
        assert_eq!(held(0), 0);
        assert_eq!(held(4), 4);
        for queries in [128, 129, 150, 600] {
            let most = held(queries);
            assert!((97..=128).contains(&most), "{queries} queries: {most}");
        }
    });
}

/// The head's logits for `next`, the tokens from position `at` on, after the target's `rows`.
fn head_logits(
    model: &Qwen35Model,
    cache: &mut MtpCache,
    next: &[i32],
    rows: &Array,
    at: i32,
) -> (Array, Array) {
    let embeds = model.embed_input_ids(&input_ids(next)).unwrap();
    let positions: Vec<i32> = (at..at + next.len() as i32).collect();
    let (streams, normalized) = model
        .mtp_hidden_from_embeds(&embeds, rows, cache, [&positions, &positions, &positions])
        .unwrap();
    let logits = model.language_head().unwrap().forward(&normalized).unwrap();
    (streams, logits)
}

fn rows(x: &Array, range: Range<i32>) -> Array {
    x.try_index((.., range, ..)).unwrap()
}

/// The head gets the streams before the final mix and the next token. It has its own cache and
/// index, whose first row is the token at position 1.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_mtp_head_matches_the_reference_however_its_rows_arrive() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let reference = Reference::open();
            let ids = reference.ids("long.input_ids");
            let next = &ids[1..];
            let expected = reference.floats("long.mtp_logits");
            let (streams, logits) = model
                .hidden_and_logits(&input_ids(&ids), &mut model.new_cache(), 0)
                .unwrap();
            // The streams are up to four times as large as the logits.
            let difference = max_difference(&host(&streams), &reference.floats("long.streams.7"));
            assert!(difference <= 4.0 * TOLERANCE, "streams: {difference}");
            assert_close(&host(&logits), &reference.floats("long.logits"), "target");

            let divisions: [&[usize]; 4] = [&[63], &[1; 63], &[2, 11, 25, 1, 24], &[35, 28]];
            for sizes in divisions {
                let mut cache = model.new_mtp_cache().unwrap();
                let (mut got, mut at) = (Vec::new(), 0);
                for &n in sizes {
                    let piece = rows(&streams, at as i32..(at + n) as i32);
                    let next = &next[at..at + n];
                    got.extend(host(
                        &head_logits(&model, &mut cache, next, &piece, at as i32 + 1).1,
                    ));
                    at += n;
                }
                println!("head in {sizes:?}: {}", max_difference(&got, &expected));
                assert_close(&got, &expected, &format!("head in {sizes:?}"));
            }

            // A second draft continues the streams the head's own layer left, as one more row of
            // the same sequence, below and above the budget and at every place in a group. The copy
            // of the cache taken before it is as it was.
            for at in [5usize, 14, 15, 16, 17, 40, 62] {
                let warm = rows(&streams, 0..at as i32);
                let mut cache = model.new_mtp_cache().unwrap();
                head_logits(&model, &mut cache, &next[..at], &warm, 1);
                let row = rows(&streams, at as i32..at as i32 + 1);
                let position = at as i32 + 1;
                let (first, _) = head_logits(&model, &mut cache, &next[at..at + 1], &row, position);
                let mut kept = cache.clone();
                let (_, second) = head_logits(&model, &mut cache, &[9], &first, position + 1);
                let (_, again) = head_logits(&model, &mut kept, &[9], &first, position + 1);

                let all = concatenate_axis(&[&warm, &row, &first], 1).unwrap();
                let tokens = [&next[..at + 1], &[9]].concat();
                let mut whole = model.new_mtp_cache().unwrap();
                let (_, whole) = head_logits(&model, &mut whole, &tokens, &all, 1);
                let expected = host(&rows(&whole, at as i32 + 1..at as i32 + 2));
                for draft in [second, again] {
                    assert_close(&host(&draft), &expected, &format!("second draft at {at}"));
                }
            }

            // A warm-up longer than one piece leaves the state of one pass.
            let long: Vec<i32> = ids.iter().cycle().take(2 * 2048 + 21).copied().collect();
            let (streams, _) = model
                .hidden_and_logits(&input_ids(&long), &mut model.new_cache(), 0)
                .unwrap();
            let n = long.len() as i32 - 2;
            let embeds = model
                .embed_input_ids(&input_ids(&long[1..=n as usize]))
                .unwrap();
            let positions: Vec<i32> = (1..=n).collect();
            let positions = [&positions[..], &positions, &positions];
            let warm = rows(&streams, 0..n);
            let (mut pieces, mut whole) = (
                model.new_mtp_cache().unwrap(),
                model.new_mtp_cache().unwrap(),
            );
            model
                .mtp_warm_from_embeds(&embeds, &warm, &mut pieces, positions)
                .unwrap();
            model
                .mtp_hidden_from_embeds(&embeds, &warm, &mut whole, positions)
                .unwrap();
            let last = rows(&streams, n..n + 1);
            let token = &long[n as usize + 1..];
            let [pieces, whole] = [&mut pieces, &mut whole]
                .map(|cache| host(&head_logits(&model, cache, token, &last, n + 1).1));
            assert_close(&pieces, &whole, "after a warm-up in pieces");
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::the_mtp_head_matches_the_reference_however_its_rows_arrive");
    });
}

/// Bytes of what Qwen4 adds to the cache.
fn state_bytes_held(cache: &Qwen35Cache) -> u64 {
    let indexes = cache.layers.iter().map(|layer| match layer {
        Qwen35LayerCache::Attn(a) => a.index.as_ref().unwrap().bytes(),
        Qwen35LayerCache::Delta(_) => 0,
    });
    (indexes.sum::<usize>() + cache.streams.as_ref().unwrap().bytes()) as u64
}

/// A copy of the cache at any position, taken where it is or inside the prefill that passed it,
/// continues as the whole run does: at every place in a group, below and above the budget, inside
/// and at the ends of the pieces a long prompt runs in. Its state costs no more than its price, and
/// the copies taken inside the prompt are gone after the first step of the reply.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_restored_prefix_continues_as_the_whole_prompt_does() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let reference = Reference::open();
            let ids = reference.ids("long.input_ids");
            let expected = reference.floats("long.logits");
            let run = |cache: &mut Qwen35Cache, ids: &[i32], at: usize| {
                host(&model.forward(&input_ids(ids), cache, at as i32).unwrap())
            };
            let assert_priced = |cache: &Qwen35Cache, tokens: usize| {
                let held = state_bytes_held(cache);
                let priced = model.config().qwen4_state_bytes(4, tokens, 0, false);
                let priced = priced.unwrap();
                assert!(held <= priced, "{tokens}: {held}, {priced}");
                (held, priced)
            };
            let inside: Vec<i32> = (1..64).collect();
            let mut whole = model.new_cache();
            whole.capture_boundaries(&inside);
            assert_close(&run(&mut whole, &ids, 0), &expected, "with captures");
            for at in 1..64 {
                let mut stopped = model.new_cache();
                run(&mut stopped, &ids[..at], 0);
                assert_priced(&stopped, at);
                for mut cache in [stopped, whole.at_boundary(at as i32).unwrap()] {
                    assert_eq!(cache.offset(), at as i32);
                    // A draft rejected right after the copy returns to it.
                    cache.arm_checkpoints(3);
                    run(&mut cache, &[7, 7, 7], at);
                    cache.truncate(at as i32).unwrap();
                    let rest = run(&mut cache, &ids[at..], at);
                    assert_close(&rest, &expected[at * 256..], &format!("resumed at {at}"));
                }
            }

            let piece = PREFILL_TOKENS as usize;
            let length = 2 * piece + 133;
            let ids: Vec<i32> = (0..length as i32).map(|i| (i * i + 7 * i) % 249).collect();
            let places = [1, 1000, piece - 1, piece, piece + 2, 2 * piece, length - 5];
            let mut whole = model.new_cache();
            whole.capture_boundaries(&places.map(|at| at as i32));
            let logits = |cache: &mut Qwen35Cache, at: usize| {
                host(
                    &model
                        .decode_logits(&input_ids(&ids[at..]), cache, at as i32)
                        .unwrap(),
                )
            };
            let expected = logits(&mut whole, 0);
            let (held, priced) = assert_priced(&whole, length);
            assert!(priced < 2 * held, "{held}, {priced}");
            for at in places {
                let mut cache = whole.at_boundary(at as i32).unwrap();
                let got = logits(&mut cache, at);
                assert_close(&got, &expected, &format!("resumed at {at} of {length}"));
            }
            // The first step of the reply lets go of them.
            let captures = |cache: &Qwen35Cache| {
                let layers = cache.layers.iter().map(|layer| match layer {
                    Qwen35LayerCache::Attn(a) => a.index.as_ref().unwrap().tail.copied.len(),
                    Qwen35LayerCache::Delta(c) => c.captured_arrays().count(),
                });
                let lookups = &cache.streams.as_ref().unwrap().lookups;
                let lookups = lookups.iter().map(|lookup| lookup.rows.copied.len());
                layers.chain(lookups).collect::<Vec<usize>>()
            };
            assert!(captures(&whole).iter().all(|&held| held >= places.len()));
            model
                .decode_logits(&input_ids(&[5]), &mut whole, length as i32)
                .unwrap();
            assert!(captures(&whole).iter().all(|&held| held == 0));
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_restored_prefix_continues_as_the_whole_prompt_does");
    });
}

fn config(max_new_tokens: usize, sampling: SamplingParams, seed: u64) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        sampling,
        seed: Some(seed),
        stop_tokens: Vec::new(),
    }
}

fn speculate<T: SpeculativeTarget>(
    model: &T,
    proposer: &mut dyn Proposer<T>,
    prompt: &[i32],
    config: &GenerationConfig,
    drafts: usize,
) -> SpeculativeRun {
    generate_speculative(
        model,
        proposer,
        SpeculativePrompt::Tokens(prompt),
        config,
        drafts,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions::default(),
    )
    .unwrap()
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

impl<T: SpeculativeTarget, P: Proposer<T>> Proposer<T> for Corrected<'_, P> {
    fn kind(&self) -> core_llm::ProposerKind {
        self.proposer.kind()
    }
    fn wants_hidden(&self) -> bool {
        true
    }
    fn warm(&mut self, model: &T, prompt: &[i32], hidden: Option<&Array>) -> Result<Option<Array>> {
        self.proposer.warm(model, prompt, hidden)
    }
    fn propose(
        &mut self,
        model: &T,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        let ids = match self.proposer.propose(model, ctx, sampler)?.drafts {
            Drafts::Host(ids) => ids,
            Drafts::Device(ids) => {
                let ids = crate::primitives::nn::contiguous(&ids)?;
                ids.eval()?;
                ids.as_slice().to_vec()
            }
        };
        let at = ctx.history.len();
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
        self.proposed.push((at, ids));
        Ok(Proposal {
            drafts: Drafts::Host(drafts),
            dists: Vec::new(),
            device_draft_logits: Vec::new(),
        })
    }
    fn commit(
        &mut self,
        model: &T,
        cur: i32,
        accepted: &[i32],
        kept: Option<&Array>,
        at: i32,
    ) -> Result<()> {
        self.proposer.commit(model, cur, accepted, kept, at)
    }
    fn catch_up(&mut self, model: &T, tokens: &[i32], rows: Option<&Array>, at: i32) -> Result<()> {
        self.proposer.catch_up(model, tokens, rows, at)
    }
}

/// What the head proposed at each of `proposed` is what a head proposes that saw nothing but the
/// tokens of `truth` before it.
fn assert_head_saw_only(
    truth: &[i32],
    model: &Qwen35Model,
    proposed: &[(usize, Vec<i32>)],
    what: &str,
) {
    // `truth[..at]` is committed, and its last token is the first that is fed. The target's rows for
    // all of it but that one warm the head.
    let (streams, _) = model
        .hidden_and_logits(&input_ids(truth), &mut model.new_cache(), 0)
        .unwrap();
    for (at, proposed) in proposed {
        let mut cache = model.new_mtp_cache().unwrap();
        let seen = rows(&streams, 0..*at as i32 - 1);
        let (hidden, logits) = head_logits(model, &mut cache, &truth[1..*at], &seen, 1);
        let last = |x: &Array| rows(x, *at as i32 - 2..*at as i32 - 1);
        let (mut hidden, mut logits) = (last(&hidden), last(&logits));
        for (depth, &draft) in proposed.iter().enumerate() {
            let scores = host(&logits);
            let best = scores.iter().copied().fold(f32::MIN, f32::max);
            assert!(
                scores[draft as usize] > best - 2.0 * TOLERANCE,
                "{what}: draft {depth} at {at}"
            );
            let next = (at + depth) as i32;
            (hidden, logits) = head_logits(model, &mut cache, &[draft], &hidden, next);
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
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let ids = Reference::open().ids("long.input_ids");
            let end_of_text = ids[37];
            for budget in [12, 2048] {
                let model = tiny_with_budget(budget);
                let mut rejected_after = std::collections::BTreeSet::new();
                for length in [1, 9, 10, 11, 12, 36, 37, 38, 39, 40, 64] {
                    let prompt = &ids[..length];
                    let greedy = config(24, SamplingParams::default(), 0);
                    let plain = generate(&model, prompt, &greedy, &CancelFlag::new(), &mut |_| {});
                    let plain = plain.unwrap().tokens;
                    let what = format!("budget {budget}, {length} tokens");
                    let run = speculate(&model, &mut MtpProposer::new(), prompt, &greedy, 3);
                    assert_eq!(run.output.tokens, plain, "{what}");

                    let truth = [prompt, &plain].concat();
                    let mut proposer = Corrected {
                        proposer: MtpProposer::new(),
                        truth: &truth,
                        wrong: end_of_text,
                        right_from: usize::MAX,
                        proposed: Vec::new(),
                    };
                    let run = speculate(&model, &mut proposer, prompt, &greedy, 3);
                    assert_eq!(run.output.tokens, plain, "{what}");
                    assert!(run.stats.accepted > 0 && run.stats.direct_rollbacks > 0);
                    assert_eq!(run.stats.replays, 0);

                    for (step, (at, proposed)) in proposer.proposed.iter().enumerate() {
                        rejected_after.insert((at + step % (proposed.len() + 1)) % 4);
                    }
                    assert_head_saw_only(&truth, &model, &proposer.proposed, &what);
                }
                assert_eq!(rejected_after.len(), 4, "{rejected_after:?}");
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::rejected_drafts_leave_no_trace_in_the_model_or_its_head");
    });
}

/// SW-7386: `auto` pauses a head that loses. The plain steps of the pause, pipelined or not, ask for
/// the rows the head needs, which are the residual streams before the final mix, and the head gets
/// them before it drafts again: it then proposes what a head proposes that drafted all along, and the
/// reply is the plain one.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_pause_loses_none_of_the_rows_its_head_needs() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let ids = Reference::open().ids("long.input_ids");
            let prompt = &ids[..38];
            let greedy = config(160, SamplingParams::default(), 0);
            for budget in [12, 2048] {
                let model = tiny_with_budget(budget);
                let plain = generate(&model, prompt, &greedy, &CancelFlag::new(), &mut |_| {});
                let plain = plain.unwrap().tokens;
                let truth = [prompt, &plain].concat();
                for pipelining in [Pipelining::Auto, Pipelining::Off] {
                    let what = format!("budget {budget}, {pipelining:?}");
                    let mut proposer = TimedHead(Corrected {
                        proposer: MtpProposer::new(),
                        truth: &truth,
                        wrong: ids[37],
                        right_from: prompt.len() + 60,
                        proposed: Vec::new(),
                    });
                    // A step over drafts costs 3.5 plain ones: the first ones lose, and the right
                    // ones gain.
                    let auto = core_llm::Speculative::Auto;
                    let run = timed_run_as(
                        auto,
                        &model,
                        &mut proposer,
                        prompt,
                        &greedy,
                        3,
                        3.5,
                        pipelining,
                    );
                    assert_eq!(run.output.tokens, plain, "{what}");
                    assert_eq!(run.report.speculative_demoted_at, None, "{what}");
                    let pipelined = run.stats.pipelined;
                    assert_eq!(pipelined > 40, pipelining == Pipelining::Auto, "{what}");
                    let proposed = &proposer.0.proposed;
                    let at: Vec<usize> = proposed.iter().map(|(at, _)| *at).collect();
                    assert!(
                        at.windows(2).any(|w| w[1] > w[0] + 40),
                        "{what}: no pause in {at:?}"
                    );
                    assert_head_saw_only(&truth, &model, proposed, &what);
                }
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_pause_loses_none_of_the_rows_its_head_needs");
    });
}

/// The first three tokens of many replies follow the product of the model's own probabilities when
/// `speculate` drafts them for a prompt, a request and the most drafts per step.
fn sampled_drafts_keep_the_distribution(
    model: &Qwen35Model,
    speculate: impl Fn(&[i32], &GenerationConfig, usize) -> SpeculativeRun,
) {
    // Above the budget, with an end of text four tokens back.
    let prompt = &Reference::open().ids("long.input_ids")[..42];
    let sampling = SamplingParams {
        temperature: 1.0,
        top_k: 3,
        top_p: 1.0,
        ..SamplingParams::default()
    };
    let distribution = |history: &[i32]| {
        let logits = model.decode_logits(&input_ids(history), &mut model.new_cache(), 0);
        let some = shaped_candidates(&logits.unwrap(), history, &sampling, None).unwrap();
        let p = dense(&some, 256);
        p.into_iter().enumerate().filter(|&(_, p)| p > 0.0)
    };
    let mut cells = HashMap::new();
    let mut p = Vec::new();
    for (a, pa) in distribution(prompt) {
        let one = [prompt, &[a as i32]].concat();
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
    for seed in 0..500 {
        let run = speculate(prompt, &config(4, sampling, seed), 2);
        counts[cells[&run.output.tokens[..3]]] += 1;
        proposed += run.stats.proposed;
        accepted += run.stats.accepted;
    }
    let (chi2, critical) = chi_square(&counts, &p);
    println!("{accepted} of {proposed} accepted, chi-square {chi2:.1} < {critical:.1}");
    assert!(accepted > 0 && chi2 < critical, "{chi2:.1}");
}

/// Sampled tokens follow the model's own distribution when the head drafts them.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sampled_mtp_drafts_keep_the_target_distribution() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            // The random head's drafts are nearly all rejected, and the other's often accepted.
            let agreeing = snapshot_with_budget(12, true);
            for weights in [
                tiny_weights(),
                Weights::from_lookup_dir(agreeing.path()).unwrap(),
            ] {
                let model = build(&weights, None);
                sampled_drafts_keep_the_distribution(&model, |prompt, config, drafts| {
                    speculate(&model, &mut MtpProposer::new(), prompt, config, drafts)
                });
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::sampled_mtp_drafts_keep_the_target_distribution");
    });
}

/// Prompts of different lengths decode together as they do alone, in either way to run a batch:
/// three at a time, so that the others join while the first ones are somewhere in their replies.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn requests_join_and_leave_a_batch_unchanged() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let ids = Reference::open().ids("long.input_ids");
            for budget in [12, 2048] {
                let model = tiny_with_budget(budget);
                let requests: Vec<BatchRequest> = [1, 9, 64, 38, 12, 39, 3, 50]
                    .into_iter()
                    .enumerate()
                    .map(|(i, length)| BatchRequest {
                        prompt_ids: ids[..length].to_vec(),
                        sampling: SamplingParams::default(),
                        seed: Some(0),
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
                    let replies = generate_continuous_qwen35(
                        &model,
                        &requests,
                        &batch,
                        &cancel,
                        &mut |_, _| {},
                    );
                    for (request, together) in requests.iter().zip(replies.unwrap()) {
                        let greedy = config(request.max_new_tokens, SamplingParams::default(), 0);
                        let prompt = &request.prompt_ids;
                        let alone = generate(&model, prompt, &greedy, &cancel, &mut |_| {});
                        assert_eq!(
                            together.tokens,
                            alone.unwrap().tokens,
                            "{budget}, {exactness:?}, {}",
                            prompt.len()
                        );
                    }
                }
            }
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::requests_join_and_leave_a_batch_unchanged");
    });
}

/// What a piece of a prompt freed is back with the system before the next one runs, in the decoder,
/// in the decoder whose rows a block draft reads, and in the head.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_piece_of_a_prompt_leaves_no_freed_buffers() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let length = 2 * PREFILL_TOKENS + 1;
            let ids = input_ids(&(0..length).map(|i| i % 249).collect::<Vec<_>>());
            let (rows, _) = model
                .prefill_hidden_and_last_logits(&ids, &mut model.new_cache(), 0)
                .unwrap();
            let embeds = model.embed_input_ids(&ids).unwrap();
            rows.eval().unwrap();
            embeds.eval().unwrap();
            let positions: Vec<i32> = (0..length).collect();

            // Cancelled, each stops between its first two pieces.
            let cancel = CancelFlag::new();
            cancel.cancel();
            let _cancel = watch_prefill(&cancel);
            let freed = |prefill: &mut dyn FnMut() -> Result<Array>| {
                mlx_rs::memory::clear_cache();
                let result = prefill();
                assert!(matches!(result, Err(Error::Canceled)), "{result:?}");
                mlx_rs::memory::get_cache_memory()
            };
            let mut cache = model.new_cache();
            let decoder = freed(&mut || model.decode_logits(&ids, &mut cache, 0));
            let mut cache = model.new_cache();
            let tapped = freed(&mut || {
                let (rows, _) =
                    model.forward_tapped(&ids, &mut cache, 0, &[0, 1], Some(64), false)?;
                Ok(rows)
            });
            let mut head = model.new_mtp_cache().unwrap();
            let warmed = freed(&mut || {
                model.mtp_warm_from_embeds(&embeds, &rows, &mut head, [positions.as_slice(); 3])
            });
            // The whole prompt's own embeddings and rotary tables, which the call drops.
            let inputs = embeds.nbytes() + 2 * length as usize * 8 * 4;
            println!("decoder {decoder}, tapped {tapped}, head {warmed}, inputs {inputs}");
            assert!(decoder <= 2 * inputs, "{decoder} bytes held");
            assert!(tapped <= 2 * inputs, "{tapped} bytes held");
            assert!(warmed <= 2 * inputs, "{warmed} bytes held");
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_piece_of_a_prompt_leaves_no_freed_buffers");
    });
}

/// A cancelled request stops between two pieces of its prompt, in the decoder and in the head.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_cancelled_prompt_stops_after_the_piece_it_is_in() {
    on_cpu(|| {
        with_compute_dtype(Dtype::Float32, || {
            let model = tiny();
            let length = 2 * PREFILL_TOKENS + 1;
            let ids = input_ids(&(0..length).map(|i| i % 249).collect::<Vec<_>>());
            let cancel = CancelFlag::new();
            cancel.cancel();
            let stopped = {
                let _cancel = watch_prefill(&cancel);
                let mut cache = model.new_cache();
                let result = model.decode_logits(&ids, &mut cache, 0);
                assert!(matches!(result, Err(Error::Canceled)), "{result:?}");
                cache.offset()
            };
            assert_eq!(stopped, PREFILL_TOKENS);

            // Nothing watches any more.
            let mut cache = model.new_cache();
            let (rows, _) = model
                .prefill_hidden_and_last_logits(&ids, &mut cache, 0)
                .unwrap();
            assert_eq!(cache.offset(), length);
            let _cancel = watch_prefill(&cancel);
            let embeds = model.embed_input_ids(&ids).unwrap();
            let positions: Vec<i32> = (0..length).collect();
            let mut head = model.new_mtp_cache().unwrap();
            let result =
                model.mtp_warm_from_embeds(&embeds, &rows, &mut head, [positions.as_slice(); 3]);
            assert!(matches!(result, Err(Error::Canceled)), "{result:?}");
            assert_eq!(head.steps, PREFILL_TOKENS as usize);
        });
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::qwen4::tests::a_cancelled_prompt_stops_after_the_piece_it_is_in");
    });
}
