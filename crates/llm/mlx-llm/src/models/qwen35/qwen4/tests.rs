//! The tiny random checkpoint and its reference outputs come from
//! `crates/llm/testdata/qwen4/generate_tiny_checkpoint.py`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::super::{with_compute_dtype, Qwen35Config, Qwen35Model};
use super::*;
use crate::primitives::input_ids;
use crate::primitives::kv_cache::testing::{host, on_cpu};
use crate::primitives::projection::QuantSpec;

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
            // starts dropping groups, across group boundaries and around the end of text at 37.
            let draft: Vec<i32> = (0..7).map(|i| 200 + i).collect();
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
/// the lookup table, which moves a model this small by 1e-3 at 8 bits and 2e-2 at 4.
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
    for (what, quant, closest) in [
        ("bf16", None, 0.999),
        ("q8", quantized(8), 0.99),
        ("q4", quantized(4), 0.85),
    ] {
        let model = Qwen35Model::build_lazy(&wide, PREFIX, wide_cfg.clone(), quant).unwrap();
        let logits = model
            .forward(&input_ids(&ids), &mut model.new_cache(), 0)
            .unwrap();
        let similarity = cosine(&host(&logits), &expected);
        println!("{what}: {similarity} {:?}", logits.dtype());
        assert!(similarity > closest, "{what}: {similarity}");
        assert_eq!(logits.dtype(), Dtype::Bfloat16);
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
            let projected = index.projection.forward(&x).unwrap();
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
                        &rows(&x),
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
