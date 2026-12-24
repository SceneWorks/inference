//! Timing diagnosis of the MLX Q8 target and its draft. It accepts nothing: it reports raw wall
//! times, the share of each phase, and whether every variant kept the product's logits.
use super::super::record::speed as record;
use super::*;
use crate::decode::{BlockDraftHost, LogitsScope, SpeculativeTarget, TappedCausalLm};
use crate::models::BlockDraftContext;
use crate::primitives::kv_cache::ContiguousKvCache;
use crate::primitives::nn::input_ids;
use crate::primitives::projection::Projection;
use mlx_layers::exec_policy::{materialize, materialize_all};
use mlx_layers::proof_timing::{self, After, Arm, Report, PRODUCT};
use mlx_layers::QuantizedLinear;
use mlx_rs::ops::indexing::TryIndexOp;
use record::{BLOCKS, LONG, ROWS, SAMPLES, SERVED, STEPS};

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-speed-cv-v1";

/// The timing arm behind a name of the record.
fn arm(name: &str) -> Arm {
    let (after, keep_tables, split) = match name {
        "product" => return PRODUCT,
        "kept_tables" => (After::Wait, true, false),
        "submit" => (After::Submit, false, false),
        "submit_kept_tables" => (After::Submit, true, false),
        "lazy_kept_tables" => (After::Nothing, true, false),
        "split" => (PRODUCT.after, PRODUCT.keep_tables, true),
        _ => panic!("unknown timing arm {name}"),
    };
    Arm {
        after,
        keep_tables,
        split,
    }
}

fn ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap()
}

fn timed(mut f: impl FnMut() -> Array) -> Vec<u64> {
    (0..SAMPLES + 2)
        .map(|_| {
            let start = Instant::now();
            materialize(&f()).unwrap();
            ns(start)
        })
        .skip(2)
        .collect()
}

fn report(report: &Report) -> Value {
    let phases = report.phases.iter();
    record::report(
        report.waits,
        phases.map(|(name, p)| (*name, [p.calls, p.rows, p.ns])),
    )
}

/// One MLP matrix of each kind, made here: a product's time does not depend on its weights.
fn matrices() -> Vec<Value> {
    let (wide, hidden) = (3 * g::HIDDEN_SIZE as i32, g::HIDDEN_SIZE as i32);
    let ones = |shape: &[i32], dtype| {
        let a = mlx_rs::ops::ones_dtype(shape, dtype).unwrap();
        let a = crate::primitives::contiguous(&a).unwrap();
        materialize(&a).unwrap();
        a
    };
    let group = mlx_layers::glimmer_q8::GROUP_SIZE;
    let table = || ones(&[wide, hidden / group], Dtype::Bfloat16);
    let packed = QuantizedLinear {
        weight: ones(&[wide, hidden / 4], Dtype::Uint32),
        scales: table(),
        biases: table(),
        group_size: group,
        bits: 8,
        bias: None,
    };
    let dense = Projection::Dense {
        weight: ones(&[hidden, wide], Dtype::Bfloat16),
        bias: None,
    };
    let tiny = ones(&[1], Dtype::Float32);
    let widened = || {
        let wide = |a: &Array| a.as_dtype(Dtype::Float32).unwrap();
        mlx_rs::ops::concatenate_axis(&[wide(&packed.scales), wide(&packed.biases)], 0).unwrap()
    };
    let mut out = vec![
        record::measurement("empty_wait", 1, &timed(|| tiny.square().unwrap())),
        record::measurement("widen_tables", 1, &timed(widened)),
    ];
    for rows in BLOCKS {
        let x = ones(&[1, rows, hidden], Dtype::Bfloat16);
        let y = ones(&[1, rows, wide], Dtype::Bfloat16);
        let product = || mlx_layers::glimmer_q8::decoder_affine(&packed, &x).unwrap();
        let rowwise =
            |by_row| mlx_layers::glimmer_q8::decoder_projection(&dense, &y, by_row).unwrap();
        for name in record::PRODUCTS {
            let ns = match name {
                "packed_product" => timed(product),
                "packed_kept_tables" => proof_timing::run(arm("kept_tables"), || timed(product)).0,
                // MLX's own multi-row kernel reads the weights once for a block. Its rounding
                // differs.
                "packed_mlx_block" => timed(|| packed.forward(&x).unwrap()),
                "dense_by_row" => timed(|| rowwise(true)),
                "dense_block" => timed(|| rowwise(false)),
                _ => panic!("unknown matrix product {name}"),
            };
            out.push(record::measurement(name, rows, &ns));
        }
    }
    proof_timing::clear_tables();
    mlx_rs::memory::clear_cache();
    out
}

/// A prompt's KV and target rows, computed in the pieces serving uses.
fn prefill(target: &TappedCausalLm<'_>, ids: &[i32]) -> (ContiguousKvCache, Array, i32) {
    let mut cache = target.new_cache();
    let mut hidden = Vec::new();
    let mut last = None;
    for piece in glimmer::prefill_pieces(true, 0, ids.len()) {
        let x = input_ids(&ids[piece.clone()]);
        let y = target
            .forward(&mut cache, &x, piece.start as i32, LogitsScope::Last, true)
            .unwrap();
        hidden.push(y.hidden.unwrap());
        materialize_all([&y.logits, hidden.last().unwrap()]).unwrap();
        last = Some(y.logits);
    }
    let hidden = mlx_rs::ops::concatenate_axis(&hidden.iter().collect::<Vec<_>>(), 1).unwrap();
    materialize(&hidden).unwrap();
    let next = crate::primitives::sampler::argmax_rows_device(&last.unwrap()).unwrap()[0];
    (cache, hidden, next)
}

/// `STEPS` forwards of `rows` tokens each. Returns each forward's time and every row's logits.
fn steps(
    target: &TappedCausalLm<'_>,
    seed: &ContiguousKvCache,
    ids: &[i32],
    rows: i32,
) -> (Vec<u64>, Vec<Vec<f32>>) {
    let mut cache = seed.clone();
    let scope = if rows == 1 {
        LogitsScope::Last
    } else {
        LogitsScope::All
    };
    let (mut times, mut logits) = (Vec::new(), Vec::new());
    for ids in ids.chunks_exact(rows as usize).take(STEPS + 1) {
        let position = cache.offset();
        let x = input_ids(ids);
        let start = Instant::now();
        let y = target
            .forward(&mut cache, &x, position, scope, true)
            .unwrap();
        materialize_all([&y.logits, y.hidden.as_ref().unwrap()]).unwrap();
        times.push(ns(start));
        let values = to_f32_host(&y.logits).unwrap();
        logits.extend(values.chunks_exact(g::VOCAB_SIZE).map(<[f32]>::to_vec));
    }
    assert_eq!(times.len(), STEPS + 1);
    times.remove(0);
    (times, logits)
}

fn prompt_times(
    target: &TappedCausalLm<'_>,
    name: &str,
    ids: &[i32],
    arms: &[&str],
) -> (Value, ContiguousKvCache, Array, Vec<i32>) {
    let mut prefills = Vec::new();
    let mut seed = None;
    for name in arms {
        let start = Instant::now();
        let (out, seen) = proof_timing::run(arm(name), || prefill(target, ids));
        prefills.push(record::prefill(name, ns(start), report(&seen)));
        if seed.is_none() {
            seed = Some(out);
        }
        mlx_rs::memory::clear_cache();
    }
    let (cache, hidden, first) = seed.unwrap();
    // The product's own greedy tokens, one at a time. Stops do not matter here.
    let need = (STEPS + 1) * ROWS[ROWS.len() - 1] as usize;
    let mut tokens = vec![first];
    let mut expected = Vec::new();
    let mut live = cache.clone();
    while expected.len() < need {
        let x = input_ids(&tokens[expected.len()..]);
        let position = live.offset();
        let y = target
            .forward(&mut live, &x, position, LogitsScope::Last, true)
            .unwrap();
        tokens.push(crate::primitives::sampler::argmax_rows_device(&y.logits).unwrap()[0]);
        expected.push(to_f32_host(&y.logits).unwrap());
    }
    drop(live);
    let mut measured = Vec::new();
    // Two passes in opposite order, so that a drifting clock speed cannot favour one arm.
    for pass in 0..2 {
        let mut order = arms.to_vec();
        if pass == 1 {
            order.reverse();
        }
        for name in order {
            for rows in ROWS {
                let ((times, logits), seen) =
                    proof_timing::run(arm(name), || steps(target, &cache, &tokens, rows));
                let equal = logits
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.iter().zip(*b).all(|(a, b)| a.to_bits() == b.to_bits()))
                    .count();
                measured.push(record::step(
                    (name, pass, rows),
                    &times,
                    [logits.len(), equal],
                    report(&seen),
                ));
            }
        }
    }
    (
        record::prompt(name, ids.len(), prefills, measured),
        cache,
        hidden,
        tokens,
    )
}

/// The draft's own work for one proposal, each part evaluated by itself.
fn draft_times(
    target: &TappedCausalLm<'_>,
    draft: &BlockDraft,
    cache: &ContiguousKvCache,
    hidden: &Array,
    tokens: &[i32],
) -> Vec<Value> {
    let evaluate = |ctx: &BlockDraftContext| materialize_all(ctx.arrays()).unwrap();
    let base = cache.offset();
    let start = base - hidden.shape()[1];
    let begin = Instant::now();
    let mut ctx = draft.new_context(start);
    draft.append_context(&mut ctx, hidden).unwrap();
    evaluate(&ctx);
    let mut out = vec![record::measurement(
        "prompt_context",
        hidden.shape()[1],
        &[ns(begin)],
    )];
    for rows in ROWS {
        let taps = hidden.try_index((.., ..rows, ..)).unwrap();
        materialize(&taps).unwrap();
        let times: Vec<_> = (0..SAMPLES + 2)
            .map(|_| {
                let begin = Instant::now();
                let mut next = ctx.clone();
                draft.append_context(&mut next, &taps).unwrap();
                evaluate(&next);
                ns(begin)
            })
            .skip(2)
            .collect();
        out.push(record::measurement("committed_context", rows, &times));
    }
    let cfg = draft.config();
    let mut block = vec![tokens[0]];
    block.resize(cfg.block_size, cfg.mask_token_id as i32);
    for proposed in record::PROPOSALS {
        let propose = || {
            let embeds = target.embed_for_block_draft(&input_ids(&block)).unwrap();
            draft
                .propose_device(
                    &ctx,
                    &embeds,
                    proposed,
                    tokens[0],
                    &|rows| target.lm_head_for_block_draft(rows),
                    &|ids| target.lm_head_rows_for_block_draft(ids),
                )
                .unwrap()
        };
        out.push(record::measurement(
            "proposal",
            proposed as i32,
            &timed(propose),
        ));
    }
    out
}

fn served(provider: &LlamaProvider, proof: &NativeProof) -> Vec<Value> {
    let mut req = request(&proof.reference, "video");
    req.max_new_tokens = 1;
    let mut out = Vec::new();
    let mut plain: Option<Vec<i32>> = None;
    for (name, limit, depth) in record::REQUESTS {
        req.max_new_tokens = limit;
        req.speculative = Some(if depth == 0 {
            Speculative::Off
        } else {
            Speculative::proposer(SpeculativeProposer::BlockDraft, depth)
        });
        provider.clear_prefix_cache();
        let ((text, events, _, elapsed), _) =
            proof_timing::run(arm(name), || observe(provider, &req, false));
        let decode = text.decode.as_ref().unwrap();
        if limit == SERVED && plain.is_none() {
            plain = Some(events.tokens.clone());
        }
        let same = plain.as_ref().is_none_or(|p| *p == events.tokens);
        out.push(record::served(
            (name, limit, depth),
            &text.usage,
            decode,
            elapsed,
            same,
        ));
    }
    provider.clear_prefix_cache();
    out
}

pub(in super::super) fn diagnostic(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    assert!(model.decodes_by_row() && provider.adapter_identity().is_none());
    let draft = &provider.block_draft.as_ref().unwrap().model;
    let target = TappedCausalLm::for_draft(model, draft);
    let ids = |name: &str| -> Vec<i32> {
        let case = proof.reference.case(name).unwrap();
        case.input_ids.iter().map(|&id| id as i32).collect()
    };
    let publish = |part: &str, values: &[Value]| record::publish(part, &json!(values));
    let matrices = matrices();
    publish("matrices", &matrices);
    let (short, cache, hidden, tokens) =
        prompt_times(&target, "short", &ids("short"), &record::ARMS);
    record::publish("prompt", &short);
    let drafted = draft_times(&target, draft, &cache, &hidden, &tokens);
    publish("draft", &drafted);
    drop((cache, hidden));
    mlx_rs::memory::clear_cache();
    let long = &ids("long")[..LONG];
    let (long, ..) = prompt_times(&target, "long", long, &record::LONG_ARMS);
    record::publish("prompt", &long);
    mlx_rs::memory::clear_cache();
    let served = served(provider, proof);
    publish("served", &served);
    proof_timing::clear_tables();
    record::generation(matrices, [short, long], drafted, served)
}
