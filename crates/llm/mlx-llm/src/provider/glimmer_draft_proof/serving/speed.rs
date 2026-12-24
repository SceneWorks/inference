//! Timing diagnosis of the MLX Q8 target and its draft. It accepts nothing: it reports raw wall
//! times, the share of each phase, and whether every variant kept the product's logits.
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

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-speed-cv-v1";
/// Measured repetitions of one matrix product, after two unmeasured ones.
const SAMPLES: usize = 15;
/// Measured forwards of one arm, after one that copies the shared KV snapshot.
const STEPS: usize = 12;
const ROWS: [i32; 3] = [1, 2, 4];
/// The long prompt is this prefix of the frozen long case, past the 2,048-row window.
const LONG: usize = 2560;
const SERVED: u32 = 96;

const fn arm(after: After, keep_tables: bool) -> Arm {
    Arm {
        after,
        keep_tables,
        split: false,
    }
}
const ARMS: [(&str, Arm); 5] = [
    ("product", PRODUCT),
    ("kept_tables", arm(After::Wait, true)),
    ("submit", arm(After::Submit, false)),
    ("submit_kept_tables", arm(After::Submit, true)),
    ("lazy_kept_tables", arm(After::Nothing, true)),
];
const SPLIT: Arm = Arm {
    split: true,
    ..PRODUCT
};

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
    let phases = report
        .phases
        .iter()
        .map(|(name, p)| {
            (
                (*name).to_owned(),
                json!({"calls":p.calls,"rows":p.rows,"ns":p.ns}),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    json!({"waits":report.waits,"phases":phases})
}

/// One MLP matrix of each kind, made here: a product's time does not depend on its weights.
fn matrices() -> Value {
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
    let mut out = vec![
        json!({"name":"empty_wait","rows":1,"ns":timed(|| tiny.square().unwrap())}),
        json!({"name":"widen_tables","rows":1,"ns":timed(|| {
            let wide = |a: &Array| a.as_dtype(Dtype::Float32).unwrap();
            mlx_rs::ops::concatenate_axis(&[wide(&packed.scales), wide(&packed.biases)], 0).unwrap()
        })}),
    ];
    for rows in [1, 2, 4, 16, 128] {
        let x = ones(&[1, rows, hidden], Dtype::Bfloat16);
        let y = ones(&[1, rows, wide], Dtype::Bfloat16);
        let mut add = |name: &str, ns| out.push(json!({"name":name,"rows":rows,"ns":ns}));
        let product = || mlx_layers::glimmer_q8::decoder_affine(&packed, &x).unwrap();
        add("packed_product", timed(product));
        add(
            "packed_kept_tables",
            proof_timing::run(arm(After::Wait, true), || timed(product)).0,
        );
        // MLX's own multi-row kernel reads the weights once for a block. Its rounding differs.
        add("packed_mlx_block", timed(|| packed.forward(&x).unwrap()));
        let rowwise =
            |by_row| mlx_layers::glimmer_q8::decoder_projection(&dense, &y, by_row).unwrap();
        add("dense_by_row", timed(|| rowwise(true)));
        add("dense_block", timed(|| rowwise(false)));
    }
    proof_timing::clear_tables();
    mlx_rs::memory::clear_cache();
    json!(out)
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
    arms: &[(&str, Arm)],
) -> (Value, ContiguousKvCache, Array, Vec<i32>) {
    let mut prefills = Vec::new();
    let mut seed = None;
    for &(label, arm) in arms {
        let start = Instant::now();
        let (out, seen) = proof_timing::run(arm, || prefill(target, ids));
        prefills.push(json!({"arm":label,"ns":ns(start),"report":report(&seen)}));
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
        for (label, arm) in order {
            for rows in ROWS {
                let ((times, logits), seen) =
                    proof_timing::run(arm, || steps(target, &cache, &tokens, rows));
                let equal = logits
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.iter().zip(*b).all(|(a, b)| a.to_bits() == b.to_bits()))
                    .count();
                measured.push(json!({"arm":label,"pass":pass,"rows":rows,"ns":times,
                    "compared":logits.len(),"equal":equal,"report":report(&seen)}));
            }
        }
    }
    (
        json!({"case":name,"tokens":ids.len(),"prefill":prefills,"steps":measured}),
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
) -> Value {
    let evaluate = |ctx: &BlockDraftContext| materialize_all(ctx.arrays()).unwrap();
    let base = cache.offset();
    let start = base - hidden.shape()[1];
    let begin = Instant::now();
    let mut ctx = draft.new_context(start);
    draft.append_context(&mut ctx, hidden).unwrap();
    evaluate(&ctx);
    let mut out = vec![json!({"name":"prompt_context","rows":hidden.shape()[1],"ns":[ns(begin)]})];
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
        out.push(json!({"name":"committed_context","rows":rows,"ns":times}));
    }
    let cfg = draft.config();
    let mut block = vec![tokens[0]];
    block.resize(cfg.block_size, cfg.mask_token_id as i32);
    for proposed in [1, 3] {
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
        out.push(json!({"name":"proposal","rows":proposed,"ns":timed(propose)}));
    }
    json!(out)
}

fn served(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let mut req = request(&proof.reference, "video");
    req.max_new_tokens = 1;
    let mut out = Vec::new();
    let mut plain: Option<Vec<i32>> = None;
    let fast = arm(After::Submit, true);
    for (label, arm, limit, depth) in [
        ("product", PRODUCT, 1, 0),
        ("product", PRODUCT, SERVED, 0),
        ("product", PRODUCT, SERVED, 1),
        ("product", PRODUCT, SERVED, 3),
        ("submit_kept_tables", fast, SERVED, 0),
        ("submit_kept_tables", fast, SERVED, 1),
        ("submit_kept_tables", fast, SERVED, 3),
    ] {
        req.max_new_tokens = limit;
        req.speculative = Some(if depth == 0 {
            Speculative::Off
        } else {
            Speculative::proposer(SpeculativeProposer::BlockDraft, depth)
        });
        provider.clear_prefix_cache();
        let ((text, events, _, elapsed), _) =
            proof_timing::run(arm, || observe(provider, &req, false));
        let decode = text.decode.as_ref().unwrap();
        if limit == SERVED && plain.is_none() {
            plain = Some(events.tokens.clone());
        }
        let same = plain.as_ref().is_none_or(|p| *p == events.tokens);
        out.push(json!({"arm":label,"limit":limit,"requested_depth":depth,
            "effective_depth":decode.draft_tokens,"prompt_tokens":text.usage.prompt_tokens,
            "generated_tokens":text.usage.generated_tokens,"elapsed_ns":elapsed,
            "target_forwards":decode.target_forwards,"verify_steps":decode.verify_steps,
            "proposed_tokens":decode.proposed_tokens,"accepted_tokens":decode.accepted_tokens,
            "same_tokens":same}));
    }
    provider.clear_prefix_cache();
    json!(out)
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
    let matrices = matrices();
    let arms = [&ARMS[..], &[("split", SPLIT)]].concat();
    let (short, cache, hidden, tokens) = prompt_times(&target, "short", &ids("short"), &arms);
    let drafted = draft_times(&target, draft, &cache, &hidden, &tokens);
    drop((cache, hidden));
    mlx_rs::memory::clear_cache();
    let long = &ids("long")[..LONG];
    let few = [ARMS[0], ARMS[3], ("split", SPLIT)];
    let (long, ..) = prompt_times(&target, "long", long, &few);
    mlx_rs::memory::clear_cache();
    let served = served(provider, proof);
    proof_timing::clear_tables();
    json!({"accepted":false,"matrices":matrices,"prompts":[short,long],"draft":drafted,"served":served})
}
