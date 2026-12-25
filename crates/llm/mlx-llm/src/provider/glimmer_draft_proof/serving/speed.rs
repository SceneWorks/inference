//! Timing diagnosis of the MLX Q8, BF16 or INT4 target and its draft. It accepts nothing: it reports raw wall
//! times and whether each block kept the logits of lone steps.
use super::super::record::speed as record;
use super::*;
use crate::decode::{BlockDraftHost, LogitsScope, SpeculativeTarget, TappedCausalLm};
use crate::models::BlockDraftContext;
use crate::primitives::kv_cache::ContiguousKvCache;
use crate::primitives::nn::input_ids;
use mlx_layers::exec_policy::{materialize, materialize_all};
use mlx_rs::ops::indexing::TryIndexOp;
use record::{CASES, DEPTHS, ROWS, SAMPLES, STEPS};

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-speed-cv-v1";
pub(in super::super) const BF16_POLICY: &str = "glimmer-draft-native-mlx-bf16-speed-cv-v1";
pub(in super::super) const INT4_POLICY: &str = "glimmer-draft-native-mlx-int4-speed-cv-v1";

#[path = "../../../../../test-support/metal_work.rs"]
mod metal_work;

/// The probe that `policy` runs, and whether it is the one of an optimized build.
pub(in super::super) fn probe(policy: &str) -> Option<(&'static str, bool)> {
    let release = policy.contains("-release-speed-");
    let policy = policy.replace("-release-speed-", "-speed-");
    [POLICY, BF16_POLICY, INT4_POLICY]
        .into_iter()
        .find(|known| *known == policy)
        .map(|known| (known, release))
}

#[test]
fn a_release_timing_runs_the_probe_of_its_build() {
    for policy in [POLICY, BF16_POLICY, INT4_POLICY] {
        assert_eq!(probe(policy), Some((policy, false)));
        let release = policy.replace("-speed-", "-release-speed-");
        assert_eq!(probe(&release), Some((policy, true)));
    }
    assert_eq!(probe(super::exact::POLICY), None);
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

/// A prompt's KV and target rows, computed in the pieces serving uses.
pub(super) fn prefill(target: &TappedCausalLm<'_>, ids: &[i32]) -> (ContiguousKvCache, Array, i32) {
    let mut cache = target.new_cache();
    let mut hidden = Vec::new();
    let mut last = None;
    for piece in glimmer::prefill_pieces(true, 0, ids.len()) {
        let x = input_ids(&ids[piece.clone()]);
        let y = {
            let _piece = crate::models::llama::PrefillPiece::begin();
            target
                .forward(&mut cache, &x, piece.start as i32, LogitsScope::Last, true)
                .unwrap()
        };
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

/// The long prompt with one, two and four 512-row pieces sharing an unpacking, in turns: the time,
/// the longest wait of a cancelled request, and the logits, whose bits must not change.
fn shared_fills(provider: &LlamaProvider, model: &CausalLm, proof: &NativeProof) {
    use crate::decode::cancel::waits::longest;
    use crate::models::llama::glimmer_row_choice::with_shared_rows;
    let runtime = provider.glimmer.as_ref().unwrap();
    let ids: Vec<i32> = proof
        .reference
        .case("long")
        .unwrap()
        .input_ids
        .iter()
        .map(|&id| id as i32)
        .collect();
    let mut first: Option<Vec<f32>> = None;
    for round in 0..2 {
        for rows in [512, 1024, 2048] {
            let mut cache = model.new_cache();
            let start = Instant::now();
            let (logits, wait) = longest(|| {
                with_shared_rows(rows, || runtime.prefill(model, &mut cache, &ids, &[], 0))
            });
            let logits = to_f32_host(&logits.unwrap()).unwrap();
            let ns = ns(start);
            let same = first.get_or_insert_with(|| logits.clone()) == &logits;
            let wait = u64::try_from(wait.as_nanos()).unwrap();
            record::publish(
                "shared_fill",
                &json!({"round":round,"tokens":ids.len(),"rows":rows,"ns":ns,"longest_wait_ns":wait,"same_logits":same}),
            );
            assert!(same);
            drop(cache);
            mlx_rs::memory::clear_cache();
        }
    }
}

/// Where a step's time goes after each prompt, for each way of submitting its layers. The ways take
/// turns, and each keeps its own cache. The first two turns are not kept. This comes last, because
/// the counter keeps command buffers until it has read their times.
fn parts(target: &TappedCausalLm<'_>, proof: &NativeProof, int4: bool) -> Vec<Value> {
    use crate::models::llama::{with_layers_ahead, LayersAheadChoice as Ahead};
    let choices = [None, Some(Ahead::Unlimited), Some(Ahead::Whole)];
    let arms = record::ARMS.into_iter().zip(choices);
    let arms: Vec<_> = arms.take(if int4 { 3 } else { 1 }).collect();
    metal_work::count().unwrap();
    let mut out = Vec::new();
    for case in record::PART_CASES {
        let input = &proof.reference.case(case).unwrap().input_ids;
        let ids: Vec<i32> = input.iter().map(|&id| id as i32).collect();
        let (seed, hidden, _) = prefill(target, &ids);
        drop(hidden);
        mlx_rs::memory::clear_cache();
        for rows in record::PART_ROWS {
            let x = input_ids(&ids[..rows as usize]);
            let scope = if rows == 1 {
                LogitsScope::Last
            } else {
                LogitsScope::All
            };
            let mut caches: Vec<_> = arms.iter().map(|_| seed.clone()).collect();
            let mut samples = vec![Vec::new(); arms.len()];
            for turn in 0..STEPS + 2 {
                for at in 0..arms.len() {
                    let arm = (at + turn) % arms.len();
                    let cache = &mut caches[arm];
                    let before = metal_work::work(true);
                    let start = Instant::now();
                    let y = with_layers_ahead(arms[arm].1, || {
                        let position = cache.offset();
                        target.forward(cache, &x, position, scope, true).unwrap()
                    });
                    let host = ns(start);
                    materialize_all([&y.logits, y.hidden.as_ref().unwrap()]).unwrap();
                    let step = ns(start);
                    let gpu = metal_work::work(true) - before;
                    if turn > 1 {
                        let busy = u64::try_from(gpu.busy.as_nanos()).unwrap();
                        samples[arm].push([host, step, busy, gpu.kernels, gpu.command_buffers]);
                    }
                }
            }
            for (&(arm, _), samples) in arms.iter().zip(&samples) {
                let row = record::part(case, seed.offset(), rows, arm, samples);
                record::publish("part", &row);
                out.push(row);
            }
        }
        drop(seed);
        mlx_rs::memory::clear_cache();
    }
    out
}

/// The time of a block of each size after a short prompt, and how many of its rows repeat the bits of
/// lone steps.
fn step_times(
    target: &TappedCausalLm<'_>,
    ids: &[i32],
) -> (Vec<Value>, ContiguousKvCache, Array, Vec<i32>) {
    let (cache, hidden, first) = prefill(target, ids);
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
    // Two passes in opposite order, so that a drifting clock speed cannot favour one size.
    for pass in 0..2 {
        let mut order = ROWS;
        if pass == 1 {
            order.reverse();
        }
        for rows in order {
            let (times, logits) = steps(target, &cache, &tokens, rows);
            let equal = logits
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.iter().zip(*b).all(|(a, b)| a.to_bits() == b.to_bits()))
                .count();
            measured.push(record::step((pass, rows), &times, [logits.len(), equal]));
        }
    }
    (measured, cache, hidden, tokens)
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

/// How much MLX holds between the steps after the long prompt, and what the releases cost.
fn held(provider: &LlamaProvider, target: &TappedCausalLm<'_>, ids: &[i32]) -> Vec<Value> {
    use crate::decode::step_memory::{released, StepMemory};
    let (seed, hidden, _) = prefill(target, ids);
    drop(hidden);
    let total = (ids.len(), 2048);
    record::HELD
        .iter()
        .map(|&(name, rows, checked)| {
            let width = *rows.iter().max().unwrap() as usize - 1;
            let route = match width {
                0 => SpeculativeRoute::Plain,
                width => SpeculativeRoute::BlockDraft { width },
            };
            let guard = checked.then(|| provider.step_memory([total], route).unwrap().unwrap());
            let mut cache = seed.clone();
            mlx_rs::memory::clear_cache();
            let bytes = || mlx_rs::memory::get_active_memory() + mlx_rs::memory::get_cache_memory();
            let (start_bytes, before) = (bytes(), released());
            let mut run = record::Held {
                keys: cache.offset(),
                steps: 0,
                elapsed_ns: 0,
                start_bytes,
                most_bytes: start_bytes,
                limit_bytes: StepMemory::limit(),
                released: (0, 0),
            };
            let (end, start) = (cache.offset() + record::HELD_TOKENS, Instant::now());
            for &rows in rows.iter().cycle() {
                let position = cache.offset();
                if position + rows > end {
                    break;
                }
                run.most_bytes = run.most_bytes.max(bytes());
                let x = input_ids(&ids[..rows as usize]);
                let y = target
                    .forward(&mut cache, &x, position, LogitsScope::All, true)
                    .unwrap();
                materialize_all([&y.logits, y.hidden.as_ref().unwrap()]).unwrap();
                run.steps += 1;
            }
            run.elapsed_ns = ns(start);
            run.most_bytes = run.most_bytes.max(bytes());
            let after = released();
            run.released = (after.0 - before.0, after.1 - before.1);
            drop((guard, cache));
            mlx_rs::memory::clear_cache();
            let row = record::held(name, &run);
            record::publish("held", &row);
            row
        })
        .collect()
}

/// What a long drafted reply leaves in memory between two releases. It runs the serving loop itself,
/// without the stop tokens, so that the reply always reaches the window.
fn footprint(
    provider: &LlamaProvider,
    target: &TappedCausalLm<'_>,
    draft: &BlockDraft,
    ids: &[i32],
) -> Value {
    use crate::decode::{engine, footprint, GenerationConfig};
    let [prompt, new, depth] = record::REPLY;
    let ids = &ids[..prompt as usize];
    let route = SpeculativeRoute::BlockDraft {
        width: depth as usize,
    };
    let price = provider
        .speculative_request_bytes(route, None, ids.len(), new, 0)
        .unwrap();
    let _held = provider.step_memory([(ids.len(), new)], route).unwrap();
    mlx_rs::memory::clear_cache();
    let start = footprint::now();
    let mut cache = target.new_cache();
    let out = {
        let _piece = crate::models::llama::PrefillPiece::begin();
        target
            .forward(&mut cache, &input_ids(ids), 0, LogitsScope::Last, true)
            .unwrap()
    };
    materialize_all([&out.logits, out.hidden.as_ref().unwrap()]).unwrap();
    glimmer::end_prefill(&[&out.logits, out.hidden.as_ref().unwrap()]).unwrap();
    let config = GenerationConfig {
        max_new_tokens: new as usize,
        sampling: SamplingParams::default(),
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let (run, samples) = footprint::during(|| {
        engine::generate_speculative(
            target,
            &mut crate::decode::block_draft::BlockDraftProposer::new(draft),
            engine::SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits: out.logits,
                hidden: out.hidden,
                history: ids,
                position_delta: 0,
            },
            &config,
            depth as usize,
            &core_llm::CancelFlag::new(),
            &mut |_| {},
            engine::EngineOptions::default(),
        )
        .unwrap()
    });
    assert_eq!(run.output.tokens.len(), new as usize);
    let counts = [run.stats.verify_steps, run.stats.accepted];
    record::footprint(
        record::REPLY,
        price,
        start,
        counts.map(|n| n as u64),
        &samples,
    )
}

/// Every depth on each case. A request limited to one token runs before the whole one, with the
/// same stored prefix, so that their difference is the time of the later tokens.
fn served(provider: &LlamaProvider, proof: &NativeProof) -> Vec<Value> {
    let mut out = Vec::new();
    for case in CASES {
        let whole = request(&proof.reference, case).max_new_tokens;
        let mut plain: Option<Vec<i32>> = None;
        for depth in DEPTHS {
            let mut req = request(&proof.reference, case);
            req.speculative = Some(if depth == 0 {
                Speculative::Off
            } else {
                Speculative::proposer(SpeculativeProposer::BlockDraft, depth)
            });
            // Plain decoding and the draft store different prefixes. Each fills its own once.
            let fill = depth <= 1;
            if fill {
                provider.clear_prefix_cache();
            }
            for (kind, limit) in [("fill", 1), ("first", 1), ("whole", whole)] {
                if kind == "fill" && !fill {
                    continue;
                }
                req.max_new_tokens = limit;
                let before = crate::decode::step_memory::released().0;
                let (text, events, _, elapsed) = observe(provider, &req, false);
                let releases = crate::decode::step_memory::released().0 - before;
                if limit == whole && plain.is_none() {
                    plain = Some(events.tokens.clone());
                }
                let same = limit != whole || plain.as_ref() == Some(&events.tokens);
                let decode = text.decode.as_ref().unwrap();
                let row = record::served(
                    (case, kind, depth),
                    &text.usage,
                    decode,
                    elapsed,
                    same,
                    releases,
                );
                // The long case takes minutes. A stopped run keeps what it has.
                record::publish("request", &row);
                out.push(row);
            }
        }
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
    if matches!(provider.glimmer_mode(), Some(Mode::Int4 { .. })) {
        shared_fills(provider, model, proof);
    }
    let short = proof.reference.case("short").unwrap();
    let ids: Vec<i32> = short.input_ids.iter().map(|&id| id as i32).collect();
    let (steps, cache, hidden, tokens) = step_times(&target, &ids);
    record::publish("steps", &json!(steps));
    let drafted = draft_times(&target, draft, &cache, &hidden, &tokens);
    record::publish("draft", &json!(drafted));
    drop((cache, hidden));
    mlx_rs::memory::clear_cache();
    // Only Q8 has a check between its steps.
    let kept = if provider.glimmer_mode() == Some(Mode::MlxQ8) {
        let long = proof.reference.case("long").unwrap();
        let ids: Vec<i32> = long.input_ids.iter().map(|&id| id as i32).collect();
        held(provider, &target, &ids)
    } else {
        Vec::new()
    };
    let long = footprint(provider, &target, draft, &ids);
    record::publish("footprint", &long);
    mlx_rs::memory::clear_cache();
    let requests = served(provider, proof);
    let int4 = matches!(provider.glimmer_mode(), Some(Mode::Int4 { .. }));
    let split = parts(&target, proof, int4);
    record::generation(steps, split, drafted, kept, long, requests)
}
