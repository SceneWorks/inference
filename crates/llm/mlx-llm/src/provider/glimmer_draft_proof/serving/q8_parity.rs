//! Frozen video greedy diagnostic. All alternate evaluation is scoped to
//! this ignored proof; ordinary and stock verification retain their kernels.
use super::*;
use crate::decode::{LogitsScope, SpeculativeTarget, TappedCausalLm};
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};
use crate::primitives::sampler::argmax_rows_device;
use mlx_rs::ops::indexing::TryIndexOp;
use sha2::{Digest, Sha256};

pub(crate) mod geometry;

const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
const MAX_KV_BYTES: u64 = 32 << 20;
const PROMPT: usize = 176;

#[derive(Default)]
struct Arm {
    serial: bool,
    pairs: usize,
    plain: Vec<i32>,
    focus: usize,
    steps: Vec<[i32; 4]>,
    probes: Vec<Value>,
    // Device selections stay private. Publish only equality with the actual
    // emitted stock token for each committed predictor row.
    choices: Vec<[[i32; 2]; 2]>,
}
thread_local! { static ARM: RefCell<Option<Arm>> = const { RefCell::new(None) }; }

pub(crate) fn historical() -> bool {
    ARM.with_borrow(Option::is_some)
}

pub(crate) fn serial() -> bool {
    ARM.with_borrow_mut(|a| {
        a.as_mut().is_some_and(|arm| {
            arm.pairs += 1;
            arm.serial
        })
    })
}

pub(super) fn commit(before: i32, after: i32, draft_before: i32, draft_after: i32) {
    ARM.with_borrow_mut(|a| {
        if let Some(arm) = a {
            assert!(arm.steps.len() < 2048);
            arm.steps.push([before, after, draft_before, draft_after]);
        }
    });
}

fn ids_hash(ids: &[i32]) -> String {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn values(a: &Array) -> Vec<f32> {
    let v = to_f32_host(a).unwrap();
    assert!(v.iter().all(|x| x.is_finite()));
    v
}

fn hash(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn delta(a: &[f32], b: &[f32]) -> Value {
    assert_eq!(a.len(), b.len());
    let (mut max, mut sq, mut changed) = (0.0_f64, 0.0, 0_usize);
    for (&x, &y) in a.iter().zip(b) {
        let d = (f64::from(x) - f64::from(y)).abs();
        max = max.max(d);
        sq += d * d;
        changed += usize::from(d != 0.);
    }
    json!({"batch":hash(a),"serial":hash(b),"changed":changed,"max_abs":max,"rmse":(sq / a.len() as f64).sqrt()})
}

fn best(v: &[f32]) -> (usize, f64) {
    let mut first = 0;
    let mut second = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > v[first] {
            second = v[first];
            first = i;
        } else {
            second = second.max(x);
        }
    }
    (first, f64::from(v[first]) - f64::from(second))
}

fn cache_bytes(cache: &ContiguousKvCache, end: i32) -> u64 {
    let (bytes, offset, _, width) = cache.retained_snapshot().unwrap().unwrap();
    assert_eq!((offset, width), (end as u64, 2));
    assert!(!cache.is_glimmer_int4() && (1..=MAX_KV_BYTES).contains(&bytes));
    bytes
}

// Digest only live history, never padded capacity. Both the cache entering
// the singleton replay and the live stock cache must retain this prefix.
fn history(cache: &ContiguousKvCache, n: i32) -> String {
    let mut h = Sha256::new();
    for layer in 0..g::NUM_LAYERS {
        let (k, v) = cache.peek(layer).unwrap().unwrap();
        for a in [k, v] {
            assert_eq!(
                a.shape(),
                [1, g::KV_HEADS as i32, cache.offset(), g::HEAD_DIM as i32]
            );
            assert_eq!(a.dtype(), Dtype::Bfloat16);
            h.update(hash(&values(&a.try_index((.., .., ..n, ..)).unwrap())));
        }
    }
    format!("{:x}", h.finalize())
}

pub(crate) struct Snapshot {
    cache: ContiguousKvCache,
    history: String,
    bytes: u64,
}

pub(crate) fn snapshot(cache: &ContiguousKvCache, pos: i32) -> Option<Snapshot> {
    ARM.with_borrow(|a| {
        let arm = a.as_ref()?;
        if arm.serial || geometry::candidate() || pos < PROMPT as i32 {
            return None;
        }
        let first = pos as usize + 1 - PROMPT;
        if first != 1 && !(first..first + 2).contains(&arm.focus) {
            return None;
        }
        assert!(arm.probes.len() < 3);
        let bytes = cache_bytes(cache, pos);
        Some(Snapshot {
            history: history(cache, pos),
            cache: cache.clone(),
            bytes,
        })
    })
}

/// Keep the original outputs on the live cache. Replay exactly these device
/// IDs on its copy-on-write snapshot at the identical absolute positions.
pub(crate) fn compare(
    target: &TappedCausalLm<'_>,
    mut seed: Snapshot,
    cache: &ContiguousKvCache,
    ids: &Array,
    hidden: &Array,
    logits: &Array,
) -> crate::Result<()> {
    let base = seed.cache.offset();
    let end = base + 2;
    assert_eq!(ids.shape(), [1, 2]);
    assert_eq!(target.layers, TAPS);
    assert_eq!(hidden.shape(), [1, 2, (g::HIDDEN_SIZE * TAPS.len()) as i32]);
    assert_eq!(logits.shape(), [1, 2, g::VOCAB_SIZE as i32]);
    let paired_logits = values(logits);
    let paired_hidden = values(hidden);
    let paired_bytes = cache_bytes(cache, end);
    let stock_kv = history(cache, end);
    assert_eq!(history(&seed.cache, base), seed.history);
    let mut observations = Vec::new();
    let batch = argmax_rows_device(logits)?;
    let mut choices = [[0; 2]; 2];
    for i in 0..2 {
        let pos = base + i;
        assert_eq!(seed.cache.offset(), pos);
        let row = target.forward(
            &mut seed.cache,
            &ids.try_index((.., i..i + 1))?,
            pos,
            LogitsScope::Last,
            true,
        )?;
        let one = values(&row.logits);
        let taps = values(row.hidden.as_ref().unwrap());
        let start = i as usize * g::VOCAB_SIZE;
        let two = &paired_logits[start..start + g::VOCAB_SIZE];
        let (first_a, am) = best(two);
        let (first_b, bm) = best(&one);
        let chosen = [batch[i as usize], argmax_rows_device(&row.logits)?[0]];
        choices[i as usize] = chosen;
        let [a, b] = chosen.map(|id| id as usize);
        let mut layers = Vec::new();
        for j in 0..TAPS.len() {
            let x = (i as usize * TAPS.len() + j) * g::HIDDEN_SIZE;
            let y = j * g::HIDDEN_SIZE;
            layers.push(delta(
                &paired_hidden[x..x + g::HIDDEN_SIZE],
                &taps[y..y + g::HIDDEN_SIZE],
            ));
        }
        let off =
            ARM.with_borrow(|arm| arm.as_ref().unwrap().plain[pos as usize + 1 - PROMPT] as usize);
        observations.push(
            json!({"position":pos,"logits":delta(two,&one),"top_equal":a==b,
            "batch_margin":am,"serial_margin":bm,"batch_top_off":a==off,"serial_top_off":b==off,
            "batch_at_max":two[first_a]==two[a],"serial_at_max":one[first_b]==one[b],
            "batch_first_max":a==first_a,"serial_first_max":b==first_b,"taps":layers}),
        );
    }
    let serial_bytes = cache_bytes(&seed.cache, end);
    assert_eq!(history(cache, end), stock_kv);
    let serial_kv = history(&seed.cache, end);
    assert_eq!(history(cache, base), seed.history);
    assert_eq!(history(&seed.cache, base), seed.history);
    let mut kv = Vec::new();
    for layer in 0..g::NUM_LAYERS {
        let (ka, va) = cache.peek(layer)?.unwrap();
        let (kb, vb) = seed.cache.peek(layer)?.unwrap();
        let mut outputs = Vec::new();
        for pos in base..end {
            for (a, b) in [(&ka, &kb), (&va, &vb)] {
                outputs.push(delta(
                    &values(&a.try_index((.., .., pos, ..))?),
                    &values(&b.try_index((.., .., pos, ..))?),
                ));
            }
        }
        kv.push(outputs);
    }
    let ids = ids.as_dtype(Dtype::Int32)?;
    let ids = ids.as_slice::<i32>();
    let (history_sha, input_sha) = EVENTS.with_borrow(|events| {
        let ev = events.as_ref().unwrap();
        assert_eq!(ev.prompt.len() + ev.cached_ids.len(), base as usize);
        let mut input = ev.cached_ids.clone();
        input.push(ids[0]);
        let prefix = ids_hash(&input);
        input.push(ids[1]);
        (prefix, ids_hash(&input))
    });
    ARM.with_borrow_mut(|a| {
        let arm = a.as_mut().unwrap();
        arm.choices.push(choices);
        arm.probes.push(json!({
        "base":base,"input_sha256":input_sha,"history_sha256":history_sha,"kv_sha256":seed.history,
        "batch_kv":stock_kv,"serial_kv":serial_kv,
        "cache_bytes":[seed.bytes,paired_bytes,serial_bytes],"rows":observations,"kv":kv}))
    });
    Ok(())
}

fn generation(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    serial: bool,
    focus: usize,
    plain: &[i32],
) -> (Events, Value, u64) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            ARM.take();
        }
    }
    let _clear = Clear;
    assert!(ARM
        .replace(Some(Arm {
            serial,
            focus,
            plain: plain.to_vec(),
            ..Default::default()
        }))
        .is_none());
    let (run, events) = run(provider, req, false);
    let mut state = ARM.take().unwrap();
    assert_eq!(run["prefix_hit_tokens"], 0);
    assert_eq!(run["done_events"], 1);
    assert!(!events.tokens.is_empty() && events.tokens.len() <= 2048 && events.restore.is_none());
    assert_eq!(events.prompt.len(), PROMPT);
    let selected = req.speculative != Some(Speculative::Off);
    if selected {
        assert!(events.incompatible_prefix && events.tokens.starts_with(&events.cached_ids));
        let (target, draft, rows) = events.committed.unwrap();
        assert_eq!(target, draft);
        assert_eq!(target as usize, PROMPT + events.cached_ids.len());
        assert_eq!(rows, draft.min(g::SLIDING_WINDOW as i32 - 1));
        assert!(!state.steps.is_empty());
        assert_eq!(state.probes.len(), state.choices.len());
        for (probe, choices) in state.probes.iter_mut().zip(state.choices) {
            let start = probe["base"].as_u64().unwrap() as usize - PROMPT;
            assert!(probe["history_sha256"] == ids_hash(&events.tokens[..=start]));
            let committed = state
                .steps
                .iter()
                .find(|step| step[0] as usize == PROMPT + start)
                .unwrap();
            for (i, [batch, serial]) in choices.into_iter().enumerate() {
                let emitted =
                    (committed[1] > committed[0] + i as i32).then(|| events.tokens[start + 1 + i]);
                probe["rows"][i]["batch_emitted"] = json!(emitted.map(|id| id == batch));
                probe["rows"][i]["serial_emitted"] = json!(emitted.map(|id| id == serial));
            }
            if committed[1] == committed[0] + 2 {
                assert!(probe["input_sha256"] == ids_hash(&events.tokens[..=start + 1]));
            }
        }
    } else {
        let active = core_llm::prefix::prefix_adapter_key(provider.adapter_identity());
        assert!(
            provider
                .prefix
                .borrow()
                .peek_reused_for_adapter::<ContiguousKvCache>(
                    active.as_deref(),
                    &events.key,
                    false
                )
                > 0
        );
    }
    let result = json!({"count":events.tokens.len(),"sha256":ids_hash(&events.tokens),
        "target_forwards":run["target_forwards"],"verify_steps":run["verify_steps"],
        "pairs":state.pairs,"proposed":run["proposed_tokens"],"accepted_tokens":run["accepted_tokens"],
        "incompatible_prefix":events.incompatible_prefix,"restored":events.restore.is_some(),"hit":run["prefix_hit_tokens"],
        "committed":events.committed,"steps":state.steps,"probes":state.probes});
    (events, result, run["elapsed_ns"].as_u64().unwrap())
}

pub(crate) fn diagnostic(provider: &LlamaProvider, proof: &NativeProof) {
    let settings = &proof.plan["mlx_q8_parity"];
    let focus = settings["index"].as_u64().unwrap() as usize;
    let mut req = request(&proof.reference, "video");
    assert!(req.sampling.is_greedy() && !req.sampling.is_penalized() && req.constraint.is_none());
    provider.clear_prefix_cache();
    let (plain, off, _) = generation(provider, &req, false, focus, &[]);
    let case = proof.reference.case("video").unwrap();
    assert!(plain
        .prompt
        .iter()
        .copied()
        .map(|id| id as u32)
        .eq(case.input_ids.iter().copied()));
    req.speculative = Some(block(provider));
    let geometry = settings.get("geometry");
    let paired = provider.adapter_identity().is_some();
    let base = geometry.map_or(0, |binding| binding["focus"].as_i64().unwrap() as i32);
    let stock = || generation(provider, &req, false, focus, &plain.tokens);
    let ((stock, batch, _), sites) = if geometry.is_some() {
        geometry::trial("stock", base, paired, stock)
    } else {
        (stock(), Value::Null)
    };
    assert!(plain.key == stock.key && plain.prompt == stock.prompt);
    let mismatch = |tokens: &[i32]| {
        plain
            .tokens
            .iter()
            .zip(tokens)
            .position(|(a, b)| a != b)
            .or_else(|| {
                (tokens.len() != plain.tokens.len()).then_some(tokens.len().min(plain.tokens.len()))
            })
    };
    let difference = mismatch(&stock.tokens);
    {
        let prior = &settings["prior"];
        assert!(
            off["sha256"] == prior["off"]
                && batch["sha256"] == prior["batch"]
                && difference == Some(focus),
            "stock greedy mismatch did not reproduce"
        );
    }
    provider.clear_prefix_cache();
    req.speculative = Some(Speculative::Off);
    let (again, _, _) = generation(provider, &req, false, focus, &[]);
    assert!(plain.tokens == again.tokens && plain.key == again.key);
    req.speculative = Some(block(provider));
    let (rowwise, serial, _) = generation(provider, &req, true, focus, &[]);
    assert!(plain.key == rowwise.key && plain.prompt == rowwise.prompt);

    if geometry.is_some() {
        assert_eq!(sites["pairs"], batch["pairs"]);
        let generation_id = geometry::generation();
        let mut arms = json!({});
        for arm in geometry::ARMS {
            provider.clear_prefix_cache();
            req.speculative = Some(Speculative::Off);
            let (ordinary, _, off_ns) = generation(provider, &req, false, focus, &[]);
            assert!(
                plain.tokens == ordinary.tokens
                    && plain.key == ordinary.key
                    && plain.prompt == ordinary.prompt
            );
            req.speculative = Some(block(provider));
            let ((events, summary, elapsed), calls) = geometry::trial(arm, base, paired, || {
                generation(provider, &req, false, focus, &plain.tokens)
            });
            assert_eq!(calls["pairs"], summary["pairs"]);
            assert!(events.key == plain.key && events.prompt == plain.prompt);
            arms[arm] = json!({"off_ns":off_ns,"elapsed_ns":elapsed,"arm":summary,"calls":calls,"difference":mismatch(&events.tokens)});
        }
        let file = std::fs::File::create_new(proof.output_dir().join("geometry.json")).unwrap();
        serde_json::to_writer(
            file,
            &json!({"metal_generation":generation_id,"stock":sites,"arms":arms}),
        )
        .unwrap();
    }
    let file = std::fs::File::create_new(proof.output_dir().join("video.json")).unwrap();
    serde_json::to_writer(file,&json!({"off":off,"batch":batch,"serial":serial,
        "prompt_sha256":ids_hash(&plain.prompt),"media_key_sha256":ids_hash(&plain.key),
        "shared_prefix_sha256":ids_hash(&plain.tokens[..focus]),"stock_difference":difference,"serial_difference":mismatch(&rowwise.tokens)})).unwrap();
}
