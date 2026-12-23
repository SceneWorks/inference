//! Dedicated, nonqualifying Glimmer draft diagnosis. Ordinary test and
//! serving paths have no active capture. The trial cache is an independent
//! restore of the actual verifier's live prefix, never a teacher-forced cache.
use std::{cell::RefCell, mem};

use candle_core::{DType, Tensor};
use core_llm::glimmer::{HIDDEN_SIZE, NUM_LAYERS, VOCAB_SIZE};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{
    decode::{LogitsScope, PrefixSnapshot, StepModel, StepRequest, StepTokens},
    error::Result,
    primitives::{
        sampler::{argmax_rows_tensor, ordinary_target_argmaxes},
        DecodeCache, StepKvCache,
    },
};

pub(crate) mod components;

pub(crate) const NVFP4_TOKENS: usize = 24;
pub(crate) const W8A16_TOKENS: usize = 40;
pub(crate) const ADAPTED_W8A16_TOKENS: usize = 91;
pub(crate) const DEPTH: usize = 3;
pub(crate) const EXTRA_BYTES: usize = 256 << 20;

#[derive(Debug, PartialEq)]
pub(crate) struct Row {
    pub position: usize,
    pub sha256: String,
    pub batched_argmax: u32,
    pub ordinary_argmax: u32,
    pub max_logit: f32,
    pub second_logit: f32,
    pub top_ids: [u32; 2],
    pub top_values: [f32; 2],
    pub layer_sha256: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CacheLayer {
    layer: usize,
    key_shape: Vec<usize>,
    value_shape: Vec<usize>,
    key_sha256: String,
    value_sha256: String,
    key_dtype: &'static str,
    value_dtype: &'static str,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Initial {
    pub row: Row,
    token_id: i32,
    target_after: i32,
    cache: Vec<CacheLayer>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Step {
    pub base: i32,
    pub history: Vec<i32>,
    pub draft_ids: Vec<i32>,
    pub considered_draft_ids: Vec<i32>,
    pub committed_ids: Vec<i32>,
    pub accepted: usize,
    target_before: i32,
    target_after: i32,
    draft_before: Option<i32>,
    draft_after: Option<i32>,
    pub rows: Vec<Row>,
    cache_before: Vec<CacheLayer>,
    cache_after: Vec<CacheLayer>,
}

impl Row {
    pub(crate) fn json(&self) -> Value {
        json!({"position":self.position,"sha256":self.sha256,"batched_argmax":self.batched_argmax,
            "ordinary_argmax":self.ordinary_argmax,"max_logit":self.max_logit,"second_logit":self.second_logit,
            "top_ids":self.top_ids,"top_values":self.top_values,"layer_sha256":self.layer_sha256})
    }
}

pub(crate) fn cache_json(layers: &[CacheLayer]) -> Vec<Value> {
    layers.iter().map(|layer| json!({"layer":layer.layer,"key_shape":layer.key_shape,"value_shape":layer.value_shape,
        "key_sha256":layer.key_sha256,"value_sha256":layer.value_sha256,"key_dtype":layer.key_dtype,"value_dtype":layer.value_dtype})).collect()
}

impl Initial {
    pub(crate) fn json(&self) -> Value {
        json!({"row":self.row.json(),"token_id":self.token_id,"target_after":self.target_after,"cache":cache_json(&self.cache)})
    }
}

impl Step {
    pub(crate) fn json(&self) -> Value {
        json!({"base":self.base,"history":self.history,"draft_ids":self.draft_ids,"considered_draft_ids":self.considered_draft_ids,
            "committed_ids":self.committed_ids,"accepted":self.accepted,"target_before":self.target_before,"target_after":self.target_after,
            "draft_before":self.draft_before,"draft_after":self.draft_after,"rows":self.rows.iter().map(Row::json).collect::<Vec<_>>(),
            "cache_before":cache_json(&self.cache_before),"cache_after":cache_json(&self.cache_after)})
    }
}

pub(crate) struct Control {
    pub step: usize,
    pub snapshot_bytes: usize,
    pub mirror_bytes: usize,
    pub cache_before: Vec<CacheLayer>,
    pub clone_before: Vec<CacheLayer>,
    pub clone_after_rollback: Vec<CacheLayer>,
    pub block_cache: Vec<CacheLayer>,
    pub serial_cache: Vec<CacheLayer>,
    pub serial_rows: Vec<Row>,
    pub block_raw: Vec<f32>,
    pub serial_raw: Vec<f32>,
    pub observation: Option<components::Observation>,
}

struct Pending {
    base: i32,
    history: Vec<i32>,
    draft_ids: Vec<i32>,
    cache_before: Vec<CacheLayer>,
    rows: Vec<Row>,
}

pub(crate) struct Trace {
    ordinary: bool,
    focus: Option<usize>,
    collect_components: bool,
    prompt_len: usize,
    budget: usize,
    pub initial: Option<Initial>,
    pub steps: Vec<Step>,
    pub ordinary_raw: Vec<f32>,
    pub control: Option<Control>,
    pending: Option<Pending>,
    layers: Vec<Vec<String>>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn capture<T>(
    ordinary: bool,
    focus: Option<usize>,
    collect_components: bool,
    budget: usize,
    run: impl FnOnce() -> T,
) -> (T, Trace) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            components::abort();
            ACTIVE.take();
        }
    }
    let _reset = Reset;
    assert!(matches!(
        budget,
        NVFP4_TOKENS | W8A16_TOKENS | ADAPTED_W8A16_TOKENS
    ));
    assert!(!ordinary || focus.is_none());
    assert!(!collect_components || focus == Some(0));
    assert!(ACTIVE
        .replace(Some(Trace {
            ordinary,
            focus,
            collect_components,
            prompt_len: 0,
            budget,
            initial: None,
            steps: Vec::new(),
            ordinary_raw: Vec::new(),
            control: None,
            pending: None,
            layers: vec![Vec::new(); NUM_LAYERS],
        }))
        .is_none());
    let value = run();
    let trace = ACTIVE.take().unwrap();
    assert!(trace.initial.is_some() && trace.pending.is_none());
    assert!(trace.steps.len() < trace.budget);
    assert_eq!(trace.control.is_some(), focus.is_some());
    assert_eq!(
        trace
            .control
            .as_ref()
            .is_some_and(|c| c.observation.is_some()),
        collect_components
    );
    if ordinary {
        assert_eq!(
            trace.ordinary_raw.len(),
            (trace.steps.len() + 1) * VOCAB_SIZE
        );
    } else {
        assert!(trace.ordinary_raw.is_empty());
    }
    (value, trace)
}

pub(crate) fn active() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

fn digest_tensor(t: &Tensor) -> Result<String> {
    assert!(t.device().is_cuda());
    let flat = t.flatten_all()?;
    let mut hash = Sha256::new();
    match t.dtype() {
        DType::BF16 => {
            for value in flat.to_vec1::<half::bf16>()? {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        DType::U8 => hash.update(flat.to_vec1::<u8>()?),
        dtype => panic!("unexpected Glimmer diagnostic dtype {dtype:?}"),
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn storage_dtype(t: &Tensor) -> &'static str {
    match t.dtype() {
        DType::BF16 => "bf16",
        DType::U8 => "u8",
        dtype => panic!("unexpected Glimmer cache dtype {dtype:?}"),
    }
}

fn cache_digest(cache: &StepKvCache) -> Result<Vec<CacheLayer>> {
    (0..NUM_LAYERS)
        .map(|layer| {
            let (k, v) = cache.layer_kv(layer)?.expect("live Glimmer cache layer");
            assert_eq!(k.dim(0)?, 1);
            assert_eq!(v.dim(0)?, 1);
            assert_eq!(k.dim(2)?, v.dim(2)?);
            assert_eq!(k.dim(2)?, cache.len() as usize);
            Ok(CacheLayer {
                layer,
                key_shape: k.dims().to_vec(),
                value_shape: v.dims().to_vec(),
                key_sha256: digest_tensor(&k)?,
                value_sha256: digest_tensor(&v)?,
                key_dtype: storage_dtype(&k),
                value_dtype: storage_dtype(&v),
            })
        })
        .collect()
}

fn cache_bytes(cache: &[CacheLayer]) -> usize {
    cache
        .iter()
        .map(|layer| {
            let bytes = |shape: &[usize], dtype: &str| {
                shape.iter().product::<usize>() * if dtype == "bf16" { 2 } else { 1 }
            };
            bytes(&layer.key_shape, layer.key_dtype) + bytes(&layer.value_shape, layer.value_dtype)
        })
        .sum()
}

// The prefill path supplies its last row per layer; each decoder step records
// every actual provisional row. No activation is kept on the device.
pub(crate) fn layer(index: usize, h: &Tensor) {
    ACTIVE.with_borrow_mut(|active| {
        let Some(trace) = active else { return };
        let (b, n, width) = h.dims3().unwrap();
        assert_eq!((b, width, h.dtype()), (1, HIDDEN_SIZE, DType::BF16));
        let start = if trace.initial.is_none() {
            n - 1
        } else {
            assert!(trace.pending.is_some() && (1..=DEPTH + 1).contains(&n));
            0
        };
        let rows = (start..n)
            .map(|row| digest_tensor(&h.narrow(1, row, 1).unwrap()).unwrap())
            .collect();
        trace.layers[index] = rows;
    });
}

fn take_layers(n: usize) -> Vec<Vec<String>> {
    ACTIVE.with_borrow_mut(|active| {
        let trace = active.as_mut().unwrap();
        let layers = mem::replace(&mut trace.layers, vec![Vec::new(); NUM_LAYERS]);
        assert!(layers.iter().all(|rows| rows.len() == n));
        (0..n)
            .map(|row| layers.iter().map(|layer| layer[row].clone()).collect())
            .collect()
    })
}

fn summarize(
    logits: &Tensor,
    base: usize,
    layers: Vec<Vec<String>>,
) -> Result<(Vec<Row>, Vec<f32>)> {
    assert!(logits.device().is_cuda());
    let n = layers.len();
    let logits = logits.reshape((1, n, VOCAB_SIZE))?;
    assert!((1..=DEPTH + 1).contains(&n));
    let batched = argmax_rows_tensor(&logits)?.to_vec1::<u32>()?;
    let ordinary = ordinary_target_argmaxes(&logits)?.to_vec1::<u32>()?;
    let raw = logits
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let rows = raw
        .chunks_exact(VOCAB_SIZE)
        .zip(layers)
        .enumerate()
        .map(|(i, (row, layer_sha256))| {
            let mut hash = Sha256::new();
            // Stable diagnostic order is highest score, then lowest token ID.
            // The two actual device selectors above need not choose that tie ID.
            let mut top = [(0u32, f32::NEG_INFINITY), (0, f32::NEG_INFINITY)];
            for (id, &score) in row.iter().enumerate() {
                assert!(score.is_finite());
                hash.update(score.to_le_bytes());
                if score > top[0].1 {
                    top[1] = top[0];
                    top[0] = (id as u32, score);
                } else if score > top[1].1 {
                    top[1] = (id as u32, score);
                }
            }
            assert_eq!(row[batched[i] as usize], top[0].1);
            assert_eq!(row[ordinary[i] as usize], top[0].1);
            Row {
                position: base + i,
                sha256: format!("{:x}", hash.finalize()),
                batched_argmax: batched[i],
                ordinary_argmax: ordinary[i],
                max_logit: top[0].1,
                second_logit: top[1].1,
                top_ids: [top[0].0, top[1].0],
                top_values: [top[0].1, top[1].1],
                layer_sha256,
            }
        })
        .collect();
    Ok((rows, raw))
}

pub(crate) fn initial<C: DecodeCache>(
    cache: &mut C,
    logits: &Tensor,
    token: i32,
    history: &[i32],
) -> Result<()> {
    if !active() {
        return Ok(());
    }
    let base = cache.len();
    assert_eq!(base as usize, history.len());
    // These two frozen prompts are much shorter than the local window; the
    // comparison copies their complete physical history, with no dropped KV.
    let budget = ACTIVE.with_borrow(|active| active.as_ref().unwrap().budget);
    assert!((1..=256 - budget - DEPTH).contains(&history.len()));
    let state = cache_digest(cache.glimmer_parity_cache()?)?;
    let (mut rows, raw) = summarize(logits, base as usize - 1, take_layers(1))?;
    let row = rows.pop().unwrap();
    assert_eq!(row.ordinary_argmax as i32, token);
    ACTIVE.with_borrow_mut(|active| {
        let trace = active.as_mut().unwrap();
        assert!(trace.initial.is_none());
        trace.prompt_len = history.len();
        trace.initial = Some(Initial {
            row,
            token_id: token,
            target_after: base,
            cache: state,
        });
        if trace.ordinary {
            trace.ordinary_raw = raw;
            // Bound the longest host logit buffer to 91 * 202048 * 4 bytes
            // without geometric growth across ordinary decode steps.
            trace
                .ordinary_raw
                .reserve_exact((trace.budget - 1) * VOCAB_SIZE);
        }
    });
    Ok(())
}

pub(crate) struct Trial<C> {
    cache: C,
    before: Vec<CacheLayer>,
    snapshot_bytes: usize,
    mirror_bytes: usize,
}

/// Save an independent copy of the exact existing state before the real
/// verifier runs, only for the block located by the original cold pair.
pub(crate) fn before<M: StepModel + ?Sized>(
    model: &M,
    cache: &mut M::Cache,
    tokens: StepTokens<'_>,
    history: &[i32],
) -> Result<Option<Trial<M::Cache>>> {
    if !active() {
        return Ok(None);
    }
    let base = cache.len();
    assert_eq!(base as usize + 1, history.len());
    let ids = tokens
        .ids(model.device())?
        .flatten_all()?
        .to_vec1::<u32>()?
        .into_iter()
        .map(|id| id as i32)
        .collect::<Vec<_>>();
    assert!((1..=DEPTH + 1).contains(&ids.len()));
    assert_eq!(ids[0], *history.last().unwrap());
    let before = cache_digest(cache.glimmer_parity_cache()?)?;
    let (focus, capacity, collect_components) = ACTIVE.with_borrow_mut(|active| {
        let trace = active.as_mut().unwrap();
        let history = history[trace.prompt_len..].to_vec();
        assert!(!history.is_empty() && history.len() < trace.budget);
        assert!(trace.layers.iter().all(Vec::is_empty));
        assert!(trace
            .pending
            .replace(Pending {
                base,
                history,
                draft_ids: ids[1..].to_vec(),
                cache_before: before,
                rows: Vec::new()
            })
            .is_none());
        (
            trace.focus == Some(trace.steps.len()),
            trace.prompt_len + trace.budget,
            trace.collect_components,
        )
    });
    if !focus {
        return Ok(None);
    }
    let snapshot_bytes = ACTIVE.with_borrow(|active| {
        cache_bytes(
            &active
                .as_ref()
                .unwrap()
                .pending
                .as_ref()
                .unwrap()
                .cache_before,
        )
    });
    assert!(snapshot_bytes <= EXTRA_BYTES / 2);
    let snapshot = cache.glimmer_parity_cache()?.snapshot(base as usize)?;
    // Glimmer's windowed KV never captures a CUDA graph. The independent
    // cache allocation must not replace a live graph or its state.
    assert!(model.graph_support().is_err());
    let mut mirror = model.new_cache_for(capacity, DEPTH)?;
    let memory = mirror.memory();
    let mirror_bytes = memory.live_bytes + memory.checkpoint_bytes;
    assert!(mirror_bytes <= EXTRA_BYTES / 2);
    mirror
        .glimmer_parity_cache()?
        .restore(&snapshot, base as usize)?;
    drop(snapshot);
    assert_eq!(mirror.len(), base);
    let before = cache_digest(mirror.glimmer_parity_cache()?)?;
    assert_eq!(snapshot_bytes, cache_bytes(&before));
    assert!(snapshot_bytes + mirror_bytes <= EXTRA_BYTES / 2);
    ACTIVE.with_borrow(|active| {
        assert_eq!(
            before,
            active
                .as_ref()
                .unwrap()
                .pending
                .as_ref()
                .unwrap()
                .cache_before
        )
    });
    if collect_components {
        components::begin(base as usize, ids.len());
    }
    Ok(Some(Trial {
        cache: mirror,
        before,
        snapshot_bytes,
        mirror_bytes,
    }))
}

/// Record the unmodified actual block. The separate mirror can then run
/// sequentially without perturbing the actual proposal or commit path.
pub(crate) fn verified<M: StepModel + ?Sized>(
    model: &M,
    cache: &mut M::Cache,
    logits: &Tensor,
    mut trial: Option<Trial<M::Cache>>,
    want_hidden: bool,
) -> Result<()> {
    if !active() {
        return Ok(());
    }
    let (base, ids, step, collect_components) = ACTIVE.with_borrow(|active| {
        let trace = active.as_ref().unwrap();
        let pending = trace.pending.as_ref().unwrap();
        let mut ids = vec![*pending.history.last().unwrap()];
        ids.extend_from_slice(&pending.draft_ids);
        (
            pending.base,
            ids,
            trace.steps.len(),
            trace.collect_components,
        )
    });
    let (rows, block_raw) = summarize(logits, base as usize, take_layers(ids.len()))?;
    ACTIVE.with_borrow_mut(|active| {
        let trace = active.as_mut().unwrap();
        trace.pending.as_mut().unwrap().rows = rows;
        if trace.ordinary {
            trace.ordinary_raw.extend_from_slice(&block_raw);
        }
    });
    let block_raw = if collect_components {
        Vec::new()
    } else {
        block_raw
    };
    if let Some(trial) = trial.as_mut() {
        assert_eq!(cache.len(), base + ids.len() as i32);
        let block_cache = cache_digest(cache.glimmer_parity_cache()?)?;
        let mut serial = Vec::with_capacity(ids.len());
        let mut layers = Vec::with_capacity(ids.len());
        for id in &ids {
            crate::decode::cancel::check_canceled()?;
            let expected = base + serial.len() as i32;
            assert_eq!(trial.cache.len(), expected);
            let request = StepRequest {
                tokens: StepTokens::Host(std::slice::from_ref(id)),
                scope: LogitsScope::All,
                want_hidden,
                prefill: false,
                snapshot_at: None,
                snapshot_points: Vec::new(),
            };
            components::serial(serial.len());
            let row = model.forward_step(&mut trial.cache, request)?;
            assert_eq!(trial.cache.len(), expected + 1);
            serial.push(row.logits.reshape((1, 1, VOCAB_SIZE))?);
            layers.push(take_layers(1).pop().unwrap());
        }
        let serial = Tensor::cat(&serial, 1)?;
        let (serial_rows, serial_raw) = summarize(&serial, base as usize, layers)?;
        let serial_raw = if collect_components {
            Vec::new()
        } else {
            serial_raw
        };
        let observation = components::finish();
        let serial_cache = cache_digest(trial.cache.glimmer_parity_cache()?)?;
        trial.cache.rollback_to(base)?;
        let after = cache_digest(trial.cache.glimmer_parity_cache()?)?;
        assert_eq!(trial.before, after);
        ACTIVE.with_borrow_mut(|active| {
            let trace = active.as_mut().unwrap();
            assert!(trace
                .control
                .replace(Control {
                    step,
                    snapshot_bytes: trial.snapshot_bytes,
                    mirror_bytes: trial.mirror_bytes,
                    cache_before: trace.pending.as_ref().unwrap().cache_before.clone(),
                    clone_before: mem::take(&mut trial.before),
                    clone_after_rollback: after,
                    block_cache,
                    serial_cache,
                    serial_rows,
                    block_raw,
                    serial_raw,
                    observation,
                })
                .is_none());
        });
    }
    Ok(())
}

/// Observe the exact retained cache after the ordinary engine's decision and
/// draft commit. The actual target and draft offsets come from their owners.
pub(crate) fn committed<C: DecodeCache>(
    cache: &mut C,
    considered: &[i32],
    committed: &[i32],
    accepted: usize,
    draft: bool,
) -> Result<()> {
    if !active() {
        return Ok(());
    }
    let target_after = cache.len();
    let cache_after = cache_digest(cache.glimmer_parity_cache()?)?;
    let mut offsets = (None, None);
    if draft {
        crate::glimmer_witness::update(|capture| {
            offsets = (Some(capture.draft_before), Some(capture.last_draft.0))
        });
    }
    ACTIVE.with_borrow_mut(|active| {
        let trace = active.as_mut().unwrap();
        let pending = trace.pending.take().unwrap();
        assert_eq!(trace.ordinary, !draft);
        assert!(pending.draft_ids.starts_with(considered));
        assert_eq!(target_after, pending.base + 1 + accepted as i32);
        if draft {
            assert_eq!(offsets, (Some(pending.base), Some(target_after)));
        }
        assert_eq!(pending.rows.len(), pending.draft_ids.len() + 1);
        trace.steps.push(Step {
            base: pending.base,
            history: pending.history,
            draft_ids: pending.draft_ids,
            considered_draft_ids: considered.to_vec(),
            committed_ids: committed.to_vec(),
            accepted,
            target_before: pending.base,
            target_after,
            draft_before: offsets.0,
            draft_after: offsets.1,
            rows: pending.rows,
            cache_before: pending.cache_before,
            cache_after,
        });
    });
    Ok(())
}
