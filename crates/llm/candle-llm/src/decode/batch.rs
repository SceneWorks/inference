//! Synchronous dynamic batching (story 7255).
//!
//! Throughput on a single CUDA stream comes from the **batch dimension**, not threads:
//! [`generate_batch`] packs N requests into one forward step so a batch of differing-length prompts
//! decodes under one device context with throughput that scales with batch occupancy — while each
//! row's output is **identical to running that request alone**.
//!
//! The host-side policy (admission, per-sequence stop/length retirement) is the backend-neutral
//! [`core_llm::schedule::Scheduler`] (landed for MLX by story 7167 and reused verbatim here); this
//! module owns only the Candle tensors that policy drives. The batch is assembled, **left-padded** to
//! a common width, prefilled together, and decoded in lockstep; finished sequences are retired and
//! the cache compacted ([`KvCache::retain_sequences`]) so the next step runs a smaller batch.
//!
//! ## Why outputs match batch-1
//! Left-padding right-aligns every sequence's real tokens, and each row carries its **own** absolute
//! RoPE positions (`prompt token i → position i`) plus an additive mask that blocks the left-pad
//! region. RoPE attention scores depend only on the *relative* offset between query and key, so
//! shifting a sequence within the padded width leaves its intra-sequence attention unchanged, and the
//! masked pad keys never contribute — the per-row logits equal the batch-1 logits, hence identical
//! sampling. (At batch > 1 the batched matmul/attention kernels reduce in a different order, so on a
//! GPU results differ at sub-ULP — enough to occasionally flip a greedy near-tie; that is numerical,
//! not a logic error.)
//!
//! Glimmer BF16 and W8A16 do not have that difference. Each sequence prefills in the tiles of its
//! single request, multiplied apart from the other sequences and straight into its row of the
//! wave cache (`PrefilledWave`). The decode steps then give it the bits of batch-1 decoding
//! whichever sequences join or retire (`CausalLm::decode_logits_left_padded`).
//!
//! ## Scope
//! This is *synchronous* dynamic batching: a batch decodes in lockstep to completion, with
//! retirement. *Iteration-level* continuous batching — admitting a new request mid-flight, which
//! needs ragged query lengths / chunked prefill — rides on the paged cache (story 7257); the
//! [`Scheduler`] already carries per-sequence offsets so that lands without reworking the policy.

use candle_core::{DType, Device, Tensor};
use candle_layers::attention::AttnMask;

use core_llm::schedule::{Scheduler, SeqId, SeqSpec};
use core_llm::FinishReason as CoreFinish;

use crate::decode::stream::{default_seed, FinishReason, GenerationOutput, StreamEvent};
use crate::decode::{record_lane_token, CancelFlag, LaneStep};
use crate::error::{Error, Result};
use crate::models::CausalLm;
use crate::primitives::kv_cache::KvCache;
use crate::primitives::sampler::{sample, SamplingParams, SplitMix64};
use crate::primitives::StepKvCache;

/// The pad token id stuffed into the left-pad region. Any in-vocabulary id works — the attention mask
/// blocks these positions and their outputs are never read — so `0` is a safe choice.
const PAD_ID: u32 = 0;

/// Additive-mask fill for a blocked attention position: a large finite negative (matching the
/// `attention` module's convention — avoids `-inf` propagation through the softmax kernel).
const MASK_NEG: f32 = -1e30;

/// One request in a batch. Mirrors the per-request knobs of a single
/// [`GenerationConfig`](crate::decode::GenerationConfig); each sequence carries its own sampling,
/// seed, budget, and stop tokens.
#[derive(Clone, Debug)]
pub struct BatchRequest {
    /// Prompt token ids (already rendered + tokenized). Must be non-empty.
    pub prompt_ids: Vec<i32>,
    /// Sampling knobs for this sequence.
    pub sampling: SamplingParams,
    /// RNG seed; `None` ⇒ a fresh per-call seed. An explicit seed reproduces the batch-1 run.
    pub seed: Option<u64>,
    /// Maximum new tokens for this sequence.
    pub max_new_tokens: usize,
    /// Token ids that stop this sequence when sampled (excluded from its output).
    pub stop_tokens: Vec<i32>,
}

/// Result and forward telemetry returned by [`generate_embeds_batch_with_cancels`].
#[derive(Clone, Debug)]
pub struct BatchedEmbedsOutcome {
    /// Per-request generated token sequences and finish reasons (in request order).
    pub outputs: Vec<GenerationOutput>,
    /// Prefill forwards executed per request (`1` for the batched prefill).
    pub prefill_forwards: Vec<u64>,
    /// Decode forwards executed per request (excluding the batched prefill forward).
    pub decode_steps: Vec<u64>,
}

/// Request carrying pre-spliced input embeddings and optional Gemma 4 vision-span block IDs for
/// one row in a left-padded batched run ([`generate_embeds_batch`]).
#[derive(Clone, Debug)]
pub struct EmbedsBatchRequest {
    /// Core scheduling/sampling configuration (expanded `prompt_ids` length must match `embeds`).
    pub request: BatchRequest,
    /// Precomputed input embeddings `[prompt_len, hidden]` in the decoder's compute dtype.
    pub embeds: Tensor,
    /// Per-token bidirectional vision block ID (`-1` for non-vision, `0, 1, ...` per image/frame).
    pub block_ids: Vec<i32>,
}

/// Per-sequence host state living alongside its row in the batch.
struct Lane {
    seq: SeqId,
    /// Left-pad width for this row (constant for the sequence's lifetime).
    pad_len: i32,
    rng: SplitMix64,
    params: SamplingParams,
    /// Prompt + generated tokens — the repetition-penalty window the sampler reads.
    history: Vec<i32>,
    /// The most recently sampled token, awaiting its feed into the next decode step.
    next_token: i32,
}

/// Generate for a batch of requests in one continuous-batched run, returning a [`GenerationOutput`]
/// per request (in request order). `on_event` receives `(request_index, event)` as each row streams —
/// the per-sequence analog of the single [`generate`](crate::decode::generate) callback.
///
/// Returns [`Error::Canceled`] if `cancel` is already set before any inference; a mid-stream cancel
/// stops promptly, and any still-running rows finish [`FinishReason::Cancelled`] with their partial
/// output.
pub fn generate_batch(
    model: &CausalLm,
    requests: &[BatchRequest],
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<GenerationOutput>> {
    if requests.is_empty() {
        return Err(Error::Msg("generate_batch: no requests".into()));
    }
    for (i, r) in requests.iter().enumerate() {
        if r.prompt_ids.is_empty() {
            return Err(Error::Msg(format!(
                "generate_batch: request {i} has an empty prompt"
            )));
        }
    }
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    if model.decodes_waves_in_fixed_order() {
        // The tiles of a single text request.
        let mut tiles = |i: usize, start: usize| {
            let ids = &requests[i].prompt_ids[start..];
            let tile = &ids[..ids.len().min(crate::models::llama::GLIMMER_BLOCK)];
            let ids = crate::primitives::input_ids(tile, model.device())?;
            Ok(Some(model.embed(&ids)?))
        };
        return Ok(
            PrefilledWave::new(model, requests, &mut tiles, &[], cancel)?
                .decode(model, &[], cancel, on_event, &mut [])?
                .outputs,
        );
    }

    let n = requests.len();
    let device = model.device().clone();
    let dtype = model.compute_dtype();
    let max_prompt = requests.iter().map(|r| r.prompt_ids.len()).max().unwrap() as i32;

    let (mut sched, lanes) = admit_lanes(&requests.iter().collect::<Vec<_>>(), max_prompt as usize);

    let mut cache: Box<dyn KvCache> = Box::new(model.new_cache());

    // ---- Prefill: left-pad every prompt to `max_prompt` and run one batched forward. ----
    let (ids, positions, mask_h) = build_prefill(requests, max_prompt);
    let ids = Tensor::from_vec(ids, (n, max_prompt as usize), &device)?;
    let tables = model.rope_tables(&positions, n as i32, max_prompt)?;
    let mp = max_prompt as usize;
    let mask = Tensor::from_vec(mask_h, (n, 1, mp, mp), &device)?.to_dtype(dtype)?;
    let logits = model.decode_logits_masked(&ids, cache.as_mut(), &tables, &mask)?;

    Ok(finish_batch_from_prefill(
        model,
        &mut sched,
        lanes,
        cache,
        &logit_rows(&logits)?,
        &[],
        cancel,
        on_event,
        &mut [],
    )?
    .outputs)
}

/// Left-padded batched generation from precomputed per-request embeddings (`[prompt_len, hidden]`),
/// preserving Gemma 4 per-layer-type sliding bidirectional vision attention during prefill and
/// lockstep cached decode afterwards.
pub fn generate_embeds_batch(
    model: &CausalLm,
    requests: &[EmbedsBatchRequest],
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<GenerationOutput>> {
    Ok(generate_embeds_batch_with_cancels(model, requests, &[], cancel, on_event)?.outputs)
}

/// [`generate_embeds_batch`] with per-lane cancellation flags (`cancels`, empty or `requests.len()`)
/// and per-request prefill/decode forward tallies ([`BatchedEmbedsOutcome`]).
pub fn generate_embeds_batch_with_cancels(
    model: &CausalLm,
    requests: &[EmbedsBatchRequest],
    cancels: &[CancelFlag],
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<BatchedEmbedsOutcome> {
    generate_controlled_batch(model, requests, cancels, cancel, on_event, &mut [])
}

/// Per-row state kept in original order, even when an earlier row retires.
pub(crate) struct LaneControl<'a> {
    pub halt: &'a std::cell::Cell<bool>,
    pub mask: Option<&'a mut dyn crate::decode::ConstraintMask>,
}

/// Admit every request, `SeqId(i)` for request `i`, and left-pad its lane to `max_prompt`.
fn admit_lanes(requests: &[&BatchRequest], max_prompt: usize) -> (Scheduler, Vec<Lane>) {
    let mut sched = Scheduler::new();
    let lanes = requests
        .iter()
        .map(|r| Lane {
            seq: sched.admit(SeqSpec::new(
                r.prompt_ids.clone(),
                r.max_new_tokens,
                r.stop_tokens.clone(),
            )),
            pad_len: (max_prompt - r.prompt_ids.len()) as i32,
            rng: SplitMix64::new(r.seed.unwrap_or_else(default_seed)),
            params: r.sampling.for_prompt(r.prompt_ids.len()),
            history: r.prompt_ids.clone(),
            next_token: 0,
        })
        .collect();
    (sched, lanes)
}

/// The prompts of a [`PrefilledWave`].
pub(crate) trait LanePrompts {
    /// Embeddings `[1, rows, hidden]` of the tile that starts at position `start` of request
    /// `i`, or `None` if that sequence ends there without its last logits.
    fn next_tile(&mut self, i: usize, start: usize) -> Result<Option<Tensor>>;

    /// Request `i` failed in its layers. An error returned here fails the whole wave.
    fn end(&mut self, _i: usize, error: Error) -> Result<()> {
        Err(error)
    }
}

impl<F: FnMut(usize, usize) -> Result<Option<Tensor>>> LanePrompts for F {
    fn next_tile(&mut self, i: usize, start: usize) -> Result<Option<Tensor>> {
        self(i, start)
    }
}

/// A wave whose sequences each prefilled in the tiles of their single request, for the modes in
/// [`CausalLm::decodes_waves_in_fixed_order`].
pub(crate) struct PrefilledWave {
    sched: Scheduler,
    lanes: Vec<Lane>,
    cache: StepKvCache,
    logits: Vec<Option<Tensor>>,
}

impl PrefilledWave {
    /// Each pass over the layers takes one tile of every prompt that still has one, so streamed
    /// layers load once per pass and not once per prompt. No product spans two prompts. Each
    /// writes its own part of the wave cache, so nothing is copied and no second cache exists.
    /// `cancels[i]` stops prompt `i` alone, also between layers.
    pub(crate) fn new(
        model: &CausalLm,
        requests: &[BatchRequest],
        prompts: &mut dyn LanePrompts,
        cancels: &[CancelFlag],
        cancel: &CancelFlag,
    ) -> Result<Self> {
        let refs: Vec<_> = requests.iter().collect();
        let width = refs.iter().map(|r| r.prompt_ids.len()).max().unwrap_or(0);
        let budget = refs.iter().map(|r| r.max_new_tokens).max().unwrap_or(0);
        let (sched, lanes) = admit_lanes(&refs, width);
        let mut cache = model.new_static_cache_batched(requests.len(), width + budget)?;
        let mut logits: Vec<Option<Tensor>> = vec![None; lanes.len()];
        // Each prompt still reading, how far it has read, and its part of the cache.
        let mut reading = lanes
            .iter()
            .enumerate()
            .map(|(i, lane)| Ok((i, 0, cache.lane(i, lane.pad_len as usize)?)))
            .collect::<Result<Vec<_>>>()?;
        while !reading.is_empty() {
            let mut tiles = Vec::with_capacity(reading.len());
            let mut at = Vec::with_capacity(reading.len());
            for (i, start, own) in &mut reading {
                if cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let flag = cancels.get(*i).unwrap_or(cancel);
                if flag.is_cancelled() {
                    continue;
                }
                let _scope = crate::decode::cancel::cancel_scope(flag);
                let Some(tile) = prompts.next_tile(*i, *start)? else {
                    continue;
                };
                *start += tile.dim(1)?;
                at.push((*i, *start));
                tiles.push((tile, own, flag));
            }
            if tiles.is_empty() {
                break;
            }
            let mut hidden = model.prefill_tiles(tiles)?.into_iter().zip(at).peekable();
            let mut kept = Vec::with_capacity(reading.len());
            for lane in reading {
                let Some((h, (i, end))) = hidden.next_if(|(_, (i, _))| *i == lane.0) else {
                    continue;
                };
                match h {
                    Ok(h) if end == requests[i].prompt_ids.len() => {
                        logits[i] = Some(model.last_position_logits(&h)?);
                    }
                    Ok(_) => kept.push(lane),
                    // Its own cancellation ends only this sequence.
                    Err(Error::Canceled) if !cancel.is_cancelled() => {}
                    Err(error) => prompts.end(i, error)?,
                }
            }
            reading = kept;
        }
        cache.lanes_written(width)?;
        Ok(Self {
            sched,
            lanes,
            cache,
            logits,
        })
    }

    /// The last logits of request `i` and its row of the cache.
    #[cfg(test)]
    pub(crate) fn lane_for_test(&self, i: usize) -> (&Tensor, StepKvCache) {
        let mut own = self.cache.lane(i, 0).unwrap();
        own.lanes_written(self.cache.offset() as usize).unwrap();
        (self.logits[i].as_ref().unwrap(), own)
    }

    pub(crate) fn decode(
        mut self,
        model: &CausalLm,
        cancels: &[CancelFlag],
        cancel: &CancelFlag,
        on_event: &mut dyn FnMut(usize, StreamEvent),
        controls: &mut [LaneControl<'_>],
    ) -> Result<BatchedEmbedsOutcome> {
        finish_batch_from_prefill(
            model,
            &mut self.sched,
            self.lanes,
            Box::new(self.cache),
            &self.logits,
            cancels,
            cancel,
            on_event,
            controls,
        )
    }
}

/// One last-logits row `[1, vocab]` per sequence of a batched prefill.
fn logit_rows(logits: &Tensor) -> Result<Vec<Option<Tensor>>> {
    (0..logits.dim(0)?)
        .map(|row| Ok(Some(logits.narrow(0, row, 1)?)))
        .collect()
}

pub(crate) fn generate_controlled_batch(
    model: &CausalLm,
    requests: &[EmbedsBatchRequest],
    cancels: &[CancelFlag],
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
    controls: &mut [LaneControl<'_>],
) -> Result<BatchedEmbedsOutcome> {
    if !controls.is_empty() && controls.len() != requests.len() {
        return Err(Error::Msg("invalid batch controls".into()));
    }
    if requests.is_empty() {
        return Err(Error::Msg("generate_embeds_batch: no requests".into()));
    }
    if !cancels.is_empty() && cancels.len() != requests.len() {
        return Err(Error::Msg(format!(
            "generate_embeds_batch: expected {} per-request cancel flags, got {}",
            requests.len(),
            cancels.len()
        )));
    }
    for (i, r) in requests.iter().enumerate() {
        let plen = r.request.prompt_ids.len();
        if plen == 0 {
            return Err(Error::Msg(format!(
                "generate_embeds_batch: request {i} has an empty prompt"
            )));
        }
        let (rows, _) = r.embeds.dims2()?;
        if rows != plen || r.block_ids.len() != plen {
            return Err(Error::Msg(format!(
                "generate_embeds_batch: request {i} mismatch: prompt={plen}, embeds={rows}, block_ids={}",
                r.block_ids.len()
            )));
        }
    }
    if cancel.is_cancelled()
        || (!cancels.is_empty() && cancels.iter().all(CancelFlag::is_cancelled))
    {
        return Err(Error::Canceled);
    }

    let n = requests.len();
    let device = model.device().clone();
    let dtype = model.compute_dtype();
    let max_prompt = requests
        .iter()
        .map(|r| r.request.prompt_ids.len())
        .max()
        .unwrap() as i32;
    let mp = max_prompt as usize;
    let hidden = requests[0].embeds.dim(1)?;
    let batch_refs: Vec<BatchRequest> = requests.iter().map(|r| r.request.clone()).collect();
    if model.decodes_waves_in_fixed_order() {
        // The tiles of a single request that brings its own embeddings.
        let mut tiles = |i: usize, start: usize| {
            let embeds = &requests[i].embeds;
            let len = (embeds.dim(0)? - start).min(crate::models::llama::GLIMMER_BLOCK);
            Ok(Some(embeds.narrow(0, start, len)?.unsqueeze(0)?))
        };
        return PrefilledWave::new(model, &batch_refs, &mut tiles, cancels, cancel)?
            .decode(model, cancels, cancel, on_event, controls);
    }
    let (mut sched, lanes) = admit_lanes(&batch_refs.iter().collect::<Vec<_>>(), mp);

    if model.config().architecture == core_llm::model_config::Architecture::Glimmer {
        let capacity = mp
            + requests
                .iter()
                .map(|r| r.request.max_new_tokens)
                .max()
                .unwrap_or_default();
        let mut cache = model.new_static_cache_batched(n, capacity)?;
        // Build just the current rows, with the diagonal always open in
        // padding. Bound the host additive mask independently of context.
        let block = (32usize << 20)
            .checked_div(n * mp)
            .unwrap_or(1)
            .clamp(1, crate::models::llama::GLIMMER_BLOCK);
        let mut last = None;
        for start in (0..mp).step_by(block) {
            if cancel.is_cancelled()
                || (!cancels.is_empty() && cancels.iter().all(CancelFlag::is_cancelled))
            {
                return Err(Error::Canceled);
            }
            let end = (start + block).min(mp);
            let len = end - start;
            let mut rows = Vec::with_capacity(n);
            let mut positions = Vec::with_capacity(n * len);
            let mut mask = Vec::with_capacity(n * len * end);
            for (lane, r) in lanes.iter().zip(requests) {
                let pad = lane.pad_len as usize;
                let zeros = pad.saturating_sub(start).min(len);
                let real = len - zeros;
                let row = if real == 0 {
                    Tensor::zeros((len, hidden), dtype, &device)?
                } else {
                    let row = r.embeds.narrow(0, start.saturating_sub(pad), real)?;
                    if zeros == 0 {
                        row
                    } else {
                        Tensor::cat(&[Tensor::zeros((zeros, hidden), dtype, &device)?, row], 0)?
                    }
                };
                rows.push(row);
                for q in start..end {
                    positions.push(q.saturating_sub(pad) as i32);
                    mask.extend((0..end).map(|k| {
                        if k == q || (k >= pad && k <= q) {
                            0.
                        } else {
                            MASK_NEG
                        }
                    }));
                }
            }
            let tables = model.rope_tables(&positions, n as i32, len as i32)?;
            let mask = Tensor::from_vec(mask, (n, 1, len, end), &device)?.to_dtype(dtype)?;
            last = Some(model.decode_logits_from_embeds_vision(
                &Tensor::stack(&rows, 0)?,
                &mut cache,
                &tables,
                AttnMask::Additive(&mask),
                None,
            )?);
        }
        let mut outcome = finish_batch_from_prefill(
            model,
            &mut sched,
            lanes,
            Box::new(cache),
            &logit_rows(&last.unwrap())?,
            cancels,
            cancel,
            on_event,
            controls,
        )?;
        outcome.prefill_forwards.fill(mp.div_ceil(block) as u64);
        return Ok(outcome);
    }
    let mut cache: Box<dyn KvCache> = Box::new(model.new_cache());

    // Build padded [B, mp, hidden] embeddings, per-row RoPE positions, full causal mask, and
    // Gemma 4 sliding bidirectional vision mask.
    let (_ids, positions, mask_h) = build_prefill(&batch_refs, max_prompt);
    let mut padded_rows = Vec::with_capacity(n);
    let mut pad_lens = Vec::with_capacity(n);
    let mut block_refs = Vec::with_capacity(n);
    for r in requests {
        let plen = r.request.prompt_ids.len();
        let pad = mp - plen;
        pad_lens.push(pad);
        block_refs.push(r.block_ids.as_slice());
        let row = r.embeds.to_dtype(dtype)?.to_device(&device)?;
        if pad == 0 {
            padded_rows.push(row.unsqueeze(0)?);
        } else {
            let zeros = Tensor::zeros((pad, hidden), dtype, &device)?;
            padded_rows.push(Tensor::cat(&[&zeros, &row], 0)?.unsqueeze(0)?);
        }
    }
    let row_refs: Vec<&Tensor> = padded_rows.iter().collect();
    let padded_embeds = Tensor::cat(&row_refs, 0)?;
    let tables = model.rope_tables(&positions, n as i32, max_prompt)?;
    let full_mask = Tensor::from_vec(mask_h, (n, 1, mp, mp), &device)?.to_dtype(dtype)?;
    let sliding_mask = model.gemma4_sliding_mask(&block_refs, &pad_lens, mp)?;

    let logits = model.decode_logits_from_embeds_vision(
        &padded_embeds,
        cache.as_mut(),
        &tables,
        AttnMask::Additive(&full_mask),
        sliding_mask.as_ref(),
    )?;

    finish_batch_from_prefill(
        model,
        &mut sched,
        lanes,
        cache,
        &logit_rows(&logits)?,
        cancels,
        cancel,
        on_event,
        controls,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_batch_from_prefill(
    model: &CausalLm,
    sched: &mut Scheduler,
    lanes: Vec<Lane>,
    mut cache: Box<dyn KvCache>,
    logits: &[Option<Tensor>],
    cancels: &[CancelFlag],
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
    controls: &mut [LaneControl<'_>],
) -> Result<BatchedEmbedsOutcome> {
    let n = lanes.len();
    let seq_ids: Vec<SeqId> = lanes.iter().map(|l| l.seq).collect();
    let device = model.device().clone();
    let dtype = model.compute_dtype();
    let prefill_forwards = vec![1u64; n];
    let mut decode_steps = vec![0u64; n];

    // Sample the first token per sequence; keep the lanes that did not immediately retire.
    let mut active: Vec<Lane> = Vec::new();
    let mut keep: Vec<i32> = Vec::new();
    for ((ri, mut lane), row) in lanes.into_iter().enumerate().zip(logits) {
        let row = row.as_ref().filter(|_| {
            !cancel.is_cancelled() && !cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
        });
        let Some(row) = row else {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: 0,
                },
            );
            continue;
        };
        if !sched.is_active(lane.seq) {
            // Zero-budget sequence: admitted already finished, never generates.
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::MaxTokens,
                    generated: 0,
                },
            );
            continue;
        }
        let tok = sample_row(row, 0, &mut lane, controls)?;
        if matches!(
            apply_token(sched, &mut lane, tok, on_event),
            LaneStep::Continue
        ) && !controls.get(lane.seq.0).is_some_and(|c| c.halt.get())
        {
            keep.push(ri as i32);
            active.push(lane);
        }
    }
    // Compact away any sequence that finished or cancelled during prefill before the first decode step.
    if !keep.is_empty() && keep.len() < n {
        cache.retain_sequences(&keep)?;
    }

    // ---- Decode: lockstep, one token per active sequence per step, retiring + compacting. ----
    while !active.is_empty() {
        if cancel.is_cancelled() {
            for lane in &active {
                let generated = sched.generated(lane.seq).len();
                on_event(
                    lane.seq.0,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated,
                    },
                );
            }
            break;
        }
        if !cancels.is_empty() {
            let prev_len = active.len();
            let mut keep_rows = Vec::with_capacity(prev_len);
            let mut survivors = Vec::with_capacity(prev_len);
            for (row, lane) in std::mem::take(&mut active).into_iter().enumerate() {
                if cancels[lane.seq.0].is_cancelled() {
                    let generated = sched.generated(lane.seq).len();
                    on_event(
                        lane.seq.0,
                        StreamEvent::Done {
                            reason: FinishReason::Cancelled,
                            generated,
                        },
                    );
                } else {
                    keep_rows.push(row as i32);
                    survivors.push(lane);
                }
            }
            active = survivors;
            if active.is_empty() {
                break;
            }
            if active.len() < prev_len {
                cache.retain_sequences(&keep_rows)?;
            }
        }

        let b = active.len();
        let width = cache.offset(); // cached columns so far; the new token lands at `width`
        let k_total = width + 1;

        let feed: Vec<u32> = active.iter().map(|l| l.next_token as u32).collect();
        let feed = Tensor::from_vec(feed, (b, 1), &device)?;
        // Per-row absolute position of the token being fed: prompt_len + (#tokens already cached).
        let positions: Vec<i32> = active
            .iter()
            .map(|l| sched.offset(l.seq) as i32 - 1)
            .collect();
        let tables = model.rope_tables(&positions, b as i32, 1)?;

        for lane in &active {
            decode_steps[lane.seq.0] += 1;
        }
        let step_logits = if model.decodes_waves_in_fixed_order() {
            let pads: Vec<_> = active.iter().map(|l| l.pad_len as u32).collect();
            model.decode_logits_left_padded(&feed, cache.as_mut(), &tables, &pads)?
        } else {
            let mask = decode_mask(&active, k_total, dtype, &device)?;
            model.decode_logits_masked(&feed, cache.as_mut(), &tables, &mask)?
        };

        let mut next_keep: Vec<i32> = Vec::new();
        let mut next_active: Vec<Lane> = Vec::new();
        for (row, mut lane) in std::mem::take(&mut active).into_iter().enumerate() {
            let tok = sample_row(&step_logits, row, &mut lane, controls)?;
            if matches!(
                apply_token(sched, &mut lane, tok, on_event),
                LaneStep::Continue
            ) && !controls.get(lane.seq.0).is_some_and(|c| c.halt.get())
            {
                next_keep.push(row as i32);
                next_active.push(lane);
            }
        }
        if next_active.is_empty() {
            break;
        }
        if next_active.len() < b {
            cache.retain_sequences(&next_keep)?;
        }
        active = next_active;
    }

    // ---- Assemble per-request outputs in request order. ----
    let outputs = seq_ids
        .iter()
        .map(|&seq| GenerationOutput {
            tokens: sched.generated(seq).to_vec(),
            finish_reason: if controls.get(seq.0).is_some_and(|c| c.halt.get()) {
                FinishReason::StopToken
            } else {
                match sched.finish_reason(seq) {
                    Some(CoreFinish::Stop) => FinishReason::StopToken,
                    Some(CoreFinish::Length) => FinishReason::MaxTokens,
                    // `None` ⇒ still active when a cancel broke the loop.
                    _ => FinishReason::Cancelled,
                }
            },
        })
        .collect();
    Ok(BatchedEmbedsOutcome {
        outputs,
        prefill_forwards,
        decode_steps,
    })
}

/// Build the left-padded prefill inputs: token ids (u32), per-row RoPE positions, and the additive
/// `[n, 1, max_prompt, max_prompt]` attention mask (host f32, row-major).
fn build_prefill(requests: &[BatchRequest], max_prompt: i32) -> (Vec<u32>, Vec<i32>, Vec<f32>) {
    let n = requests.len();
    let mp = max_prompt as usize;
    let mut ids = Vec::with_capacity(n * mp);
    let mut positions = Vec::with_capacity(n * mp);
    let mut mask = Vec::with_capacity(n * mp * mp);
    for r in requests {
        let pad = mp - r.prompt_ids.len();
        for c in 0..mp {
            if c < pad {
                ids.push(PAD_ID);
                positions.push(0);
            } else {
                ids.push(r.prompt_ids[c - pad] as u32);
                positions.push((c - pad) as i32);
            }
        }
        let pad = pad as i32;
        for i in 0..max_prompt {
            for j in 0..max_prompt {
                // Causal, and a key is attendable only if it is a real (non-pad) token. The diagonal
                // is always allowed so a pure-padding query row never attends an all-masked set
                // (which would yield NaN); such rows are discarded anyway.
                let ok = j <= i && (j >= pad || j == i);
                mask.push(if ok { 0.0 } else { MASK_NEG });
            }
        }
    }
    (ids, positions, mask)
}

/// Build the decode-step additive mask `[b, 1, 1, k_total]`: the single new (real) query attends
/// every cached key except this row's left-pad region.
fn decode_mask(active: &[Lane], k_total: i32, dtype: DType, device: &Device) -> Result<Tensor> {
    let b = active.len();
    let mut mask = Vec::with_capacity(b * k_total as usize);
    for lane in active {
        for j in 0..k_total {
            mask.push(if j >= lane.pad_len { 0.0 } else { MASK_NEG });
        }
    }
    Ok(Tensor::from_vec(mask, (b, 1, 1, k_total as usize), device)?.to_dtype(dtype)?)
}

/// Sample the token for batch row `row` of a `[b, vocab]` logits tensor, using the lane's own sampler
/// state (identical call to the single-sequence path ⇒ identical token for identical logits).
fn sample_row(
    logits: &Tensor,
    row: usize,
    lane: &mut Lane,
    controls: &mut [LaneControl<'_>],
) -> Result<i32> {
    let lg = logits.narrow(0, row, 1)?; // [1, vocab]
    let mask = controls.get_mut(lane.seq.0).and_then(|c| c.mask.as_mut());
    if let Some(mask) = mask {
        let token = sample(
            &lg,
            &lane.history,
            &lane.params,
            &mut lane.rng,
            Some(mask.allowed()),
        )?;
        mask.accept(token);
        Ok(token)
    } else {
        sample(&lg, &lane.history, &lane.params, &mut lane.rng, None)
    }
}

/// Record `tok` for `lane` through the scheduler and emit its stream events, mirroring the
/// single-sequence loop: a stop token retires the lane (excluded, no `Token` event); otherwise the
/// token is emitted + kept, and a filled budget retires the lane after including it.
fn apply_token(
    sched: &mut Scheduler,
    lane: &mut Lane,
    tok: i32,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> LaneStep {
    record_lane_token(
        sched,
        lane.seq,
        lane.seq.0,
        tok,
        &mut lane.history,
        &mut lane.next_token,
        on_event,
    )
}
