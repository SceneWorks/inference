//! Iteration-level continuous batching (story 7347; the Candle port of mlx-llm sc-7281).
//!
//! [`generate_batch`](crate::decode::generate_batch) (story 7255) is *synchronous*: a batch is
//! assembled, left-padded, decoded in lockstep to completion, and only then does the next batch start.
//! [`generate_continuous`] is *iteration-level*: it keeps up to `max_batch` sequences decoding at once
//! over **per-sequence** [`PagedKvCache`]s on one shared [`BlockPool`], and the moment a sequence
//! retires it prefills a waiting request into the freed slot — the batch never drains, and there is no
//! left-padding (each sequence attends only its own real KV). The host-side admission / retirement
//! policy is the backend-neutral [`core_llm::schedule::Scheduler`]; this module owns only the tensors.
//!
//! ## Two modes — an irreducible tradeoff (see [`BatchExactness`])
//! On a GPU, bit-exactness to a batch-1 run and throughput-scaling-with-occupancy are **mutually
//! exclusive**: the throughput win of batching *is* the restructured matmul reduction (amortizing the
//! weight reads across the batch), which is exactly what perturbs the floating-point result (Candle's
//! bf16 matmul is not M-invariant — the same caveat the batched and prefix-reuse paths already carry).
//! So:
//! - [`BatchExactness::Exact`] runs each sequence as its own batch-1 forward
//!   ([`CausalLm::decode_logits`] on that sequence's cache): **byte-identical** to running the
//!   request alone. The bit-exact equality assertions run against this mode.
//! - [`BatchExactness::Throughput`] batches the projections / MLP / lm_head and runs only attention
//!   per-sequence ([`CausalLm::decode_logits_per_seq`]): throughput scales with occupancy, at the
//!   cost of a row *tracking* (not matching) its batch-1 run — like `generate_batch`.
//!
//! Both modes get iteration-level admission (admit-on-retire) and per-sequence paged attention (no
//! padding mask, no max-context reservation).

use std::cell::RefCell;
use std::rc::Rc;

use candle_core::{Device, Tensor};

use core_llm::schedule::{Scheduler, SeqId, SeqSpec};
use core_llm::FinishReason as CoreFinish;

use crate::decode::batch::BatchRequest;
use crate::decode::cancel::{cancel_scope, CancelFlag};
use crate::decode::stream::{
    default_seed, ConstraintMask, FinishReason, GenerationOutput, StreamEvent,
};
use crate::decode::{record_lane_token_with_stop, LaneStep};
use crate::error::{Error, Result};
use crate::models::{CausalLm, Qwen35Cache, Qwen35Model};
use crate::primitives::input_ids;
use crate::primitives::kv_cache::KvCache;
use crate::primitives::sampler::{sample, SamplingParams, SplitMix64};
use crate::primitives::{BlockPool, PagedKvCache};

/// Numerical mode for [`generate_continuous`]'s decode forward — a throughput/exactness tradeoff that
/// is fundamental, not an implementation choice (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchExactness {
    /// Each sequence is decoded as its own batch-1 forward, so a row's output is **byte-identical** to
    /// running that request alone. Throughput does not scale with occupancy. The default, and the mode
    /// the bit-exact equality assertions run against.
    #[default]
    Exact,
    /// The projections, MLP, and lm_head are **batched** over the active sequences and only attention
    /// runs per-sequence. Throughput scales with occupancy (weight reads amortized across the batch),
    /// but a row only **tracks** its batch-1 run — the batched matmul is not M-invariant on a GPU, so
    /// the logits diverge at sub-ULP (the same class as the `generate_batch` caveat).
    Throughput,
}

/// Configuration for [`generate_continuous`].
#[derive(Clone, Debug)]
pub struct ContinuousConfig {
    /// Maximum number of sequences decoding concurrently. Requests beyond this wait in admission order
    /// and fill a slot the instant one retires.
    pub max_batch: usize,
    /// Tokens per block in the shared paged-KV [`BlockPool`].
    pub block_size: usize,
    /// Numerical mode (see [`BatchExactness`]).
    pub exactness: BatchExactness,
}

impl Default for ContinuousConfig {
    fn default() -> Self {
        Self {
            max_batch: 8,
            block_size: 16,
            exactness: BatchExactness::Exact,
        }
    }
}

/// Prefill output of one slot admitted into the hybrid [`Qwen35Model`] continuous loop.
pub(crate) struct PrefilledHybridSlot {
    pub cache: Qwen35Cache,
    pub logits: Tensor,
    pub history: Vec<i32>,
    pub position_delta: i32,
}

pub(crate) enum HybridPrefillError {
    Backend(Error),
    Core(core_llm::Error),
}

pub(crate) type HybridPrefillFn<'a> = Box<
    dyn FnOnce(
            &Qwen35Model,
            &Rc<RefCell<BlockPool>>,
        ) -> std::result::Result<PrefilledHybridSlot, HybridPrefillError>
        + 'a,
>;

/// One request slot scheduled into [`generate_continuous_qwen35_slots`]. Prefill is deferred until
/// slot admission so at most one slot's vision/prefill workspace is live at a time.
pub(crate) struct HybridContinuousSlot<'a> {
    pub request: BatchRequest,
    /// Admitted prompt length (expanded multimodal token count when known) used if the slot
    /// retires before `prefill` executes (`max_new_tokens == 0` or pre-admission cancel).
    pub prompt_len: usize,
    pub cancel: CancelFlag,
    pub constraint: Option<&'a mut dyn ConstraintMask>,
    pub should_stop: Option<&'a dyn Fn() -> bool>,
    pub prefill: HybridPrefillFn<'a>,
}

/// Per-request result and telemetry returned by [`generate_continuous_qwen35_slots`].
#[derive(Clone, Debug)]
pub(crate) struct HybridContinuousOutput {
    pub output: GenerationOutput,
    pub resolved_seed: Option<u64>,
    pub prompt_len: usize,
    pub target_forwards: u64,
    pub prefill_forwards: u64,
    pub decode_steps: u64,
}

/// Per-sequence host state for one in-flight slot, alongside its backend cache.
struct Lane<'a, C> {
    seq: SeqId,
    /// Request index == admission index == `seq.0`; kept explicit for the `on_event` callback.
    req_index: usize,
    cache: C,
    rng: SplitMix64,
    params: SamplingParams,
    /// Prompt + generated tokens (the repetition-penalty window the sampler reads).
    history: Vec<i32>,
    /// The token to feed at the next decode step (the most recently sampled token).
    next_token: i32,
    /// M-RoPE delta added to `cache.offset()` for post-vision decode positions (0 for text).
    position_delta: i32,
    constraint: Option<&'a mut dyn ConstraintMask>,
    should_stop: Option<&'a dyn Fn() -> bool>,
}

type PreparedLane<'a, C, L> = Result<Option<(Lane<'a, C>, L)>>;

trait ContinuousDriver<'a> {
    type Cache;
    type Logits;

    fn cancelled(&self, _ri: usize) -> bool {
        false
    }

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        sched: &mut Scheduler,
    ) -> PreparedLane<'a, Self::Cache, Self::Logits>;

    fn admit_wave(
        &mut self,
        wave: &[usize],
        seq_ids: &[SeqId],
        sched: &mut Scheduler,
        on_event: &mut dyn FnMut(usize, StreamEvent),
    ) -> Result<Vec<Lane<'a, Self::Cache>>> {
        let mut admitted = Vec::new();
        for &ri in wave {
            if let Some(lane) = admit_driver_lane(self, seq_ids, ri, sched, on_event)? {
                admitted.push(lane);
            }
        }
        Ok(admitted)
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, Self::Cache>]) -> Result<Vec<Self::Logits>>;

    fn sample_logits(
        &self,
        logits: &Self::Logits,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32>;
}

fn validate_continuous_args(
    requests: &[BatchRequest],
    config: &ContinuousConfig,
    cancel: &CancelFlag,
) -> Result<()> {
    if requests.is_empty() {
        return Err(Error::Msg("generate_continuous: no requests".into()));
    }
    if config.max_batch == 0 {
        return Err(Error::Msg(
            "generate_continuous: max_batch must be > 0".into(),
        ));
    }
    if config.block_size == 0 {
        return Err(Error::Msg(
            "generate_continuous: block_size must be > 0".into(),
        ));
    }
    for (i, r) in requests.iter().enumerate() {
        if r.prompt_ids.is_empty() {
            return Err(Error::Msg(format!(
                "generate_continuous: request {i} has an empty prompt"
            )));
        }
    }
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    Ok(())
}

fn generation_output(sched: &Scheduler, seq: SeqId) -> GenerationOutput {
    GenerationOutput {
        tokens: sched.generated(seq).to_vec(),
        finish_reason: match sched.finish_reason(seq) {
            Some(CoreFinish::Stop) => FinishReason::StopToken,
            Some(CoreFinish::Length) => FinishReason::MaxTokens,
            // `None` ⇒ still active when a cancel broke the loop (or never admitted).
            _ => FinishReason::Cancelled,
        },
    }
}

fn emit_lane_event(index: usize, event: StreamEvent, on_event: &mut dyn FnMut(usize, StreamEvent)) {
    if matches!(event, StreamEvent::Done { .. }) {
        core_llm::report_generation_phase_for(index, None);
    }
    on_event(index, event);
}

fn admit_driver_lane<'a, D: ContinuousDriver<'a> + ?Sized>(
    driver: &mut D,
    seq_ids: &[SeqId],
    ri: usize,
    sched: &mut Scheduler,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Option<Lane<'a, D::Cache>>> {
    let seq = seq_ids[ri];
    if !sched.is_active(seq) {
        on_event(
            ri,
            StreamEvent::Done {
                reason: FinishReason::MaxTokens,
                generated: 0,
            },
        );
        return Ok(None);
    }
    if driver.cancelled(ri) {
        on_event(
            ri,
            StreamEvent::Done {
                reason: FinishReason::Cancelled,
                generated: 0,
            },
        );
        return Ok(None);
    }
    let Some((mut lane, logits)) = driver.prepare_lane(ri, seq, sched)? else {
        return Ok(None);
    };
    let tok = {
        let mask = lane.constraint.as_mut().map(|c| c.allowed());
        driver.sample_logits(&logits, &lane.history, &lane.params, &mut lane.rng, mask)?
    };
    core_llm::report_generation_phase_for(
        lane.req_index,
        Some(core_llm::GenerationPhase::Generating),
    );
    Ok(
        match record_lane_token_with_stop(
            sched,
            lane.seq,
            lane.req_index,
            tok,
            &mut lane.history,
            &mut lane.next_token,
            lane.constraint.as_deref_mut(),
            lane.should_stop,
            on_event,
        ) {
            LaneStep::Continue => Some(lane),
            LaneStep::Done => None,
        },
    )
}

struct ContinuousState<'a, C> {
    seq_ids: Vec<SeqId>,
    lanes: Vec<Lane<'a, C>>,
    sched: Scheduler,
    next_req: usize,
    total_requests: usize,
    max_batch: usize,
}

fn admit_to_capacity<'a, D: ContinuousDriver<'a>>(
    driver: &mut D,
    state: &mut ContinuousState<'a, D::Cache>,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<()> {
    while state.lanes.len() < state.max_batch && state.next_req < state.total_requests {
        let avail = state.max_batch - state.lanes.len();
        let mut wave = Vec::with_capacity(avail);
        while wave.len() < avail && state.next_req < state.total_requests {
            wave.push(state.next_req);
            state.next_req += 1;
        }
        let admitted = driver.admit_wave(&wave, &state.seq_ids, &mut state.sched, on_event)?;
        state.lanes.extend(admitted);
    }
    Ok(())
}

fn run_continuous<'a, D: ContinuousDriver<'a>>(
    requests: &[BatchRequest],
    max_batch: usize,
    cancel: &CancelFlag,
    driver: &mut D,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<(Scheduler, Vec<SeqId>)> {
    let mut emit = |index, event| emit_lane_event(index, event, on_event);
    let on_event: &mut dyn FnMut(usize, StreamEvent) = &mut emit;

    let mut sched = Scheduler::new();
    let seq_ids: Vec<SeqId> = requests
        .iter()
        .map(|r| {
            sched.admit(SeqSpec::new(
                r.prompt_ids.clone(),
                r.max_new_tokens,
                r.stop_tokens.clone(),
            ))
        })
        .collect();

    let mut state = ContinuousState {
        seq_ids,
        lanes: Vec::new(),
        sched,
        next_req: 0,
        total_requests: requests.len(),
        max_batch,
    };
    admit_to_capacity(driver, &mut state, on_event)?;

    while !state.lanes.is_empty() {
        if cancel.is_cancelled() {
            break;
        }
        let mut kept = Vec::with_capacity(state.lanes.len());
        for lane in std::mem::take(&mut state.lanes) {
            if driver.cancelled(lane.req_index) {
                on_event(
                    lane.req_index,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: state.sched.generated(lane.seq).len(),
                    },
                );
            } else {
                kept.push(lane);
            }
        }
        state.lanes = kept;
        if state.lanes.is_empty() {
            admit_to_capacity(driver, &mut state, on_event)?;
            continue;
        }

        let per_lane = driver.step_logits(&mut state.lanes)?;
        let mut survivors: Vec<Lane<'a, D::Cache>> = Vec::with_capacity(state.lanes.len());
        for (mut lane, logits) in std::mem::take(&mut state.lanes).into_iter().zip(per_lane) {
            let tok = {
                let mask = lane.constraint.as_mut().map(|c| c.allowed());
                driver.sample_logits(&logits, &lane.history, &lane.params, &mut lane.rng, mask)?
            };
            core_llm::report_generation_phase_for(
                lane.req_index,
                Some(core_llm::GenerationPhase::Generating),
            );
            if let LaneStep::Continue = record_lane_token_with_stop(
                &mut state.sched,
                lane.seq,
                lane.req_index,
                tok,
                &mut lane.history,
                &mut lane.next_token,
                lane.constraint.as_deref_mut(),
                lane.should_stop,
                on_event,
            ) {
                survivors.push(lane);
            }
        }
        state.lanes = survivors;

        admit_to_capacity(driver, &mut state, on_event)?;
    }

    if cancel.is_cancelled() {
        for lane in &state.lanes {
            on_event(
                lane.req_index,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: state.sched.generated(lane.seq).len(),
                },
            );
        }
        for (ri, &seq) in state.seq_ids.iter().enumerate().skip(state.next_req) {
            let reason = match state.sched.finish_reason(seq) {
                Some(CoreFinish::Length) => FinishReason::MaxTokens,
                _ => FinishReason::Cancelled,
            };
            on_event(
                ri,
                StreamEvent::Done {
                    reason,
                    generated: 0,
                },
            );
        }
    }

    Ok((state.sched, state.seq_ids))
}

struct CausalDriver<'m, 'r> {
    model: &'m CausalLm,
    pool: Rc<RefCell<BlockPool>>,
    num_layers: usize,
    requests: &'r [BatchRequest],
    cancels: Vec<CancelFlag>,
    exactness: BatchExactness,
    device: Device,
}

impl<'a> ContinuousDriver<'a> for CausalDriver<'_, '_> {
    type Cache = PagedKvCache;
    type Logits = Tensor;

    fn cancelled(&self, ri: usize) -> bool {
        self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
    }

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        _sched: &mut Scheduler,
    ) -> PreparedLane<'a, PagedKvCache, Tensor> {
        let r = &self.requests[ri];
        let mut cache = PagedKvCache::with_pool(self.pool.clone(), self.num_layers);
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Prefilling));
        let logits =
            self.model
                .decode_logits(&input_ids(&r.prompt_ids, &self.device)?, &mut cache, 0)?;
        Ok(Some((
            Lane {
                seq,
                req_index: ri,
                cache,
                rng: SplitMix64::new(r.seed.unwrap_or_else(default_seed)),
                params: r.sampling.for_prompt(r.prompt_ids.len()),
                history: r.prompt_ids.clone(),
                next_token: 0,
                position_delta: 0,
                constraint: None,
                should_stop: None,
            },
            logits,
        )))
    }

    fn admit_wave(
        &mut self,
        wave: &[usize],
        seq_ids: &[SeqId],
        sched: &mut Scheduler,
        on_event: &mut dyn FnMut(usize, StreamEvent),
    ) -> Result<Vec<Lane<'a, PagedKvCache>>> {
        match self.exactness {
            BatchExactness::Exact => {
                let mut lanes = Vec::new();
                for &ri in wave {
                    if let Some(lane) = admit_driver_lane(self, seq_ids, ri, sched, on_event)? {
                        lanes.push(lane);
                    }
                }
                Ok(lanes)
            }
            BatchExactness::Throughput => {
                let requests = self.requests;
                admit_wave_grouped(
                    self,
                    requests,
                    seq_ids,
                    wave,
                    sched,
                    on_event,
                    |driver, len, group, _sched| {
                        // Batched prefill: `group.len()` fresh caches, one `decode_logits_per_seq` over `[g, len]`.
                        let g = group.len();
                        let mut caches: Vec<PagedKvCache> = (0..g)
                            .map(|_| {
                                PagedKvCache::with_pool(driver.pool.clone(), driver.num_layers)
                            })
                            .collect();
                        let ids: Vec<u32> = group
                            .iter()
                            .flat_map(|&ri| {
                                driver.requests[ri].prompt_ids.iter().map(|&t| t as u32)
                            })
                            .collect();
                        let ids = Tensor::from_vec(ids, (g, len), &driver.device)?;
                        // Each row's RoPE positions are `0..len` — a fresh prefill at offset 0.
                        let mut positions: Vec<i32> = Vec::with_capacity(g * len);
                        for _ in 0..g {
                            positions.extend(0..len as i32);
                        }
                        let logits = {
                            let mut crefs: Vec<&mut PagedKvCache> = caches.iter_mut().collect();
                            driver
                                .model
                                .decode_logits_per_seq(&ids, &mut crefs, &positions)?
                            // [g, vocab]
                        };
                        let mut prepared = Vec::with_capacity(g);
                        for (gi, (cache, &ri)) in caches.into_iter().zip(group.iter()).enumerate() {
                            let r = &driver.requests[ri];
                            let lg = logits.narrow(0, gi, 1)?; // [1, vocab]
                            prepared.push((
                                Lane {
                                    seq: seq_ids[ri],
                                    req_index: ri,
                                    cache,
                                    rng: SplitMix64::new(r.seed.unwrap_or_else(default_seed)),
                                    params: r.sampling.for_prompt(r.prompt_ids.len()),
                                    history: r.prompt_ids.clone(),
                                    next_token: 0,
                                    position_delta: 0,
                                    constraint: None,
                                    should_stop: None,
                                },
                                lg,
                            ));
                        }
                        Ok(prepared)
                    },
                )
            }
        }
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, PagedKvCache>]) -> Result<Vec<Tensor>> {
        step_logits_causal(self.model, lanes, self.exactness, &self.device)
    }

    fn sample_logits(
        &self,
        logits: &Tensor,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32> {
        sample(logits, history, params, rng, mask)
    }
}

struct Qwen35Driver<'m, 'a> {
    model: &'m Qwen35Model,
    pool: Rc<RefCell<BlockPool>>,
    slots: Vec<Option<HybridContinuousSlot<'a>>>,
    cancels: Vec<CancelFlag>,
    resolved_seeds: Vec<Option<u64>>,
    prompt_lens: Vec<usize>,
    prefill_forwards: Vec<u64>,
    decode_steps: Vec<u64>,
    slot_errors: Vec<Option<HybridPrefillError>>,
    exactness: BatchExactness,
}

impl<'a> ContinuousDriver<'a> for Qwen35Driver<'_, 'a> {
    type Cache = Qwen35Cache;
    type Logits = Tensor;

    fn cancelled(&self, ri: usize) -> bool {
        self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
    }

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        _sched: &mut Scheduler,
    ) -> PreparedLane<'a, Qwen35Cache, Tensor> {
        let slot = self.slots[ri].take().expect("slot admitted once");
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Prefilling));
        let prefilled = {
            let _cancel = self.cancels.get(ri).map(cancel_scope);
            (slot.prefill)(self.model, &self.pool)
        };
        let prefilled = match prefilled {
            Ok(prefilled) => prefilled,
            Err(err) => {
                core_llm::report_generation_phase_for(ri, None);
                self.slot_errors[ri] = Some(err);
                return Ok(None);
            }
        };
        let seed = slot.request.seed.unwrap_or_else(default_seed);
        let prompt_len = prefilled.history.len();
        self.resolved_seeds[ri] = Some(seed);
        self.prompt_lens[ri] = prompt_len;
        self.prefill_forwards[ri] = 1;
        Ok(Some((
            Lane {
                seq,
                req_index: ri,
                cache: prefilled.cache,
                rng: SplitMix64::new(seed),
                params: slot.request.sampling.for_prompt(prompt_len),
                history: prefilled.history,
                next_token: 0,
                position_delta: prefilled.position_delta,
                constraint: slot.constraint,
                should_stop: slot.should_stop,
            },
            prefilled.logits,
        )))
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, Qwen35Cache>]) -> Result<Vec<Tensor>> {
        for lane in lanes.iter() {
            self.decode_steps[lane.req_index] += 1;
        }
        step_logits_qwen35(self.model, lanes, self.exactness)
    }

    fn sample_logits(
        &self,
        logits: &Tensor,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32> {
        sample(logits, history, params, rng, mask)
    }
}

/// Generate for many requests with **iteration-level continuous batching**: up to `config.max_batch`
/// sequences decode at once over per-sequence paged caches, and a retiring sequence's slot is
/// immediately refilled from the waiting requests. Returns a [`GenerationOutput`] per request, in
/// request order. `on_event` receives `(request_index, event)` as each row streams.
///
/// Returns [`Error::Canceled`] if `cancel` is already set before any inference. A mid-stream cancel
/// stops promptly: every request still decoding **or still waiting in the queue** finishes
/// [`FinishReason::Cancelled`] with whatever partial output it had, and each request emits exactly one
/// terminal [`StreamEvent::Done`].
pub fn generate_continuous(
    model: &CausalLm,
    requests: &[BatchRequest],
    config: &ContinuousConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<GenerationOutput>> {
    generate_continuous_with_cancels(model, requests, &[], config, cancel, on_event)
}

/// Provider continuous entry point for [`CausalLm`] supporting per-request cancellation flags.
pub(crate) fn generate_continuous_with_cancels(
    model: &CausalLm,
    requests: &[BatchRequest],
    cancels: &[CancelFlag],
    config: &ContinuousConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<GenerationOutput>> {
    validate_continuous_args(requests, config, cancel)?;
    if ![0, requests.len()].contains(&cancels.len()) {
        return Err(Error::Msg(
            "generate_continuous: per-request cancels need one entry per request".into(),
        ));
    }

    let mut driver = CausalDriver {
        model,
        pool: BlockPool::new(config.block_size),
        num_layers: model.config().num_layers,
        requests,
        cancels: cancels.to_vec(),
        exactness: config.exactness,
        device: model.device().clone(),
    };
    let (sched, seq_ids) =
        run_continuous(requests, config.max_batch, cancel, &mut driver, on_event)?;

    Ok(seq_ids
        .iter()
        .map(|&seq| generation_output(&sched, seq))
        .collect())
}

/// Generate for many requests on the hybrid [`Qwen35Model`] decoder with **iteration-level
/// continuous batching** (`B >= 1`): interleaved Gated DeltaNet recurrent states and pooled
/// full-attention KV caches per sequence, batched projections/convs/recurrence/MLPs in
/// [`BatchExactness::Throughput`] mode or per-sequence forwards in [`BatchExactness::Exact`] mode.
pub fn generate_continuous_qwen35(
    model: &Qwen35Model,
    requests: &[BatchRequest],
    config: &ContinuousConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<GenerationOutput>> {
    let slots = requests
        .iter()
        .map(|r| {
            let prompt_ids = r.prompt_ids.clone();
            let prompt_len = prompt_ids.len();
            HybridContinuousSlot {
                request: r.clone(),
                prompt_len,
                cancel: CancelFlag::new(),
                constraint: None,
                should_stop: None,
                prefill: Box::new(move |m, pool| {
                    let mut cache = m.new_paged_cache(pool.clone());
                    cache.set_prompt_ids(&prompt_ids);
                    let ids =
                        input_ids(&prompt_ids, m.device()).map_err(HybridPrefillError::Backend)?;
                    let logits = m
                        .decode_logits(&ids, &mut cache, 0)
                        .map_err(HybridPrefillError::Backend)?;
                    Ok(PrefilledHybridSlot {
                        cache,
                        logits,
                        history: prompt_ids,
                        position_delta: 0,
                    })
                }),
            }
        })
        .collect();
    generate_continuous_qwen35_slots(model, slots, config, cancel, on_event)?
        .into_iter()
        .map(|slot_res| match slot_res {
            Ok(o) => Ok(o.output),
            Err(HybridPrefillError::Backend(err)) => Err(err),
            Err(HybridPrefillError::Core(err)) => Err(Error::Msg(err.to_string())),
        })
        .collect()
}

/// Provider continuous entry point for hybrid [`Qwen35Model`] supporting lazy per-slot multimodal
/// prefill, independent per-slot constraints, stop-string predicates, and per-slot cancellation.
/// Per-slot deferred prefill failures are isolated in the returned `Vec` so already-completed and
/// healthy active slots finish cleanly.
pub(crate) fn generate_continuous_qwen35_slots<'a>(
    model: &Qwen35Model,
    slots: Vec<HybridContinuousSlot<'a>>,
    config: &ContinuousConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<std::result::Result<HybridContinuousOutput, HybridPrefillError>>> {
    if !model.is_continuous_capable() {
        return Err(Error::Unsupported(
            "generate_continuous_qwen35 requires a continuous-capable Qwen35Model".into(),
        ));
    }
    let requests: Vec<BatchRequest> = slots.iter().map(|s| s.request.clone()).collect();
    validate_continuous_args(&requests, config, cancel)?;

    let prompt_lens = slots.iter().map(|s| s.prompt_len).collect();
    let cancels = slots.iter().map(|s| s.cancel.clone()).collect();
    let n = slots.len();
    let mut driver = Qwen35Driver {
        model,
        pool: BlockPool::new(config.block_size),
        slots: slots.into_iter().map(Some).collect(),
        cancels,
        resolved_seeds: vec![None; n],
        prompt_lens,
        prefill_forwards: vec![0; n],
        decode_steps: vec![0; n],
        slot_errors: (0..n).map(|_| None).collect(),
        exactness: config.exactness,
    };
    let (sched, seq_ids) =
        run_continuous(&requests, config.max_batch, cancel, &mut driver, on_event)?;

    Ok(seq_ids
        .iter()
        .enumerate()
        .map(|(ri, &seq)| {
            if let Some(err) = driver.slot_errors[ri].take() {
                return Err(err);
            }
            Ok(HybridContinuousOutput {
                output: generation_output(&sched, seq),
                resolved_seed: driver.resolved_seeds[ri].or_else(|| {
                    (sched.finish_reason(seq) == Some(CoreFinish::Length))
                        .then(|| requests[ri].seed.unwrap_or_else(default_seed))
                }),
                prompt_len: driver.prompt_lens[ri],
                target_forwards: driver.prefill_forwards[ri] + driver.decode_steps[ri],
                prefill_forwards: driver.prefill_forwards[ri],
                decode_steps: driver.decode_steps[ri],
            })
        })
        .collect())
}

/// Prefill an admission `wave` for the `Throughput` mode (story 7485): group the requests by prompt
/// length and prefill each same-length group of ≥2 in **one** batched forward via `prefill_group`
/// (projections / MLP / lm_head batched, attention per-sequence over fresh paged caches), sampling
/// each lane's first token from its row's logits. Singletons (and any group of one) prefill batch-1
/// via `admit_driver_lane`. Zero-budget, already-retired, and cancelled requests are dropped with
/// their terminal `Done` before prefill and before first-token emission — including when an earlier
/// lane's token callback cancels a later lane in the same or a subsequent length group. Like the
/// `Throughput` decode step, a batched-prefilled row only *tracks* its batch-1 run on a GPU (the
/// batched matmul is not M-invariant); on CPU it is bit-exact.
#[allow(clippy::too_many_arguments)]
fn admit_wave_grouped<'a, D: ContinuousDriver<'a>>(
    driver: &mut D,
    requests: &[BatchRequest],
    seq_ids: &[SeqId],
    wave: &[usize],
    sched: &mut Scheduler,
    on_event: &mut dyn FnMut(usize, StreamEvent),
    mut prefill_group: impl FnMut(
        &mut D,
        usize,
        &[usize],
        &mut Scheduler,
    ) -> Result<Vec<(Lane<'a, D::Cache>, D::Logits)>>,
) -> Result<Vec<Lane<'a, D::Cache>>> {
    use std::collections::BTreeMap;

    // Drop zero-budget, already-retired, or already-cancelled requests before grouping, emitting
    // their terminal `Done` once — keep only those that still need a prefill.
    let mut active: Vec<usize> = Vec::with_capacity(wave.len());
    for &ri in wave {
        if !sched.is_active(seq_ids[ri]) {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::MaxTokens,
                    generated: 0,
                },
            );
        } else if driver.cancelled(ri) {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: 0,
                },
            );
        } else {
            active.push(ri);
        }
    }
    let mut lanes = Vec::new();
    if active.is_empty() {
        return Ok(lanes);
    }

    // Group by prompt length so each batched prefill is a clean uniform-width forward (no left-pad).
    // `BTreeMap` keeps groups in a deterministic order; within a group, admission order is preserved.
    let mut by_len: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &ri in &active {
        by_len
            .entry(requests[ri].prompt_ids.len())
            .or_default()
            .push(ri);
    }

    for (len, group) in by_len {
        // Re-check per-request cancellations before prefilling this group: an earlier group's
        // first-token callback may have cancelled one or more requests here.
        let mut live_group = Vec::with_capacity(group.len());
        for ri in group {
            if driver.cancelled(ri) {
                on_event(
                    ri,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: 0,
                    },
                );
            } else {
                live_group.push(ri);
            }
        }
        if live_group.is_empty() {
            continue;
        }
        if live_group.len() < 2 {
            // Singleton: a batched-of-1 forward buys nothing, so prefill batch-1 through the same
            // driver (preserving its per-request cancellation flags).
            if let Some(lane) = admit_driver_lane(driver, seq_ids, live_group[0], sched, on_event)?
            {
                lanes.push(lane);
            }
            continue;
        }

        for &ri in &live_group {
            core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Prefilling));
        }
        let prepared = prefill_group(driver, len, &live_group, sched)?;

        // Sample each lane's first token from its row and create the lane (mirrors
        // `admit_driver_lane`), checking cancellation before emitting so an earlier lane's token
        // callback can cancel a later lane in the same length group cleanly.
        for (mut lane, logits) in prepared {
            if driver.cancelled(lane.req_index) {
                on_event(
                    lane.req_index,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: 0,
                    },
                );
                continue;
            }
            let tok = {
                let mask = lane.constraint.as_mut().map(|c| c.allowed());
                driver.sample_logits(&logits, &lane.history, &lane.params, &mut lane.rng, mask)?
            };
            core_llm::report_generation_phase_for(
                lane.req_index,
                Some(core_llm::GenerationPhase::Generating),
            );
            if let LaneStep::Continue = record_lane_token_with_stop(
                sched,
                lane.seq,
                lane.req_index,
                tok,
                &mut lane.history,
                &mut lane.next_token,
                lane.constraint.as_deref_mut(),
                lane.should_stop,
                on_event,
            ) {
                lanes.push(lane);
            }
        }
    }
    Ok(lanes)
}

/// One decode step's logits, one `[1, vocab]` per live lane (in lane order). `Exact` runs each
/// sequence's own batch-1 forward; `Throughput` runs one batched forward with per-sequence attention
/// and splits the rows.
fn step_logits_causal(
    model: &CausalLm,
    lanes: &mut [Lane<'_, PagedKvCache>],
    exactness: BatchExactness,
    device: &Device,
) -> Result<Vec<Tensor>> {
    match exactness {
        BatchExactness::Exact => {
            let mut logits = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                let off = lane.cache.offset();
                let ids = input_ids(&[lane.next_token], device)?;
                logits.push(model.decode_logits(&ids, &mut lane.cache, off)?); // [1, vocab]
            }
            Ok(logits)
        }
        BatchExactness::Throughput => {
            let b = lanes.len();
            let feed: Vec<u32> = lanes.iter().map(|l| l.next_token as u32).collect();
            let ids = Tensor::from_vec(feed, (b, 1), device)?;
            let positions: Vec<i32> = lanes.iter().map(|l| l.cache.offset()).collect();
            let mut caches: Vec<&mut PagedKvCache> =
                lanes.iter_mut().map(|l| &mut l.cache).collect();
            let logits = model.decode_logits_per_seq(&ids, &mut caches, &positions)?; // [b, vocab]
            (0..b).map(|i| Ok(logits.narrow(0, i, 1)?)).collect() // [1, vocab] each
        }
    }
}

/// One decode step's logits for [`Qwen35Model`], one `[1, vocab]` per live lane.
fn step_logits_qwen35(
    model: &Qwen35Model,
    lanes: &mut [Lane<'_, Qwen35Cache>],
    exactness: BatchExactness,
) -> Result<Vec<Tensor>> {
    match exactness {
        BatchExactness::Exact => {
            let mut logits = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                let off = lane.cache.offset() + lane.position_delta;
                lane.cache.set_prompt_ids(&[lane.next_token]);
                let ids = input_ids(&[lane.next_token], model.device())?;
                logits.push(model.decode_logits(&ids, &mut lane.cache, off)?);
            }
            Ok(logits)
        }
        BatchExactness::Throughput => {
            let b = lanes.len();
            let feed: Vec<u32> = lanes.iter().map(|l| l.next_token as u32).collect();
            let ids = Tensor::from_vec(feed, (b, 1), model.device())?;
            let positions: Vec<i32> = lanes
                .iter()
                .map(|l| l.cache.offset() + l.position_delta)
                .collect();
            let mut caches: Vec<&mut Qwen35Cache> = lanes
                .iter_mut()
                .map(|l| {
                    l.cache.set_prompt_ids(&[l.next_token]);
                    &mut l.cache
                })
                .collect();
            let logits = model.decode_logits_per_seq(&ids, &mut caches, &positions)?;
            (0..b).map(|i| Ok(logits.narrow(0, i, 1)?)).collect()
        }
    }
}

#[cfg(test)]
mod hybrid_batch_cpu_tests {
    use super::*;
    use std::cell::Cell;

    struct FakeCache {
        slot: usize,
        offset: i32,
        delta: i32,
    }

    struct FakeConstraint {
        allowed: Vec<bool>,
        accepted: Vec<i32>,
    }

    impl ConstraintMask for FakeConstraint {
        fn allowed(&mut self) -> &[bool] {
            &self.allowed
        }
        fn accept(&mut self, token: i32) {
            self.accepted.push(token);
        }
    }

    struct MockSlot<'a> {
        req: BatchRequest,
        delta: i32,
        constraint: Option<&'a mut dyn ConstraintMask>,
        should_stop: Option<&'a dyn Fn() -> bool>,
    }

    struct MockLogits(Vec<f32>);

    struct MockDriver<'a> {
        slots: Vec<Option<MockSlot<'a>>>,
        cancels: Vec<CancelFlag>,
        step_log: Vec<Vec<(usize, i32)>>,
        next_emit_by_slot: Vec<Vec<i32>>,
        vocab: usize,
    }

    impl<'a> ContinuousDriver<'a> for MockDriver<'a> {
        type Cache = FakeCache;
        type Logits = MockLogits;

        fn cancelled(&self, ri: usize) -> bool {
            self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
        }

        fn prepare_lane(
            &mut self,
            ri: usize,
            seq: SeqId,
            _sched: &mut Scheduler,
        ) -> PreparedLane<'a, FakeCache, MockLogits> {
            let Some(slot) = self.slots[ri].take() else {
                return Ok(None);
            };
            let mut logits = vec![-100.0f32; self.vocab];
            let first = self.next_emit_by_slot[ri].remove(0) as usize;
            logits[first] = 10.0;
            Ok(Some((
                Lane {
                    seq,
                    req_index: ri,
                    cache: FakeCache {
                        slot: ri,
                        offset: slot.req.prompt_ids.len() as i32,
                        delta: slot.delta,
                    },
                    rng: SplitMix64::new(slot.req.seed.unwrap_or(0)),
                    params: slot.req.sampling.for_prompt(slot.req.prompt_ids.len()),
                    history: slot.req.prompt_ids.clone(),
                    next_token: 0,
                    position_delta: slot.delta,
                    constraint: slot.constraint,
                    should_stop: slot.should_stop,
                },
                MockLogits(logits),
            )))
        }

        fn step_logits(&mut self, lanes: &mut [Lane<'a, FakeCache>]) -> Result<Vec<MockLogits>> {
            let mut step_entries = Vec::with_capacity(lanes.len());
            let mut out = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                lane.cache.offset += 1;
                step_entries.push((lane.cache.slot, lane.cache.offset + lane.cache.delta));
                let mut logits = vec![-100.0f32; self.vocab];
                let tok = self.next_emit_by_slot[lane.cache.slot].remove(0) as usize;
                logits[tok] = 10.0;
                out.push(MockLogits(logits));
            }
            self.step_log.push(step_entries);
            Ok(out)
        }

        fn sample_logits(
            &self,
            logits: &MockLogits,
            _history: &[i32],
            _params: &SamplingParams,
            _rng: &mut SplitMix64,
            mask: Option<&[bool]>,
        ) -> Result<i32> {
            let best = logits
                .0
                .iter()
                .enumerate()
                .filter(|&(idx, _)| mask.is_none_or(|m| m.get(idx).copied().unwrap_or(false)))
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i as i32)
                .unwrap_or(0);
            Ok(best)
        }
    }

    fn req(prompt: Vec<i32>, max_new_tokens: usize, stop_tokens: Vec<i32>) -> BatchRequest {
        BatchRequest {
            prompt_ids: prompt,
            sampling: SamplingParams::default(),
            seed: Some(1),
            max_new_tokens,
            stop_tokens,
        }
    }

    #[test]
    fn continuous_driver_handles_staggered_eviction_refill_constraints_stops_and_cancel() {
        let mut mask0 = FakeConstraint {
            allowed: vec![false, true, true, true, true, true, true, true],
            accepted: Vec::new(),
        };
        let stop_cell = Cell::new(false);
        let cancel2 = CancelFlag::new();
        cancel2.cancel();

        let requests = vec![
            req(vec![10, 11], 2, vec![7]), // slot 0: constrained, finishes on len 2 ([1, 2])
            req(vec![20, 21, 22, 23], 5, vec![7]), // slot 1: stops early via should_stop on step 1
            req(vec![30], 3, vec![7]),     // slot 2: pre-cancelled before admission
            req(vec![40, 41], 0, vec![7]), // slot 3: zero-budget
            req(vec![50, 51, 52], 3, vec![7]), // slot 4: refills freed slot, finishes on EOS 7 after [4, 5]
        ];

        let stop_fn = || stop_cell.get();
        let mut driver = MockDriver {
            cancels: vec![
                CancelFlag::new(),
                CancelFlag::new(),
                cancel2,
                CancelFlag::new(),
                CancelFlag::new(),
            ],
            slots: vec![
                Some(MockSlot {
                    req: requests[0].clone(),
                    delta: 0,
                    constraint: Some(&mut mask0),
                    should_stop: None,
                }),
                Some(MockSlot {
                    req: requests[1].clone(),
                    delta: -2, // e.g. M-RoPE image prompt delta
                    constraint: None,
                    should_stop: Some(&stop_fn),
                }),
                Some(MockSlot {
                    req: requests[2].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
                Some(MockSlot {
                    req: requests[3].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
                Some(MockSlot {
                    req: requests[4].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
            ],
            step_log: Vec::new(),
            next_emit_by_slot: vec![vec![1, 2], vec![3, 4, 5], vec![6, 6], vec![], vec![4, 5, 7]],
            vocab: 8,
        };

        let mut done_events: Vec<(usize, FinishReason, usize)> = Vec::new();
        let mut step_hits = 0usize;
        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &CancelFlag::new(),
            &mut driver,
            &mut |ri, ev| match ev {
                StreamEvent::Token { id, .. } => {
                    if ri == 1 && id == 4 {
                        stop_cell.set(true);
                    }
                    step_hits += 1;
                }
                StreamEvent::Done { reason, generated } => {
                    done_events.push((ri, reason, generated));
                }
            },
        )
        .unwrap();

        assert_eq!(sched.generated(seq_ids[0]), &[1, 2]);
        assert_eq!(sched.finish_reason(seq_ids[0]), Some(CoreFinish::Length));

        assert_eq!(sched.generated(seq_ids[1]), &[3, 4]);
        assert_eq!(sched.finish_reason(seq_ids[1]), Some(CoreFinish::Stop));

        assert!(sched.generated(seq_ids[2]).is_empty());
        assert_eq!(sched.finish_reason(seq_ids[2]), None);

        assert!(sched.generated(seq_ids[3]).is_empty());
        assert_eq!(sched.finish_reason(seq_ids[3]), Some(CoreFinish::Length));

        assert_eq!(sched.generated(seq_ids[4]), &[4, 5]);
        assert_eq!(sched.finish_reason(seq_ids[4]), Some(CoreFinish::Stop));
        assert!(step_hits > 0);

        // Slot 1 carried M-RoPE position_delta = -2 (offset 4 -> pos 2+1 = 3).
        assert!(driver
            .step_log
            .iter()
            .flatten()
            .any(|&(slot, pos)| slot == 1 && pos == 3));
        assert_eq!(done_events.len(), 5);
        assert!(done_events.contains(&(1, FinishReason::Stopped, 2)));
        assert!(done_events.contains(&(2, FinishReason::Cancelled, 0)));
        assert!(done_events.contains(&(3, FinishReason::MaxTokens, 0)));
        assert!(done_events.contains(&(4, FinishReason::StopToken, 2)));
        drop(driver);
        assert_eq!(mask0.accepted, vec![1, 2]);
    }

    #[test]
    fn continuous_driver_cancels_active_and_queued_lanes_on_global_cancel() {
        let requests = vec![
            req(vec![10, 11], 5, vec![7]),
            req(vec![20, 21], 5, vec![7]),
            req(vec![30, 31], 5, vec![7]),
        ];
        let global_cancel = CancelFlag::new();
        let mut driver = MockDriver {
            cancels: vec![CancelFlag::new(); 3],
            slots: requests
                .iter()
                .map(|r| {
                    Some(MockSlot {
                        req: r.clone(),
                        delta: 0,
                        constraint: None,
                        should_stop: None,
                    })
                })
                .collect(),
            step_log: Vec::new(),
            next_emit_by_slot: vec![vec![1, 2, 3], vec![4, 5, 6], vec![1, 2]],
            vocab: 8,
        };
        let mut done_events = Vec::new();
        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &global_cancel,
            &mut driver,
            &mut |ri, ev| match ev {
                StreamEvent::Token { step, .. } if step == 1 && ri == 0 => {
                    global_cancel.cancel();
                }
                StreamEvent::Done { reason, generated } => {
                    done_events.push((ri, reason, generated));
                }
                _ => {}
            },
        )
        .unwrap();
        assert_eq!(sched.generated(seq_ids[0]), &[1, 2]);
        assert_eq!(sched.generated(seq_ids[1]), &[4, 5]);
        assert!(sched.generated(seq_ids[2]).is_empty());
        assert_eq!(done_events.len(), 3);
        assert!(done_events.contains(&(0, FinishReason::Cancelled, 2)));
        assert!(done_events.contains(&(1, FinishReason::Cancelled, 2)));
        assert!(done_events.contains(&(2, FinishReason::Cancelled, 0)));
    }

    #[test]
    fn continuous_driver_isolates_per_slot_prefill_failure() {
        // Slot 0 finishes before slot 2 is admitted; slot 2 fails deferred prefill (`None`),
        // while slot 1 stays active and slot 3 refills cleanly afterward.
        let requests = vec![
            req(vec![10, 11], 1, vec![7]),
            req(vec![20, 21], 3, vec![7]),
            req(vec![30, 31], 2, vec![7]),
            req(vec![40, 41], 2, vec![7]),
        ];
        let mut driver = MockDriver {
            cancels: vec![CancelFlag::new(); 4],
            slots: vec![
                Some(MockSlot {
                    req: requests[0].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
                Some(MockSlot {
                    req: requests[1].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
                None, // simulates per-slot prefill error returning `Ok(None)`
                Some(MockSlot {
                    req: requests[3].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
            ],
            step_log: Vec::new(),
            next_emit_by_slot: vec![vec![1], vec![2, 3, 4], vec![], vec![5, 6]],
            vocab: 8,
        };
        let mut done_events = Vec::new();
        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &CancelFlag::new(),
            &mut driver,
            &mut |ri, ev| {
                if let StreamEvent::Done { reason, generated } = ev {
                    done_events.push((ri, reason, generated));
                }
            },
        )
        .unwrap();
        assert_eq!(sched.generated(seq_ids[0]), &[1]);
        assert_eq!(sched.generated(seq_ids[1]), &[2, 3, 4]);
        assert!(sched.generated(seq_ids[2]).is_empty());
        assert_eq!(sched.generated(seq_ids[3]), &[5, 6]);
        assert_eq!(done_events.len(), 3);
        assert!(done_events.contains(&(0, FinishReason::MaxTokens, 1)));
        assert!(done_events.contains(&(1, FinishReason::MaxTokens, 3)));
        assert!(done_events.contains(&(3, FinishReason::MaxTokens, 2)));
        assert!(!done_events.iter().any(|&(ri, _, _)| ri == 2));
    }

    #[test]
    fn throughput_wave_admission_honors_per_request_cancellations_across_and_within_groups() {
        struct GroupedMockDriver<'a> {
            requests: &'a [BatchRequest],
            inner: MockDriver<'a>,
            prefilled: Vec<usize>,
        }

        impl<'a> ContinuousDriver<'a> for GroupedMockDriver<'a> {
            type Cache = FakeCache;
            type Logits = MockLogits;

            fn cancelled(&self, ri: usize) -> bool {
                self.inner.cancelled(ri)
            }

            fn prepare_lane(
                &mut self,
                ri: usize,
                seq: SeqId,
                sched: &mut Scheduler,
            ) -> PreparedLane<'a, FakeCache, MockLogits> {
                self.prefilled.push(ri);
                self.inner.prepare_lane(ri, seq, sched)
            }

            fn admit_wave(
                &mut self,
                wave: &[usize],
                seq_ids: &[SeqId],
                sched: &mut Scheduler,
                on_event: &mut dyn FnMut(usize, StreamEvent),
            ) -> Result<Vec<Lane<'a, FakeCache>>> {
                let requests = self.requests;
                admit_wave_grouped(
                    self,
                    requests,
                    seq_ids,
                    wave,
                    sched,
                    on_event,
                    |driver, _len, group, sched| {
                        let mut out = Vec::with_capacity(group.len());
                        for &ri in group {
                            driver.prefilled.push(ri);
                            let Some(pair) = driver.inner.prepare_lane(ri, seq_ids[ri], sched)?
                            else {
                                continue;
                            };
                            out.push(pair);
                        }
                        Ok(out)
                    },
                )
            }

            fn step_logits(
                &mut self,
                lanes: &mut [Lane<'a, FakeCache>],
            ) -> Result<Vec<MockLogits>> {
                self.inner.step_logits(lanes)
            }

            fn sample_logits(
                &self,
                logits: &MockLogits,
                history: &[i32],
                params: &SamplingParams,
                rng: &mut SplitMix64,
                mask: Option<&[bool]>,
            ) -> Result<i32> {
                self.inner.sample_logits(logits, history, params, rng, mask)
            }
        }

        // Group len=2: lane 0 (2 tokens) + lane 1 (1 token, cancelled from lane 0's first token).
        // Group len=3: lane 2 (singleton, cancelled from lane 0's first token before prefill).
        // Group len=4: lane 3 (pre-cancelled before admission) + lane 4 (reduces to singleton, succeeds).
        let requests = vec![
            req(vec![10, 11], 2, vec![7]),
            req(vec![20, 21], 1, vec![7]),
            req(vec![30, 31, 32], 2, vec![7]),
            req(vec![40, 41, 42, 43], 2, vec![7]),
            req(vec![50, 51, 52, 53], 2, vec![7]),
        ];
        let cancels = vec![
            CancelFlag::new(),
            CancelFlag::new(),
            CancelFlag::new(),
            CancelFlag::new(),
            CancelFlag::new(),
        ];
        cancels[3].cancel();
        let cancel_lane1 = cancels[1].clone();
        let cancel_lane2 = cancels[2].clone();

        let mut driver = GroupedMockDriver {
            requests: &requests,
            inner: MockDriver {
                cancels,
                slots: requests
                    .iter()
                    .map(|r| {
                        Some(MockSlot {
                            req: r.clone(),
                            delta: 0,
                            constraint: None,
                            should_stop: None,
                        })
                    })
                    .collect(),
                step_log: Vec::new(),
                next_emit_by_slot: vec![vec![1, 2], vec![3], vec![4, 5], vec![6, 6], vec![2, 3]],
                vocab: 8,
            },
            prefilled: Vec::new(),
        };

        let mut token_events: Vec<(usize, i32)> = Vec::new();
        let mut done_events: Vec<(usize, FinishReason, usize)> = Vec::new();
        let (sched, seq_ids) = run_continuous(
            &requests,
            5,
            &CancelFlag::new(),
            &mut driver,
            &mut |ri, ev| match ev {
                StreamEvent::Token { id, step } => {
                    token_events.push((ri, id));
                    if ri == 0 && step == 0 {
                        cancel_lane1.cancel();
                        cancel_lane2.cancel();
                    }
                }
                StreamEvent::Done { reason, generated } => {
                    done_events.push((ri, reason, generated));
                }
            },
        )
        .unwrap();

        // Lane 0 and lane 4 complete normally.
        assert_eq!(sched.generated(seq_ids[0]), &[1, 2]);
        assert_eq!(sched.finish_reason(seq_ids[0]), Some(CoreFinish::Length));
        assert_eq!(sched.generated(seq_ids[4]), &[2, 3]);
        assert_eq!(sched.finish_reason(seq_ids[4]), Some(CoreFinish::Length));

        // Lane 1 (same-length group, max_new_tokens=1) was cancelled by lane 0's first token
        // callback: it must emit 0 tokens and finish Cancelled, never Length.
        assert!(sched.generated(seq_ids[1]).is_empty());
        assert_eq!(sched.finish_reason(seq_ids[1]), None);
        assert_eq!(
            generation_output(&sched, seq_ids[1]).finish_reason,
            FinishReason::Cancelled
        );

        // Lane 2 (later length group) and lane 3 (pre-cancelled) were never prefilled and emit 0 tokens.
        assert!(sched.generated(seq_ids[2]).is_empty());
        assert_eq!(
            generation_output(&sched, seq_ids[2]).finish_reason,
            FinishReason::Cancelled
        );
        assert!(sched.generated(seq_ids[3]).is_empty());
        assert_eq!(
            generation_output(&sched, seq_ids[3]).finish_reason,
            FinishReason::Cancelled
        );
        assert!(
            !driver.prefilled.contains(&2),
            "cancelled later group must not prefill"
        );
        assert!(
            !driver.prefilled.contains(&3),
            "pre-cancelled request must not prefill"
        );
        assert!(!token_events.iter().any(|&(ri, _)| matches!(ri, 1..=3)));

        assert_eq!(done_events.len(), 5);
        assert!(done_events.contains(&(0, FinishReason::MaxTokens, 2)));
        assert!(done_events.contains(&(1, FinishReason::Cancelled, 0)));
        assert!(done_events.contains(&(2, FinishReason::Cancelled, 0)));
        assert!(done_events.contains(&(3, FinishReason::Cancelled, 0)));
        assert!(done_events.contains(&(4, FinishReason::MaxTokens, 2)));
    }
}
