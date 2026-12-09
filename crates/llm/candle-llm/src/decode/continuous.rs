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
use core_llm::{accept_token, Acceptance, DraftTime, FinishReason as CoreFinish, ProposerKind};

use crate::decode::batch::BatchRequest;
use crate::decode::block_draft::BlockDraftProposer;
use crate::decode::cancel::{cancel_scope, CancelFlag};
use crate::decode::engine::{
    DraftSampler, Drafts, ProposeContext, Proposer, RewindableConstraintMask,
};
use crate::decode::proposers::{MtpProposer, NgramProposer};
use crate::decode::step::LogitsScope;
use crate::decode::stream::{
    default_seed, FinishReason, GenerationConfig, GenerationOutput, StreamEvent,
};
use crate::decode::{record_lane_token_with_stop, LaneStep};
use crate::error::{Error, Result};
use crate::models::{BlockDraft, CausalLm, Qwen35Cache, Qwen35Model, Qwen35Mtp};
use crate::primitives::input_ids;
use crate::primitives::kv_cache::KvCache;
use crate::primitives::sampler::{
    acceptance_target_host, sample, shaped_candidates, SamplingParams, SplitMix64, TokenRng,
};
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

/// Per-slot speculative proposer state held inside the continuous `Qwen35Model` loop (SW-7432).
pub(crate) enum HybridSlotProposer<'a> {
    None,
    PromptLookup {
        proposer: NgramProposer,
        depth: usize,
    },
    Mtp {
        proposer: MtpProposer<'a>,
        depth: usize,
    },
    BlockDraft {
        proposer: Box<BlockDraftProposer<'a>>,
        tap_layers: Vec<usize>,
        depth: usize,
        lookup_cascade: Option<core_llm::SuffixAutomaton>,
    },
}

impl HybridSlotProposer<'_> {
    pub(crate) fn kind(&self) -> ProposerKind {
        match self {
            Self::None => ProposerKind::None,
            Self::PromptLookup { .. } => ProposerKind::PromptLookup,
            Self::Mtp { .. } => ProposerKind::Mtp,
            Self::BlockDraft { .. } => ProposerKind::BlockDraft,
        }
    }

    pub(crate) fn depth(&self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::PromptLookup { depth, .. }
            | Self::Mtp { depth, .. }
            | Self::BlockDraft { depth, .. } => Some(*depth as u32),
        }
    }

    fn max_drafts(&self) -> usize {
        match self {
            Self::None => 0,
            Self::PromptLookup { depth, .. }
            | Self::Mtp { depth, .. }
            | Self::BlockDraft { depth, .. } => *depth,
        }
    }

    fn wants_mtp_hidden(&self) -> bool {
        matches!(self, Self::Mtp { .. })
    }

    fn tap_layers(&self) -> Option<&[usize]> {
        match self {
            Self::BlockDraft { tap_layers, .. } => Some(tap_layers),
            _ => None,
        }
    }
}

/// Speculative proposer selection for model-level [`generate_continuous_qwen35_speculative`].
#[derive(Clone, Copy, Default)]
pub enum ContinuousSpeculative<'a> {
    /// Plain continuous batching with no speculation.
    #[default]
    Off,
    /// N-gram prompt-lookup proposer at the given draft depth (`>= 1`).
    PromptLookup { depth: usize },
    /// Checkpoint-native Qwen3.8 / Qwen4 MTP proposer at the given draft depth (`>= 1`).
    Mtp { mtp: &'a Qwen35Mtp, depth: usize },
    /// Block-draft (DSpine / DFlash2) proposer at the given draft depth (`>= 1`).
    BlockDraft { draft: &'a BlockDraft, depth: usize },
}

/// Per-request result and speculative counters returned by
/// [`generate_continuous_qwen35_speculative`].
#[derive(Clone, Debug)]
pub struct ContinuousSpeculativeOutput {
    pub output: GenerationOutput,
    pub proposer: ProposerKind,
    pub draft_depth: Option<u32>,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub verify_steps: u64,
}

/// Prefill output of one slot admitted into the hybrid [`Qwen35Model`] continuous loop.
pub(crate) struct PrefilledHybridSlot<'a> {
    pub cache: Qwen35Cache,
    pub logits: Tensor,
    pub history: Vec<i32>,
    pub position_delta: i32,
    pub last_hidden: Option<Tensor>,
    pub proposer: HybridSlotProposer<'a>,
}

pub(crate) enum HybridPrefillError {
    Backend(Error),
    Core(core_llm::Error),
}

pub(crate) type HybridPrefillFn<'a> = Box<
    dyn FnOnce(
            &'a Qwen35Model,
            &Rc<RefCell<BlockPool>>,
        ) -> std::result::Result<PrefilledHybridSlot<'a>, HybridPrefillError>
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
    pub constraint: Option<&'a mut dyn RewindableConstraintMask>,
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
    pub proposer: ProposerKind,
    pub draft_depth: Option<u32>,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub verify_steps: u64,
    pub draft_time: Option<DraftTime>,
    pub lookup_cascade_steps: u64,
    pub lookup_cascade_accepted: u64,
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
    constraint: Option<&'a mut dyn RewindableConstraintMask>,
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

    fn retire_lane(&mut self, _lane: Lane<'a, Self::Cache>) -> Result<()> {
        Ok(())
    }

    fn run_step(
        &mut self,
        lanes: Vec<Lane<'a, Self::Cache>>,
        sched: &mut Scheduler,
        on_event: &mut dyn FnMut(usize, StreamEvent),
    ) -> Result<Vec<Lane<'a, Self::Cache>>> {
        run_plain_step(self, lanes, sched, on_event)
    }
}

fn run_plain_step<'a, D: ContinuousDriver<'a> + ?Sized>(
    driver: &mut D,
    mut lanes: Vec<Lane<'a, D::Cache>>,
    sched: &mut Scheduler,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<Lane<'a, D::Cache>>> {
    let per_lane = driver.step_logits(&mut lanes)?;
    let mut survivors: Vec<Lane<'a, D::Cache>> = Vec::with_capacity(lanes.len());
    for (mut lane, logits) in lanes.into_iter().zip(per_lane) {
        let tok = {
            let mask = lane.constraint.as_mut().map(|c| c.allowed());
            driver.sample_logits(&logits, &lane.history, &lane.params, &mut lane.rng, mask)?
        };
        core_llm::report_generation_phase_for(
            lane.req_index,
            Some(core_llm::GenerationPhase::Generating),
        );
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
            LaneStep::Continue => survivors.push(lane),
            LaneStep::Done => driver.retire_lane(lane)?,
        }
    }
    Ok(survivors)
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
        LaneStep::Continue => Ok(Some(lane)),
        LaneStep::Done => {
            driver.retire_lane(lane)?;
            Ok(None)
        }
    }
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
                driver.retire_lane(lane)?;
            } else {
                kept.push(lane);
            }
        }
        state.lanes = kept;
        if state.lanes.is_empty() {
            admit_to_capacity(driver, &mut state, on_event)?;
            continue;
        }

        state.lanes =
            driver.run_step(std::mem::take(&mut state.lanes), &mut state.sched, on_event)?;

        if cancel.is_cancelled() {
            break;
        }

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

struct Qwen35Driver<'a> {
    model: &'a Qwen35Model,
    pool: Rc<RefCell<BlockPool>>,
    slots: Vec<Option<HybridContinuousSlot<'a>>>,
    cancels: Vec<CancelFlag>,
    batch_cancel: CancelFlag,
    resolved_seeds: Vec<Option<u64>>,
    prompt_lens: Vec<usize>,
    prefill_forwards: Vec<u64>,
    decode_steps: Vec<u64>,
    proposer_kinds: Vec<ProposerKind>,
    draft_depths: Vec<Option<u32>>,
    proposed_tokens: Vec<u64>,
    accepted_tokens: Vec<u64>,
    verify_steps: Vec<u64>,
    draft_times: Vec<Option<DraftTime>>,
    lookup_cascade_steps: Vec<u64>,
    lookup_cascade_accepted: Vec<u64>,
    lookup_cascade_backoff: Vec<core_llm::LookupCascadeBackoff>,
    lane_proposers: Vec<HybridSlotProposer<'a>>,
    lane_last_hidden: Vec<Option<Tensor>>,
    lane_draft_rngs: Vec<SplitMix64>,
    lane_stop_tokens: Vec<Vec<i32>>,
    lane_max_new_tokens: Vec<usize>,
    slot_errors: Vec<Option<HybridPrefillError>>,
    exactness: BatchExactness,
}

struct SlotDraftProposal {
    drafts: Vec<i32>,
    dists: Vec<Vec<(i32, f32)>>,
    proposed: bool,
    lookup_cascade: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpeculativeLaneStatus {
    Continue,
    Finished,
    Cancelled,
}

struct SpeculativeLaneCommit {
    accepted_tokens: Vec<i32>,
    status: SpeculativeLaneStatus,
}

/// Verify and emit a lane's proposed draft tokens plus optional bonus token, rechecking
/// cancellation before starting and after every non-terminal emission so a streaming callback
/// that cancels on an accepted draft stops immediately rather than emitting remaining drafts
/// or the bonus token (which could otherwise retire the lane with `MaxTokens` or `StopToken`).
#[allow(clippy::too_many_arguments)]
fn commit_speculative_lane_tokens<C>(
    lane: &mut Lane<'_, C>,
    drafts: &[i32],
    sched: &mut Scheduler,
    is_cancelled: &dyn Fn() -> bool,
    mut verify_draft: impl FnMut(usize, &mut Lane<'_, C>) -> Result<(i32, bool)>,
    mut sample_bonus: impl FnMut(&mut Lane<'_, C>) -> Result<i32>,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<SpeculativeLaneCommit> {
    let ri = lane.req_index;
    let mut accepted_tokens = Vec::with_capacity(drafts.len());
    if is_cancelled() {
        on_event(
            ri,
            StreamEvent::Done {
                reason: FinishReason::Cancelled,
                generated: sched.generated(lane.seq).len(),
            },
        );
        return Ok(SpeculativeLaneCommit {
            accepted_tokens,
            status: SpeculativeLaneStatus::Cancelled,
        });
    }

    let mut rejected = false;
    let mut finished = false;
    for (j, &draft) in drafts.iter().enumerate() {
        let (emitted, accepted) = verify_draft(j, lane)?;
        if accepted {
            accepted_tokens.push(draft);
        } else {
            rejected = true;
        }
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Generating));
        if let LaneStep::Done = record_lane_token_with_stop(
            sched,
            lane.seq,
            ri,
            emitted,
            &mut lane.history,
            &mut lane.next_token,
            lane.constraint.as_deref_mut(),
            lane.should_stop,
            on_event,
        ) {
            finished = true;
            break;
        }
        if is_cancelled() {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: sched.generated(lane.seq).len(),
                },
            );
            return Ok(SpeculativeLaneCommit {
                accepted_tokens,
                status: SpeculativeLaneStatus::Cancelled,
            });
        }
        if rejected {
            break;
        }
    }

    if !finished && !rejected {
        let bonus = sample_bonus(lane)?;
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Generating));
        if let LaneStep::Done = record_lane_token_with_stop(
            sched,
            lane.seq,
            ri,
            bonus,
            &mut lane.history,
            &mut lane.next_token,
            lane.constraint.as_deref_mut(),
            lane.should_stop,
            on_event,
        ) {
            finished = true;
        } else if is_cancelled() {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: sched.generated(lane.seq).len(),
                },
            );
            return Ok(SpeculativeLaneCommit {
                accepted_tokens,
                status: SpeculativeLaneStatus::Cancelled,
            });
        }
    }

    Ok(SpeculativeLaneCommit {
        accepted_tokens,
        status: if finished {
            SpeculativeLaneStatus::Finished
        } else {
            SpeculativeLaneStatus::Continue
        },
    })
}

impl<'a> Qwen35Driver<'a> {
    fn run_speculative_step(
        &mut self,
        mut lanes: Vec<Lane<'a, Qwen35Cache>>,
        sched: &mut Scheduler,
        on_event: &mut dyn FnMut(usize, StreamEvent),
    ) -> Result<Vec<Lane<'a, Qwen35Cache>>> {
        let b = lanes.len();
        let mut proposals: Vec<SlotDraftProposal> = Vec::with_capacity(b);
        let mut any_mtp = false;
        let mut tap_layers: Option<Vec<usize>> = None;

        // ---- Phase 1: Per-lane draft proposal (with rewindable constraint protection). ----
        for lane in lanes.iter_mut() {
            let ri = lane.req_index;
            let generated = sched.generated(lane.seq).len();
            let remaining = self.lane_max_new_tokens[ri].saturating_sub(generated);
            let budget_drafts = remaining.saturating_sub(1);
            let proposer = &mut self.lane_proposers[ri];
            if proposer.wants_mtp_hidden() {
                any_mtp = true;
            }
            if let Some(layers) = proposer.tap_layers() {
                if let Some(existing) = &tap_layers {
                    if existing.as_slice() != layers {
                        return Err(Error::Unsupported(
                            "batched speculative decode requires matching block-draft tap layers"
                                .into(),
                        ));
                    }
                } else {
                    tap_layers = Some(layers.to_vec());
                }
            }
            let max_drafts = proposer.max_drafts().min(budget_drafts);
            if max_drafts == 0 {
                proposals.push(SlotDraftProposal {
                    drafts: Vec::new(),
                    dists: Vec::new(),
                    proposed: false,
                    lookup_cascade: false,
                });
                continue;
            }

            if self.lookup_cascade_backoff[ri].is_ready() {
                if let HybridSlotProposer::BlockDraft {
                    lookup_cascade: Some(sam),
                    ..
                } = proposer
                {
                    if let Some(drafts) = crate::decode::engine::propose_lookup_cascade(
                        sam,
                        &lane.history,
                        max_drafts,
                        1,
                        &self.lane_stop_tokens[ri],
                        lane.constraint.as_deref_mut(),
                    ) {
                        let dists = if lane.params.temperature <= 0.0 {
                            Vec::new()
                        } else {
                            drafts.iter().map(|&d| vec![(d, 1.0)]).collect()
                        };
                        self.proposed_tokens[ri] += drafts.len() as u64;
                        proposals.push(SlotDraftProposal {
                            drafts,
                            dists,
                            proposed: true,
                            lookup_cascade: true,
                        });
                        continue;
                    }
                }
            }

            let pos = lane.cache.offset() + lane.position_delta;
            let cur_ids = input_ids(&[lane.next_token], self.model.device())?;
            let ctx = ProposeContext {
                cur: lane.next_token,
                cur_ids: &cur_ids,
                history: &lane.history,
                previous_hidden: self.lane_last_hidden[ri].as_ref(),
                position: pos,
                max_drafts,
                budget_drafts,
                max_rows: max_drafts,
            };
            let gen_cfg = GenerationConfig {
                sampling: lane.params,
                seed: self.resolved_seeds[ri],
                max_new_tokens: self.lane_max_new_tokens[ri],
                stop_tokens: self.lane_stop_tokens[ri].clone(),
            };
            let ckpt = lane.constraint.as_ref().map(|c| c.checkpoint());
            let started = std::time::Instant::now();
            let proposal = {
                let mut ds = DraftSampler::new(
                    &gen_cfg,
                    &mut self.lane_draft_rngs[ri],
                    lane.constraint.as_deref_mut(),
                    false,
                );
                match proposer {
                    HybridSlotProposer::None => unreachable!("max_drafts > 0"),
                    HybridSlotProposer::PromptLookup { proposer, .. } => {
                        proposer.propose(&ctx, &mut ds)?
                    }
                    HybridSlotProposer::Mtp { proposer, .. } => proposer.propose(&ctx, &mut ds)?,
                    HybridSlotProposer::BlockDraft { proposer, .. } => {
                        proposer.propose(&ctx, &mut ds)?
                    }
                }
            };
            if let (Some(c), Some(cp)) = (lane.constraint.as_mut(), ckpt) {
                c.rewind(cp);
            }
            let elapsed = started.elapsed();
            let (mut drafts, host_sync) = match proposal.drafts {
                Some(Drafts::Host(d)) => (d, true),
                Some(Drafts::Device(t)) => {
                    let ids = t
                        .flatten_all()?
                        .to_vec1::<u32>()?
                        .into_iter()
                        .map(|v| v as i32)
                        .collect();
                    (ids, false)
                }
                None => (Vec::new(), true),
            };
            let mut dists = proposal.dists;
            if dists.is_empty()
                && !proposal.device_draft_logits.is_empty()
                && lane.params.temperature > 0.0
            {
                let mut draft_history = lane.history.clone();
                let ckpt2 = lane.constraint.as_ref().map(|c| c.checkpoint());
                for (j, dl) in proposal.device_draft_logits.iter().enumerate() {
                    if j >= drafts.len() {
                        break;
                    }
                    let mask = lane.constraint.as_mut().map(|c| c.allowed());
                    dists.push(shaped_candidates(dl, &draft_history, &lane.params, mask)?);
                    draft_history.push(drafts[j]);
                    if !self.lane_stop_tokens[ri].contains(&drafts[j]) {
                        if let Some(c) = lane.constraint.as_mut() {
                            c.accept(drafts[j]);
                        }
                    }
                }
                if let (Some(c), Some(cp)) = (lane.constraint.as_mut(), ckpt2) {
                    c.rewind(cp);
                }
            }
            drafts.truncate(max_drafts);
            dists.truncate(drafts.len());
            self.draft_times[ri]
                .get_or_insert_with(DraftTime::default)
                .record(elapsed, host_sync);
            self.proposed_tokens[ri] += drafts.len() as u64;
            proposals.push(SlotDraftProposal {
                drafts,
                dists,
                proposed: true,
                lookup_cascade: false,
            });
        }

        // ---- Phase 2: Batched target verification forward over [B, s_max]. ----
        let s_max = proposals
            .iter()
            .map(|p| 1 + p.drafts.len())
            .max()
            .unwrap_or(1);
        let base_offsets: Vec<i32> = lanes.iter().map(|l| l.cache.offset()).collect();
        for lane in lanes.iter() {
            self.decode_steps[lane.req_index] += 1;
            self.verify_steps[lane.req_index] += 1;
        }

        let per_lane_outputs: Vec<(Tensor, Option<Tensor>, Option<Tensor>)> = match self.exactness {
            BatchExactness::Exact => {
                let mut outs = Vec::with_capacity(b);
                for (bi, lane) in lanes.iter_mut().enumerate() {
                    let ri = lane.req_index;
                    let len = 1 + proposals[bi].drafts.len();
                    let mut row_ids = Vec::with_capacity(len);
                    row_ids.push(lane.next_token);
                    row_ids.extend_from_slice(&proposals[bi].drafts);
                    lane.cache.set_prompt_ids(&row_ids);
                    let pos0 = base_offsets[bi] + lane.position_delta;
                    let pos: Vec<i32> = (0..len as i32).map(|t| pos0 + t).collect();
                    let ids = input_ids(&row_ids, self.model.device())?;
                    let want_mtp = self.lane_proposers[ri].wants_mtp_hidden();
                    let taps = self.lane_proposers[ri].tap_layers();
                    let out = self.model.verify_per_seq(
                        &ids,
                        &mut [&mut lane.cache],
                        &pos,
                        want_mtp,
                        taps,
                    )?;
                    outs.push((out.logits, out.mtp_hidden, out.tapped_hidden));
                }
                outs
            }
            BatchExactness::Throughput => {
                let mut flat_ids: Vec<u32> = Vec::with_capacity(b * s_max);
                let mut positions: Vec<i32> = Vec::with_capacity(b * s_max);
                for (bi, lane) in lanes.iter_mut().enumerate() {
                    let mut row_i32 = Vec::with_capacity(s_max);
                    row_i32.push(lane.next_token);
                    row_i32.extend_from_slice(&proposals[bi].drafts);
                    row_i32.resize(s_max, 0);
                    lane.cache.set_prompt_ids(&row_i32);
                    flat_ids.extend(row_i32.iter().map(|&v| v as u32));
                    let pos0 = base_offsets[bi] + lane.position_delta;
                    for t in 0..s_max as i32 {
                        positions.push(pos0 + t);
                    }
                }
                let ids = Tensor::from_vec(flat_ids, (b, s_max), self.model.device())?;
                let mut caches: Vec<&mut Qwen35Cache> =
                    lanes.iter_mut().map(|l| &mut l.cache).collect();
                let out = self.model.verify_per_seq(
                    &ids,
                    &mut caches,
                    &positions,
                    any_mtp,
                    tap_layers.as_deref(),
                )?;
                let mut outs = Vec::with_capacity(b);
                for bi in 0..b {
                    let lg = out.logits.narrow(0, bi, 1)?;
                    let mtp_h = match &out.mtp_hidden {
                        Some(h) => Some(h.narrow(0, bi, 1)?),
                        None => None,
                    };
                    let tap_h = match &out.tapped_hidden {
                        Some(h) => Some(h.narrow(0, bi, 1)?),
                        None => None,
                    };
                    outs.push((lg, mtp_h, tap_h));
                }
                outs
            }
        };

        // ---- Phase 3: Per-lane verification, acceptance, rollback, and proposer commit. ----
        let vocab = self.model.config().vocab_size as usize;
        let mut survivors = Vec::with_capacity(b);
        for (bi, (mut lane, (row_logits, mtp_h, tap_h))) in
            lanes.into_iter().zip(per_lane_outputs).enumerate()
        {
            let ri = lane.req_index;
            let cur = lane.next_token;
            let prop = &proposals[bi];
            let k = prop.drafts.len();
            let greedy = lane.params.temperature <= 0.0;
            let batch_cancel = self.batch_cancel.clone();
            let lane_cancel = self.cancels.get(ri).cloned();
            let is_cancelled = || {
                batch_cancel.is_cancelled()
                    || lane_cancel.as_ref().is_some_and(CancelFlag::is_cancelled)
            };

            let commit = commit_speculative_lane_tokens(
                &mut lane,
                &prop.drafts,
                sched,
                &is_cancelled,
                |j, lane| {
                    let lg_j = row_logits.narrow(1, j, 1)?.reshape((1, vocab))?;
                    if greedy {
                        let mask = lane.constraint.as_mut().map(|c| c.allowed());
                        let target_tok =
                            sample(&lg_j, &lane.history, &lane.params, &mut lane.rng, mask)?;
                        if target_tok == prop.drafts[j] {
                            Ok((prop.drafts[j], true))
                        } else {
                            Ok((target_tok, false))
                        }
                    } else {
                        let mask = lane.constraint.as_mut().map(|c| c.allowed());
                        let row = lg_j
                            .to_dtype(candle_core::DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let p = acceptance_target_host(row, &lane.history, &lane.params, mask);
                        let point_mass = [(prop.drafts[j], 1.0f32)];
                        let q = prop
                            .dists
                            .get(j)
                            .filter(|d| !d.is_empty())
                            .map_or(point_mass.as_slice(), Vec::as_slice);
                        let u1 = lane.rng.next_f32();
                        let u2 = lane.rng.next_f32();
                        match accept_token(&p, q, prop.drafts[j], u1, u2) {
                            Acceptance::Accepted(_) => Ok((prop.drafts[j], true)),
                            Acceptance::Rejected(corrected) => Ok((corrected, false)),
                        }
                    }
                },
                |lane| {
                    let lg_bonus = row_logits.narrow(1, k, 1)?.reshape((1, vocab))?;
                    let mask = lane.constraint.as_mut().map(|c| c.allowed());
                    sample(&lg_bonus, &lane.history, &lane.params, &mut lane.rng, mask)
                },
                on_event,
            )?;

            let accepted_tokens = commit.accepted_tokens;
            let accepted_count = accepted_tokens.len();
            self.accepted_tokens[ri] += accepted_count as u64;
            if prop.lookup_cascade {
                self.lookup_cascade_steps[ri] += 1;
                self.lookup_cascade_accepted[ri] += accepted_count as u64;
                self.lookup_cascade_backoff[ri]
                    .record_cascade_outcome(prop.drafts.len(), accepted_count);
            } else {
                self.lookup_cascade_backoff[ri].tick_non_cascade_step();
            }

            if commit.status != SpeculativeLaneStatus::Continue {
                self.retire_lane(lane)?;
                continue;
            }

            // Roll back target paged KV + DeltaNet recurrent state to keep `[..., cur, accepted...]`.
            let keep_len = base_offsets[bi] + 1 + accepted_count as i32;
            lane.cache.rollback_to(keep_len)?;

            // Commit kept target states to the lane's proposer.
            let pos0 = base_offsets[bi] + lane.position_delta;
            match &mut self.lane_proposers[ri] {
                HybridSlotProposer::None | HybridSlotProposer::PromptLookup { .. } => {}
                HybridSlotProposer::Mtp { proposer, .. } => {
                    let h = mtp_h.as_ref().ok_or_else(|| {
                        Error::Msg("batched MTP verify returned no target hidden rows".into())
                    })?;
                    if prop.proposed {
                        let kept_h = h.narrow(1, 0, 1 + accepted_count)?;
                        proposer.commit(cur, &accepted_tokens, Some(&kept_h), pos0 + 1)?;
                    } else {
                        let prev = self.lane_last_hidden[ri].as_ref().ok_or_else(|| {
                            Error::Msg("batched MTP catch-up missing previous hidden row".into())
                        })?;
                        proposer.catch_up(&[cur], Some(prev), pos0)?;
                    }
                    let next_last = h.narrow(1, accepted_count, 1)?.force_contiguous()?;
                    self.lane_last_hidden[ri] = Some(next_last);
                }
                HybridSlotProposer::BlockDraft { proposer, .. } => {
                    let h = tap_h.as_ref().ok_or_else(|| {
                        Error::Msg("batched block-draft verify returned no tapped rows".into())
                    })?;
                    let kept_taps = h.narrow(1, 0, 1 + accepted_count)?;
                    proposer.commit(cur, &accepted_tokens, Some(&kept_taps), pos0 + 1)?;
                }
            }

            survivors.push(lane);
        }

        Ok(survivors)
    }
}

impl<'a> ContinuousDriver<'a> for Qwen35Driver<'a> {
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
        self.proposer_kinds[ri] = prefilled.proposer.kind();
        self.draft_depths[ri] = prefilled.proposer.depth();
        self.lane_proposers[ri] = prefilled.proposer;
        self.lane_last_hidden[ri] = prefilled.last_hidden;
        self.lane_draft_rngs[ri] = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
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

    fn retire_lane(&mut self, lane: Lane<'a, Qwen35Cache>) -> Result<()> {
        let ri = lane.req_index;
        self.lane_proposers[ri] = HybridSlotProposer::None;
        self.lane_last_hidden[ri] = None;
        Ok(())
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, Qwen35Cache>]) -> Result<Vec<Tensor>> {
        for lane in lanes.iter() {
            self.decode_steps[lane.req_index] += 1;
            self.verify_steps[lane.req_index] += 1;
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

    fn run_step(
        &mut self,
        lanes: Vec<Lane<'a, Qwen35Cache>>,
        sched: &mut Scheduler,
        on_event: &mut dyn FnMut(usize, StreamEvent),
    ) -> Result<Vec<Lane<'a, Qwen35Cache>>> {
        let any_speculative = lanes
            .iter()
            .any(|l| !matches!(self.lane_proposers[l.req_index], HybridSlotProposer::None));
        if any_speculative {
            self.run_speculative_step(lanes, sched, on_event)
        } else {
            run_plain_step(self, lanes, sched, on_event)
        }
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
    Ok(generate_continuous_qwen35_speculative(
        model,
        requests,
        config,
        ContinuousSpeculative::Off,
        cancel,
        on_event,
    )?
    .into_iter()
    .map(|o| o.output)
    .collect())
}

/// Generate for many requests on the hybrid [`Qwen35Model`] decoder with **iteration-level
/// continuous batching** (`B >= 1`) and optional batched speculative decoding (SW-7432):
/// supports prompt-lookup, native MTP, and block-draft proposers with exact per-slot paged KV
/// and Gated DeltaNet recurrent-state rollback on rejected draft tokens.
pub fn generate_continuous_qwen35_speculative(
    model: &Qwen35Model,
    requests: &[BatchRequest],
    config: &ContinuousConfig,
    speculative: ContinuousSpeculative<'_>,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<ContinuousSpeculativeOutput>> {
    let slots: Vec<HybridContinuousSlot<'_>> = requests
        .iter()
        .map(|r| {
            let prompt_ids = r.prompt_ids.clone();
            let prompt_len = prompt_ids.len();
            let prefill: HybridPrefillFn<'_> = match speculative {
                ContinuousSpeculative::Off => Box::new(move |m, pool| {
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
                        last_hidden: None,
                        proposer: HybridSlotProposer::None,
                    })
                }),
                ContinuousSpeculative::PromptLookup { depth } => Box::new(move |m, pool| {
                    if depth == 0 {
                        return Err(HybridPrefillError::Backend(Error::Msg(
                            "generate_continuous_qwen35_speculative: depth must be >= 1".into(),
                        )));
                    }
                    let mut cache = m.new_paged_cache_with_checkpoints(pool.clone(), depth + 1);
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
                        last_hidden: None,
                        proposer: HybridSlotProposer::PromptLookup {
                            proposer: NgramProposer::default(),
                            depth,
                        },
                    })
                }),
                ContinuousSpeculative::Mtp { mtp, depth } => Box::new(move |m, pool| {
                    if depth == 0 {
                        return Err(HybridPrefillError::Backend(Error::Msg(
                            "generate_continuous_qwen35_speculative: depth must be >= 1".into(),
                        )));
                    }
                    let mut cache = m.new_paged_cache_with_checkpoints(pool.clone(), depth + 1);
                    cache.set_prompt_ids(&prompt_ids);
                    let ids =
                        input_ids(&prompt_ids, m.device()).map_err(HybridPrefillError::Backend)?;
                    let (logits, prompt_hidden) = m
                        .prefill_with_hidden(&ids, &mut cache, 0)
                        .map_err(HybridPrefillError::Backend)?;
                    let mut proposer = MtpProposer::new(mtp);
                    proposer
                        .warm(&prompt_ids, Some(&prompt_hidden))
                        .map_err(HybridPrefillError::Backend)?;
                    let rows = prompt_hidden
                        .dim(1)
                        .map_err(|e| HybridPrefillError::Backend(e.into()))?;
                    let last_hidden = prompt_hidden
                        .narrow(1, rows - 1, 1)
                        .and_then(|t| t.force_contiguous())
                        .map_err(|e| HybridPrefillError::Backend(e.into()))?;
                    Ok(PrefilledHybridSlot {
                        cache,
                        logits,
                        history: prompt_ids,
                        position_delta: 0,
                        last_hidden: Some(last_hidden),
                        proposer: HybridSlotProposer::Mtp { proposer, depth },
                    })
                }),
                ContinuousSpeculative::BlockDraft { draft, depth } => Box::new(move |m, pool| {
                    if depth == 0 {
                        return Err(HybridPrefillError::Backend(Error::Msg(
                            "generate_continuous_qwen35_speculative: depth must be >= 1".into(),
                        )));
                    }
                    let mut cache = m.new_paged_cache_with_checkpoints(pool.clone(), depth + 1);
                    cache.set_prompt_ids(&prompt_ids);
                    let ids =
                        input_ids(&prompt_ids, m.device()).map_err(HybridPrefillError::Backend)?;
                    let tap_layers = draft.config().target_layer_ids.clone();
                    let keep = draft.config().context_rows();
                    let (logits, tapped) = m
                        .forward_tapped(&ids, &mut cache, 0, &tap_layers, keep, LogitsScope::Last)
                        .map_err(HybridPrefillError::Backend)?;
                    let mut proposer = BlockDraftProposer::new(draft, m);
                    proposer
                        .warm(&prompt_ids, Some(&tapped))
                        .map_err(HybridPrefillError::Backend)?;
                    Ok(PrefilledHybridSlot {
                        cache,
                        logits,
                        history: prompt_ids,
                        position_delta: 0,
                        last_hidden: None,
                        proposer: HybridSlotProposer::BlockDraft {
                            proposer: Box::new(proposer),
                            tap_layers,
                            depth,
                            lookup_cascade: None,
                        },
                    })
                }),
            };
            HybridContinuousSlot {
                request: r.clone(),
                prompt_len,
                cancel: CancelFlag::new(),
                constraint: None,
                should_stop: None,
                prefill,
            }
        })
        .collect();
    generate_continuous_qwen35_slots(model, slots, config, cancel, on_event)?
        .into_iter()
        .map(|slot_res| match slot_res {
            Ok(o) => Ok(ContinuousSpeculativeOutput {
                output: o.output,
                proposer: o.proposer,
                draft_depth: o.draft_depth,
                proposed_tokens: o.proposed_tokens,
                accepted_tokens: o.accepted_tokens,
                verify_steps: o.verify_steps,
            }),
            Err(HybridPrefillError::Backend(err)) => Err(err),
            Err(HybridPrefillError::Core(err)) => Err(Error::Msg(err.to_string())),
        })
        .collect()
}

/// Provider continuous entry point for hybrid [`Qwen35Model`] supporting lazy per-slot multimodal
/// prefill, independent per-slot constraints, stop-string predicates, per-slot speculative
/// proposers (SW-7432), and per-slot cancellation.
/// Per-slot deferred prefill failures are isolated in the returned `Vec` so already-completed and
/// healthy active slots finish cleanly.
pub(crate) fn generate_continuous_qwen35_slots<'a>(
    model: &'a Qwen35Model,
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
    let lane_stop_tokens = slots
        .iter()
        .map(|s| s.request.stop_tokens.clone())
        .collect();
    let lane_max_new_tokens = slots.iter().map(|s| s.request.max_new_tokens).collect();
    let n = slots.len();
    let mut driver = Qwen35Driver {
        model,
        pool: BlockPool::new(config.block_size),
        slots: slots.into_iter().map(Some).collect(),
        cancels,
        batch_cancel: cancel.clone(),
        resolved_seeds: vec![None; n],
        prompt_lens,
        prefill_forwards: vec![0; n],
        decode_steps: vec![0; n],
        proposer_kinds: vec![ProposerKind::None; n],
        draft_depths: vec![None; n],
        proposed_tokens: vec![0; n],
        accepted_tokens: vec![0; n],
        verify_steps: vec![0; n],
        draft_times: vec![None; n],
        lookup_cascade_steps: vec![0; n],
        lookup_cascade_accepted: vec![0; n],
        lookup_cascade_backoff: vec![core_llm::LookupCascadeBackoff::default(); n],
        lane_proposers: (0..n).map(|_| HybridSlotProposer::None).collect(),
        lane_last_hidden: vec![None; n],
        lane_draft_rngs: vec![SplitMix64::new(0); n],
        lane_stop_tokens,
        lane_max_new_tokens,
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
                proposer: driver.proposer_kinds[ri],
                draft_depth: driver.draft_depths[ri],
                proposed_tokens: driver.proposed_tokens[ri],
                accepted_tokens: driver.accepted_tokens[ri],
                verify_steps: driver.verify_steps[ri],
                draft_time: driver.draft_times[ri],
                lookup_cascade_steps: driver.lookup_cascade_steps[ri],
                lookup_cascade_accepted: driver.lookup_cascade_accepted[ri],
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
                driver.retire_lane(lane)?;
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
                LaneStep::Continue => lanes.push(lane),
                LaneStep::Done => driver.retire_lane(lane)?,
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

    impl crate::decode::stream::ConstraintMask for FakeConstraint {
        fn allowed(&mut self) -> &[bool] {
            &self.allowed
        }
        fn accept(&mut self, token: i32) {
            self.accepted.push(token);
        }
    }

    impl RewindableConstraintMask for FakeConstraint {
        fn checkpoint(&self) -> usize {
            self.accepted.len()
        }

        fn rewind(&mut self, checkpoint: usize) {
            self.accepted.truncate(checkpoint);
        }
    }

    struct MockSlot<'a> {
        req: BatchRequest,
        delta: i32,
        constraint: Option<&'a mut dyn RewindableConstraintMask>,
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

    #[test]
    fn continuous_driver_speculative_run_step_rewinds_constraints_handles_eos_and_refills_slots() {
        struct SpecMockDriver<'a> {
            inner: MockDriver<'a>,
            drafts_by_slot: Vec<Vec<i32>>,
            proposed: Vec<u64>,
            accepted: Vec<u64>,
            rollbacks: Vec<i32>,
            retired: Vec<usize>,
        }

        impl<'a> ContinuousDriver<'a> for SpecMockDriver<'a> {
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
                self.inner.prepare_lane(ri, seq, sched)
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

            fn retire_lane(&mut self, lane: Lane<'a, FakeCache>) -> Result<()> {
                self.retired.push(lane.req_index);
                Ok(())
            }

            fn run_step(
                &mut self,
                lanes: Vec<Lane<'a, FakeCache>>,
                sched: &mut Scheduler,
                on_event: &mut dyn FnMut(usize, StreamEvent),
            ) -> Result<Vec<Lane<'a, FakeCache>>> {
                let mut survivors = Vec::new();
                for mut lane in lanes {
                    let ri = lane.req_index;
                    let base = lane.cache.offset;
                    let ckpt = lane.constraint.as_ref().map(|c| c.checkpoint());
                    let mut drafts = Vec::new();
                    for _ in 0..2 {
                        if let Some(d) = self.drafts_by_slot[ri].first().copied() {
                            self.drafts_by_slot[ri].remove(0);
                            if let Some(c) = lane.constraint.as_deref_mut() {
                                c.accept(d);
                            }
                            drafts.push(d);
                        }
                    }
                    if let (Some(c), Some(cp)) = (lane.constraint.as_deref_mut(), ckpt) {
                        c.rewind(cp);
                    }
                    self.proposed[ri] += drafts.len() as u64;
                    lane.cache.offset = base + 1 + drafts.len() as i32;

                    let mut accepted_here = 0usize;
                    let mut rejected = false;
                    let mut finished = false;
                    for d in drafts {
                        let target = self.inner.next_emit_by_slot[ri].remove(0);
                        let emitted = if target == d {
                            accepted_here += 1;
                            d
                        } else {
                            rejected = true;
                            target
                        };
                        if let LaneStep::Done = record_lane_token_with_stop(
                            sched,
                            lane.seq,
                            ri,
                            emitted,
                            &mut lane.history,
                            &mut lane.next_token,
                            lane.constraint.as_deref_mut(),
                            lane.should_stop,
                            on_event,
                        ) {
                            finished = true;
                            break;
                        }
                        if rejected {
                            break;
                        }
                    }
                    if !finished && !rejected {
                        let bonus = self.inner.next_emit_by_slot[ri].remove(0);
                        if let LaneStep::Done = record_lane_token_with_stop(
                            sched,
                            lane.seq,
                            ri,
                            bonus,
                            &mut lane.history,
                            &mut lane.next_token,
                            lane.constraint.as_deref_mut(),
                            lane.should_stop,
                            on_event,
                        ) {
                            finished = true;
                        }
                    }
                    self.accepted[ri] += accepted_here as u64;
                    let keep = base + 1 + accepted_here as i32;
                    if lane.cache.offset > keep {
                        self.rollbacks[ri] += lane.cache.offset - keep;
                        lane.cache.offset = keep;
                    }
                    if !finished {
                        survivors.push(lane);
                    } else {
                        self.retire_lane(lane)?;
                    }
                }
                Ok(survivors)
            }
        }

        let mut mask0 = FakeConstraint {
            allowed: vec![true; 8],
            accepted: Vec::new(),
        };
        let requests = vec![
            req(vec![10, 11], 4, vec![7]),
            req(vec![20, 21], 4, vec![7]),
            req(vec![30, 31], 3, vec![7]),
            req(vec![40, 41], 2, vec![7]),
        ];
        let mut driver = SpecMockDriver {
            inner: MockDriver {
                cancels: vec![CancelFlag::new(); 4],
                slots: vec![
                    Some(MockSlot {
                        req: requests[0].clone(),
                        delta: 0,
                        constraint: Some(&mut mask0),
                        should_stop: None,
                    }),
                    Some(MockSlot {
                        req: requests[1].clone(),
                        delta: 0,
                        constraint: None,
                        should_stop: None,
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
                ],
                step_log: Vec::new(),
                next_emit_by_slot: vec![
                    vec![1, 2, 3, 4],
                    vec![2, 3, 7, 5],
                    vec![1, 2, 3, 4],
                    vec![5, 6],
                ],
                vocab: 8,
            },
            drafts_by_slot: vec![vec![2, 6, 4], vec![3, 7], vec![2, 3], vec![6]],
            proposed: vec![0; 4],
            accepted: vec![0; 4],
            rollbacks: vec![0; 4],
            retired: Vec::new(),
        };

        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &CancelFlag::new(),
            &mut driver,
            &mut |_, _| {},
        )
        .unwrap();

        assert_eq!(sched.generated(seq_ids[0]), &[1, 2, 3, 4]);
        assert_eq!(sched.finish_reason(seq_ids[0]), Some(CoreFinish::Length));
        assert_eq!(sched.generated(seq_ids[1]), &[2, 3]);
        assert_eq!(sched.finish_reason(seq_ids[1]), Some(CoreFinish::Stop));
        assert_eq!(sched.generated(seq_ids[2]), &[1, 2, 3]);
        assert_eq!(sched.finish_reason(seq_ids[2]), Some(CoreFinish::Length));
        assert_eq!(sched.generated(seq_ids[3]), &[5, 6]);
        assert_eq!(sched.finish_reason(seq_ids[3]), Some(CoreFinish::Length));

        assert_eq!(driver.proposed, vec![3, 2, 2, 1]);
        assert_eq!(driver.accepted, vec![2, 2, 2, 1]);
        assert_eq!(driver.rollbacks[0], 1, "slot 0 rejected 1 draft");
        let mut retired = driver.retired.clone();
        retired.sort_unstable();
        assert_eq!(retired, vec![0, 1, 2, 3]);
        drop(driver);
        assert_eq!(
            mask0.accepted,
            vec![1, 2, 3, 4],
            "constraint state must match committed tokens only (rewound rejected draft 6)"
        );
    }

    #[test]
    fn continuous_driver_retires_lanes_on_one_token_finish_and_per_slot_cancel() {
        struct RetireTrackingDriver<'a> {
            inner: MockDriver<'a>,
            retired: Vec<usize>,
        }

        impl<'a> ContinuousDriver<'a> for RetireTrackingDriver<'a> {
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
                self.inner.prepare_lane(ri, seq, sched)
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

            fn retire_lane(&mut self, lane: Lane<'a, FakeCache>) -> Result<()> {
                self.retired.push(lane.req_index);
                Ok(())
            }
        }

        // Slot 0 finishes on its first (prefill) token (`max_new_tokens == 1` -> `admit_driver_lane`
        // `LaneStep::Done`). Slot 1 is cancelled after prefill before its first decode step
        // (`run_continuous` per-slot cancellation branch). Slot 2 refills and finishes normally.
        let requests = vec![
            req(vec![10, 11], 1, vec![7]),
            req(vec![20, 21], 4, vec![7]),
            req(vec![30, 31], 2, vec![7]),
        ];
        let cancels = vec![CancelFlag::new(), CancelFlag::new(), CancelFlag::new()];
        let cancel_slot1 = cancels[1].clone();
        let mut driver = RetireTrackingDriver {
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
                next_emit_by_slot: vec![vec![1], vec![2, 3, 4, 5], vec![5, 6]],
                vocab: 8,
            },
            retired: Vec::new(),
        };

        let mut done_events = Vec::new();
        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &CancelFlag::new(),
            &mut driver,
            &mut |ri, ev| match ev {
                StreamEvent::Token { step: 0, .. } if ri == 1 => {
                    cancel_slot1.cancel();
                }
                StreamEvent::Done { reason, generated } => {
                    done_events.push((ri, reason, generated));
                }
                _ => {}
            },
        )
        .unwrap();

        assert_eq!(sched.generated(seq_ids[0]), &[1]);
        assert_eq!(sched.finish_reason(seq_ids[0]), Some(CoreFinish::Length));
        assert_eq!(sched.generated(seq_ids[1]), &[2]);
        assert_eq!(
            generation_output(&sched, seq_ids[1]).finish_reason,
            FinishReason::Cancelled
        );
        assert_eq!(sched.generated(seq_ids[2]), &[5, 6]);
        assert_eq!(sched.finish_reason(seq_ids[2]), Some(CoreFinish::Length));

        assert!(done_events.contains(&(0, FinishReason::MaxTokens, 1)));
        assert!(done_events.contains(&(1, FinishReason::Cancelled, 1)));
        assert!(done_events.contains(&(2, FinishReason::MaxTokens, 2)));

        assert_eq!(
            driver.retired,
            vec![0, 1, 2],
            "retire_lane must fire on 1-token prefill finish, per-slot cancel, and normal finish"
        );
    }

    #[test]
    fn speculative_commit_rechecks_per_slot_cancel_after_first_accepted_draft() {
        // Covers both failure modes from PR #1586 review:
        // - Slot 0 (max_new_tokens = 4, drafts = [2, 3], bonus = 4): continuing past draft 0 would
        //   exhaust the token budget and retire with `MaxTokens` instead of `Cancelled`.
        // - Slot 1 (stop_tokens = [7], drafts = [5, 7]): continuing past draft 0 would hit the
        //   stop token and retire with `StopToken` instead of `Cancelled`.
        // - Slot 2 refills a freed slot and completes normally.
        struct CancelSpecMockDriver<'a> {
            inner: MockDriver<'a>,
            batch_cancel: CancelFlag,
            drafts_by_slot: Vec<Vec<i32>>,
            bonus_sampled: Vec<usize>,
            accepted: Vec<u64>,
            retired: Vec<usize>,
        }

        impl<'a> ContinuousDriver<'a> for CancelSpecMockDriver<'a> {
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
                self.inner.prepare_lane(ri, seq, sched)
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

            fn retire_lane(&mut self, lane: Lane<'a, FakeCache>) -> Result<()> {
                self.retired.push(lane.req_index);
                Ok(())
            }

            fn run_step(
                &mut self,
                lanes: Vec<Lane<'a, FakeCache>>,
                sched: &mut Scheduler,
                on_event: &mut dyn FnMut(usize, StreamEvent),
            ) -> Result<Vec<Lane<'a, FakeCache>>> {
                let mut survivors = Vec::new();
                for mut lane in lanes {
                    let ri = lane.req_index;
                    let drafts: Vec<i32> = self.drafts_by_slot[ri].drain(..).collect();
                    let batch_cancel = self.batch_cancel.clone();
                    let lane_cancel = self.inner.cancels.get(ri).cloned();
                    let is_cancelled = || {
                        batch_cancel.is_cancelled()
                            || lane_cancel.as_ref().is_some_and(CancelFlag::is_cancelled)
                    };
                    let targets =
                        RefCell::new(std::mem::take(&mut self.inner.next_emit_by_slot[ri]));
                    let bonus_hits = &mut self.bonus_sampled[ri];
                    let commit = commit_speculative_lane_tokens(
                        &mut lane,
                        &drafts,
                        sched,
                        &is_cancelled,
                        |j, _lane| {
                            let target = targets.borrow_mut().remove(0);
                            if target == drafts[j] {
                                Ok((drafts[j], true))
                            } else {
                                Ok((target, false))
                            }
                        },
                        |_lane| {
                            *bonus_hits += 1;
                            Ok(targets.borrow_mut().remove(0))
                        },
                        on_event,
                    )?;
                    self.inner.next_emit_by_slot[ri] = targets.into_inner();
                    self.accepted[ri] += commit.accepted_tokens.len() as u64;
                    if commit.status == SpeculativeLaneStatus::Continue {
                        survivors.push(lane);
                    } else {
                        self.retire_lane(lane)?;
                    }
                }
                Ok(survivors)
            }
        }

        let requests = vec![
            req(vec![10, 11], 4, vec![7]),
            req(vec![20, 21], 5, vec![7]),
            req(vec![30, 31], 2, vec![7]),
        ];
        let cancels = vec![CancelFlag::new(), CancelFlag::new(), CancelFlag::new()];
        let cancel0 = cancels[0].clone();
        let cancel1 = cancels[1].clone();
        let batch_cancel = CancelFlag::new();
        let mut driver = CancelSpecMockDriver {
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
                next_emit_by_slot: vec![vec![1, 2, 3, 4], vec![4, 5, 7, 6], vec![1, 2]],
                vocab: 8,
            },
            batch_cancel: batch_cancel.clone(),
            drafts_by_slot: vec![vec![2, 3], vec![5, 7], vec![2]],
            bonus_sampled: vec![0; 3],
            accepted: vec![0; 3],
            retired: Vec::new(),
        };

        let mut emitted_tokens: Vec<(usize, i32)> = Vec::new();
        let mut done_events: Vec<(usize, FinishReason, usize)> = Vec::new();
        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &batch_cancel,
            &mut driver,
            &mut |ri, ev| match ev {
                StreamEvent::Token { id, step } => {
                    emitted_tokens.push((ri, id));
                    if ri == 0 && step == 1 {
                        cancel0.cancel();
                    }
                    if ri == 1 && step == 1 {
                        cancel1.cancel();
                    }
                }
                StreamEvent::Done { reason, generated } => {
                    done_events.push((ri, reason, generated));
                }
            },
        )
        .unwrap();

        assert_eq!(sched.generated(seq_ids[0]), &[1, 2]);
        assert_eq!(
            generation_output(&sched, seq_ids[0]).finish_reason,
            FinishReason::Cancelled,
            "cancelling after draft 0 must not continue into budget-exhausting draft 1 / bonus"
        );
        assert_eq!(sched.generated(seq_ids[1]), &[4, 5]);
        assert_eq!(
            generation_output(&sched, seq_ids[1]).finish_reason,
            FinishReason::Cancelled,
            "cancelling after draft 0 must not continue into stop-token draft 1"
        );
        assert_eq!(sched.generated(seq_ids[2]), &[1, 2]);
        assert_eq!(
            generation_output(&sched, seq_ids[2]).finish_reason,
            FinishReason::MaxTokens
        );

        assert_eq!(
            driver.bonus_sampled[0], 0,
            "bonus must not be sampled after cancel"
        );
        assert_eq!(
            driver.bonus_sampled[1], 0,
            "bonus must not be sampled after cancel"
        );
        assert_eq!(driver.accepted[0], 1);
        assert_eq!(driver.accepted[1], 1);
        assert_eq!(
            done_events.len(),
            3,
            "each request must emit exactly one Done event"
        );
        assert!(done_events.contains(&(0, FinishReason::Cancelled, 2)));
        assert!(done_events.contains(&(1, FinishReason::Cancelled, 2)));
        assert!(done_events.contains(&(2, FinishReason::MaxTokens, 2)));
        assert_eq!(driver.retired, vec![0, 1, 2]);
        assert!(!emitted_tokens.contains(&(0, 3)));
        assert!(!emitted_tokens.contains(&(0, 4)));
        assert!(!emitted_tokens.contains(&(1, 7)));
    }

    #[test]
    fn speculative_commit_rechecks_batch_cancel_after_first_accepted_draft() {
        struct BatchCancelSpecMockDriver<'a> {
            inner: MockDriver<'a>,
            batch_cancel: CancelFlag,
            drafts_by_slot: Vec<Vec<i32>>,
            bonus_sampled: Vec<usize>,
            retired: Vec<usize>,
        }

        impl<'a> ContinuousDriver<'a> for BatchCancelSpecMockDriver<'a> {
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
                self.inner.prepare_lane(ri, seq, sched)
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

            fn retire_lane(&mut self, lane: Lane<'a, FakeCache>) -> Result<()> {
                self.retired.push(lane.req_index);
                Ok(())
            }

            fn run_step(
                &mut self,
                lanes: Vec<Lane<'a, FakeCache>>,
                sched: &mut Scheduler,
                on_event: &mut dyn FnMut(usize, StreamEvent),
            ) -> Result<Vec<Lane<'a, FakeCache>>> {
                let mut survivors = Vec::new();
                for mut lane in lanes {
                    let ri = lane.req_index;
                    let drafts: Vec<i32> = self.drafts_by_slot[ri].drain(..).collect();
                    let batch_cancel = self.batch_cancel.clone();
                    let lane_cancel = self.inner.cancels.get(ri).cloned();
                    let is_cancelled = || {
                        batch_cancel.is_cancelled()
                            || lane_cancel.as_ref().is_some_and(CancelFlag::is_cancelled)
                    };
                    let targets =
                        RefCell::new(std::mem::take(&mut self.inner.next_emit_by_slot[ri]));
                    let bonus_hits = &mut self.bonus_sampled[ri];
                    let commit = commit_speculative_lane_tokens(
                        &mut lane,
                        &drafts,
                        sched,
                        &is_cancelled,
                        |j, _lane| {
                            let target = targets.borrow_mut().remove(0);
                            if target == drafts[j] {
                                Ok((drafts[j], true))
                            } else {
                                Ok((target, false))
                            }
                        },
                        |_lane| {
                            *bonus_hits += 1;
                            Ok(targets.borrow_mut().remove(0))
                        },
                        on_event,
                    )?;
                    self.inner.next_emit_by_slot[ri] = targets.into_inner();
                    if commit.status == SpeculativeLaneStatus::Continue {
                        survivors.push(lane);
                    } else {
                        self.retire_lane(lane)?;
                    }
                }
                Ok(survivors)
            }
        }

        let requests = vec![
            req(vec![10, 11], 4, vec![7]),
            req(vec![20, 21], 4, vec![7]),
            req(vec![30, 31], 3, vec![7]),
        ];
        let batch_cancel = CancelFlag::new();
        let cancel_trigger = batch_cancel.clone();
        let mut driver = BatchCancelSpecMockDriver {
            inner: MockDriver {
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
                next_emit_by_slot: vec![vec![1, 2, 3, 4], vec![4, 5, 6, 1], vec![1, 2, 3]],
                vocab: 8,
            },
            batch_cancel: batch_cancel.clone(),
            drafts_by_slot: vec![vec![2, 3], vec![5, 6], vec![2, 3]],
            bonus_sampled: vec![0; 3],
            retired: Vec::new(),
        };

        let mut done_events: Vec<(usize, FinishReason, usize)> = Vec::new();
        let (sched, seq_ids) = run_continuous(
            &requests,
            2,
            &batch_cancel,
            &mut driver,
            &mut |ri, ev| match ev {
                StreamEvent::Token { step: 1, .. } if ri == 0 => {
                    cancel_trigger.cancel();
                }
                StreamEvent::Done { reason, generated } => {
                    done_events.push((ri, reason, generated));
                }
                _ => {}
            },
        )
        .unwrap();

        assert_eq!(sched.generated(seq_ids[0]), &[1, 2]);
        assert_eq!(
            generation_output(&sched, seq_ids[0]).finish_reason,
            FinishReason::Cancelled
        );
        assert_eq!(sched.generated(seq_ids[1]), &[4]);
        assert_eq!(
            generation_output(&sched, seq_ids[1]).finish_reason,
            FinishReason::Cancelled
        );
        assert!(
            sched.generated(seq_ids[2]).is_empty(),
            "queued request must not be prefilled after batch cancel"
        );
        assert_eq!(
            generation_output(&sched, seq_ids[2]).finish_reason,
            FinishReason::Cancelled
        );
        assert_eq!(driver.bonus_sampled, vec![0, 0, 0]);
        assert_eq!(
            done_events.len(),
            3,
            "no double Done emission on batch cancel"
        );
        assert!(done_events.contains(&(0, FinishReason::Cancelled, 2)));
        assert!(done_events.contains(&(1, FinishReason::Cancelled, 1)));
        assert!(done_events.contains(&(2, FinishReason::Cancelled, 0)));
        assert_eq!(driver.retired, vec![0, 1]);
    }
}
