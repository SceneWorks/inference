//! Iteration-level continuous batching (epic 7153, story 7281).
//!
//! [`generate_batch`](crate::decode::generate_batch) (story 7167) is *synchronous*: a batch is
//! assembled, decoded in lockstep to completion, and only then does the next batch start.
//! [`generate_continuous`] is *iteration-level*: it keeps up to `max_batch` sequences decoding at
//! once over **per-sequence** [`PagedKvCache`]s on one shared [`BlockPool`], and the moment a
//! sequence retires it prefills a waiting request into the freed slot — the batch never drains.
//! The host-side admission / retirement policy is the backend-neutral [`core_llm::Scheduler`]; this
//! module owns only the MLX tensors.
//!
//! ## Two modes — an irreducible tradeoff (see [`BatchExactness`])
//! On MLX (and any GPU backend) bit-exactness to a batch-1 run and throughput-scaling-with-occupancy
//! are **mutually exclusive**, because the throughput win of batching *is* the restructured matmul
//! reduction (amortizing the weight reads across the batch), which is exactly what perturbs the
//! floating-point result. Measured on this engine: MLX's bf16 matmul is not row-invariant (a batched
//! projection's row diverges from its batch-1 value by up to ~1 bf16 ULP on the logits — enough to
//! flip a greedy near-tie), and conversely per-sequence forwards do not overlap on the device (decode
//! tok/s is flat across occupancy). So:
//! - [`BatchExactness::Exact`] runs each sequence as its own batch-1 forward: **byte-identical** to
//!   running that request alone, but no throughput scaling.
//! - [`BatchExactness::Throughput`] batches the projections / MLP / lm_head and runs only attention
//!   per-sequence ([`CausalLm::decode_logits_per_seq`]): throughput scales with occupancy, at the
//!   cost of sub-ULP divergence (a row *tracks* its batch-1 run, like `generate_batch`).
//!
//! The BF16 and MLX Q8 builds of Glimmer are the exception: their `Throughput` rows have the bits of
//! a one-row step, so they are byte-identical to `Exact` and share only the dispatches whose bits do not depend on the
//! row count. That covers decode steps. A prompt's bits also depend on where its prefill is cut,
//! which each slot's prefill decides.
//!
//! Both modes get iteration-level admission (admit-on-retire) and per-sequence paged attention (no
//! padding mask, no max-context reservation). The bit-exact equality assertion in `tests/batch.rs`
//! runs against `Exact`.
//!
//! ## Compressed KV (story sc-20681)
//! [`generate_continuous_kv`] runs the same loop under the product's compressed-KV policy
//! ([`ContinuousKv`]), qualified exactly as the single-request plan
//! ([`core_llm::qualify_kv_compression`]) with the run's batch — the sequences that decode
//! together, `min(requests, max_batch)`. The table's evidence is single-sequence, so a run of more
//! than one concurrent sequence decodes every request on the dense paged cache with
//! [`KvCacheFallbackReason::BatchedDecode`] (sc-20688 review). The paged compressed cache is never
//! engaged by a product run: a lone qualified request on this path runs dense as
//! [`KvCacheFallbackReason::UnsupportedRequest`] (a product serves a single request through the
//! measured contiguous path instead). Only this crate's own tests arm the per-sequence
//! experiment, under which each sequence of a batch qualifies on its own: a qualified request then
//! decodes on K8V8 pages of one shared [`PackedPagePool`] read in place by the fused paged
//! reader, every other request on the dense paged cache beside it. Each output carries its own [`KvCacheReport`] saying which it ran and why. In `Throughput` mode the compressed sequences of a step attend through one fused paged
//! dispatch per layer — a page table and per-sequence lengths, no padding mask — so jagged
//! sequences batch compressed. With a [`PagedPrefixCache`] a request starts on the longest stored
//! prefix's pages (reference-counted, copy-on-write) and stores its own sequence back; a store of
//! another cache identity is refused and never consulted.

use std::cell::RefCell;
use std::rc::Rc;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::Array;

use core_llm::schedule::{Scheduler, SeqId, SeqSpec};
use core_llm::{
    accept_token, Acceptance, DraftTime, FinishReason as CoreFinish, KvCacheFallbackReason,
    KvCacheReport, KvCompressionPolicy, KvModelFamily, ProposerKind,
};

use crate::decode::batch::BatchRequest;
use crate::decode::block_draft::{BlockDraftProposer, TappedQwen35};
use crate::decode::cancel::{watch_prefill, CancelFlag};
use crate::decode::engine::{
    seq_rows, DraftSampler, Drafts, ProposeContext, Proposer, RewindableConstraintMask,
    SampledToken, TokenSampler,
};
use crate::decode::prefix::{PagedPrefixCache, PagedPrefixLookup};
use crate::decode::proposers::{MtpProposer, NgramProposer};
use crate::decode::stream::{
    default_seed, FinishReason, GenerationConfig, GenerationOutput, StreamEvent,
};
use crate::decode::{record_lane_token_with_stop, BufferRelease, LaneStep};
use crate::error::{Error, Result};
use crate::models::{BlockDraft, CausalLm, Qwen35Cache, Qwen35Model};
use crate::primitives::kv_cache::KvCache;
use crate::primitives::nn::input_ids;
use crate::primitives::sampler::{
    acceptance_target, argmax_rows_array, argmax_rows_device, draw_token, read_i32_array,
    sample_with_path, SamplingParams, SplitMix64, TokenRng,
};
use crate::primitives::{
    BlockPool, CompiledKernelHandle, PackedCodeBits, PackedPagePool, PagedCacheIdentity,
    PagedCacheRequest, PagedCacheSelection, PagedKvCache, PagedModelKey, PagedPackedKvCache,
    PACKED_METAL_QUANT_GROUP_SIZE,
};

/// Numerical mode for [`generate_continuous`]'s decode forward — a throughput/exactness tradeoff
/// that is fundamental, not an implementation choice (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchExactness {
    /// Each sequence is decoded as its own batch-1 forward, so a row's output is **byte-identical**
    /// to running that request alone. Throughput does **not** scale with occupancy (MLX serializes
    /// the independent per-sequence forwards). The default, and the mode the bit-exact equality
    /// assertion runs against.
    #[default]
    Exact,
    /// The projections, MLP, and lm_head are **batched** over the active sequences and only attention
    /// runs per-sequence. Throughput scales with occupancy (weight reads amortized across the batch),
    /// but a row only **tracks** its batch-1 run — MLX's batched matmul is not row-invariant, so the
    /// logits diverge at sub-ULP (the same class as the `generate_batch` caveat).
    Throughput,
}

/// Configuration for [`generate_continuous`].
#[derive(Clone, Debug)]
pub struct ContinuousConfig {
    /// Maximum number of sequences decoding concurrently. Requests beyond this wait in admission
    /// order and fill a slot the instant one retires.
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

/// The compressed-KV policy of one [`generate_continuous_kv`] run (sc-20681).
pub struct ContinuousKv<'a> {
    /// The product's opt-in; [`KvCompressionPolicy::Off`] (the default) runs every request on the
    /// dense paged cache exactly as [`generate_continuous`] does.
    pub policy: KvCompressionPolicy,
    /// The loaded decoder's qualification-table family (`None` when it has none).
    pub family: Option<KvModelFamily>,
    /// Tokens per packed page (a positive multiple of the 32-token quantization group) of the
    /// run's own page pool; a prefix store brings its own pool.
    pub page_tokens: usize,
    /// The fused paged reader; `None` builds the K8V8 reader when the policy is on.
    pub reader: Option<CompiledKernelHandle>,
    /// A shared-prefix store over paged compressed KV, consulted and filled by the compressed
    /// requests when its identity matches this run's (its pool is then the run's pool).
    pub prefix: Option<&'a mut PagedPrefixCache>,
    /// The page pool to run on when no matching prefix store brings one (a long-lived caller
    /// keeps one pool across runs); `None` makes one for the run.
    pub pool: Option<Rc<RefCell<PackedPagePool>>>,
    /// The model identity (checkpoint and revision) the run's compressed caches are keyed by,
    /// with the decoder's [`CausalLm::cache_fingerprint`]. Empty means unkeyed: a prefix store
    /// is then refused, never shared.
    pub model_identity: &'a str,
    /// Per-request cancellation (one flag per request, or empty for none): a cancelled request
    /// leaves the batch — finishing [`FinishReason::Cancelled`] with its partial output and its
    /// pages released — while the others keep decoding. The run's own `cancel` stops them all.
    pub cancels: &'a [CancelFlag],
    /// Per-request opt-ins (one per request, or empty to apply [`Self::policy`] to all): a
    /// server batch mixes requests that opted in with requests that did not.
    pub policies: &'a [KvCompressionPolicy],
    /// Experimental, and compiled only into this crate's own tests: qualify every sequence of a
    /// run on its own, so the paged compressed machinery (shared page pool, fused paged reader,
    /// prefix store, copy-on-write) can run. Without it — every build outside those tests — no
    /// request runs paged compressed: a batch of more than one is
    /// [`KvCacheFallbackReason::BatchedDecode`], a lone request
    /// [`KvCacheFallbackReason::UnsupportedRequest`].
    #[cfg(test)]
    pub(crate) experimental_per_sequence_compression: bool,
}

impl ContinuousKv<'_> {
    /// Whether this run arms the per-sequence paged compressed experiment (only ever in tests).
    #[cfg(test)]
    fn per_sequence_armed(&self) -> bool {
        self.experimental_per_sequence_compression
    }

    #[cfg(not(test))]
    fn per_sequence_armed(&self) -> bool {
        false
    }
}

impl Default for ContinuousKv<'_> {
    fn default() -> Self {
        Self {
            policy: KvCompressionPolicy::Off,
            family: None,
            page_tokens: 64,
            reader: None,
            prefix: None,
            pool: None,
            model_identity: "",
            cancels: &[],
            policies: &[],
            #[cfg(test)]
            experimental_per_sequence_compression: false,
        }
    }
}

/// One request's result from [`generate_continuous_kv`].
#[derive(Clone, Debug)]
pub struct ContinuousOutput {
    pub output: GenerationOutput,
    /// The KV cache the request ran on: compressed, or dense with its reason.
    pub kv_cache: KvCacheReport,
    /// Prompt positions started from a stored prefix instead of prefilled.
    pub reused_prefix_tokens: usize,
    /// Why the run's prefix store was not consulted for this request (an identity mismatch).
    pub prefix_refused: Option<String>,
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
        proposer: BlockDraftProposer<'a>,
        target: TappedQwen35<'a>,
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
            Self::BlockDraft { target, .. } => Some(&target.layers),
            _ => None,
        }
    }
}

/// Speculative proposer selection for model-level [`generate_continuous_qwen35_speculative`].
#[derive(Clone, Copy, Debug, Default)]
pub enum ContinuousSpeculative<'a> {
    /// Plain continuous batching with no speculation.
    #[default]
    Off,
    /// N-gram prompt-lookup proposer at the given draft depth (`>= 1`).
    PromptLookup { depth: usize },
    /// Checkpoint-native Qwen3.8 / Qwen4 MTP proposer at the given draft depth (`>= 1`).
    Mtp { depth: usize },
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

/// Prefill output of one slot admitted into the hybrid `Qwen35Model` continuous loop.
pub(crate) struct PrefilledHybridSlot<'a> {
    pub cache: Qwen35Cache,
    pub logits: Array,
    pub history: Vec<i32>,
    pub position_delta: i32,
    pub last_hidden: Option<Array>,
    pub proposer: HybridSlotProposer<'a>,
}

pub(crate) enum HybridPrefillError {
    Backend(Error),
    Core(core_llm::Error),
}

pub(crate) type HybridPrefillFn<'a> = Box<
    dyn FnOnce(&'a Qwen35Model) -> std::result::Result<PrefilledHybridSlot<'a>, HybridPrefillError>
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

type CausalLane<'a> = Lane<'a, PagedCacheSelection>;

impl CausalLane<'_> {
    fn kv_cache(&mut self) -> &mut dyn KvCache {
        self.cache.cache_mut()
    }

    fn packed(&mut self) -> Option<&mut PagedPackedKvCache> {
        self.cache
            .cache_mut()
            .as_any_mut()
            .downcast_mut::<PagedPackedKvCache>()
    }
}

/// The caches, pools and prefix store one run draws from.
struct KvRun<'a> {
    policy: KvCompressionPolicy,
    family: Option<KvModelFamily>,
    dense_pool: Rc<RefCell<BlockPool>>,
    /// `None` when the policy is off, or when no pool fits this decoder (`pool_refusal`).
    packed_pool: Option<Rc<RefCell<PackedPagePool>>>,
    pool_refusal: Option<String>,
    reader: Option<CompiledKernelHandle>,
    /// The store and this run's identity, when they match.
    store: Option<(&'a mut PagedPrefixCache, PagedCacheIdentity)>,
    /// A store refused for its identity: the store to record each refusal on, and why.
    refused_store: Option<(&'a mut PagedPrefixCache, String)>,
    /// Per request: the report it finished with and the positions it reused.
    reports: Vec<Option<KvCacheReport>>,
    reused: Vec<usize>,
    /// Per-request cancellation flags (empty for none).
    cancels: Vec<CancelFlag>,
    /// Per-request opt-ins (empty: `policy` for all).
    policies: Vec<KvCompressionPolicy>,
    /// The batch every request is qualified with: the run's concurrent sequences, or `1` for a
    /// test-armed per-sequence experiment.
    batch: u64,
    /// The per-sequence paged compressed experiment is armed (tests only).
    armed: bool,
}

impl<'a> KvRun<'a> {
    fn new(model: &CausalLm, config: &ContinuousConfig, kv: ContinuousKv<'a>, n: usize) -> Self {
        let cfg = model.config();
        let concurrent = n.min(config.max_batch);
        let armed = kv.per_sequence_armed();
        let batch = if armed {
            1
        } else {
            u64::try_from(concurrent).unwrap_or(u64::MAX)
        };
        let mut run = Self {
            policy: kv.policy,
            family: kv.family,
            dense_pool: BlockPool::new(config.block_size),
            packed_pool: None,
            pool_refusal: None,
            reader: None,
            store: None,
            refused_store: None,
            reports: vec![None; n],
            reused: vec![0; n],
            cancels: kv.cancels.to_vec(),
            policies: kv.policies.to_vec(),
            batch,
            armed,
        };
        let any_opted_in = kv.policy != KvCompressionPolicy::Off
            || kv.policies.contains(&KvCompressionPolicy::Qualified);
        // A product run decodes dense: no page pool, reader or prefix store is engaged. Every
        // opted-in request of a batch reports `BatchedDecode` from the shared qualification, and
        // a lone one `UnsupportedRequest` (see `select`).
        if !any_opted_in || !armed {
            return run;
        }
        let new_pool = |page_tokens: usize| {
            PackedPagePool::new(
                cfg.num_layers,
                usize::try_from(cfg.num_kv_heads).unwrap_or(0),
                usize::try_from(cfg.head_dim).unwrap_or(0),
                page_tokens,
                PackedCodeBits::Eight,
            )
        };
        if let Some(store) = kv.prefix {
            let key = PagedModelKey::new(kv.model_identity, model.cache_fingerprint());
            let verdict = if kv.model_identity.is_empty() {
                Err(
                    "the run names no model identity, so its caches cannot be keyed for sharing"
                        .to_owned(),
                )
            } else {
                match new_pool(store.identity().page_tokens) {
                    Ok(pool) => {
                        let identity = pool.borrow().identity(&key);
                        match store.identity().mismatch(&identity) {
                            None => Ok(identity),
                            Some(mismatch) => Err(mismatch),
                        }
                    }
                    Err(error) => Err(error.to_string()),
                }
            };
            match verdict {
                Ok(identity) => {
                    run.packed_pool = Some(store.pool().clone());
                    run.store = Some((store, identity));
                }
                Err(reason) => run.refused_store = Some((store, reason)),
            }
        }
        if run.packed_pool.is_none() {
            match kv.pool.map_or_else(|| new_pool(kv.page_tokens), Ok) {
                Ok(pool) => run.packed_pool = Some(pool),
                Err(error) => run.pool_refusal = Some(error.to_string()),
            }
        }
        run.reader = kv
            .reader
            .or_else(|| crate::kv_policy::group_affine_reader(PackedCodeBits::Eight).ok());
        run
    }

    /// The cache request `r` runs on, before any K/V mutation.
    fn select(&self, model: &CausalLm, ri: usize, r: &BatchRequest) -> PagedCacheSelection {
        let policy = self.policies.get(ri).copied().unwrap_or(self.policy);
        let prompt_tokens = u64::try_from(r.prompt_ids.len()).unwrap_or(u64::MAX);
        let max_new_tokens = u64::try_from(r.max_new_tokens).unwrap_or(u64::MAX);
        let Some(packed_pool) = self.packed_pool.as_ref() else {
            let reason = match core_llm::qualify_kv_compression(
                policy,
                self.family,
                prompt_tokens,
                max_new_tokens,
                self.batch,
            ) {
                Err(reason) => KvCacheReport::dense(reason, None),
                Ok(_) if !self.armed => KvCacheReport::dense(
                    KvCacheFallbackReason::UnsupportedRequest,
                    Some(
                        "continuous batching decodes dense; a single request runs compressed \
                         on the contiguous path"
                            .into(),
                    ),
                ),
                Ok(_) => KvCacheReport::dense(
                    KvCacheFallbackReason::UnsupportedGeometry,
                    self.pool_refusal.clone(),
                ),
            };
            return PagedCacheSelection::dense(
                PagedKvCache::with_pool(self.dense_pool.clone(), model.config().num_layers),
                reason,
            );
        };
        model.select_paged_cache(PagedCacheRequest {
            policy,
            family: self.family,
            prompt_tokens,
            max_new_tokens,
            batch: self.batch,
            dense_pool: &self.dense_pool,
            packed_pool,
            reader: self.reader.as_ref(),
        })
    }

    /// The report of a request that never ran (cancelled in the queue, or a zero budget).
    fn planned_report(
        &self,
        model: &CausalLm,
        ri: usize,
        r: &BatchRequest,
    ) -> Result<KvCacheReport> {
        self.select(model, ri, r).report()
    }

    /// Start a compressed `selection` on the longest stored prefix of `prompt`; the positions it
    /// already holds.
    fn reuse_prefix(
        &mut self,
        selection: &mut PagedCacheSelection,
        prompt: &[i32],
    ) -> Result<usize> {
        if !selection.is_compressed() {
            return Ok(0);
        }
        if let Some((store, _)) = self.refused_store.as_mut() {
            // Counted on the store; nothing is reused.
            store.record_refusal();
            return Ok(0);
        }
        let Some((store, identity)) = self.store.as_mut() else {
            return Ok(0);
        };
        match store.lookup(identity, prompt)? {
            PagedPrefixLookup::Hit { cache, tokens } => {
                selection.replace_compressed(*cache)?;
                Ok(tokens)
            }
            PagedPrefixLookup::Miss | PagedPrefixLookup::Refused(_) => Ok(0),
        }
    }

    /// Offer the sequence `selection` holds (`tokens` truncated to its offset) to the prefix store.
    fn store_sequence(
        &mut self,
        selection: &mut PagedCacheSelection,
        tokens: &[i32],
    ) -> Result<()> {
        let Some((store, identity)) = self.store.as_mut() else {
            return Ok(());
        };
        if let Some(cache) = selection
            .cache_mut()
            .as_any_mut()
            .downcast_mut::<PagedPackedKvCache>()
        {
            store.insert(identity, tokens, cache)?;
        }
        Ok(())
    }

    /// Whether request `ri` was cancelled on its own.
    fn cancelled(&self, ri: usize) -> bool {
        self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
    }

    fn prefix_refused(&self) -> Option<String> {
        self.refused_store
            .as_ref()
            .map(|(_, reason)| reason.clone())
    }

    /// Before a compressed `selection` prefills `prompt_len` positions: reserve its pages in one
    /// growth (the pool's live pages, the prompt's pages, and one for the first decode group).
    fn reserve_prefill(&self, selection: &PagedCacheSelection, prompt_len: usize) -> Result<()> {
        let Some(pool) = self
            .packed_pool
            .as_ref()
            .filter(|_| selection.is_compressed())
        else {
            return Ok(());
        };
        let mut pool = pool.borrow_mut();
        let pages = pool.live_pages() + prompt_len.div_ceil(pool.page_tokens()) + 1;
        pool.reserve(pages)
    }

    /// After a retirement: compact the pool — the live pages above the live count move into the
    /// freed holes and the capacity past them is returned — and remap every holder (`lanes` and
    /// the prefix store's entries). When some holder of the pool's pages is not in hand (a
    /// caller's pool with sequences outside this run), only the capacity above the highest live
    /// page is returned.
    fn compact(&mut self, lanes: &mut [&mut CausalLane<'_>]) -> Result<()> {
        let Some(pool) = self.packed_pool.clone() else {
            return Ok(());
        };
        let mut holders = lanes
            .iter_mut()
            .filter_map(|l| l.packed())
            .filter(|cache| Rc::ptr_eq(cache.pool(), &pool))
            .collect::<Vec<_>>();
        if let Some((store, _)) = self.store.as_mut() {
            holders.extend(store.caches_mut());
        }
        let held = holders
            .iter()
            .map(|cache| cache.page_ids().len())
            .sum::<usize>();
        if held != pool.borrow().page_references()
            || holders.iter().any(|cache| cache.has_open_step())
        {
            return pool.borrow_mut().trim();
        }
        let moves = pool.borrow_mut().compact()?;
        if !moves.is_empty() {
            for cache in holders {
                cache.remap_pages(&moves)?;
            }
        }
        Ok(())
    }

    /// Return the pool's capacity above its highest live page (after a sequence retired).
    fn trim(&self) -> Result<()> {
        match self.packed_pool.as_ref() {
            Some(pool) => pool.borrow_mut().trim(),
            None => Ok(()),
        }
    }
}

impl Drop for KvRun<'_> {
    /// A run that ends — normally, cancelled, or on an error — leaves its pool holding only what
    /// is still live (a prefix store's entries). The sequences are dropped first (they are
    /// declared after the run), so their pages are already back.
    fn drop(&mut self) {
        if let Err(error) = self.trim() {
            eprintln!("generate_continuous: trimming the page pool failed: {error}");
        }
    }
}

type PreparedLane<'a, C, L> = Result<Option<(Lane<'a, C>, L)>>;

trait ContinuousDriver<'a> {
    type Cache;
    type Logits;

    fn cancelled(&self, ri: usize) -> bool;

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        sched: &mut Scheduler,
    ) -> PreparedLane<'a, Self::Cache, Self::Logits>;

    fn after_prefill(&mut self, _lane: &mut Lane<'a, Self::Cache>) -> Result<()> {
        Ok(())
    }

    fn retire_lane(&mut self, _lane: Lane<'a, Self::Cache>) -> Result<()> {
        Ok(())
    }

    fn on_cancel_drain(&mut self, _lane: Lane<'a, Self::Cache>) -> Result<()> {
        Ok(())
    }

    fn compact(&mut self, _lanes: &mut [&mut Lane<'a, Self::Cache>]) -> Result<()> {
        Ok(())
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, Self::Cache>]) -> Result<Vec<Self::Logits>>;

    fn sample_logits(
        &self,
        logits: Self::Logits,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32>;

    /// Execute one decode iteration over `lanes`, emitting tokens / terminal `Done` events via
    /// `on_event`, retiring finished lanes (with compaction), and returning the surviving lanes.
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
    let mut slots = lanes.into_iter().map(Some).collect::<Vec<_>>();
    for (i, logits) in per_lane.into_iter().enumerate() {
        let mut lane = slots[i].take().expect("each lane is sampled once");
        let tok = {
            let mask = lane.constraint.as_mut().map(|c| c.allowed());
            driver.sample_logits(logits, &lane.history, &lane.params, &mut lane.rng, mask)?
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
            LaneStep::Continue => slots[i] = Some(lane),
            LaneStep::Done => {
                driver.retire_lane(lane)?;
                let mut remaining = Vec::new();
                for s in slots.iter_mut().flatten() {
                    remaining.push(s);
                }
                driver.compact(&mut remaining)?;
            }
        }
    }
    Ok(slots.into_iter().flatten().collect())
}

#[allow(clippy::too_many_arguments)]
fn admit_driver_lane<'a, D: ContinuousDriver<'a>>(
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
        driver.sample_logits(logits, &lane.history, &lane.params, &mut lane.rng, mask)?
    };
    driver.after_prefill(&mut lane)?;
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

    let mut lanes: Vec<Lane<'a, D::Cache>> = Vec::new();
    let mut next_req = 0usize;

    while lanes.len() < max_batch && next_req < requests.len() {
        if let Some(lane) = admit_driver_lane(driver, &seq_ids, next_req, &mut sched, on_event)? {
            lanes.push(lane);
        }
        next_req += 1;
    }

    let mut release = BufferRelease::new();

    while !lanes.is_empty() {
        if cancel.is_cancelled() {
            break;
        }
        let lanes_before = lanes.len();
        let mut kept = Vec::with_capacity(lanes.len());
        for lane in std::mem::take(&mut lanes) {
            if driver.cancelled(lane.req_index) {
                on_event(
                    lane.req_index,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: sched.generated(lane.seq).len(),
                    },
                );
                driver.retire_lane(lane)?;
            } else {
                kept.push(lane);
            }
        }
        let cancelled = kept.len() < lanes_before;
        lanes = kept;
        if cancelled {
            let mut refs: Vec<&mut Lane<'a, D::Cache>> = lanes.iter_mut().collect();
            driver.compact(&mut refs)?;
        }
        if lanes.is_empty() {
            while lanes.len() < max_batch && next_req < requests.len() {
                if let Some(lane) =
                    admit_driver_lane(driver, &seq_ids, next_req, &mut sched, on_event)?
                {
                    lanes.push(lane);
                }
                next_req += 1;
            }
            continue;
        }

        lanes = driver.run_step(std::mem::take(&mut lanes), &mut sched, on_event)?;
        release.advance(1);

        if cancel.is_cancelled() {
            break;
        }

        let mut admitted_retired = false;
        while lanes.len() < max_batch && next_req < requests.len() {
            match admit_driver_lane(driver, &seq_ids, next_req, &mut sched, on_event)? {
                Some(lane) => lanes.push(lane),
                None => admitted_retired = true,
            }
            next_req += 1;
        }
        if admitted_retired {
            let mut refs: Vec<&mut Lane<'a, D::Cache>> = lanes.iter_mut().collect();
            driver.compact(&mut refs)?;
        }
    }

    if cancel.is_cancelled() {
        for lane in &lanes {
            on_event(
                lane.req_index,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: sched.generated(lane.seq).len(),
                },
            );
        }
        for (ri, &seq) in seq_ids.iter().enumerate().skip(next_req) {
            let reason = match sched.finish_reason(seq) {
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
    for lane in lanes {
        driver.on_cancel_drain(lane)?;
    }
    Ok((sched, seq_ids))
}

struct CausalDriver<'m, 'r> {
    model: &'m CausalLm,
    requests: &'r [BatchRequest],
    exactness: BatchExactness,
    run: &'r mut KvRun<'m>,
}

impl<'a> ContinuousDriver<'a> for CausalDriver<'a, '_> {
    type Cache = PagedCacheSelection;
    type Logits = Array;

    fn cancelled(&self, ri: usize) -> bool {
        self.run.cancelled(ri)
    }

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        _sched: &mut Scheduler,
    ) -> PreparedLane<'a, PagedCacheSelection, Array> {
        let r = &self.requests[ri];
        let mut selection = self.run.select(self.model, ri, r);
        let reused = self.run.reuse_prefix(&mut selection, &r.prompt_ids)?;
        self.run.reused[ri] = reused;
        self.run.reserve_prefill(&selection, r.prompt_ids.len())?;
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Prefilling));
        let logits = self.model.decode_logits(
            &input_ids(&r.prompt_ids[reused..]),
            selection.cache_mut(),
            reused as i32,
        )?;
        Ok(Some((
            Lane {
                seq,
                req_index: ri,
                cache: selection,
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

    fn after_prefill(&mut self, lane: &mut CausalLane<'a>) -> Result<()> {
        let prompt_len = self.requests[lane.req_index].prompt_ids.len();
        self.run
            .store_sequence(&mut lane.cache, &lane.history[..prompt_len])?;
        Ok(())
    }

    fn retire_lane(&mut self, mut lane: CausalLane<'a>) -> Result<()> {
        let mut tokens = lane.history.clone();
        tokens.truncate(lane.kv_cache().offset().max(0) as usize);
        self.run.store_sequence(&mut lane.cache, &tokens)?;
        self.run.reports[lane.req_index] = Some(lane.cache.report()?);
        drop(lane);
        self.run.trim()
    }

    fn on_cancel_drain(&mut self, lane: CausalLane<'a>) -> Result<()> {
        self.run.reports[lane.req_index] = Some(lane.cache.report()?);
        Ok(())
    }

    fn compact(&mut self, lanes: &mut [&mut CausalLane<'a>]) -> Result<()> {
        self.run.compact(lanes)
    }

    fn step_logits(&mut self, lanes: &mut [CausalLane<'a>]) -> Result<Vec<Array>> {
        step_logits_causal(self.model, lanes, self.exactness)
    }

    fn sample_logits(
        &self,
        logits: Array,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32> {
        draw_token(&logits, history, params, rng, mask)
    }
}

pub(crate) struct PrefilledCausalSlot {
    pub cache: Box<dyn KvCache>,
    pub logits: Array,
    pub history: Vec<i32>,
}

pub(crate) enum CausalPrefillError {
    Core(core_llm::Error),
    Backend(Error),
}

pub(crate) type CausalPrefillFn<'a> = Box<
    dyn FnOnce(
            &CausalLm,
            Rc<RefCell<BlockPool>>,
        ) -> std::result::Result<PrefilledCausalSlot, CausalPrefillError>
        + 'a,
>;

/// A lazy prefill slot for [`generate_continuous_causal_slots`]: allows mixed multimodal and
/// text-only [`CausalLm`] requests (e.g. Gemma 4 image/video + text) to prefill independently into
/// their own caches and share batched per-step decoding.
pub(crate) struct CausalContinuousSlot<'a> {
    pub request: BatchRequest,
    pub prompt_len: usize,
    pub cancel: CancelFlag,
    pub prefill: CausalPrefillFn<'a>,
    pub constraint: Option<&'a mut dyn RewindableConstraintMask>,
    pub should_stop: Option<&'a dyn Fn() -> bool>,
}

pub(crate) struct CausalContinuousOutput {
    pub output: GenerationOutput,
    pub prompt_len: usize,
}

struct CausalSlotDriver<'m, 'a> {
    model: &'m CausalLm,
    pool: Rc<RefCell<BlockPool>>,
    slots: Vec<Option<CausalContinuousSlot<'a>>>,
    cancels: Vec<CancelFlag>,
    prompt_lens: Vec<usize>,
    slot_errors: Vec<Option<CausalPrefillError>>,
    exactness: BatchExactness,
}

impl<'a> ContinuousDriver<'a> for CausalSlotDriver<'_, 'a> {
    type Cache = Box<dyn KvCache>;
    type Logits = Array;

    fn cancelled(&self, ri: usize) -> bool {
        self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
    }

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        _sched: &mut Scheduler,
    ) -> PreparedLane<'a, Box<dyn KvCache>, Array> {
        let slot = self.slots[ri].take().expect("slot admitted once");
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Prefilling));
        let _cancel = watch_prefill(&slot.cancel);
        let prefilled = match (slot.prefill)(self.model, self.pool.clone()) {
            Ok(prefilled) => prefilled,
            Err(err) => {
                core_llm::report_generation_phase_for(ri, None);
                self.slot_errors[ri] = Some(err);
                return Ok(None);
            }
        };
        if let Err(err) = MlxExecPolicy::new().materialize(&prefilled.logits) {
            core_llm::report_generation_phase_for(ri, None);
            self.slot_errors[ri] = Some(CausalPrefillError::Backend(err.into()));
            return Ok(None);
        }
        let prompt_len = prefilled.history.len();
        self.prompt_lens[ri] = prompt_len;
        Ok(Some((
            Lane {
                seq,
                req_index: ri,
                cache: prefilled.cache,
                rng: SplitMix64::new(slot.request.seed.unwrap_or_else(default_seed)),
                params: slot.request.sampling.for_prompt(prompt_len),
                history: prefilled.history,
                next_token: 0,
                position_delta: 0,
                constraint: slot.constraint,
                should_stop: slot.should_stop,
            },
            prefilled.logits,
        )))
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, Box<dyn KvCache>>]) -> Result<Vec<Array>> {
        step_logits_causal_dyn(self.model, lanes, |c| c.as_mut(), self.exactness)
    }

    fn sample_logits(
        &self,
        logits: Array,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32> {
        draw_token(&logits, history, params, rng, mask)
    }
}

/// Provider continuous entry point for mixed multimodal/text [`CausalLm`] batches.
pub(crate) fn generate_continuous_causal_slots<'a>(
    model: &CausalLm,
    slots: Vec<CausalContinuousSlot<'a>>,
    config: &ContinuousConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<std::result::Result<CausalContinuousOutput, CausalPrefillError>>> {
    let requests: Vec<BatchRequest> = slots.iter().map(|s| s.request.clone()).collect();
    validate_continuous_args(&requests, config, cancel)?;

    let prompt_lens = slots.iter().map(|s| s.prompt_len).collect();
    let cancels = slots.iter().map(|s| s.cancel.clone()).collect();
    let n = slots.len();
    let mut driver = CausalSlotDriver {
        model,
        pool: BlockPool::new(config.block_size),
        slots: slots.into_iter().map(Some).collect(),
        cancels,
        prompt_lens,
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
            Ok(CausalContinuousOutput {
                output: generation_output(&sched, seq),
                prompt_len: driver.prompt_lens[ri],
            })
        })
        .collect())
}

/// Generate for many requests with **iteration-level continuous batching**: up to
/// `config.max_batch` sequences decode at once over per-sequence paged caches, and a retiring
/// sequence's slot is immediately refilled from the waiting requests. Returns a
/// [`GenerationOutput`] per request, in request order. `on_event` receives `(request_index, event)`
/// as each row streams.
///
/// Returns [`Error::Canceled`] if `cancel` is already set before any inference. A mid-stream cancel
/// stops promptly: every request still decoding **or still waiting in the queue** finishes
/// [`FinishReason::Cancelled`] with whatever partial output it had, and each request emits exactly
/// one terminal [`StreamEvent::Done`].
pub fn generate_continuous(
    model: &CausalLm,
    requests: &[BatchRequest],
    config: &ContinuousConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<GenerationOutput>> {
    Ok(generate_continuous_kv(
        model,
        requests,
        config,
        ContinuousKv::default(),
        cancel,
        on_event,
    )?
    .into_iter()
    .map(|out| out.output)
    .collect())
}

/// [`generate_continuous`] under the compressed-KV policy `kv` (sc-20681; see the module docs):
/// each request is qualified with the run's batch — more than one concurrent sequence is dense as
/// [`KvCacheFallbackReason::BatchedDecode`] unless test-armed — and reports which cache it ran on;
/// compressed requests may share prefixes through `kv.prefix`. With the policy off this is
/// exactly [`generate_continuous`]. A step that fails returns the error with every sequence's
/// pages released (a prefix store keeps only the entries it already held).
pub fn generate_continuous_kv(
    model: &CausalLm,
    requests: &[BatchRequest],
    config: &ContinuousConfig,
    kv: ContinuousKv<'_>,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<ContinuousOutput>> {
    validate_continuous_args(requests, config, cancel)?;
    if kv.page_tokens == 0 || !kv.page_tokens.is_multiple_of(PACKED_METAL_QUANT_GROUP_SIZE) {
        return Err(Error::Msg(format!(
            "generate_continuous: page_tokens must be a positive multiple of \
             {PACKED_METAL_QUANT_GROUP_SIZE}"
        )));
    }
    if ![0, requests.len()].contains(&kv.cancels.len())
        || ![0, requests.len()].contains(&kv.policies.len())
    {
        return Err(Error::Msg(
            "generate_continuous: per-request cancels and policies need one entry per request"
                .into(),
        ));
    }

    let mut run = KvRun::new(model, config, kv, requests.len());
    let (sched, seq_ids) = {
        let mut driver = CausalDriver {
            model,
            requests,
            exactness: config.exactness,
            run: &mut run,
        };
        run_continuous(requests, config.max_batch, cancel, &mut driver, on_event)?
    };

    let prefix_refused = run.prefix_refused();
    seq_ids
        .iter()
        .enumerate()
        .map(|(ri, &seq)| {
            let kv_cache = match run.reports[ri].take() {
                Some(report) => report,
                None => run.planned_report(model, ri, &requests[ri])?,
            };
            Ok(ContinuousOutput {
                output: generation_output(&sched, seq),
                kv_cache,
                reused_prefix_tokens: run.reused[ri],
                prefix_refused: prefix_refused.clone(),
            })
        })
        .collect()
}

/// Generate for many requests on the hybrid [`Qwen35Model`] decoder with **iteration-level
/// continuous batching** (`B >= 1`): interleaved Gated DeltaNet recurrent states and full-attention
/// KV caches per sequence, batched projections/convs/recurrence/MLPs in [`BatchExactness::Throughput`]
/// mode or per-sequence forwards in [`BatchExactness::Exact`] mode.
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
/// supports prompt-lookup, native MTP, and block-draft proposers with exact per-slot KV and
/// Gated DeltaNet recurrent-state rollback on rejected draft tokens.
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
                ContinuousSpeculative::Off => Box::new(move |m| {
                    let mut cache = m.new_cache();
                    let logits = m
                        .decode_logits(&input_ids(&prompt_ids), &mut cache, 0)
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
                ContinuousSpeculative::PromptLookup { depth } => Box::new(move |m| {
                    if depth == 0 {
                        return Err(HybridPrefillError::Backend(Error::Msg(
                            "generate_continuous_qwen35_speculative: depth must be >= 1".into(),
                        )));
                    }
                    let mut cache = m.new_cache();
                    let logits = m
                        .decode_logits(&input_ids(&prompt_ids), &mut cache, 0)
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
                ContinuousSpeculative::Mtp { depth } => Box::new(move |m| {
                    if depth == 0 {
                        return Err(HybridPrefillError::Backend(Error::Msg(
                            "generate_continuous_qwen35_speculative: depth must be >= 1".into(),
                        )));
                    }
                    let mut cache = m.new_cache();
                    let (prompt_hidden, logits) = m
                        .prefill_hidden_and_last_logits(&input_ids(&prompt_ids), &mut cache, 0)
                        .map_err(HybridPrefillError::Backend)?;
                    let mut proposer = MtpProposer::new();
                    let seed = proposer
                        .warm(m, &prompt_ids, Some(&prompt_hidden))
                        .map_err(HybridPrefillError::Backend)?;
                    let rows = prompt_hidden.shape()[1];
                    let last_hidden = seq_rows(&prompt_hidden, rows - 1, 1)
                        .map_err(HybridPrefillError::Backend)?;
                    let mut pending = vec![&last_hidden];
                    if let Some(s) = seed.as_ref() {
                        pending.push(s);
                    }
                    MlxExecPolicy::new()
                        .materialize_all(pending)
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
                ContinuousSpeculative::BlockDraft { draft, depth } => Box::new(move |m| {
                    if depth == 0 {
                        return Err(HybridPrefillError::Backend(Error::Msg(
                            "generate_continuous_qwen35_speculative: depth must be >= 1".into(),
                        )));
                    }
                    let mut cache = m.new_cache();
                    let target = TappedQwen35::for_draft(m, draft);
                    let (tapped, logits) = m
                        .forward_tapped(
                            &input_ids(&prompt_ids),
                            &mut cache,
                            0,
                            &target.layers,
                            target.keep,
                            false,
                        )
                        .map_err(HybridPrefillError::Backend)?;
                    let mut proposer = BlockDraftProposer::new(draft);
                    let seed = proposer
                        .warm(&target, &prompt_ids, Some(&tapped))
                        .map_err(HybridPrefillError::Backend)?;
                    if let Some(s) = seed.as_ref() {
                        MlxExecPolicy::new()
                            .materialize(s)
                            .map_err(|e| HybridPrefillError::Backend(e.into()))?;
                    }
                    Ok(PrefilledHybridSlot {
                        cache,
                        logits,
                        history: prompt_ids,
                        position_delta: 0,
                        last_hidden: None,
                        proposer: HybridSlotProposer::BlockDraft {
                            proposer,
                            target,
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
            let verify_steps = driver.verify_steps[ri];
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
                verify_steps,
                draft_time: driver.draft_times[ri],
                lookup_cascade_steps: driver.lookup_cascade_steps[ri],
                lookup_cascade_accepted: driver.lookup_cascade_accepted[ri],
            })
        })
        .collect())
}

/// Host-verify sampler adapter used during batched speculative drafting so stochastic proposals
/// always return host `(token, weight)` distributions for exact per-lane rejection sampling.
struct HostVerifyMlxSampler<'r> {
    params: SamplingParams,
    rng: &'r mut SplitMix64,
}

impl TokenSampler for HostVerifyMlxSampler<'_> {
    fn params(&self) -> &SamplingParams {
        &self.params
    }

    fn sample(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<SampledToken> {
        let (token, _) = sample_with_path(logits, history, &self.params, self.rng, allowed)?;
        Ok(token)
    }

    fn argmax_rows(&mut self, logits: &Array) -> Result<Vec<i32>> {
        argmax_rows_device(logits)
    }

    fn argmax_rows_array(&mut self, logits: &Array) -> Result<Array> {
        argmax_rows_array(logits)
    }

    fn distribution(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<Vec<(i32, f32)>> {
        acceptance_target(logits, history, &self.params, allowed)
    }

    fn uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }

    fn path(&self) -> Option<core_llm::SamplerPath> {
        None
    }

    fn reads_history(&self) -> bool {
        self.params.is_penalized()
    }
}

struct Qwen35Driver<'a> {
    model: &'a Qwen35Model,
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
    lane_last_hidden: Vec<Option<Array>>,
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
            let ctx = ProposeContext {
                cur: lane.next_token,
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
            let mut host_sampler = HostVerifyMlxSampler {
                params: lane.params,
                rng: &mut self.lane_draft_rngs[ri],
            };
            let (proposal, did_advance) = {
                let mut ds =
                    DraftSampler::new(&gen_cfg, &mut host_sampler, lane.constraint.as_deref_mut());
                let proposal = match proposer {
                    HybridSlotProposer::None => unreachable!("max_drafts > 0"),
                    HybridSlotProposer::PromptLookup { proposer, .. } => {
                        proposer.propose(self.model, &ctx, &mut ds)?
                    }
                    HybridSlotProposer::Mtp { proposer, .. } => {
                        proposer.propose(self.model, &ctx, &mut ds)?
                    }
                    HybridSlotProposer::BlockDraft {
                        proposer, target, ..
                    } => proposer.propose(target, &ctx, &mut ds)?,
                };
                (proposal, ds.did_advance())
            };
            if did_advance {
                if let (Some(c), Some(cp)) = (lane.constraint.as_mut(), ckpt) {
                    c.rewind(cp);
                }
            }
            let elapsed = started.elapsed();
            let (mut drafts, host_sync) = match proposal.drafts {
                Drafts::Host(d) => (d, true),
                Drafts::Device(arr) => (read_i32_array(&arr)?, false),
            };
            let mut dists = proposal.dists;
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

        let per_lane_outputs: Vec<(Array, Option<Array>, Option<Array>)> = match self.exactness {
            BatchExactness::Exact => {
                let mut outs = Vec::with_capacity(b);
                for (bi, lane) in lanes.iter_mut().enumerate() {
                    let ri = lane.req_index;
                    let len = 1 + proposals[bi].drafts.len();
                    if len > 1 {
                        lane.cache.arm_checkpoints(len as i32);
                    }
                    let mut row_ids = Vec::with_capacity(len);
                    row_ids.push(lane.next_token);
                    row_ids.extend_from_slice(&proposals[bi].drafts);
                    let pos0 = base_offsets[bi] + lane.position_delta;
                    let pos: Vec<i32> = (0..len as i32).map(|t| pos0 + t).collect();
                    let ids = Array::from_slice(&row_ids, &[1, len as i32]);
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
                let mut to_eval: Vec<&Array> = Vec::new();
                for (logits, mtp_h, tap_h) in &outs {
                    to_eval.push(logits);
                    if let Some(h) = mtp_h {
                        to_eval.push(h);
                    }
                    if let Some(h) = tap_h {
                        to_eval.push(h);
                    }
                }
                for lane in lanes.iter() {
                    lane.cache.push_live_delta_arrays(&mut to_eval);
                }
                MlxExecPolicy::new().materialize_all(to_eval)?;
                outs
            }
            BatchExactness::Throughput => {
                let mut flat_ids = Vec::with_capacity(b * s_max);
                let mut positions = Vec::with_capacity(b * s_max);
                for (bi, lane) in lanes.iter_mut().enumerate() {
                    if s_max > 1 {
                        lane.cache.arm_checkpoints(s_max as i32);
                    }
                    flat_ids.push(lane.next_token);
                    flat_ids.extend_from_slice(&proposals[bi].drafts);
                    flat_ids.resize((bi + 1) * s_max, 0);
                    let pos0 = base_offsets[bi] + lane.position_delta;
                    for t in 0..s_max as i32 {
                        positions.push(pos0 + t);
                    }
                }
                let ids = Array::from_slice(&flat_ids, &[b as i32, s_max as i32]);
                let mut caches: Vec<&mut Qwen35Cache> =
                    lanes.iter_mut().map(|l| &mut l.cache).collect();
                let out = self.model.verify_per_seq(
                    &ids,
                    &mut caches,
                    &positions,
                    any_mtp,
                    tap_layers.as_deref(),
                )?;
                {
                    let mut to_eval = vec![&out.logits];
                    if let Some(h) = out.mtp_hidden.as_ref() {
                        to_eval.push(h);
                    }
                    if let Some(h) = out.tapped_hidden.as_ref() {
                        to_eval.push(h);
                    }
                    for c in caches.iter() {
                        c.push_live_delta_arrays(&mut to_eval);
                    }
                    MlxExecPolicy::new().materialize_all(to_eval)?;
                }
                let mut outs = Vec::with_capacity(b);
                for bi in 0..b as i32 {
                    let lg = out.logits.try_index((bi..bi + 1, .., ..))?;
                    let mtp_h = match &out.mtp_hidden {
                        Some(h) => Some(h.try_index((bi..bi + 1, .., ..))?),
                        None => None,
                    };
                    let tap_h = match &out.tapped_hidden {
                        Some(h) => Some(h.try_index((bi..bi + 1, .., ..))?),
                        None => None,
                    };
                    outs.push((lg, mtp_h, tap_h));
                }
                outs
            }
        };

        // ---- Phase 3: Per-lane verification, acceptance, rollback, and proposer commit. ----
        let vocab = self.model.config().vocab_size;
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
                    let lg_j = row_logits
                        .try_index((0, j as i32, ..))?
                        .reshape(&[1, vocab])?;
                    if greedy {
                        let mask = lane.constraint.as_mut().map(|c| c.allowed());
                        let target_tok =
                            draw_token(&lg_j, &lane.history, &lane.params, &mut lane.rng, mask)?;
                        if target_tok == prop.drafts[j] {
                            Ok((prop.drafts[j], true))
                        } else {
                            Ok((target_tok, false))
                        }
                    } else {
                        let mask = lane.constraint.as_mut().map(|c| c.allowed());
                        let p = acceptance_target(&lg_j, &lane.history, &lane.params, mask)?;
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
                    let lg_bonus = row_logits
                        .try_index((0, k as i32, ..))?
                        .reshape(&[1, vocab])?;
                    let mask = lane.constraint.as_mut().map(|c| c.allowed());
                    draw_token(&lg_bonus, &lane.history, &lane.params, &mut lane.rng, mask)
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

            // Roll back target KV + DeltaNet recurrent state to keep `[..., cur, accepted...]`.
            let keep_len = base_offsets[bi] + 1 + accepted_count as i32;
            lane.cache.truncate(keep_len)?;

            // Commit kept target states to the lane's proposer.
            let pos0 = base_offsets[bi] + lane.position_delta;
            match &mut self.lane_proposers[ri] {
                HybridSlotProposer::None | HybridSlotProposer::PromptLookup { .. } => {}
                HybridSlotProposer::Mtp { proposer, .. } => {
                    let h = mtp_h.as_ref().ok_or_else(|| {
                        Error::Msg("batched MTP verify returned no target hidden rows".into())
                    })?;
                    if prop.proposed {
                        let kept_h = seq_rows(h, 0, (1 + accepted_count) as i32)?;
                        proposer.commit(
                            self.model,
                            cur,
                            &accepted_tokens,
                            Some(&kept_h),
                            pos0 + 1,
                        )?;
                    } else {
                        let prev = self.lane_last_hidden[ri].as_ref().ok_or_else(|| {
                            Error::Msg("batched MTP catch-up missing previous hidden row".into())
                        })?;
                        proposer.catch_up(self.model, &[cur], Some(prev), pos0)?;
                    }
                    let next_last = seq_rows(h, accepted_count as i32, 1)?;
                    MlxExecPolicy::new().materialize(&next_last)?;
                    self.lane_last_hidden[ri] = Some(next_last);
                }
                HybridSlotProposer::BlockDraft {
                    proposer, target, ..
                } => {
                    let h = tap_h.as_ref().ok_or_else(|| {
                        Error::Msg("batched block-draft verify returned no tapped rows".into())
                    })?;
                    let kept_taps = seq_rows(h, 0, (1 + accepted_count) as i32)?;
                    proposer.commit(target, cur, &accepted_tokens, Some(&kept_taps), pos0 + 1)?;
                }
            }

            survivors.push(lane);
        }

        Ok(survivors)
    }
}

impl<'a> ContinuousDriver<'a> for Qwen35Driver<'a> {
    type Cache = Qwen35Cache;
    type Logits = Array;

    fn cancelled(&self, ri: usize) -> bool {
        self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
    }

    fn prepare_lane(
        &mut self,
        ri: usize,
        seq: SeqId,
        _sched: &mut Scheduler,
    ) -> PreparedLane<'a, Qwen35Cache, Array> {
        let slot = self.slots[ri].take().expect("slot admitted once");
        core_llm::report_generation_phase_for(ri, Some(core_llm::GenerationPhase::Prefilling));
        let _cancel = watch_prefill(&slot.cancel);
        let prefilled = match (slot.prefill)(self.model) {
            Ok(prefilled) => prefilled,
            Err(err) => {
                core_llm::report_generation_phase_for(ri, None);
                self.slot_errors[ri] = Some(err);
                return Ok(None);
            }
        };
        // Materialize prefill logits + DeltaNet live slices now so large prefill conv traces are
        // released before another slot prefills.
        {
            let mut to_eval = vec![&prefilled.logits];
            if let Some(h) = prefilled.last_hidden.as_ref() {
                to_eval.push(h);
            }
            prefilled.cache.push_live_delta_arrays(&mut to_eval);
            if let Err(err) = MlxExecPolicy::new().materialize_all(to_eval) {
                core_llm::report_generation_phase_for(ri, None);
                self.slot_errors[ri] = Some(HybridPrefillError::Backend(err.into()));
                return Ok(None);
            }
        }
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

    fn on_cancel_drain(&mut self, lane: Lane<'a, Qwen35Cache>) -> Result<()> {
        self.retire_lane(lane)
    }

    fn step_logits(&mut self, lanes: &mut [Lane<'a, Qwen35Cache>]) -> Result<Vec<Array>> {
        for lane in lanes.iter() {
            self.decode_steps[lane.req_index] += 1;
            self.verify_steps[lane.req_index] += 1;
        }
        step_logits_qwen35(self.model, lanes, self.exactness)
    }

    fn sample_logits(
        &self,
        logits: Array,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut SplitMix64,
        mask: Option<&[bool]>,
    ) -> Result<i32> {
        draw_token(&logits, history, params, rng, mask)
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

/// The shared terminal boundary for active, queued, and cancelled lanes. Clear before the
/// callback or fallible cache retirement, while other requests keep their current phase.
fn emit_lane_event(index: usize, event: StreamEvent, on_event: &mut dyn FnMut(usize, StreamEvent)) {
    if matches!(event, StreamEvent::Done { .. }) {
        core_llm::report_generation_phase_for(index, None);
    }
    on_event(index, event);
}

/// One decode step's logits, one `[1, vocab]` per live causal lane (in lane order).
fn step_logits_causal(
    model: &CausalLm,
    lanes: &mut [CausalLane<'_>],
    exactness: BatchExactness,
) -> Result<Vec<Array>> {
    step_logits_causal_dyn(model, lanes, |c| c.cache_mut(), exactness)
}

fn step_logits_causal_dyn<'a, C>(
    model: &CausalLm,
    lanes: &mut [Lane<'a, C>],
    mut cache_of: impl FnMut(&mut C) -> &mut dyn KvCache,
    exactness: BatchExactness,
) -> Result<Vec<Array>> {
    match exactness {
        BatchExactness::Exact => {
            let mut logits = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                let cache = cache_of(&mut lane.cache);
                let off = cache.offset();
                logits.push(model.decode_logits(&input_ids(&[lane.next_token]), cache, off)?);
            }
            MlxExecPolicy::new().materialize_all(logits.iter())?; // force the whole step in one go
            Ok(logits)
        }
        BatchExactness::Throughput => {
            let b = lanes.len();
            let feed: Vec<i32> = lanes.iter().map(|l| l.next_token).collect();
            let ids = Array::from_slice(&feed, &[b as i32, 1]);
            let mut caches: Vec<&mut dyn KvCache> = lanes
                .iter_mut()
                .map(|lane| cache_of(&mut lane.cache))
                .collect();
            let positions: Vec<i32> = caches.iter_mut().map(|c| c.offset()).collect();
            let logits = model.decode_logits_per_seq_dyn(&ids, &mut caches, &positions)?; // [b, vocab]
            (0..b as i32)
                .map(|i| {
                    let idx = Array::from_slice(&[i], &[1]);
                    Ok(logits.take_axis(&idx, 0)?) // [1, vocab]
                })
                .collect()
        }
    }
}

/// One decode step's logits for hybrid [`Qwen35Model`] lanes, evaluating both logits and updated
/// live DeltaNet slices in one device barrier.
fn step_logits_qwen35(
    model: &Qwen35Model,
    lanes: &mut [Lane<'_, Qwen35Cache>],
    exactness: BatchExactness,
) -> Result<Vec<Array>> {
    match exactness {
        BatchExactness::Exact => {
            let mut logits = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                let pos = lane.cache.offset() + lane.position_delta;
                logits.push(model.decode_logits(
                    &input_ids(&[lane.next_token]),
                    &mut lane.cache,
                    pos,
                )?);
            }
            let mut to_eval: Vec<&Array> = logits.iter().collect();
            for lane in lanes.iter() {
                lane.cache.push_live_delta_arrays(&mut to_eval);
            }
            MlxExecPolicy::new().materialize_all(to_eval)?;
            Ok(logits)
        }
        BatchExactness::Throughput => {
            let b = lanes.len();
            let feed: Vec<i32> = lanes.iter().map(|l| l.next_token).collect();
            let ids = Array::from_slice(&feed, &[b as i32, 1]);
            let positions: Vec<i32> = lanes
                .iter()
                .map(|lane| lane.cache.offset() + lane.position_delta)
                .collect();
            let mut caches: Vec<&mut Qwen35Cache> =
                lanes.iter_mut().map(|lane| &mut lane.cache).collect();
            let batched = model.decode_logits_per_seq(&ids, &mut caches, &positions)?; // [b, vocab]
            {
                let mut to_eval = vec![&batched];
                for c in caches.iter() {
                    c.push_live_delta_arrays(&mut to_eval);
                }
                MlxExecPolicy::new().materialize_all(to_eval)?;
            }
            (0..b as i32)
                .map(|i| {
                    let idx = Array::from_slice(&[i], &[1]);
                    Ok(batched.take_axis(&idx, 0)?) // [1, vocab]
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod progress_tests {
    use super::{emit_lane_event, FinishReason, StreamEvent};
    use core_llm::{
        install_generation_batch_progress, report_generation_phase_for, GenerationPhase,
        GenerationProgressObserver,
    };
    use std::sync::{Arc, Mutex};

    #[test]
    fn terminal_lane_clears_before_done_while_other_lane_keeps_generating() {
        for reason in [
            FinishReason::Cancelled,
            FinishReason::StopToken,
            FinishReason::MaxTokens,
        ] {
            let phases = Arc::new(Mutex::new([Vec::new(), Vec::new()]));
            let observers = (0..2).map(|index| {
                let phases = phases.clone();
                Some(GenerationProgressObserver::new(move |phase| {
                    phases.lock().unwrap()[index].push(phase);
                }))
            });
            let mut wire = Vec::new();
            let failed = || -> Result<(), ()> {
                let _batch = install_generation_batch_progress(observers);
                for index in 0..2 {
                    report_generation_phase_for(index, Some(GenerationPhase::Generating));
                }
                let mut sink = |index, event| {
                    if matches!(event, StreamEvent::Done { .. }) {
                        let phases = phases.lock().unwrap().clone();
                        assert_eq!(phases[0].last(), Some(&None));
                        assert_eq!(phases[1], [Some(GenerationPhase::Generating)]);
                    }
                    wire.push((index, event));
                };
                emit_lane_event(0, StreamEvent::Token { id: 7, step: 0 }, &mut sink);
                let observed = phases.lock().unwrap().clone();
                assert_eq!(
                    observed[0],
                    [Some(GenerationPhase::Generating)],
                    "a token does not retire its lane"
                );
                emit_lane_event(
                    0,
                    StreamEvent::Done {
                        reason,
                        generated: 1,
                    },
                    &mut sink,
                );
                emit_lane_event(1, StreamEvent::Token { id: 8, step: 1 }, &mut sink);
                let observed = phases.lock().unwrap().clone();
                assert_eq!(
                    observed[0],
                    [Some(GenerationPhase::Generating), None],
                    "the first lane clears while the second still runs"
                );
                // A subsequent cache/engine error must still clear the remaining lane.
                Err(())
            };
            assert!(failed().is_err());
            assert_eq!(
                wire,
                [
                    (0, StreamEvent::Token { id: 7, step: 0 }),
                    (
                        0,
                        StreamEvent::Done {
                            reason,
                            generated: 1
                        }
                    ),
                    (1, StreamEvent::Token { id: 8, step: 1 }),
                ],
                "terminal cleanup preserves the token/done wire events"
            );
            assert_eq!(phases.lock().unwrap()[1].last(), Some(&None));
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

    struct MockDriver<'a> {
        slots: Vec<Option<MockSlot<'a>>>,
        cancels: Vec<CancelFlag>,
        step_log: Vec<Vec<(usize, i32)>>,
        next_emit_by_slot: Vec<Vec<i32>>,
        vocab: usize,
    }

    impl<'a> ContinuousDriver<'a> for MockDriver<'a> {
        type Cache = FakeCache;
        type Logits = Vec<f32>;

        fn cancelled(&self, ri: usize) -> bool {
            self.cancels.get(ri).is_some_and(CancelFlag::is_cancelled)
        }

        fn prepare_lane(
            &mut self,
            ri: usize,
            seq: SeqId,
            _sched: &mut Scheduler,
        ) -> PreparedLane<'a, FakeCache, Vec<f32>> {
            let slot = self.slots[ri].take().unwrap();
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
                logits,
            )))
        }

        fn step_logits(&mut self, lanes: &mut [Lane<'a, FakeCache>]) -> Result<Vec<Vec<f32>>> {
            let mut step_entries = Vec::with_capacity(lanes.len());
            let mut out = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                lane.cache.offset += 1;
                step_entries.push((lane.cache.slot, lane.cache.offset + lane.cache.delta));
                let mut logits = vec![-100.0f32; self.vocab];
                let tok = self.next_emit_by_slot[lane.cache.slot].remove(0) as usize;
                logits[tok] = 10.0;
                out.push(logits);
            }
            self.step_log.push(step_entries);
            Ok(out)
        }

        fn sample_logits(
            &self,
            logits: Vec<f32>,
            _history: &[i32],
            _params: &SamplingParams,
            _rng: &mut SplitMix64,
            mask: Option<&[bool]>,
        ) -> Result<i32> {
            let best = logits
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

    /// Request 1 is cancelled inside its prefill, while request 0 holds a token and request 2
    /// waits. The unpadded batch keeps every output and ends each request once.
    #[test]
    fn unpadded_batch_keeps_partial_output_when_a_prefill_is_cancelled() {
        struct Driver {
            cancel: CancelFlag,
            errors: Vec<Option<Error>>,
        }
        impl<'a> ContinuousDriver<'a> for Driver {
            type Cache = ();
            type Logits = i32;
            fn cancelled(&self, _: usize) -> bool {
                self.cancel.is_cancelled()
            }
            fn prepare_lane(
                &mut self,
                ri: usize,
                seq: SeqId,
                _: &mut Scheduler,
            ) -> PreparedLane<'a, (), i32> {
                if ri == 1 {
                    self.cancel.cancel();
                    self.errors[ri] = Some(Error::Canceled);
                    return Ok(None);
                }
                let lane = Lane {
                    seq,
                    req_index: ri,
                    cache: (),
                    rng: SplitMix64::new(1),
                    params: SamplingParams::default(),
                    history: Vec::new(),
                    next_token: 0,
                    position_delta: 0,
                    constraint: None,
                    should_stop: None,
                };
                Ok(Some((lane, 5)))
            }
            fn step_logits(&mut self, _: &mut [Lane<'a, ()>]) -> Result<Vec<i32>> {
                unreachable!("cancelled before the first step")
            }
            fn sample_logits(
                &self,
                token: i32,
                _: &[i32],
                _: &SamplingParams,
                _: &mut SplitMix64,
                _: Option<&[bool]>,
            ) -> Result<i32> {
                Ok(token)
            }
        }
        let requests = [1, 2, 3].map(|token| req(vec![token], 4, Vec::new()));
        let cancel = CancelFlag::new();
        let mut driver = Driver {
            cancel: cancel.clone(),
            errors: vec![None, None, None],
        };
        let mut done = Vec::new();
        let mut on_event = |i, event| {
            if let StreamEvent::Done { reason, generated } = event {
                done.push((i, reason, generated));
            }
        };
        let (sched, ids) =
            run_continuous(&requests, 3, &cancel, &mut driver, &mut on_event).unwrap();
        let slots = driver
            .errors
            .into_iter()
            .zip(&ids)
            .map(|(error, &id)| error.map_or_else(|| Ok(generation_output(&sched, id)), Err));
        let outputs = crate::decode::batch::finish_unpadded(slots, &mut on_event).unwrap();
        let tokens: Vec<_> = outputs.iter().map(|out| out.tokens.as_slice()).collect();
        assert_eq!(tokens, [&[5][..], &[], &[]]);
        assert!(outputs
            .iter()
            .all(|out| out.finish_reason == FinishReason::Cancelled));
        done.sort_by_key(|&(i, ..)| i);
        let cancelled = FinishReason::Cancelled;
        assert_eq!(
            done,
            [(0, cancelled, 1), (1, cancelled, 0), (2, cancelled, 0)]
        );

        // Any other failure still fails the call.
        let failed = [Err(Error::Msg("device".into()))].into_iter();
        assert!(crate::decode::batch::finish_unpadded(failed, &mut |_, _| {}).is_err());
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
        let cancel_mid = CancelFlag::new();

        let requests = vec![
            req(vec![10, 11], 2, vec![7]), // slot 0: constrained, finishes on len 2 ([1, 2])
            req(vec![20, 21, 22, 23], 5, vec![7]), // slot 1: stops early via should_stop on step 1
            req(vec![30], 3, vec![7]),     // slot 2: pre-cancelled before admission
            req(vec![40, 41], 0, vec![7]), // slot 3: zero-budget
            req(vec![50, 51, 52], 3, vec![7]), // slot 4: refills freed slot, finishes on EOS 7 after [4, 5]
            req(vec![60, 61], 5, vec![7]), // slot 5: cancelled mid-stream after emitting 1 token
        ];

        let stop_fn = || stop_cell.get();
        let mut driver = MockDriver {
            cancels: vec![
                CancelFlag::new(),
                CancelFlag::new(),
                cancel2,
                CancelFlag::new(),
                CancelFlag::new(),
                cancel_mid.clone(),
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
                    delta: -2,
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
                Some(MockSlot {
                    req: requests[5].clone(),
                    delta: 0,
                    constraint: None,
                    should_stop: None,
                }),
            ],
            step_log: Vec::new(),
            next_emit_by_slot: vec![
                vec![1, 2],
                vec![3, 4, 5],
                vec![6, 6],
                vec![],
                vec![4, 5, 7],
                vec![6, 6, 6],
            ],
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
                    if ri == 5 && id == 6 {
                        cancel_mid.cancel();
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

        assert_eq!(sched.generated(seq_ids[5]), &[6]);
        assert_eq!(sched.finish_reason(seq_ids[5]), None);
        assert!(step_hits > 0);

        assert!(driver
            .step_log
            .iter()
            .flatten()
            .any(|&(slot, pos)| slot == 1 && pos == 3));
        assert_eq!(done_events.len(), 6);
        assert!(done_events.contains(&(1, FinishReason::Stopped, 2)));
        assert!(done_events.contains(&(2, FinishReason::Cancelled, 0)));
        assert!(done_events.contains(&(3, FinishReason::MaxTokens, 0)));
        assert!(done_events.contains(&(4, FinishReason::StopToken, 2)));
        assert!(done_events.contains(&(5, FinishReason::Cancelled, 1)));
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
    fn continuous_driver_speculative_run_step_rewinds_constraints_handles_eos_and_refills_slots() {
        // Weights-free mock driver verifying multi-token speculative `run_step`:
        // drafts 2 tokens per lane, rewinds constraint state after drafting, accepts matching
        // targets, stops mid-step on EOS, rolls back unaccepted cache offsets, and refills slots.
        struct SpecMockDriver<'a> {
            inner: MockDriver<'a>,
            drafts_by_slot: Vec<Vec<i32>>,
            proposed: Vec<u64>,
            accepted: Vec<u64>,
            rollbacks: Vec<i32>,
        }

        impl<'a> ContinuousDriver<'a> for SpecMockDriver<'a> {
            type Cache = FakeCache;
            type Logits = Vec<f32>;

            fn cancelled(&self, ri: usize) -> bool {
                self.inner.cancelled(ri)
            }

            fn prepare_lane(
                &mut self,
                ri: usize,
                seq: SeqId,
                sched: &mut Scheduler,
            ) -> PreparedLane<'a, FakeCache, Vec<f32>> {
                self.inner.prepare_lane(ri, seq, sched)
            }

            fn step_logits(&mut self, lanes: &mut [Lane<'a, FakeCache>]) -> Result<Vec<Vec<f32>>> {
                self.inner.step_logits(lanes)
            }

            fn sample_logits(
                &self,
                logits: Vec<f32>,
                history: &[i32],
                params: &SamplingParams,
                rng: &mut SplitMix64,
                mask: Option<&[bool]>,
            ) -> Result<i32> {
                self.inner.sample_logits(logits, history, params, rng, mask)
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
                    // Propose up to 2 drafts, advancing and then rewinding constraint state.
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
                    // Simulate verify advancing cache by 1 + drafts.len().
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
            req(vec![10, 11], 4, vec![7]), // slot 0: constrained, 1st draft matches, 2nd rejected
            req(vec![20, 21], 4, vec![7]), // slot 1: hits EOS 7 mid-verify step
            req(vec![30, 31], 3, vec![7]), // slot 2: refills freed slot, accepts 2 + bonus
            req(vec![40, 41], 2, vec![7]), // slot 3: refills freed slot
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
                    vec![1, 2, 3, 4], // slot 0: prefill 1, verify [2, 3], next [4]
                    vec![2, 3, 7, 5], // slot 1: prefill 2, verify [3, 7(EOS)] -> stops!
                    vec![1, 2, 3, 4], // slot 2: prefill 1, verify [2, 3] -> finishes len 3
                    vec![5, 6],       // slot 3: prefill 5, verify [6]
                ],
                vocab: 8,
            },
            drafts_by_slot: vec![
                vec![2, 6, 4], // slot 0: 2 accepted, 6 rejected -> 3 emitted, next step 4 accepted
                vec![3, 7],    // slot 1: 3 accepted, 7 accepted (EOS!)
                vec![2, 3],    // slot 2: both accepted -> finishes on len 3
                vec![6],       // slot 3: 6 accepted -> finishes on len 2
            ],
            proposed: vec![0; 4],
            accepted: vec![0; 4],
            rollbacks: vec![0; 4],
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
        drop(driver);
        assert_eq!(
            mask0.accepted,
            vec![1, 2, 3, 4],
            "constraint state must match committed tokens only (rewound rejected draft 6)"
        );
    }

    #[test]
    fn speculative_commit_rechecks_per_slot_cancel_after_first_accepted_draft() {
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
            type Logits = Vec<f32>;

            fn cancelled(&self, ri: usize) -> bool {
                self.inner.cancelled(ri)
            }

            fn prepare_lane(
                &mut self,
                ri: usize,
                seq: SeqId,
                sched: &mut Scheduler,
            ) -> PreparedLane<'a, FakeCache, Vec<f32>> {
                self.inner.prepare_lane(ri, seq, sched)
            }

            fn step_logits(&mut self, lanes: &mut [Lane<'a, FakeCache>]) -> Result<Vec<Vec<f32>>> {
                self.inner.step_logits(lanes)
            }

            fn sample_logits(
                &self,
                logits: Vec<f32>,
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
                    let targets = std::cell::RefCell::new(std::mem::take(
                        &mut self.inner.next_emit_by_slot[ri],
                    ));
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
            type Logits = Vec<f32>;

            fn cancelled(&self, ri: usize) -> bool {
                self.inner.cancelled(ri)
            }

            fn prepare_lane(
                &mut self,
                ri: usize,
                seq: SeqId,
                sched: &mut Scheduler,
            ) -> PreparedLane<'a, FakeCache, Vec<f32>> {
                self.inner.prepare_lane(ri, seq, sched)
            }

            fn step_logits(&mut self, lanes: &mut [Lane<'a, FakeCache>]) -> Result<Vec<Vec<f32>>> {
                self.inner.step_logits(lanes)
            }

            fn sample_logits(
                &self,
                logits: Vec<f32>,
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
                    let targets = std::cell::RefCell::new(std::mem::take(
                        &mut self.inner.next_emit_by_slot[ri],
                    ));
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

/// sc-20681 on a synthetic two-layer GQA model (hidden 128, 4 query / 2 KV heads, head dim 64).
/// Requests that must qualify carry real prompts at the Qwen3 row's memory-material minimum
/// (10 240 tokens), so the production qualification — not a test override — admits them.
#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::decode::prefix::PagedPrefixStats;
    use crate::primitives::{PagedCacheSnapshot, PagedModelKey};
    use core_llm::KvCompressionFormat;

    const MODEL: &str = "synthetic-tiny@1";

    fn model() -> CausalLm {
        crate::provider::tests::tiny_causal_model(4, 2, 64)
    }

    fn reader() -> CompiledKernelHandle {
        crate::kv_policy::group_affine_reader(PackedCodeBits::Eight).unwrap()
    }

    fn tokens(len: usize, salt: usize) -> Vec<i32> {
        (0..len)
            .map(|i| ((i * 7 + salt * 13 + i / 97) % 31 + 1) as i32)
            .collect()
    }

    fn request(prompt: Vec<i32>, max_new_tokens: usize) -> BatchRequest {
        BatchRequest {
            prompt_ids: prompt,
            sampling: SamplingParams::default(), // greedy
            seed: Some(0),
            max_new_tokens,
            stop_tokens: Vec::new(),
        }
    }

    fn config(max_batch: usize, exactness: BatchExactness) -> ContinuousConfig {
        ContinuousConfig {
            max_batch,
            block_size: 16,
            exactness,
        }
    }

    fn qualified<'a>(prefix: Option<&'a mut PagedPrefixCache>) -> ContinuousKv<'a> {
        ContinuousKv {
            policy: KvCompressionPolicy::Qualified,
            family: Some(KvModelFamily::Qwen3),
            page_tokens: 64,
            reader: Some(reader()),
            prefix,
            model_identity: MODEL,
            experimental_per_sequence_compression: true,
            ..ContinuousKv::default()
        }
    }

    fn run(
        model: &CausalLm,
        requests: &[BatchRequest],
        config: &ContinuousConfig,
        kv: ContinuousKv<'_>,
    ) -> Vec<ContinuousOutput> {
        generate_continuous_kv(
            model,
            requests,
            config,
            kv,
            &CancelFlag::new(),
            &mut |_, _| {},
        )
        .unwrap()
    }

    fn store(model: &CausalLm, identity: &str) -> PagedPrefixCache {
        let cfg = model.config();
        let pool = PackedPagePool::new(
            cfg.num_layers,
            cfg.num_kv_heads as usize,
            cfg.head_dim as usize,
            64,
            PackedCodeBits::Eight,
        )
        .unwrap();
        PagedPrefixCache::new(
            pool,
            PagedModelKey::new(identity, model.cache_fingerprint()),
            16,
        )
    }

    /// A report without the shared pool's held bytes (which depend on what else the pool holds).
    fn own(report: &KvCacheReport) -> KvCacheReport {
        let mut report = report.clone();
        report.counters.pool_held_bytes = 0;
        report
    }

    fn assert_compressed(out: &ContinuousOutput) {
        let report = &out.kv_cache;
        assert!(report.ran_compressed(), "{report:?}");
        assert_eq!(report.format, Some(KvCompressionFormat::GroupAffineK8V8));
        // A cold prefill attends its fresh K/V densely; a prefill after a reused prefix and every
        // decode step read the pages fused, in both layers.
        let fed = out.output.tokens.len() as u64 - 1 + u64::from(out.reused_prefix_tokens > 0);
        assert_eq!(report.counters.fused_attention_calls, 2 * fed, "{report:?}");
        assert_eq!(report.counters.dense_gather_fallbacks, 0);
        assert!(report.counters.compressed_cache_bytes > 0);
    }

    /// sc-20688 review: a product run (no test arm) of two concurrent qualified requests decodes
    /// both on the dense paged cache with `BatchedDecode` — the same reason the single-request
    /// plan gives a batch — engages no page or prefix store, and emits exactly the policy-off
    /// tokens. Unarmed, even a run that decodes one sequence at a time (`max_batch` 1) never
    /// engages the paged compressed cache: each qualified request runs dense as
    /// `UnsupportedRequest` (a product serves a lone request on the contiguous path); only the
    /// test arm runs it compressed.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn concurrent_qualified_requests_decode_dense_as_batched_unless_test_armed() {
        let model = model();
        let requests = vec![request(tokens(10_240, 0), 4), request(tokens(10_301, 1), 5)];
        let mut store = store(&model, MODEL);
        fn product(prefix: Option<&mut PagedPrefixCache>) -> ContinuousKv<'_> {
            ContinuousKv {
                experimental_per_sequence_compression: false,
                ..qualified(prefix)
            }
        }
        let batched = run(
            &model,
            &requests,
            &config(2, BatchExactness::Throughput),
            product(Some(&mut store)),
        );
        let off = run(
            &model,
            &requests,
            &config(2, BatchExactness::Throughput),
            ContinuousKv::default(),
        );
        for (i, (out, off)) in batched.iter().zip(&off).enumerate() {
            assert_eq!(
                out.kv_cache,
                KvCacheReport::dense(KvCacheFallbackReason::BatchedDecode, None),
                "request {i}"
            );
            assert_eq!(
                core_llm::qualify_kv_compression(
                    KvCompressionPolicy::Qualified,
                    Some(KvModelFamily::Qwen3),
                    requests[i].prompt_ids.len() as u64,
                    requests[i].max_new_tokens as u64,
                    2,
                ),
                Err(KvCacheFallbackReason::BatchedDecode),
                "the static plan's reason"
            );
            assert_eq!(out.output.tokens, off.output.tokens, "request {i}");
            assert_eq!(out.reused_prefix_tokens, 0);
        }
        assert!(store.is_empty(), "a batched run stores nothing");
        assert_eq!(store.stats().refused, 0);
        let serial = run(
            &model,
            &requests,
            &config(1, BatchExactness::Exact),
            product(None),
        );
        for out in &serial {
            assert_eq!(
                out.kv_cache.fallback,
                Some(KvCacheFallbackReason::UnsupportedRequest),
                "{:?}",
                out.kv_cache
            );
            assert_eq!(out.kv_cache.format, None);
        }
        let armed = run(
            &model,
            &requests,
            &config(1, BatchExactness::Exact),
            qualified(None),
        );
        for out in &armed {
            assert_compressed(out);
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::concurrent_qualified_requests_decode_dense_as_batched_unless_test_armed");
    }

    /// AC1: a continuous batch of jagged qualified requests (and more requests than slots) runs
    /// each qualified request on compressed pages and the short one dense with its reason. In
    /// `Exact` mode every request's tokens equal it run alone; in `Throughput` mode the
    /// compressed requests stay wholly compressed (no padding mask, no dense gather). With the
    /// policy off the run is exactly `generate_continuous`.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn continuous_batching_runs_jagged_qualified_requests_compressed_and_the_rest_dense() {
        let model = model();
        let requests = vec![
            request(tokens(10_240, 0), 9),
            request(tokens(10_301, 1), 14),
            request(tokens(300, 2), 6),
            request(tokens(10_433, 3), 11),
        ];
        let exact = run(
            &model,
            &requests,
            &config(3, BatchExactness::Exact),
            qualified(None),
        );
        for (i, out) in exact.iter().enumerate() {
            assert_eq!(out.output.tokens.len(), requests[i].max_new_tokens);
            let alone = run(
                &model,
                std::slice::from_ref(&requests[i]),
                &config(1, BatchExactness::Exact),
                qualified(None),
            );
            assert_eq!(out.output.tokens, alone[0].output.tokens, "request {i}");
            assert_eq!(own(&out.kv_cache), own(&alone[0].kv_cache), "request {i}");
            if i == 2 {
                assert_eq!(
                    out.kv_cache,
                    KvCacheReport::dense(KvCacheFallbackReason::BelowMinimumContext, None)
                );
            } else {
                assert_compressed(out);
            }
        }

        let throughput = run(
            &model,
            &requests,
            &config(3, BatchExactness::Throughput),
            qualified(None),
        );
        for (i, out) in throughput.iter().enumerate() {
            assert_eq!(out.output.tokens.len(), requests[i].max_new_tokens);
            if i == 2 {
                assert_eq!(
                    out.kv_cache.fallback,
                    Some(KvCacheFallbackReason::BelowMinimumContext)
                );
            } else {
                assert_compressed(out);
            }
        }

        let off = run(
            &model,
            &requests,
            &config(3, BatchExactness::Throughput),
            ContinuousKv::default(),
        );
        let established = generate_continuous(
            &model,
            &requests,
            &config(3, BatchExactness::Throughput),
            &CancelFlag::new(),
            &mut |_, _| {},
        )
        .unwrap();
        for (out, established) in off.iter().zip(&established) {
            assert_eq!(out.output.tokens, established.tokens);
            assert_eq!(
                out.kv_cache,
                KvCacheReport::dense(KvCacheFallbackReason::PolicyDisabled, None)
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::continuous_batching_runs_jagged_qualified_requests_compressed_and_the_rest_dense");
    }

    enum Layout {
        /// Compressed lanes on one pool: one batched dispatch per layer.
        Shared,
        /// Compressed lanes on their own pools: each attends on its own.
        Separate,
        /// Every lane dense paged.
        Dense,
    }

    /// AC1 at the decode-forward boundary: in a `Throughput` step mixing three paged compressed
    /// sequences of jagged lengths with a dense one, the compressed sequences attend through one
    /// batched paged dispatch per layer and produce exactly the logits they produce attending one
    /// by one; the dense sequence's logits are exactly those of an all-dense batch; the
    /// compressed rows stay within 8-bit rounding of the dense run.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn throughput_batches_compressed_sequences_in_one_dispatch_beside_a_dense_one() {
        let model = model();
        let reader = reader();
        let lengths = [40, 75, 130, 57];
        let run = |layout: Layout| {
            let cfg = model.config();
            let new_pool =
                || PackedPagePool::new(cfg.num_layers, 2, 64, 32, PackedCodeBits::Eight).unwrap();
            let shared = new_pool();
            let mut caches: Vec<Box<dyn KvCache>> = (0..4)
                .map(|b| -> Box<dyn KvCache> {
                    match (&layout, b) {
                        (Layout::Dense, _) | (_, 1) => Box::new(PagedKvCache::new(2, 16)),
                        (Layout::Shared, _) => Box::new(
                            PagedPackedKvCache::with_pool(shared.clone(), reader.clone()).unwrap(),
                        ),
                        (Layout::Separate, _) => Box::new(
                            PagedPackedKvCache::with_pool(new_pool(), reader.clone()).unwrap(),
                        ),
                    }
                })
                .collect();
            for (b, cache) in caches.iter_mut().enumerate() {
                let logits = model
                    .decode_logits(&input_ids(&tokens(lengths[b], b)), cache.as_mut(), 0)
                    .unwrap();
                logits.eval().unwrap();
            }
            let mut rows = Vec::new();
            for step in 0..24 {
                let feed = (0..4)
                    .map(|b| (step * 5 + b) % 31 + 1)
                    .collect::<Vec<i32>>();
                let ids = Array::from_slice(&feed, &[4, 1]);
                let positions = caches
                    .iter()
                    .map(|cache| cache.offset())
                    .collect::<Vec<_>>();
                let mut refs: Vec<&mut dyn KvCache> = caches
                    .iter_mut()
                    .map(|cache| cache.as_mut() as &mut dyn KvCache)
                    .collect();
                let logits = model
                    .decode_logits_per_seq_dyn(&ids, &mut refs, &positions)
                    .unwrap()
                    .as_dtype(mlx_rs::Dtype::Float32)
                    .unwrap();
                logits.eval().unwrap();
                let flat = logits.as_slice::<f32>().to_vec();
                rows.push(flat.chunks(32).map(<[f32]>::to_vec).collect::<Vec<_>>());
            }
            let batched = caches
                .iter_mut()
                .map(|cache| {
                    cache
                        .as_any_mut()
                        .downcast_mut::<PagedPackedKvCache>()
                        .map_or(0, |cache| cache.batched_calls())
                })
                .collect::<Vec<_>>();
            (rows, batched)
        };
        let (shared, shared_batched) = run(Layout::Shared);
        let (separate, separate_batched) = run(Layout::Separate);
        let (dense, _) = run(Layout::Dense);
        assert_eq!(
            shared, separate,
            "batched vs one-by-one compressed attention"
        );
        // The first step's layer 0 warms the paged reader one sequence at a time.
        assert_eq!(shared_batched, vec![2 * 24 - 1, 0, 2 * 24 - 1, 2 * 24 - 1]);
        assert_eq!(separate_batched, vec![0; 4]);
        let range = dense
            .iter()
            .flatten()
            .flatten()
            .fold(0.0f32, |max, value| max.max(value.abs()));
        let mut worst = 0.0f32;
        for (shared_step, dense_step) in shared.iter().zip(&dense) {
            assert_eq!(shared_step[1], dense_step[1], "the dense lane is untouched");
            for b in [0, 2, 3] {
                for (a, d) in shared_step[b].iter().zip(&dense_step[b]) {
                    worst = worst.max((a - d).abs() / range);
                }
            }
        }
        assert!(worst < 0.02, "compressed vs dense paged: {worst}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::throughput_batches_compressed_sequences_in_one_dispatch_beside_a_dense_one");
    }

    /// AC2: requests sharing a 10 272-token prefix (not page-aligned, so the shared last page is
    /// partially filled and every writer copies it) decode in one batch, the later ones started on
    /// the first one's pages while it still decodes. Each request's tokens and report equal the
    /// same requests run one after another on a fresh store — so no request saw another's writes
    /// — and when the run ends the pool holds exactly the store's pages; clearing the store frees
    /// every page.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn in_batch_prefix_sharing_equals_sequential_sharing_and_returns_every_page() {
        let model = model();
        let prefix = tokens(10_272, 9);
        // Suffixes start with distinct tokens, so the longest shared prefix is exactly `prefix`.
        let with_suffix = |salt: usize, len: usize| {
            let mut prompt = prefix.clone();
            prompt.push(salt as i32 + 1);
            prompt.extend(tokens(len - 1, 20 + salt));
            prompt
        };
        let requests = vec![
            request(with_suffix(0, 37), 8),
            request(with_suffix(1, 101), 12),
            request(with_suffix(2, 5), 6),
        ];
        let mut concurrent = store(&model, MODEL);
        let batched = run(
            &model,
            &requests,
            &config(3, BatchExactness::Exact),
            qualified(Some(&mut concurrent)),
        );
        assert_eq!(
            batched
                .iter()
                .map(|out| out.reused_prefix_tokens)
                .collect::<Vec<_>>(),
            vec![0, 10_272, 10_272]
        );
        let stats = concurrent.stats();
        assert_eq!((stats.hits, stats.reused_tokens), (2, 2 * 10_272));
        assert_eq!(stats.refused, 0);

        let mut sequential = store(&model, MODEL);
        for (i, r) in requests.iter().enumerate() {
            let alone = run(
                &model,
                std::slice::from_ref(r),
                &config(1, BatchExactness::Exact),
                qualified(Some(&mut sequential)),
            );
            assert_eq!(
                batched[i].output.tokens, alone[0].output.tokens,
                "request {i}"
            );
            assert_eq!(
                batched[i].reused_prefix_tokens,
                alone[0].reused_prefix_tokens
            );
            assert_compressed(&batched[i]);
        }

        for store in [&mut concurrent, &mut sequential] {
            let pool = store.pool().clone();
            assert!(pool.borrow().live_pages() > 0);
            assert_eq!(
                pool.borrow().live_pages(),
                store.held_pages(),
                "only the store's pages"
            );
            store.clear().unwrap();
            assert_eq!(pool.borrow().live_pages(), 0);
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::in_batch_prefix_sharing_equals_sequential_sharing_and_returns_every_page");
    }

    /// AC2 refcounts: a run cancelled mid-decode, and a run whose fused reader faults mid-decode
    /// (an error, not a fallback), both leave the pool holding exactly the prefix store's pages.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cancellation_and_failure_return_the_pool_to_the_store_baseline() {
        let model = model();
        let prefix = tokens(10_240, 4);
        let requests = (0..4)
            .map(|i| {
                let mut prompt = prefix.clone();
                prompt.extend(tokens(20 + 7 * i, 30 + i));
                request(prompt, 10)
            })
            .collect::<Vec<_>>();

        let mut cancelled_store = store(&model, MODEL);
        let cancel = CancelFlag::new();
        let mut emitted = 0;
        let outputs = generate_continuous_kv(
            &model,
            &requests,
            &config(2, BatchExactness::Throughput),
            qualified(Some(&mut cancelled_store)),
            &cancel,
            &mut |_, event| {
                emitted += usize::from(matches!(event, StreamEvent::Token { .. }));
                if emitted == 5 {
                    cancel.cancel();
                }
            },
        )
        .unwrap();
        assert!(outputs
            .iter()
            .any(|out| out.output.finish_reason == FinishReason::Cancelled));
        let pool = cancelled_store.pool().clone();
        assert_eq!(pool.borrow().live_pages(), cancelled_store.held_pages());
        cancelled_store.clear().unwrap();
        assert_eq!(pool.borrow().live_pages(), 0);

        let mut failed_store = store(&model, MODEL);
        let failing = ContinuousKv {
            reader: Some(crate::primitives::paged_packed_kv::tests::interrupting(
                9, false,
            )),
            ..qualified(Some(&mut failed_store))
        };
        let error = generate_continuous_kv(
            &model,
            &requests,
            &config(2, BatchExactness::Exact),
            failing,
            &CancelFlag::new(),
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(error.to_string().contains("injected"), "{error}");
        let pool = failed_store.pool().clone();
        assert!(
            !failed_store.is_empty(),
            "the admitted prompts were stored before the fault"
        );
        assert_eq!(pool.borrow().live_pages(), failed_store.held_pages());
        failed_store.clear().unwrap();
        assert_eq!(pool.borrow().live_pages(), 0);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::cancellation_and_failure_return_the_pool_to_the_store_baseline");
    }

    /// AC2 identity: a store keyed by another model identity, or built for another page geometry,
    /// is refused for every compressed request — nothing is reused from it or stored into it, and
    /// its pool is untouched — while the requests still run (compressed, on the run's own pool)
    /// exactly as they do with no store.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_store_of_another_identity_is_refused_and_never_reused() {
        let model = model();
        let prefix = tokens(10_240, 6);
        let requests = (0..2)
            .map(|i| {
                let mut prompt = prefix.clone();
                prompt.extend(tokens(11 + i, 40 + i));
                request(prompt, 5)
            })
            .collect::<Vec<_>>();
        let plain = run(
            &model,
            &requests,
            &config(2, BatchExactness::Exact),
            qualified(None),
        );
        let mut primed = store(&model, "another-model@2");
        run(
            &model,
            &requests[..1],
            &config(1, BatchExactness::Exact),
            ContinuousKv {
                model_identity: "another-model@2",
                ..qualified(Some(&mut primed))
            },
        );
        let held = (primed.len(), primed.held_pages(), primed.stats());
        let other_geometry = PagedPrefixCache::new(
            PackedPagePool::new(2, 1, 64, 64, PackedCodeBits::Eight).unwrap(),
            PagedModelKey::new(MODEL, model.cache_fingerprint()),
            4,
        );
        for (mut store, field) in [(primed, "model"), (other_geometry, "KV heads")] {
            let before = store.pool().borrow().live_pages();
            let refused_before = store.stats().refused;
            let outputs = run(
                &model,
                &requests,
                &config(2, BatchExactness::Exact),
                qualified(Some(&mut store)),
            );
            for (out, plain) in outputs.iter().zip(&plain) {
                assert_eq!(out.reused_prefix_tokens, 0);
                let refused = out.prefix_refused.as_deref().unwrap_or_default();
                assert!(refused.contains(field), "{field}: {refused}");
                assert_eq!(out.output.tokens, plain.output.tokens);
                assert_compressed(out);
            }
            assert_eq!(store.stats().refused, refused_before + 2);
            assert_eq!(store.pool().borrow().live_pages(), before);
            if field == "model" {
                let after = store.stats();
                assert_eq!((store.len(), store.held_pages()), (held.0, held.1));
                assert_eq!(
                    (after.hits, after.stored),
                    (held.2.hits, held.2.stored),
                    "nothing reused or stored"
                );
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::a_store_of_another_identity_is_refused_and_never_reused");
    }

    /// AC2 restore: a store saved as bytes and restored into a new pool (a process restart) serves
    /// a new request exactly as the original store does; a snapshot whose KV format version was
    /// changed is refused and counted, and nothing is stored.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_saved_prefix_store_restores_and_a_version_mismatch_is_refused() {
        let model = model();
        let prefix = tokens(10_240, 8);
        let with_suffix = |salt: usize| {
            let mut prompt = prefix.clone();
            prompt.extend(tokens(17 + salt, 50 + salt));
            request(prompt, 6)
        };
        let mut original = store(&model, MODEL);
        run(
            &model,
            &[with_suffix(0)],
            &config(1, BatchExactness::Exact),
            qualified(Some(&mut original)),
        );
        let saved = original
            .snapshots()
            .unwrap()
            .into_iter()
            .map(|(tokens, snapshot)| (tokens, snapshot.to_bytes().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(saved.len(), 2, "the prompt and the finished sequence");

        let mut restored = store(&model, MODEL);
        for (tokens, bytes) in &saved {
            let snapshot = PagedCacheSnapshot::from_bytes(bytes).unwrap();
            restored
                .restore(tokens.clone(), &snapshot, reader())
                .unwrap();
        }
        assert_eq!(restored.len(), 2);
        let next = [with_suffix(1)];
        let from_original = run(
            &model,
            &next,
            &config(1, BatchExactness::Exact),
            qualified(Some(&mut original)),
        );
        let from_restored = run(
            &model,
            &next,
            &config(1, BatchExactness::Exact),
            qualified(Some(&mut restored)),
        );
        assert_eq!(from_restored[0].reused_prefix_tokens, 10_240);
        assert_eq!(
            from_original[0].reused_prefix_tokens,
            from_restored[0].reused_prefix_tokens
        );
        assert_eq!(
            from_original[0].output.tokens,
            from_restored[0].output.tokens
        );

        // An edited header (here its format version) fails the digest when read back.
        let mut tampered = saved[0].1.clone();
        let needle = br#""format_version":1"#;
        let at = tampered
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("the header names the format version");
        tampered[at + needle.len() - 1] = b'2';
        let error = PagedCacheSnapshot::from_bytes(&tampered)
            .unwrap_err()
            .to_string();
        assert!(error.contains("digest"), "{error}");

        // A snapshot of another format version, and one bound to other (same-length) tokens, are
        // refused and counted; nothing is stored or allocated.
        let mut fresh = store(&model, MODEL);
        let original_snapshot = PagedCacheSnapshot::from_bytes(&saved[0].1).unwrap();
        let mut other_version = original_snapshot.clone();
        other_version.identity_mut().format_version += 1;
        let error = fresh
            .restore(saved[0].0.clone(), &other_version, reader())
            .unwrap_err()
            .to_string();
        assert!(error.contains("KV format version"), "{error}");
        let mut other_tokens = saved[0].0.clone();
        other_tokens[0] = other_tokens[0] % 31 + 1;
        assert_eq!(other_tokens.len(), saved[0].0.len());
        let error = fresh
            .restore(other_tokens, &original_snapshot, reader())
            .unwrap_err()
            .to_string();
        assert!(error.contains("token ids"), "{error}");
        assert_eq!(
            fresh.stats(),
            PagedPrefixStats {
                refused: 2,
                ..PagedPrefixStats::default()
            }
        );
        assert!(fresh.is_empty());
        assert_eq!(fresh.pool().borrow().live_pages(), 0);

        // A sequence on another pool is never stored: its pages are not the store's to share.
        let foreign_pool = PackedPagePool::new(2, 2, 64, 64, PackedCodeBits::Eight).unwrap();
        let mut foreign = PagedPackedKvCache::with_pool(foreign_pool, reader()).unwrap();
        let prompt = tokens(40, 1);
        model
            .decode_logits(&input_ids(&prompt), &mut foreign, 0)
            .unwrap()
            .eval()
            .unwrap();
        let identity = fresh.identity().clone();
        assert!(!fresh.insert(&identity, &prompt, &foreign).unwrap());
        assert_eq!(fresh.stats().refused, 3);
        assert!(fresh.is_empty());
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::a_saved_prefix_store_restores_and_a_version_mismatch_is_refused");
    }

    /// AC1 pool sizing: four jagged qualified requests (page_tokens 32) admitted together hold no
    /// more page capacity than their live pages plus one growth chunk while they prefill and
    /// decode — each prefill reserves exactly its pages (at most two spare while they are
    /// admitted), growth is bounded — and every report names the pool's held bytes. The last
    /// request admitted (holding the top pages) retires first and the pool is trimmed right away;
    /// once every request has retired it is trimmed back to (at most) one growth chunk.
    ///
    /// The resident-memory claim, at every decode event: the bytes the pool holds (its whole
    /// capacity, not only the live pages) stay at or under 0.60 of the dense bf16 K/V of the
    /// positions the live sequences hold, before and after every retirement — the top-page one
    /// (request 3) and one below the top (request 1, whose freed pages the pool compacts away by
    /// moving the pages above them into the holes). Doubling growth, unreserved prefills, a pool
    /// that is never trimmed or never compacted hold more (0.85 of dense measured before
    /// sc-20681's fix).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn continuous_runs_reserve_their_prefill_and_trim_the_pool_on_retirement() {
        let model = model();
        let pool = PackedPagePool::new(2, 2, 64, 32, PackedCodeBits::Eight).unwrap();
        let (page_codes, page_metadata) = pool.borrow().page_bytes();
        let requests = [10_240, 10_331, 10_478, 10_603]
            .into_iter()
            .enumerate()
            .map(|(i, len)| request(tokens(len, i), [70, 20, 70, 2][i]))
            .collect::<Vec<_>>();
        let mut checked = 0;
        let (mut first_tokens, mut retired) = (0, 0);
        let watched = pool.clone();
        let prompt_lens = requests
            .iter()
            .map(|request| request.prompt_ids.len() as u64)
            .collect::<Vec<_>>();
        // Positions each sequence's cache holds at its latest event (0 once retired).
        let mut cached = vec![0_u64; requests.len()];
        let (mut ratio_checks, mut after_retirement, mut after_below_top, mut worst) =
            (0, 0, 0, 0.0_f64);
        // Dense bf16 K/V per position: 2 layers × K and V × 2 KV heads × 64 dims × 2 bytes.
        let dense_per_position = (2 * 2 * 2 * 64 * 2) as u64;
        let outputs = generate_continuous_kv(
            &model,
            &requests,
            &config(4, BatchExactness::Throughput),
            ContinuousKv {
                page_tokens: 32,
                pool: Some(pool.clone()),
                ..qualified(None)
            },
            &CancelFlag::new(),
            &mut |i, event| {
                match event {
                    StreamEvent::Done { .. } => {
                        retired += 1;
                        cached[i] = 0;
                    }
                    StreamEvent::Token { step, .. } => {
                        if step == 0 {
                            first_tokens += 1;
                        }
                        cached[i] = prompt_lens[i] + step as u64;
                        if first_tokens == 4 {
                            // Every request is prefilled: compare the pool's held bytes with the
                            // dense K/V the live sequences hold (a retired sequence's pages are
                            // back before the next event).
                            let storage = watched.borrow().storage();
                            let held = (storage.code_bytes + storage.metadata_bytes) as f64;
                            let dense = (cached.iter().sum::<u64>() * dense_per_position) as f64;
                            let ratio = held / dense;
                            worst = worst.max(ratio);
                            assert!(
                                ratio <= 0.60,
                                "pool holds {ratio:.3} of dense bf16 ({retired} retired, \
                                 {storage:?})"
                            );
                            ratio_checks += 1;
                            after_retirement += usize::from(retired == 1);
                            after_below_top += usize::from(retired >= 2);
                        }
                    }
                }
                if retired > 1 {
                    return;
                }
                let pool = watched.borrow();
                let storage = pool.storage();
                let live = pool.live_pages() as u64;
                // Retirement events precede the retirement's trim: check the next event.
                if retired == 0 || !matches!(event, StreamEvent::Done { .. }) {
                    // After the first retirement's trim: rounded to the (pre-trim) growth chunk.
                    let chunk = (4_u64).max(live / 32) * if retired == 0 { 1 } else { 2 };
                    let bound = (live + chunk) * (page_codes + page_metadata);
                    assert!(
                        storage.code_bytes + storage.metadata_bytes <= bound,
                        "{} pages held for {live} live",
                        storage.capacity_pages
                    );
                    checked += 1;
                }
                if retired == 0 && first_tokens < 4 {
                    // While admitting: exactly the reserved prefill pages, plus one.
                    assert!(storage.capacity_pages <= live + 2, "{storage:?}");
                }
            },
        )
        .unwrap();
        assert!(
            checked >= 4 + 3,
            "every prefill and decode step was checked"
        );
        eprintln!("pool held / dense bf16: worst {worst:.3} over {ratio_checks} events");
        // Compaction moved live pages under running sequences: each still decodes exactly as it
        // does alone.
        for (request, out) in requests.iter().zip(&outputs) {
            let alone = run(
                &model,
                std::slice::from_ref(request),
                &config(1, BatchExactness::Throughput),
                ContinuousKv {
                    page_tokens: 32,
                    ..qualified(None)
                },
            );
            assert_eq!(out.output.tokens, alone[0].output.tokens);
        }
        // Decode steps after the first retirement (request 3 leaves after 2 tokens) were checked.
        assert!(
            ratio_checks >= 4 && after_retirement >= 3 && after_below_top >= 3,
            "{ratio_checks} ratio checks, {after_retirement} after the first retirement, \
             {after_below_top} after a retirement below the top"
        );
        for out in &outputs {
            assert_compressed(out);
            assert!(
                out.kv_cache.counters.pool_held_bytes
                    >= out.kv_cache.counters.compressed_cache_bytes
            );
        }
        let pool = pool.borrow();
        assert_eq!(pool.live_pages(), 0);
        assert!(
            pool.capacity_pages() <= pool.growth_chunk(),
            "{} pages kept after every request retired",
            pool.capacity_pages()
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::continuous_runs_reserve_their_prefill_and_trim_the_pool_on_retirement");
    }

    /// Per-request cancellation in a batch: a request cancelled while it decodes leaves with its
    /// partial output (`Cancelled`), one cancelled while it waits is never prefilled, and the
    /// others decode to their budgets, each with exactly one terminal event.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_request_cancelled_on_its_own_leaves_the_batch_and_the_rest_finish() {
        let model = model();
        let requests = (0..3)
            .map(|i| request(tokens(40 + 9 * i, i), 8))
            .collect::<Vec<_>>();
        let cancels = [CancelFlag::new(), CancelFlag::new(), CancelFlag::new()];
        cancels[2].cancel();
        let mut dones = vec![Vec::new(); 3];
        let mut tokens_seen = [0usize; 3];
        let outputs = generate_continuous_kv(
            &model,
            &requests,
            &config(2, BatchExactness::Throughput),
            ContinuousKv {
                cancels: &cancels,
                ..ContinuousKv::default()
            },
            &CancelFlag::new(),
            &mut |i, event| match event {
                StreamEvent::Token { .. } => {
                    tokens_seen[i] += 1;
                    if i == 1 && tokens_seen[i] == 3 {
                        cancels[1].cancel();
                    }
                }
                StreamEvent::Done { reason, generated } => dones[i].push((reason, generated)),
            },
        )
        .unwrap();
        assert_eq!(outputs[0].output.finish_reason, FinishReason::MaxTokens);
        assert_eq!(outputs[0].output.tokens.len(), 8);
        assert_eq!(outputs[1].output.finish_reason, FinishReason::Cancelled);
        assert_eq!(outputs[1].output.tokens.len(), 3);
        assert_eq!(outputs[2].output.finish_reason, FinishReason::Cancelled);
        assert!(outputs[2].output.tokens.is_empty());
        assert_eq!(dones[0], vec![(FinishReason::MaxTokens, 8)]);
        assert_eq!(dones[1], vec![(FinishReason::Cancelled, 3)]);
        assert_eq!(dones[2], vec![(FinishReason::Cancelled, 0)]);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::a_request_cancelled_on_its_own_leaves_the_batch_and_the_rest_finish");
    }

    /// AC2 identity: a store keyed by one decoder is refused by another decoder of the same
    /// geometry and name but another configuration (here its RoPE base), naming the fingerprint;
    /// and a run with no model identity never consults a store.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_store_of_another_decoder_or_an_unnamed_run_is_refused() {
        let model = model();
        let other = crate::provider::tests::synthetic_causal_model_with_rope(128, 2, 4, 2, 64, 5e5);
        assert_ne!(model.cache_fingerprint(), other.cache_fingerprint());
        let prompt = tokens(10_240, 12);
        let with_suffix = |salt: usize| {
            let mut ids = prompt.clone();
            ids.extend(tokens(9 + salt, 60 + salt));
            request(ids, 4)
        };
        let mut store = store(&model, MODEL);
        run(
            &model,
            &[with_suffix(0)],
            &config(1, BatchExactness::Exact),
            qualified(Some(&mut store)),
        );
        let held = store.held_pages();
        for (decoder, identity, refusal) in [
            (&other, MODEL, "model fingerprint"),
            (&model, "", "no model identity"),
        ] {
            let refused_before = store.stats().refused;
            let outputs = run(
                decoder,
                &[with_suffix(1)],
                &config(1, BatchExactness::Exact),
                ContinuousKv {
                    model_identity: identity,
                    ..qualified(Some(&mut store))
                },
            );
            let reason = outputs[0].prefix_refused.as_deref().unwrap_or_default();
            assert!(reason.contains(refusal), "{refusal}: {reason}");
            assert_eq!(outputs[0].reused_prefix_tokens, 0);
            assert_compressed(&outputs[0]);
            assert_eq!(store.stats().refused, refused_before + 1);
            assert_eq!(store.held_pages(), held, "nothing stored");
        }
        // A store keyed by an empty identity serves nobody, not even its own identity.
        let mut unnamed = super::tests::store(&model, "");
        let identity = unnamed.identity().clone();
        match unnamed.lookup(&identity, &prompt).unwrap() {
            PagedPrefixLookup::Refused(reason) => {
                assert!(reason.contains("no model identity"), "{reason}")
            }
            other => panic!("an unnamed store served a lookup: {other:?}"),
        }
        assert_eq!(unnamed.stats().refused, 1);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::a_store_of_another_decoder_or_an_unnamed_run_is_refused");
    }

    /// AC3 measurement (not a gate): `Throughput` continuous batching of `B` qualified sequences
    /// with jagged ~10–11k-token contexts on a synthetic 4-layer GQA model (8 query / 2 KV heads,
    /// head dim 128), paged compressed (K8V8, one batched paged dispatch per layer) against the
    /// dense paged cache. Reports the KV memory the caches hold after prefill (MLX active memory
    /// over the weights-only baseline), the decode step's peak, and steady decode throughput over
    /// three rounds of 64 teacher-forced batched steps (median).
    ///
    /// ```text
    /// cargo test -p mlx-llm --lib -- --ignored --nocapture continuous_batching_memory_and_decode
    /// ```
    #[test]
    #[ignore = "GPU measurement; run explicitly with --ignored --nocapture"]
    fn continuous_batching_memory_and_decode_throughput_vs_dense_paged() {
        use mlx_rs::memory;
        let model = crate::provider::tests::synthetic_causal_model(256, 4, 8, 2, 128);
        let reader = reader();
        for batch in [4usize, 8] {
            let lengths = (0..batch)
                .map(|b| 10_240 + (b * 97) % 700)
                .collect::<Vec<_>>();
            let tokens_total = lengths.iter().sum::<usize>();
            let mut results = Vec::new();
            for policy in [KvCompressionPolicy::Qualified, KvCompressionPolicy::Off] {
                memory::clear_cache();
                let baseline = memory::get_active_memory() as u64;
                let cfg = model.config();
                let dense_pool = BlockPool::new(16);
                let packed_pool = PackedPagePool::new(
                    cfg.num_layers,
                    cfg.num_kv_heads as usize,
                    cfg.head_dim as usize,
                    64,
                    PackedCodeBits::Eight,
                )
                .unwrap();
                let mut lanes = lengths
                    .iter()
                    .map(|&len| {
                        model.select_paged_cache(PagedCacheRequest {
                            policy,
                            family: Some(KvModelFamily::Qwen3),
                            prompt_tokens: len as u64,
                            max_new_tokens: 1_024,
                            batch: 1,
                            dense_pool: &dense_pool,
                            packed_pool: &packed_pool,
                            reader: Some(&reader),
                        })
                    })
                    .collect::<Vec<_>>();
                for (b, lane) in lanes.iter_mut().enumerate() {
                    assert_eq!(
                        lane.is_compressed(),
                        policy == KvCompressionPolicy::Qualified
                    );
                    if lane.is_compressed() {
                        // What `generate_continuous_kv` reserves before each prefill.
                        let mut pool = packed_pool.borrow_mut();
                        let pages = pool.live_pages() + lengths[b].div_ceil(64) + 1;
                        pool.reserve(pages).unwrap();
                    }
                    let logits = model
                        .decode_logits(&input_ids(&tokens(lengths[b], b)), lane.cache_mut(), 0)
                        .unwrap();
                    logits.eval().unwrap();
                }
                memory::clear_cache();
                let held = memory::get_active_memory() as u64 - baseline;
                // The compressed pages' own bytes (live pages, not the pool's doubled capacity)
                // plus each sequence's table and residuals; the dense caches' K/V.
                let attributed = lanes
                    .iter()
                    .map(|lane| {
                        lane.cache()
                            .compressed_storage()
                            .unwrap()
                            .map_or(0, |storage| storage.device_bytes())
                    })
                    .sum::<u64>();
                let capacity = packed_pool.borrow().storage();
                let step = |lanes: &mut [PagedCacheSelection], i: usize| {
                    let feed = (0..lanes.len())
                        .map(|b| ((i * 5 + b) % 31 + 1) as i32)
                        .collect::<Vec<_>>();
                    let ids = Array::from_slice(&feed, &[lanes.len() as i32, 1]);
                    let positions = lanes
                        .iter()
                        .map(|lane| lane.cache().offset())
                        .collect::<Vec<_>>();
                    let mut refs: Vec<&mut dyn KvCache> =
                        lanes.iter_mut().map(|lane| lane.cache_mut()).collect();
                    let logits = model
                        .decode_logits_per_seq_dyn(&ids, &mut refs, &positions)
                        .unwrap();
                    logits.eval().unwrap();
                };
                for i in 0..4 {
                    step(&mut lanes, i);
                }
                memory::reset_peak_memory();
                // Median of three 64-step rounds (the host GPU is shared).
                let steps = 64;
                let mut rates = (0..3)
                    .map(|round| {
                        let started = std::time::Instant::now();
                        for i in 0..steps {
                            step(&mut lanes, 4 + round * steps + i);
                        }
                        (batch * steps) as f64 / started.elapsed().as_secs_f64()
                    })
                    .collect::<Vec<_>>();
                rates.sort_by(f64::total_cmp);
                let peak = memory::get_peak_memory() as u64 - baseline;
                let reports = lanes
                    .iter()
                    .map(|lane| lane.report().unwrap())
                    .collect::<Vec<_>>();
                if policy == KvCompressionPolicy::Qualified {
                    assert!(reports.iter().all(KvCacheReport::ran_compressed));
                }
                if policy == KvCompressionPolicy::Qualified {
                    eprintln!(
                        "  (B={batch} compressed: live pages + tables + residuals {:.1} MiB; pool \
                         capacity {} pages for {} live = {:.1} MiB)",
                        attributed as f64 / (1 << 20) as f64,
                        capacity.capacity_pages,
                        capacity.live_pages,
                        (capacity.code_bytes + capacity.metadata_bytes) as f64 / (1 << 20) as f64
                    );
                }
                results.push((policy, held, peak, rates[1]));
                drop(lanes);
            }
            let dense_kv = tokens_total as u64
                * model.config().num_layers as u64
                * 2
                * model.config().num_kv_heads as u64
                * model.config().head_dim as u64
                * 2;
            eprintln!(
                "B={batch}, {tokens_total} context tokens (dense bf16 K/V {:.1} MiB):",
                dense_kv as f64 / (1 << 20) as f64
            );
            for (policy, held, peak, rate) in &results {
                eprintln!(
                    "  {policy:?}: KV held after prefill {:.1} MiB, decode peak {:.1} MiB, \
                     decode {rate:.1} tok/s",
                    *held as f64 / (1 << 20) as f64,
                    *peak as f64 / (1 << 20) as f64
                );
            }
            let (compressed, dense) = (&results[0], &results[1]);
            let held = compressed.1 as f64 / dense.1 as f64;
            eprintln!(
                "  compressed / dense: memory {held:.3}, decode-step peak {:.3}, throughput {:.3}",
                compressed.2 as f64 / dense.2 as f64,
                compressed.3 / dense.3
            );
            // The resident (held) KV, pool capacity included, not only the live pages.
            assert!(
                held <= 0.60,
                "B={batch}: held compressed / held dense {held:.3}"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED decode::continuous::tests::continuous_batching_memory_and_decode_throughput_vs_dense_paged");
    }
}
