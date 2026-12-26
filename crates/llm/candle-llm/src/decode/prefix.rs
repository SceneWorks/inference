//! The cross-turn prefix cache (epic 7253 story 7256; epic sc-24432 story sc-24437).
//!
//! Requests routinely share a leading run of tokens — a common system prompt, a few-shot preamble,
//! the growing history of a multi-turn chat. A causal decoder's state after position `i` depends
//! only on tokens `0..=i`, so that shared run's state is **identical** across the requests; the
//! [`PrefixCache`] keeps it and a later request restores it instead of re-prefilling it.
//!
//! **One** cache type serves every Candle decoder family (E8). The policy — which stored prefix
//! the prompt extends furthest, a byte budget with least-recently-used eviction — is the
//! backend-neutral [`core_llm::PrefixStore`]; this module owns the Candle state it points at
//! ([`PrefixEntry`]), always **copies** (the static KV buffers and the DeltaNet checkpoint ring are
//! written in place, so an entry must never alias a live cache):
//!
//! * a softmax decoder's KV — the step seam's [`StepKvCache`] (static or growing) or the reference
//!   loop's [`ContiguousKvCache`] — is copied after a request, keyed by the tokens it holds, and
//!   any later prompt sharing a leading run reuses that run: the copy's first `len` positions are
//!   written into the new request's cache;
//! * the Qwen3.5/3.6 hybrid cannot truncate its DeltaNet recurrence, so its entry is the **whole**
//!   cache at a prefill boundary ([`Qwen35PrefixState`]: attention KV by offset, every linear
//!   layer's conv tail and recurrent state), reusable only by a prompt extending exactly those
//!   tokens ([`PrefixReuse::WholeEntry`]). The restore hands each linear layer its state through
//!   its checkpoint ring (sc-24131) as the ring's oldest restorable position, so a verify step's
//!   rollback never reaches below the restored prefix. The provider snapshots at the end of the
//!   rendered conversation before its generation prompt; when the request ran the MTP head its
//!   state at the boundary rides along ([`MtpBoundary`]).
//!
//! Reuse is exact: the restored state is what a prefill of those tokens computed, attended over by
//! the same kernels. [`prefill_restored`] is the seam the provider's engine routes and the tests
//! drive; [`generate_cached`] is the older reference-loop entry on the same cache.

use std::sync::Arc;
use std::time::{Duration, Instant};

use candle_core::{Device, Tensor};

use core_llm::{
    CheckpointTelemetry, PlannedAdmission, PlannedBoundary, PrefixAdmission, PrefixKind,
    PrefixPlannedContext, PrefixReuse, PrefixStore, PREFIX_CANCELLED_NOT_STORED,
    PREFIX_PROTECTED_CAP_DEMOTED, PREFIX_PROTECTED_PRESERVED,
};

use crate::decode::cancel::CancelFlag;
use crate::decode::proposers::MtpBoundary;
use crate::decode::step::{StepModel, StepRequest};
use crate::decode::stream::{decode_loop, GenerationConfig, GenerationOutput, StreamEvent};
use crate::error::{Error, Result};
use crate::models::{
    BlockDraftIdentity, BlockDraftPrefixSnapshot, CausalLm, Qwen35Cache, Qwen35PrefixState,
};
use crate::primitives::decode_cache::{tensor_bytes, DecodeCache};
use crate::primitives::input_ids;
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache, SEQ_AXIS};
use crate::primitives::lasting::{lasting_copy, LastingMemory};
use crate::primitives::sampler::SplitMix64;
use crate::primitives::StepKvCache;

pub use core_llm::PrefixStats;

/// One stored prefix's Candle state (copies, never views of a live cache).
#[derive(Clone, Debug)]
pub enum PrefixEntry {
    /// A softmax decoder's per-layer KV `[1, heads, len, dim]` (`None` for a layer that caches
    /// nothing), plus an optional co-cached block-draft KV snapshot. Packed and windowed KV
    /// require the complete entry, even before the first eviction.
    Kv {
        /// Per-layer cached `(k, v)` tensors, or the exact (codes, metadata)
        /// pair for a packed Glimmer global layer.
        layers: Vec<Option<(Tensor, Tensor)>>,
        /// Absolute end for windowed layouts. Once every layer has evicted
        /// rows, even the longest retained tensor is only a suffix.
        window_end: Option<usize>,
        /// Compact block-draft KV snapshot aligned to this prefix entry (when captured).
        block_draft: Option<Box<BlockDraftPrefixSnapshot>>,
    },
    /// The Qwen3.5/3.6 hybrid's whole cache at a prefill boundary, plus the MTP head's and/or
    /// block draft's state there when captured by the storing request.
    Hybrid {
        /// Attention KV and every linear layer's recurrent state.
        state: Qwen35PrefixState,
        /// The MTP head at the same boundary.
        mtp: Option<MtpBoundary>,
        /// Compact 5-layer block-draft KV snapshot at the same boundary (boxed so `Hybrid` matches
        /// `Kv`'s inline variant size).
        block_draft: Option<Box<BlockDraftPrefixSnapshot>>,
    },
}

impl PrefixEntry {
    /// Positions the stored state covers.
    fn positions(&self) -> usize {
        match self {
            PrefixEntry::Kv {
                window_end: Some(end),
                ..
            } => *end,
            PrefixEntry::Kv { layers, .. } => layers
                .iter()
                .flatten()
                .map(|(k, _)| k.dims()[SEQ_AXIS])
                .max()
                .unwrap_or(0),
            PrefixEntry::Hybrid { state, .. } => state.len(),
        }
    }

    /// Bytes the stored tensors occupy (including any co-cached MTP / block-draft snapshots).
    fn bytes(&self) -> u64 {
        match self {
            PrefixEntry::Kv {
                layers,
                block_draft,
                ..
            } => layers
                .iter()
                .flatten()
                .fold(0u64, |acc, (k, v)| {
                    acc.saturating_add(tensor_bytes(k) as u64)
                        .saturating_add(tensor_bytes(v) as u64)
                })
                .saturating_add(
                    block_draft
                        .as_deref()
                        .map_or(0, BlockDraftPrefixSnapshot::bytes),
                ),
            PrefixEntry::Hybrid {
                state,
                mtp,
                block_draft,
            } => (state
                .bytes()
                .saturating_add(mtp.as_ref().map_or(0, MtpBoundary::bytes))
                as u64)
                .saturating_add(
                    block_draft
                        .as_deref()
                        .map_or(0, BlockDraftPrefixSnapshot::bytes),
                ),
        }
    }

    /// The decoder's stored K/V.
    #[cfg(test)]
    pub(crate) fn tensors_for_test(&self) -> impl Iterator<Item = &Tensor> {
        let PrefixEntry::Kv { layers, .. } = self else {
            panic!("expected K/V")
        };
        layers.iter().flatten().flat_map(|(k, v)| [k, v])
    }

    /// The address and the bytes of every tensor of a K/V entry, its draft's included.
    #[cfg(test)]
    fn addresses_for_test(&self) -> Vec<(usize, usize)> {
        let PrefixEntry::Kv {
            layers,
            block_draft,
            ..
        } = self
        else {
            return Vec::new();
        };
        let target = layers.iter().flatten().flat_map(|(k, v)| [k, v]);
        let draft = block_draft
            .iter()
            .flat_map(|d| d.keys.iter().chain(&d.values));
        let of = |t| crate::primitives::kv_cache::storage_address(t).unwrap();
        target
            .chain(draft)
            .map(|t| (of(t), tensor_bytes(t)))
            .collect()
    }

    /// Attach an optional [`BlockDraftPrefixSnapshot`] to a KV or hybrid entry.
    pub fn with_block_draft(self, draft: Option<BlockDraftPrefixSnapshot>) -> Self {
        match self {
            PrefixEntry::Kv {
                layers, window_end, ..
            } => PrefixEntry::Kv {
                layers,
                window_end,
                block_draft: draft.map(Box::new),
            },
            PrefixEntry::Hybrid {
                state,
                mtp,
                block_draft: _,
            } => PrefixEntry::Hybrid {
                state,
                mtp,
                block_draft: draft.map(Box::new),
            },
        }
    }

    /// Drop any co-cached block-draft snapshot (target-only tight-budget fallback).
    pub fn without_block_draft(&self) -> Option<Self> {
        match self {
            PrefixEntry::Kv {
                layers,
                window_end,
                block_draft: Some(_),
            } => Some(PrefixEntry::Kv {
                layers: layers.clone(),
                window_end: *window_end,
                block_draft: None,
            }),
            PrefixEntry::Hybrid {
                state,
                mtp,
                block_draft: Some(_),
            } => Some(PrefixEntry::Hybrid {
                state: state.clone(),
                mtp: mtp.clone(),
                block_draft: None,
            }),
            _ => None,
        }
    }

    /// A tiled Glimmer prefill appends every new tap row to the draft immediately.
    /// It cannot reconstruct missing historical draft rows from a target-only hit.
    fn positions_for(&self, mtp: bool, draft: Option<&BlockDraftIdentity>) -> Option<usize> {
        if !self.serves(mtp) {
            return None;
        }
        let end = self.positions();
        if let Some(id) = draft.filter(|id| id.requires_exact_prefix()) {
            let Self::Kv {
                block_draft: Some(snap),
                ..
            } = self
            else {
                return None;
            };
            if &snap.identity != id || snap.next_position() != end as i32 {
                return None;
            }
        }
        Some(end)
    }

    /// Whether a request can resume from this entry: one running the MTP head needs the head's
    /// state at the boundary too.
    fn serves(&self, mtp: bool) -> bool {
        match self {
            PrefixEntry::Kv { .. } => !mtp,
            PrefixEntry::Hybrid { mtp: head, .. } => !mtp || head.is_some(),
        }
    }
}

/// A decode cache the prefix cache can copy and restore.
pub trait PrefixSnapshot {
    /// How a stored copy may be reused.
    const REUSE: PrefixReuse;
    /// Copy the first `len` positions (the hybrid copies its whole state, or the boundary its last
    /// prefill captured: `len` must be one of those).
    fn snapshot(&self, len: usize) -> Result<PrefixEntry>;
    /// Write the entry's first `len` positions into this **empty** cache.
    fn restore(&mut self, entry: &PrefixEntry, len: usize) -> Result<()>;
    /// Positions held.
    fn positions(&self) -> usize;
}

/// Copy `(k, v)` narrowed to `len` positions into compact storage of exactly that size: never a
/// view of the live buffer (a later write would reach it), and never a clone of the whole buffer
/// (`Tensor::copy` keeps the view's layout over a copy of all of its storage, so an entry would
/// hold the cache's full capacity while charged for `len` positions).
fn copy_kv(k: &Tensor, v: &Tensor, len: usize) -> Result<(Tensor, Tensor)> {
    Ok((
        k.narrow(SEQ_AXIS, 0, len)?.force_contiguous()?,
        v.narrow(SEQ_AXIS, 0, len)?.force_contiguous()?,
    ))
}

/// Pick a captured block-draft snapshot aligned to `len` (`PrefixReuse::AnyPrefix` KV entries):
/// exact `next_position() == len`, sliced `[0..len]` from a complete snapshot (`rows == next >= len`),
/// or (for conversation entries with `allow_shorter`) the longest snapshot with `next <= len`.
fn draft_snapshot_for_kv(
    captured: &[BlockDraftPrefixSnapshot],
    len: usize,
    allow_shorter: bool,
) -> Result<Option<BlockDraftPrefixSnapshot>> {
    if let Some(exact) = captured.iter().find(|s| s.next_position() == len as i32) {
        return Ok(Some(exact.clone()));
    }
    for snap in captured {
        if snap.next_position() > len as i32 {
            if let Some(sliced) = snap.slice_to(len)? {
                return Ok(Some(sliced));
            }
        }
    }
    if allow_shorter {
        return Ok(captured
            .iter()
            .filter(|s| s.next_position() > 0 && (s.next_position() as usize) <= len)
            .max_by_key(|s| s.next_position())
            .cloned());
    }
    Ok(None)
}

/// Write a [`PrefixEntry::Kv`]'s first `len` positions into an empty softmax cache.
fn restore_kv(cache: &mut dyn KvCache, entry: &PrefixEntry, len: usize) -> Result<()> {
    let PrefixEntry::Kv {
        layers, window_end, ..
    } = entry
    else {
        return Err(Error::Msg(
            "prefix cache: a hybrid entry cannot seed a softmax KV cache".into(),
        ));
    };
    if cache.offset() != 0 {
        return Err(Error::Msg(format!(
            "prefix cache: a prefix restores into an empty cache, not one at {}",
            cache.offset()
        )));
    }
    if let Some(target) = cache
        .as_any_mut()
        .downcast_mut::<StepKvCache>()
        .filter(|c| c.glimmer_packed_tier().is_some())
    {
        target.check_glimmer_prefix(layers, len)?;
    } else if layers
        .iter()
        .flatten()
        .any(|(k, v)| StepKvCache::packed_glimmer_slot(k, v))
    {
        return Err(Error::Msg(
            "cannot restore packed Glimmer KV to a dense cache".into(),
        ));
    }
    if window_end.is_some_and(|end| end != len) {
        return Err(Error::Msg(
            "windowed KV restores only its exact boundary".into(),
        ));
    }
    let end = entry.positions();
    for (k, _) in layers.iter().flatten() {
        let rows = k.dim(SEQ_AXIS)?;
        if rows > end || (rows < end && len != end) {
            return Err(Error::Msg(
                "windowed KV restores only its exact boundary".into(),
            ));
        }
    }
    for (layer, kv) in layers.iter().enumerate() {
        if let Some((k, v)) = kv {
            let first = end - k.dims()[SEQ_AXIS];
            let (k, v) = if end == len {
                (k.clone(), v.clone())
            } else {
                (
                    k.narrow(SEQ_AXIS, 0, len)?.contiguous()?,
                    v.narrow(SEQ_AXIS, 0, len)?.contiguous()?,
                )
            };
            cache.restore_layer(layer, first, &k, &v)?;
        }
    }
    Ok(())
}

/// The parts of [`PrefixSnapshot::snapshot`], for a prefill whose layers do not reach `len`
/// together.
impl StepKvCache {
    /// A copy of the first `len` positions of `layer`.
    pub(crate) fn snapshot_layer(
        &self,
        layer: usize,
        len: usize,
    ) -> Result<Option<(Tensor, Tensor)>> {
        self.layer_kv(layer)?
            .map(|(k, v)| copy_kv(&k, &v, len.min(k.dims()[SEQ_AXIS])))
            .transpose()
    }

    /// A snapshot of the whole cache, which holds `len` positions, in its [`Self::lasting`] memory if
    /// there is some.
    pub(crate) fn lasting_snapshot(&self, len: usize) -> Result<PrefixEntry> {
        let Some(lasting) = self.lasting() else {
            return self.snapshot(len);
        };
        let copy = |layer| {
            let rows = self.snapshot_layer(layer, len)?;
            let copy = |(k, v): (Tensor, Tensor)| -> Result<_> {
                Ok((lasting_copy(lasting, &k)?, lasting_copy(lasting, &v)?))
            };
            rows.map(copy).transpose()
        };
        let layers = (0..KvCache::num_layers(self)).map(copy);
        Ok(self.snapshot_of(layers.collect::<Result<_>>()?, len))
    }

    /// The snapshot at `len` from a copy of every layer.
    pub(crate) fn snapshot_of(
        &self,
        layers: Vec<Option<(Tensor, Tensor)>>,
        len: usize,
    ) -> PrefixEntry {
        PrefixEntry::Kv {
            layers,
            window_end: self.block().map(|_| len),
            block_draft: None,
        }
    }
}

impl PrefixSnapshot for StepKvCache {
    const REUSE: PrefixReuse = PrefixReuse::AnyPrefix;

    fn snapshot(&self, len: usize) -> Result<PrefixEntry> {
        let window_end = self.block().map(|_| self.positions());
        if window_end.is_some_and(|end| len != end) {
            return Err(Error::Msg(
                "windowed KV snapshots only its exact boundary".into(),
            ));
        }
        let layers = (0..KvCache::num_layers(self))
            .map(|layer| self.snapshot_layer(layer, len))
            .collect::<Result<_>>()?;
        Ok(self.snapshot_of(layers, len))
    }

    fn restore(&mut self, entry: &PrefixEntry, len: usize) -> Result<()> {
        restore_kv(self, entry, len)
    }

    fn positions(&self) -> usize {
        DecodeCache::len(self).max(0) as usize
    }
}

impl PrefixSnapshot for ContiguousKvCache {
    const REUSE: PrefixReuse = PrefixReuse::AnyPrefix;

    fn snapshot(&self, len: usize) -> Result<PrefixEntry> {
        let window_end = self.block().map(|_| self.positions());
        if window_end.is_some_and(|end| len != end) {
            return Err(Error::Msg(
                "windowed KV snapshots only its exact boundary".into(),
            ));
        }
        (0..self.num_layers())
            .map(|layer| {
                self.peek(layer)
                    .map(|(k, v)| copy_kv(k, v, len.min(k.dims()[SEQ_AXIS])))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()
            .map(|layers| PrefixEntry::Kv {
                layers,
                window_end,
                block_draft: None,
            })
    }

    fn restore(&mut self, entry: &PrefixEntry, len: usize) -> Result<()> {
        restore_kv(self, entry, len)
    }

    fn positions(&self) -> usize {
        self.offset().max(0) as usize
    }
}

impl PrefixSnapshot for Qwen35Cache {
    const REUSE: PrefixReuse = PrefixReuse::WholeEntry;

    /// The cache at its length, or at a boundary its last prefill captured
    /// ([`StepRequest::snapshot_at`]): a recurrent state exists only where it was taken.
    fn snapshot(&self, len: usize) -> Result<PrefixEntry> {
        Ok(PrefixEntry::Hybrid {
            state: self.prefix_snapshot_at(len)?,
            mtp: None,
            block_draft: None,
        })
    }

    fn restore(&mut self, entry: &PrefixEntry, len: usize) -> Result<()> {
        match entry {
            PrefixEntry::Hybrid { state, .. } if state.len() == len => self.restore_prefix(state),
            PrefixEntry::Hybrid { state, .. } => Err(Error::Msg(format!(
                "prefix cache: a recurrent state holds exactly {} positions, not {len}",
                state.len()
            ))),
            PrefixEntry::Kv { .. } => Err(Error::Msg(
                "prefix cache: a softmax KV entry cannot seed the hybrid cache".into(),
            )),
        }
    }

    fn positions(&self) -> usize {
        self.offset().max(0) as usize
    }
}

/// What a restore put into the cache: the prompt positions it holds and, for an MTP / block-draft
/// request, any compatible proposer state at the same boundary.
#[derive(Debug)]
pub struct Restored {
    /// Leading prompt positions restored.
    pub reused: usize,
    /// The MTP head's state at `reused` (only when the lookup asked for it).
    pub mtp: Option<MtpBoundary>,
    /// Compact 5-layer block-draft KV snapshot at `reused` (when matching `BlockDraftIdentity`).
    pub block_draft: Option<BlockDraftPrefixSnapshot>,
    /// Semantic kind of the matched checkpoint.
    pub kind: PrefixKind,
    /// Whether the matched entry is protected against unprotected eviction.
    pub protected: bool,
}

/// Outcome of a diagnostic prefix lookup + state restore (SW-F356).
#[derive(Debug)]
pub struct PrefixRestoreOutcome {
    /// Restored prefix metadata, or `None` on a miss.
    pub restored: Option<Restored>,
    /// `true` when a longer stored entry could have matched except its proposer state was incompatible.
    pub proposer_skipped_longer: bool,
    /// Wall duration spent looking up and restoring the state into the cache.
    pub restore_time: Duration,
}

pub use core_llm::prefix::PrefixStoreOutcome;

/// A bounded, value-aware cross-turn prefix cache for one loaded model (see the module
/// docs). Resident bytes never exceed the budget; a request short of memory evicts entries first
/// ([`admit`](Self::admit)).
pub struct PrefixCache {
    store: PrefixStore<PrefixEntry>,
    /// The pool of the entries of a Glimmer decoder, from its first one on.
    lasting: Option<Arc<dyn LastingMemory>>,
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        if self.resident_bytes() > 0 {
            self.store.clear();
        }
    }
}

impl PrefixCache {
    /// A cache holding at most `budget_bytes` of stored state (`0` stores nothing).
    pub fn with_budget(budget_bytes: u64) -> Self {
        Self::with_budget_and_adapter(budget_bytes, None)
    }

    /// A cache holding at most `budget_bytes` of stored state scoped by `active_adapter`
    /// (`None` for unadapted base weights, `Some(adapter_digest)` for an adapted load).
    pub fn with_budget_and_adapter(budget_bytes: u64, active_adapter: Option<&str>) -> Self {
        Self {
            store: PrefixStore::new(budget_bytes)
                .with_active_adapter(active_adapter.map(ToString::to_string)),
            lasting: None,
        }
    }

    /// The memory in which a Glimmer request on `device` makes its snapshots. `None` off CUDA and
    /// when the driver refuses the pool.
    pub(crate) fn lasting(&mut self, device: &Device) -> Option<Arc<dyn LastingMemory>> {
        #[cfg(feature = "cuda")]
        if self.lasting.is_none() {
            let pool = candle_quant_kernels::cuda_mempool::LastingPool::open(device);
            self.lasting = pool.map(|pool| Arc::new(pool) as _);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = device;
        self.lasting.clone()
    }

    /// Give the memory of evicted entries back to the device, and return what the pool of the others
    /// holds. Its blocks are larger than their tensors, and what is idle in it serves only later
    /// entries.
    pub(crate) fn release_evicted(&self) -> u64 {
        self.lasting.as_ref().map_or(0, |lasting| lasting.release())
    }

    /// Active adapter isolation key (`None` for unadapted base weights).
    pub fn active_adapter(&self) -> Option<&str> {
        self.store.active_adapter()
    }

    /// Update the active adapter isolation key without discarding entries held for other keys.
    pub fn set_active_adapter(&mut self, adapter_key: Option<&str>) {
        self.store
            .set_active_adapter(adapter_key.map(ToString::to_string));
    }

    /// Cumulative reuse accounting since construction.
    pub fn stats(&self) -> PrefixStats {
        self.store.stats()
    }

    /// Entries held.
    pub fn len(&self) -> usize {
        self.store.len()
    }

    /// Whether nothing is held.
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// The byte budget.
    pub fn budget_bytes(&self) -> u64 {
        self.store.budget_bytes()
    }

    /// Bytes held, always `<= budget_bytes`.
    pub fn resident_bytes(&self) -> u64 {
        self.store.resident_bytes()
    }

    /// Bytes currently held in protected entries (`Document` / `SharedRoot`).
    pub fn protected_bytes(&self) -> u64 {
        self.store.protected_bytes()
    }

    /// Drop every cached prefix entry.
    pub fn clear(&mut self) {
        self.store.clear();
        self.release_evicted();
    }

    /// Whether an entry with exact token key `tokens` is currently held for the active adapter.
    pub fn contains_exact(&self, tokens: &[i32]) -> bool {
        self.store.contains_exact(tokens)
    }

    /// Adapter-isolated [`contains_exact`](Self::contains_exact).
    pub fn contains_exact_for_adapter(&self, adapter_key: Option<&str>, tokens: &[i32]) -> bool {
        self.store.contains_exact_for_adapter(adapter_key, tokens)
    }

    /// Read-only inspection returning the index and reused token count of the best matching
    /// entry right now without updating lookup statistics or recency (SW-F356).
    pub fn peek_match(&self, prompt: &[i32], mtp: bool) -> Option<(usize, usize)> {
        self.store
            .peek_match(prompt, |e| e.serves(mtp).then(|| e.positions()))
    }

    /// Adapter-isolated [`peek_match`](Self::peek_match).
    pub fn peek_match_for_adapter(
        &self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        mtp: bool,
    ) -> Option<(usize, usize)> {
        self.peek_for_draft(adapter_key, prompt, mtp, None)
    }

    pub(crate) fn peek_for_draft(
        &self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        mtp: bool,
        draft: Option<&BlockDraftIdentity>,
    ) -> Option<(usize, usize)> {
        self.store
            .peek_match_for_adapter(adapter_key, prompt, |e| e.positions_for(mtp, draft))
    }

    /// Read-only inspection returning how many leading prompt tokens would be reused right now
    /// without updating lookup statistics or recency (SW-F356).
    pub fn peek_reused(&self, prompt: &[i32], mtp: bool) -> usize {
        self.store
            .peek_reused(prompt, |e| e.serves(mtp).then(|| e.positions()))
    }

    /// Adapter-isolated [`peek_reused`](Self::peek_reused).
    pub fn peek_reused_for_adapter(
        &self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        mtp: bool,
    ) -> usize {
        self.store
            .peek_reused_for_adapter(adapter_key, prompt, |e| {
                e.serves(mtp).then(|| e.positions())
            })
    }

    /// Promote an existing exact entry `tokens` to protected `kind` in-place when permitted.
    pub fn promote_protected(&mut self, tokens: &[i32], kind: PrefixKind) -> bool {
        self.store.promote_protected(tokens, kind)
    }

    /// Adapter-isolated [`promote_protected`](Self::promote_protected).
    pub fn promote_protected_for_adapter(
        &mut self,
        adapter_key: Option<&str>,
        tokens: &[i32],
        kind: PrefixKind,
    ) -> bool {
        self.store
            .promote_protected_for_adapter(adapter_key, tokens, kind)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn promote_protected_counting_evictions(
        &mut self,
        tokens: &[i32],
        kind: PrefixKind,
        evicted_entries: &mut u32,
    ) -> bool {
        self.store
            .promote_protected_counting_evictions(tokens, kind, evicted_entries)
    }

    pub(crate) fn promote_protected_counting_evictions_for_adapter(
        &mut self,
        adapter_key: Option<&str>,
        tokens: &[i32],
        kind: PrefixKind,
        evicted_entries: &mut u32,
    ) -> bool {
        self.store.promote_protected_counting_evictions_for_adapter(
            adapter_key,
            tokens,
            kind,
            evicted_entries,
        )
    }

    /// The held entries' token keys, least-recently-used first.
    pub fn keys(&self) -> Vec<Vec<i32>> {
        self.store.keys().into_iter().map(<[i32]>::to_vec).collect()
    }

    /// Evict least-recently-used entries so a request needing `required` bytes fits when
    /// `available` are free; returns the availability to admit against (see
    /// [`PrefixStore::reclaim_for`]).
    pub fn reclaim_for(&mut self, required: u64, available: u64) -> u64 {
        self.store.reclaim_for(required, available)
    }

    /// Request admission with the cache (E7): evict so the request and the snapshot it would
    /// leave behind (`snapshot_bytes`, an upper bound) fit, or run it without keeping one (see
    /// [`PrefixStore::admit`]).
    pub fn admit(&mut self, required: u64, snapshot_bytes: u64, available: u64) -> PrefixAdmission {
        self.store.admit(required, snapshot_bytes, available)
    }

    /// Admit planned boundary snapshots `(boundary, snapshot_bytes)` with graceful priority-based
    /// trimming under tight budget or device memory headroom (SW-F356).
    pub fn admit_planned(
        &mut self,
        required: u64,
        planned: &[(PlannedBoundary, u64)],
        available: u64,
    ) -> PlannedAdmission {
        self.admit_planned_for(
            required,
            planned,
            available,
            PrefixPlannedContext::default(),
        )
    }

    /// Context-aware [`admit_planned`](Self::admit_planned) pinning the matched hit entry and
    /// accounting for `promote_reused` and `AnyPrefix` `Conversation` supersession.
    pub fn admit_planned_for(
        &mut self,
        required: u64,
        planned: &[(PlannedBoundary, u64)],
        available: u64,
        ctx: PrefixPlannedContext<'_>,
    ) -> PlannedAdmission {
        self.store
            .admit_planned_with(required, planned, available, ctx)
    }

    /// Restore the longest prefix of `prompt` this cache can serve into the **empty** `cache`,
    /// reporting semantic kind, proposer-compatibility skip diagnostics, and restore duration
    /// (SW-F356).
    pub fn restore_with_diagnostic<C: PrefixSnapshot>(
        &mut self,
        cache: &mut C,
        prompt: &[i32],
        mtp: bool,
    ) -> Result<PrefixRestoreOutcome> {
        self.restore_with_diagnostic_with_draft(cache, prompt, mtp, None)
    }

    /// Restore with optional [`BlockDraftIdentity`] matching for co-cached 5-layer draft KV.
    pub fn restore_with_diagnostic_with_draft<C: PrefixSnapshot>(
        &mut self,
        cache: &mut C,
        prompt: &[i32],
        mtp: bool,
        block_draft_id: Option<&BlockDraftIdentity>,
    ) -> Result<PrefixRestoreOutcome> {
        let adapter_key = self.active_adapter().map(str::to_string);
        self.restore_with_diagnostic_for_adapter_with_draft(
            adapter_key.as_deref(),
            cache,
            prompt,
            mtp,
            block_draft_id,
        )
    }

    /// Adapter-isolated [`restore_with_diagnostic`](Self::restore_with_diagnostic): only cached
    /// entries tagged with `adapter_key` (`None` for base, `Some(adapter_digest)` for adapted) are
    /// eligible to match or seed `cache`.
    pub fn restore_with_diagnostic_for_adapter<C: PrefixSnapshot>(
        &mut self,
        adapter_key: Option<&str>,
        cache: &mut C,
        prompt: &[i32],
        mtp: bool,
    ) -> Result<PrefixRestoreOutcome> {
        self.restore_with_diagnostic_for_adapter_with_draft(adapter_key, cache, prompt, mtp, None)
    }

    /// Adapter-isolated [`restore_with_diagnostic_with_draft`](Self::restore_with_diagnostic_with_draft).
    pub fn restore_with_diagnostic_for_adapter_with_draft<C: PrefixSnapshot>(
        &mut self,
        adapter_key: Option<&str>,
        cache: &mut C,
        prompt: &[i32],
        mtp: bool,
        block_draft_id: Option<&BlockDraftIdentity>,
    ) -> Result<PrefixRestoreOutcome> {
        let started = Instant::now();
        let lookup =
            self.store
                .lookup_with_proposer_diagnostic_for_adapter(adapter_key, prompt, |e| {
                    e.positions_for(mtp, block_draft_id)
                });
        let proposer_skipped_longer = lookup.proposer_skipped_longer;
        let Some(hit) = lookup.hit else {
            return Ok(PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer,
                restore_time: started.elapsed(),
            });
        };
        let reused = hit.reused;
        let kind = hit.kind;
        let protected = hit.protected;
        cache.restore(hit.state, reused)?;
        let mtp = match hit.state {
            PrefixEntry::Hybrid {
                mtp: Some(head), ..
            } if mtp => Some(head.clone()),
            _ => None,
        };
        let block_draft = match (hit.state, block_draft_id) {
            (
                PrefixEntry::Hybrid {
                    block_draft: Some(snap),
                    ..
                },
                Some(expected_id),
            ) if snap.identity == *expected_id && snap.next_position() == reused as i32 => {
                Some((**snap).clone())
            }
            (
                PrefixEntry::Kv {
                    block_draft: Some(snap),
                    ..
                },
                Some(expected_id),
            ) if snap.identity == *expected_id => snap.slice_to(reused)?,
            _ => None,
        };
        Ok(PrefixRestoreOutcome {
            restored: Some(Restored {
                reused,
                mtp,
                block_draft,
                kind,
                protected,
            }),
            proposer_skipped_longer,
            restore_time: started.elapsed(),
        })
    }

    /// Restore the longest prefix of `prompt` this cache can serve into the **empty** `cache`, or
    /// `None` (a miss; the cache is untouched). `mtp`: the request runs the MTP head, so only
    /// entries carrying its state qualify. The reuse is clamped to the positions the stored state
    /// really holds — defence in depth against an entry whose key over-states it (the
    /// budget-finish off-by-one of sc-12455) — and the stats count what was granted.
    pub fn restore_into<C: PrefixSnapshot>(
        &mut self,
        cache: &mut C,
        prompt: &[i32],
        mtp: bool,
    ) -> Result<Option<Restored>> {
        Ok(self.restore_with_diagnostic(cache, prompt, mtp)?.restored)
    }

    /// Keep a request's state for later requests. A [`PrefixReuse::AnyPrefix`] cache is copied
    /// after the run, keyed by the tokens it holds — `prompt + generated`, cut to the cache length
    /// (a budget or host-stop finish never feeds the last generated token, sc-12455); a
    /// [`PrefixReuse::WholeEntry`] cache keeps only the boundary snapshot its prefill took, with
    /// the MTP head's state there when the request captured one. An entry larger than the budget
    /// is not kept. An error is a failed copy; nothing is stored then.
    pub fn store<C: PrefixSnapshot>(
        &mut self,
        prompt: &[i32],
        generated: &[i32],
        cache: &C,
        boundary: Option<Boundary>,
        mtp: Option<MtpBoundary>,
    ) -> Result<()> {
        let adapter_key = self.active_adapter().map(str::to_string);
        self.store_for_adapter_with_draft(
            adapter_key.as_deref(),
            prompt,
            generated,
            cache,
            boundary,
            mtp,
            None,
        )
    }

    /// Adapter-isolated [`store`](Self::store) carrying an optional co-cached
    /// [`BlockDraftPrefixSnapshot`].
    #[allow(clippy::too_many_arguments)]
    pub fn store_for_adapter_with_draft<C: PrefixSnapshot>(
        &mut self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        generated: &[i32],
        cache: &C,
        boundary: Option<Boundary>,
        mtp: Option<MtpBoundary>,
        block_draft: Option<BlockDraftPrefixSnapshot>,
    ) -> Result<()> {
        match C::REUSE {
            PrefixReuse::AnyPrefix => {
                let mut tokens = prompt.to_vec();
                tokens.extend_from_slice(generated);
                tokens.truncate(cache.positions());
                if !tokens.is_empty() {
                    let entry = cache.snapshot(tokens.len())?;
                    let _ = self.insert_entry_for_adapter(
                        adapter_key,
                        tokens,
                        entry,
                        PrefixKind::Conversation,
                        false,
                    );
                }
            }
            PrefixReuse::WholeEntry => {
                if let Some(Boundary {
                    len,
                    entry,
                    kind,
                    protected,
                }) = boundary
                {
                    let mtp = mtp.filter(|m| m.len() == len);
                    let draft = block_draft.filter(|d| d.next_position() == len as i32);
                    let entry = match entry {
                        PrefixEntry::Hybrid { state, .. } => PrefixEntry::Hybrid {
                            state,
                            mtp,
                            block_draft: draft.map(Box::new),
                        },
                        kv => kv,
                    };
                    let _ = self.insert_entry_respecting_tight_budget_for_adapter(
                        adapter_key,
                        prompt[..len].to_vec(),
                        entry,
                        kind,
                        protected,
                    );
                }
            }
        }
        Ok(())
    }

    /// Store checkpoints from a completed request respecting cancellation safety, multi-boundary
    /// captures, protected promotion, and protected-cap fallbacks (SW-F356).
    #[allow(clippy::too_many_arguments)]
    pub fn store_checkpoints<C: PrefixSnapshot>(
        &mut self,
        prompt: &[i32],
        generated: &[i32],
        finish_reason: crate::decode::FinishReason,
        cache: &C,
        planned: &[PlannedBoundary],
        boundaries: Vec<Boundary>,
        mtp_captured: &[MtpBoundary],
        promote_reused: Option<PlannedBoundary>,
    ) -> Result<PrefixStoreOutcome> {
        let adapter_key = self.active_adapter().map(str::to_string);
        self.store_checkpoints_for_adapter(
            adapter_key.as_deref(),
            prompt,
            generated,
            finish_reason,
            cache,
            planned,
            boundaries,
            mtp_captured,
            promote_reused,
        )
    }

    /// Adapter-isolated [`store_checkpoints`](Self::store_checkpoints): tags every inserted entry
    /// and promoted checkpoint with `adapter_key` (`None` for base, `Some(adapter_digest)` for an
    /// adapted load).
    #[allow(clippy::too_many_arguments)]
    pub fn store_checkpoints_for_adapter<C: PrefixSnapshot>(
        &mut self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        generated: &[i32],
        finish_reason: crate::decode::FinishReason,
        cache: &C,
        planned: &[PlannedBoundary],
        boundaries: Vec<Boundary>,
        mtp_captured: &[MtpBoundary],
        promote_reused: Option<PlannedBoundary>,
    ) -> Result<PrefixStoreOutcome> {
        self.store_checkpoints_for_adapter_with_draft(
            adapter_key,
            prompt,
            generated,
            finish_reason,
            cache,
            planned,
            boundaries,
            mtp_captured,
            &[],
            promote_reused,
        )
    }

    /// Adapter-isolated checkpoint store supporting co-cached 5-layer [`BlockDraftPrefixSnapshot`]s.
    #[allow(clippy::too_many_arguments)]
    pub fn store_checkpoints_for_adapter_with_draft<C: PrefixSnapshot>(
        &mut self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        generated: &[i32],
        finish_reason: crate::decode::FinishReason,
        cache: &C,
        planned: &[PlannedBoundary],
        boundaries: Vec<Boundary>,
        mtp_captured: &[MtpBoundary],
        draft_captured: &[BlockDraftPrefixSnapshot],
        promote_reused: Option<PlannedBoundary>,
    ) -> Result<PrefixStoreOutcome> {
        if finish_reason == crate::decode::FinishReason::Cancelled {
            return Ok(PrefixStoreOutcome {
                fallbacks: vec![PREFIX_CANCELLED_NOT_STORED.to_string()],
                ..PrefixStoreOutcome::default()
            });
        }
        let started = Instant::now();
        let mut outcome = PrefixStoreOutcome::default();
        let mut promoted = false;
        match C::REUSE {
            PrefixReuse::AnyPrefix => {
                let mut protected_planned: Vec<PlannedBoundary> = planned
                    .iter()
                    .copied()
                    .filter(|pb| {
                        pb.protected
                            && pb.position > 0
                            && pb.position <= cache.positions()
                            && pb.position <= prompt.len()
                    })
                    .collect();
                protected_planned.sort_by_key(|pb| (pb.kind.priority(), pb.position));
                for pb in protected_planned {
                    if !promoted {
                        if let Some(promo) = promote_reused {
                            if promo.kind.priority() <= pb.kind.priority() {
                                self.try_promote_reused_for_adapter(
                                    adapter_key,
                                    prompt,
                                    promo,
                                    &mut outcome,
                                );
                                promoted = true;
                            }
                        }
                    }
                    let draft = draft_snapshot_for_kv(draft_captured, pb.position, false)?;
                    let entry = cache.snapshot(pb.position)?.with_block_draft(draft);
                    self.record_checkpoint_entry_for_adapter(
                        adapter_key,
                        prompt[..pb.position].to_vec(),
                        entry,
                        pb.kind,
                        true,
                        &mut outcome,
                    );
                }
                if !promoted {
                    if let Some(promo) = promote_reused {
                        self.try_promote_reused_for_adapter(
                            adapter_key,
                            prompt,
                            promo,
                            &mut outcome,
                        );
                    }
                }
                let store_conversation = planned.is_empty()
                    || planned.iter().any(|b| b.kind == PrefixKind::Conversation);
                if store_conversation {
                    let mut tokens = prompt.to_vec();
                    tokens.extend_from_slice(generated);
                    tokens.truncate(cache.positions());
                    if !tokens.is_empty() {
                        let draft = draft_snapshot_for_kv(draft_captured, tokens.len(), true)?;
                        let entry = cache.snapshot(tokens.len())?.with_block_draft(draft);
                        self.record_checkpoint_entry_for_adapter(
                            adapter_key,
                            tokens,
                            entry,
                            PrefixKind::Conversation,
                            false,
                            &mut outcome,
                        );
                    }
                }
            }
            PrefixReuse::WholeEntry => {
                self.store_extracted_boundaries_for_adapter_with_draft(
                    adapter_key,
                    prompt,
                    boundaries,
                    mtp_captured,
                    draft_captured,
                    promote_reused,
                    &mut outcome,
                );
            }
        }
        outcome.capture_time = started.elapsed();
        Ok(outcome)
    }

    /// Store pre-extracted pure-text boundary snapshots (used for pre-vision multimodal prefix
    /// storage so post-prefix vision tokens never enter the prefix cache).
    #[allow(clippy::too_many_arguments)]
    pub fn store_boundary_snapshots_for_adapter_with_draft(
        &mut self,
        adapter_key: Option<&str>,
        prompt_prefix: &[i32],
        finish_reason: crate::decode::FinishReason,
        boundaries: Vec<Boundary>,
        mtp_captured: &[MtpBoundary],
        draft_captured: &[BlockDraftPrefixSnapshot],
        promote_reused: Option<PlannedBoundary>,
    ) -> PrefixStoreOutcome {
        if finish_reason == crate::decode::FinishReason::Cancelled {
            return PrefixStoreOutcome {
                fallbacks: vec![PREFIX_CANCELLED_NOT_STORED.to_string()],
                ..PrefixStoreOutcome::default()
            };
        }
        let started = Instant::now();
        let mut outcome = PrefixStoreOutcome::default();
        self.store_extracted_boundaries_for_adapter_with_draft(
            adapter_key,
            prompt_prefix,
            boundaries,
            mtp_captured,
            draft_captured,
            promote_reused,
            &mut outcome,
        );
        outcome.capture_time = started.elapsed();
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn store_extracted_boundaries_for_adapter_with_draft(
        &mut self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        boundaries: Vec<Boundary>,
        mtp_captured: &[MtpBoundary],
        draft_captured: &[BlockDraftPrefixSnapshot],
        promote_reused: Option<PlannedBoundary>,
        outcome: &mut PrefixStoreOutcome,
    ) {
        let mut promoted = false;
        let mut protected_bounds = Vec::new();
        let mut unprot_bounds = Vec::new();
        for b in boundaries {
            if b.len > 0 && b.len <= prompt.len() {
                if b.protected {
                    protected_bounds.push(b);
                } else {
                    unprot_bounds.push(b);
                }
            }
        }
        protected_bounds.sort_by_key(|b| (b.kind.priority(), b.len));
        unprot_bounds.sort_by_key(|b| (std::cmp::Reverse(b.kind.priority()), b.len));

        for Boundary {
            len,
            entry,
            kind,
            protected,
        } in protected_bounds
        {
            if !promoted {
                if let Some(promo) = promote_reused {
                    if promo.kind.priority() <= kind.priority() {
                        self.try_promote_reused_for_adapter(adapter_key, prompt, promo, outcome);
                        promoted = true;
                    }
                }
            }
            let entry = entry.with_block_draft(
                draft_captured
                    .iter()
                    .find(|d| d.next_position() == len as i32)
                    .cloned(),
            );
            let entry = match entry {
                PrefixEntry::Hybrid {
                    state, block_draft, ..
                } => PrefixEntry::Hybrid {
                    state,
                    mtp: mtp_captured.iter().find(|m| m.len() == len).cloned(),
                    block_draft,
                },
                kv => kv,
            };
            self.record_checkpoint_entry_for_adapter(
                adapter_key,
                prompt[..len].to_vec(),
                entry,
                kind,
                protected,
                outcome,
            );
        }
        if !promoted {
            if let Some(promo) = promote_reused {
                self.try_promote_reused_for_adapter(adapter_key, prompt, promo, outcome);
            }
        }
        for Boundary {
            len,
            entry,
            kind,
            protected,
        } in unprot_bounds
        {
            let entry = entry.with_block_draft(
                draft_captured
                    .iter()
                    .find(|d| d.next_position() == len as i32)
                    .cloned(),
            );
            let entry = match entry {
                PrefixEntry::Hybrid {
                    state, block_draft, ..
                } => PrefixEntry::Hybrid {
                    state,
                    mtp: mtp_captured.iter().find(|m| m.len() == len).cloned(),
                    block_draft,
                },
                kv => kv,
            };
            self.record_checkpoint_entry_for_adapter(
                adapter_key,
                prompt[..len].to_vec(),
                entry,
                kind,
                protected,
                outcome,
            );
        }
    }

    /// Record a request's store outcome, including evictions committed before a snapshot failed.
    pub(crate) fn record_checkpoint_store(
        &mut self,
        telemetry: &mut CheckpointTelemetry,
        store: impl FnOnce(&mut Self) -> Result<PrefixStoreOutcome>,
    ) -> Result<()> {
        let evicted_before = self.stats().evicted;
        match store(self) {
            Ok(outcome) => {
                telemetry.record_store(outcome);
                Ok(())
            }
            Err(error) => {
                let evicted =
                    u32::try_from(self.stats().evicted - evicted_before).unwrap_or(u32::MAX);
                telemetry.evicted_entries = telemetry.evicted_entries.saturating_add(evicted);
                Err(error)
            }
        }
    }

    fn record_checkpoint_entry_for_adapter(
        &mut self,
        adapter_key: Option<&str>,
        tokens: Vec<i32>,
        entry: PrefixEntry,
        kind: PrefixKind,
        protected: bool,
        outcome: &mut PrefixStoreOutcome,
    ) {
        let (out, stored_bytes) = self.insert_entry_respecting_tight_budget_for_adapter(
            adapter_key,
            tokens,
            entry,
            kind,
            protected,
        );
        if out.stored {
            outcome.checkpoints_captured = outcome.checkpoints_captured.saturating_add(1);
            outcome.captured_bytes = outcome.captured_bytes.saturating_add(stored_bytes);
        }
        if out.evicted > 0 {
            outcome.evicted_entries = outcome.evicted_entries.saturating_add(out.evicted as u32);
        }
        if out.demoted_from_protected
            && !outcome
                .fallbacks
                .iter()
                .any(|f| f == PREFIX_PROTECTED_CAP_DEMOTED)
        {
            outcome
                .fallbacks
                .push(PREFIX_PROTECTED_CAP_DEMOTED.to_string());
        }
        if out.skipped_for_protected
            && !outcome
                .fallbacks
                .iter()
                .any(|f| f == PREFIX_PROTECTED_PRESERVED)
        {
            outcome
                .fallbacks
                .push(PREFIX_PROTECTED_PRESERVED.to_string());
        }
    }

    fn insert_entry_respecting_tight_budget_for_adapter(
        &mut self,
        adapter_key: Option<&str>,
        tokens: Vec<i32>,
        entry: PrefixEntry,
        kind: PrefixKind,
        protected: bool,
    ) -> (core_llm::PrefixInsertOutcome, u64) {
        if let Some(target_only) = entry.without_block_draft() {
            let full_bytes = entry.bytes();
            let fits_full = full_bytes <= self.store.budget_bytes()
                && (!protected
                    || self.store.fits_protected_for_adapter(
                        adapter_key,
                        &tokens,
                        kind,
                        full_bytes,
                    ));
            if fits_full {
                let out = self.insert_entry_for_adapter(
                    adapter_key,
                    tokens.clone(),
                    entry,
                    kind,
                    protected,
                );
                if out.stored {
                    return (out, full_bytes);
                }
            }
            let target_bytes = target_only.bytes();
            let out =
                self.insert_entry_for_adapter(adapter_key, tokens, target_only, kind, protected);
            return (out, if out.stored { target_bytes } else { 0 });
        }
        let bytes = entry.bytes();
        let out = self.insert_entry_for_adapter(adapter_key, tokens, entry, kind, protected);
        (out, if out.stored { bytes } else { 0 })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn try_promote_reused(
        &mut self,
        prompt: &[i32],
        pb: PlannedBoundary,
        outcome: &mut PrefixStoreOutcome,
    ) {
        let adapter_key = self.active_adapter().map(str::to_string);
        self.try_promote_reused_for_adapter(adapter_key.as_deref(), prompt, pb, outcome);
    }

    fn try_promote_reused_for_adapter(
        &mut self,
        adapter_key: Option<&str>,
        prompt: &[i32],
        pb: PlannedBoundary,
        outcome: &mut PrefixStoreOutcome,
    ) {
        if pb.position > 0 && pb.position <= prompt.len() {
            let key = &prompt[..pb.position];
            if !self.promote_protected_counting_evictions_for_adapter(
                adapter_key,
                key,
                pb.kind,
                &mut outcome.evicted_entries,
            ) && self.contains_exact_for_adapter(adapter_key, key)
                && !outcome
                    .fallbacks
                    .iter()
                    .any(|f| f == PREFIX_PROTECTED_CAP_DEMOTED)
            {
                outcome
                    .fallbacks
                    .push(PREFIX_PROTECTED_CAP_DEMOTED.to_string());
            }
        }
    }

    #[cfg(test)]
    fn insert_entry(
        &mut self,
        tokens: Vec<i32>,
        entry: PrefixEntry,
        kind: PrefixKind,
        protected: bool,
    ) -> core_llm::PrefixInsertOutcome {
        let adapter_key = self.active_adapter().map(str::to_string);
        self.insert_entry_for_adapter(adapter_key.as_deref(), tokens, entry, kind, protected)
    }

    fn insert_entry_for_adapter(
        &mut self,
        adapter_key: Option<&str>,
        tokens: Vec<i32>,
        entry: PrefixEntry,
        kind: PrefixKind,
        protected: bool,
    ) -> core_llm::PrefixInsertOutcome {
        let bytes = entry.bytes();
        // Compare retained rows against the absolute end, including when
        // all windows retain equal suffixes. Only dense snapshots derive
        // their end from the longest tensor so a longer key can be clamped.
        let held = entry.positions();
        let reuse = match &entry {
            // Honor the planned prefill boundary even before the first eviction.
            // Slicing a short windowed snapshot would repartition the next forward.
            PrefixEntry::Kv {
                window_end: Some(_),
                ..
            } => PrefixReuse::WholeEntry,
            // The DFlash2 ring can already have wrapped before a local
            // target layer evicts its first row.
            PrefixEntry::Kv {
                block_draft: Some(snap),
                ..
            } if snap.identity.requires_exact_prefix() => PrefixReuse::WholeEntry,
            PrefixEntry::Kv { layers, .. }
                if layers.iter().flatten().any(|(k, v)| {
                    StepKvCache::packed_glimmer_slot(k, v) || k.dims()[SEQ_AXIS] != held
                }) =>
            {
                PrefixReuse::WholeEntry
            }
            PrefixEntry::Kv { .. } => PrefixReuse::AnyPrefix,
            PrefixEntry::Hybrid { .. } => PrefixReuse::WholeEntry,
        };
        #[cfg(test)]
        let mut addresses = None;
        #[cfg(test)]
        crate::glimmer_witness::update(|_| addresses = Some(entry.addresses_for_test()));
        let out = self.store.insert_with_meta_for_adapter(
            adapter_key,
            tokens,
            reuse,
            bytes,
            entry,
            kind,
            protected,
        );
        #[cfg(test)]
        if out.stored {
            crate::glimmer_witness::update(|c| c.stored.extend(addresses));
        }
        out
    }

    #[cfg(test)]
    fn insert(&mut self, tokens: Vec<i32>, entry: PrefixEntry) {
        let _ = self.insert_entry(tokens, entry, PrefixKind::Conversation, false);
    }
}

/// A snapshot a prefill took at a boundary inside the prompt, for [`PrefixCache::store`].
#[derive(Debug)]
pub struct Boundary {
    len: usize,
    entry: PrefixEntry,
    kind: PrefixKind,
    protected: bool,
}

impl Boundary {
    /// Construct a typed boundary snapshot.
    pub fn new(len: usize, entry: PrefixEntry, kind: PrefixKind, protected: bool) -> Self {
        Self {
            len,
            entry,
            kind,
            protected,
        }
    }

    /// The prompt positions the snapshot covers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the snapshot covers no position (never true for a taken snapshot).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Semantic checkpoint kind.
    pub fn kind(&self) -> PrefixKind {
        self.kind
    }

    /// Whether this boundary is protected from unprotected eviction.
    pub fn is_protected(&self) -> bool {
        self.protected
    }

    /// The decoder's stored K/V.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn tensors_for_test(&self) -> impl Iterator<Item = &Tensor> {
        self.entry.tensors_for_test()
    }
}

/// A prompt prefilled on top of a restored prefix.
#[derive(Debug)]
pub struct PrefixPrefill {
    /// Last-position logits, `[1, vocab]`.
    pub logits: Tensor,
    /// The target's hidden rows for the prefilled positions `reused..prompt.len()` (when asked).
    pub hidden: Option<Tensor>,
    /// Leading prompt positions the lookup restored (the prefill starts past them).
    pub reused: usize,
    /// Prompt tokens the prefill fed through the model — `prompt.len() - reused` when the
    /// restored cache was really prefilled on top of; the provider reports
    /// `prefix_hit_tokens = prompt.len() - fed_tokens`, so the report measures the prefill it ran.
    pub fed_tokens: usize,
    /// The MTP head's state at `reused`, for
    /// [`MtpProposer::resume_from`](super::MtpProposer::resume_from).
    pub mtp: Option<MtpBoundary>,
    /// Co-cached 5-layer block-draft snapshot at `reused` when compatible.
    pub block_draft: Option<BlockDraftPrefixSnapshot>,
    /// The primary snapshot at the requested boundary, for [`PrefixCache::store`].
    pub boundary: Option<Boundary>,
    /// All boundary snapshots captured during this prefill (SW-F356).
    pub boundaries: Vec<Boundary>,
    /// Semantic kind of the restored prefix entry, if any.
    pub matched_kind: Option<PrefixKind>,
    /// `true` when a longer cached prefix existed with incompatible proposer state.
    pub proposer_skipped_longer: bool,
    /// Duration spent restoring prefix state before prefill.
    pub restore_time: Duration,
    /// Duration spent extracting boundary snapshots during prefill.
    pub capture_time: Duration,
}

/// Prefill `prompt` through `model` into `cache`, which holds the `restored` prefix (or is empty
/// on a miss): only `prompt[reused..]` runs, in **one** forward. `boundary` is a prompt length to
/// snapshot at — honoured for a [`PrefixReuse::WholeEntry`] cache when it falls strictly inside
/// the prefilled span, by capturing the state there inside the forward
/// ([`StepRequest::snapshot_at`], sc-24446; a softmax cache is copied after the run instead).
/// `want_hidden` returns the target's hidden rows for the prefilled positions (the MTP warm-up).
/// The cancel flag is checked before and after the forward; a cancelled prefill returns
/// [`Error::Canceled`] and snapshots nothing.
pub fn prefill_restored<M>(
    model: &M,
    cache: &mut M::Cache,
    restored: Option<Restored>,
    prompt: &[i32],
    boundary: Option<usize>,
    want_hidden: bool,
    cancel: &CancelFlag,
) -> Result<PrefixPrefill>
where
    M: StepModel + ?Sized,
    M::Cache: PrefixSnapshot,
{
    let outcome = PrefixRestoreOutcome {
        restored,
        proposer_skipped_longer: false,
        restore_time: Duration::ZERO,
    };
    let planned: Vec<PlannedBoundary> = boundary
        .into_iter()
        .map(|position| PlannedBoundary {
            position,
            kind: PrefixKind::Conversation,
            protected: false,
        })
        .collect();
    prefill_restored_with_plan(model, cache, outcome, prompt, &planned, want_hidden, cancel)
}

/// Prefill `prompt` through `model` into `cache` on top of `restore_outcome`, capturing every
/// valid planned boundary in `planned` for `WholeEntry` caches (SW-F356).
pub fn prefill_restored_with_plan<M>(
    model: &M,
    cache: &mut M::Cache,
    restore_outcome: PrefixRestoreOutcome,
    prompt: &[i32],
    planned: &[PlannedBoundary],
    want_hidden: bool,
    cancel: &CancelFlag,
) -> Result<PrefixPrefill>
where
    M: StepModel + ?Sized,
    M::Cache: PrefixSnapshot,
{
    let restore_time = restore_outcome.restore_time;
    let proposer_skipped_longer = restore_outcome.proposer_skipped_longer;
    let (reused, mtp, block_draft, matched_kind) = match restore_outcome.restored {
        Some(r) => (r.reused, r.mtp, r.block_draft, Some(r.kind)),
        None => (0, None, None, None),
    };
    if reused >= prompt.len() {
        return Err(Error::Msg(format!(
            "prefill_restored: {reused} restored positions leave nothing of a {}-token prompt \
             to prefill",
            prompt.len()
        )));
    }
    let splits: Vec<PlannedBoundary> =
        if <M::Cache as PrefixSnapshot>::REUSE == PrefixReuse::WholeEntry {
            planned
                .iter()
                .copied()
                .filter(|b| b.position > reused && b.position < prompt.len())
                .collect()
        } else {
            Vec::new()
        };
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let mut request = StepRequest::last(&prompt[reused..])
        .with_hidden(want_hidden)
        .as_prefill();
    if !splits.is_empty() {
        let relative: Vec<usize> = splits.iter().map(|b| b.position - reused).collect();
        request = request.with_snapshot_points(relative);
    }
    core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
    let out = model.forward_step(cache, request)?;
    if cancel.is_cancelled() {
        // Cancelled while the forward ran: no snapshot of a prefill the request abandons.
        return Err(Error::Canceled);
    }
    // Extract boundary snapshots; an uncapturable boundary costs only the cache entry.
    let cap_started = Instant::now();
    let boundaries: Vec<Boundary> = splits
        .into_iter()
        .filter_map(|b| {
            cache
                .snapshot(b.position)
                .ok()
                .map(|entry| Boundary::new(b.position, entry, b.kind, b.protected))
        })
        .collect();
    let capture_time = if boundaries.is_empty() {
        Duration::ZERO
    } else {
        cap_started.elapsed()
    };
    let primary_pos = boundaries
        .iter()
        .position(|b| b.kind == PrefixKind::Conversation)
        .or_else(|| boundaries.len().checked_sub(1));
    let boundary = primary_pos.map(|idx| {
        let b = &boundaries[idx];
        Boundary::new(b.len, b.entry.clone(), b.kind, b.protected)
    });
    Ok(PrefixPrefill {
        logits: out.logits,
        hidden: out.hidden,
        reused,
        fed_tokens: prompt.len() - reused,
        mtp,
        block_draft,
        boundary,
        boundaries,
        matched_kind,
        proposer_skipped_longer,
        restore_time,
        capture_time,
    })
}

/// Like [`generate`](crate::decode::generate), but reusing a shared prefix's KV through
/// `prefix_cache`.
///
/// On each call: restore the longest cached prefix of `prompt_ids` and prefill only the remaining
/// suffix (a miss prefills the whole prompt cold), decode to a stop token / the budget / a
/// mid-stream cancel, then store the request's KV for future reuse. The output is
/// **token-for-token identical** to a cold [`generate`](crate::decode::generate) of the same
/// prompt.
///
/// Returns [`Error::Canceled`] if `cancel` is already set before any inference.
pub fn generate_cached(
    model: &CausalLm,
    prompt_ids: &[i32],
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    prefix_cache: &mut PrefixCache,
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    if prompt_ids.is_empty() {
        return Err(Error::Msg("generate_cached: empty prompt".into()));
    }

    let rng = SplitMix64::new(config.execution_seed());
    let mut cache = model.new_cache();
    let matched_len = prefix_cache
        .restore_into(&mut cache, prompt_ids, false)?
        .map_or(0, |r| r.reused);
    let suffix = input_ids(&prompt_ids[matched_len..], model.device())?;
    let logits = model.decode_logits(&suffix, &mut cache, matched_len as i32)?;

    let out = decode_loop(
        model,
        &mut cache,
        logits,
        rng,
        prompt_ids.to_vec(),
        config,
        cancel,
        on_event,
        None,
    )?;
    prefix_cache.store(prompt_ids, &out.tokens, &cache, None, None)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;

    fn kv(seq: usize, value: f64) -> ContiguousKvCache {
        let t = (Tensor::ones((1, 1, seq, 2), DType::F32, &Device::Cpu).unwrap() * value).unwrap();
        let mut cache = ContiguousKvCache::new(1);
        cache.update(0, &t, &t).unwrap();
        cache
    }

    #[test]
    fn reused_checkpoint_promotion_reports_protected_evictions() {
        let prompt = [10, 11, 12];
        let boundary = PlannedBoundary {
            position: 2,
            kind: PrefixKind::Document,
            protected: true,
        };
        let document = &prompt[..boundary.position];
        for (during_storage, snapshot_fails) in [(false, false), (true, false), (true, true)] {
            let mut cache = PrefixCache::with_budget(100);
            // Synthetic byte sizes exercise the 75-byte document cap without tensor operations.
            for (key, bytes, kind, protected) in [
                (&[1, 2][..], 30, PrefixKind::SharedRoot, true),
                (document, 60, PrefixKind::Conversation, false),
            ] {
                let entry = PrefixEntry::Kv {
                    layers: Vec::new(),
                    window_end: None,
                    block_draft: None,
                };
                assert!(
                    cache
                        .store
                        .insert_with_meta(
                            key.to_vec(),
                            PrefixReuse::WholeEntry,
                            bytes,
                            entry,
                            kind,
                            protected,
                        )
                        .stored
                );
            }

            let mut telemetry = CheckpointTelemetry {
                evicted_entries: 2,
                ..Default::default()
            };
            if during_storage {
                let result = cache.record_checkpoint_store(&mut telemetry, |prefix| {
                    let mut outcome = PrefixStoreOutcome::default();
                    prefix.try_promote_reused(&prompt, boundary, &mut outcome);
                    if snapshot_fails {
                        return Err(Error::Msg("snapshot failed after promotion".into()));
                    }
                    Ok(outcome)
                });
                assert_eq!(result.is_err(), snapshot_fails);
            } else {
                assert!(cache.promote_protected_counting_evictions(
                    document,
                    boundary.kind,
                    &mut telemetry.evicted_entries,
                ));
            }

            assert_eq!(cache.keys(), vec![document.to_vec()]);
            assert_eq!(cache.protected_bytes(), 60);
            assert!(cache.promote_protected_counting_evictions(
                document,
                boundary.kind,
                &mut telemetry.evicted_entries,
            ));
            let report = telemetry.into_report(
                "document",
                2,
                1,
                cache.resident_bytes(),
                cache.protected_bytes(),
            );
            assert_eq!(
                report.evicted_entries, 3,
                "during storage: {during_storage}, snapshot fails: {snapshot_fails}"
            );
            assert_eq!(report.checkpoints_captured, 0);
        }
    }

    #[test]
    fn pre_vision_prefix_keeps_the_whole_window_boundary_before_eviction() -> Result<()> {
        // Glimmer's image request, with only the date changing from 2026-09-02 to 2026-09-03.
        let cases: serde_json::Value = serde_json::from_str(include_str!(
            "../../../testdata/glimmer/reference_inputs.json"
        ))
        .unwrap();
        let image = cases
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "image")
            .unwrap();
        let ids: Vec<i32> = serde_json::from_value(image["input_ids"].clone()).unwrap();
        let end = ids
            .iter()
            .position(|&t| t == core_llm::glimmer::IMAGE_START as i32)
            .unwrap();
        let prompt = core_llm::pre_vision_lookup_key(&ids, end).unwrap();
        let mut changed = prompt.to_vec();
        assert_eq!(changed[39], 2974);
        changed[39] = 3167;

        for (retention, partial) in [(Some((2048, 256)), 0), (None, 39)] {
            let layout = crate::primitives::KvLayout {
                layers: vec![Some(crate::primitives::LayerKvShape {
                    retention,
                    kv_heads: 1,
                    key_dim: 1,
                    value_dim: 1,
                    device: Device::Cpu,
                })],
                dtype: DType::F32,
            };
            let rows = Tensor::ones((1, 1, end, 1), DType::F32, &Device::Cpu)?;
            for mut live in [
                StepKvCache::preallocated(&layout, ids.len())?,
                StepKvCache::growing(&layout),
            ] {
                live.update(0, &rows, &rows)?;
                let entry = live.snapshot(end)?;
                if retention.is_some() {
                    let mut direct = StepKvCache::growing(&layout);
                    assert!(direct.restore(&entry, 39).is_err());
                    assert_eq!(direct.offset(), 0);
                }
                let adapter = Some("adapter");
                let mut pc = PrefixCache::with_budget_and_adapter(1 << 20, adapter);
                let stored = pc.store_boundary_snapshots_for_adapter_with_draft(
                    adapter,
                    &ids[..end],
                    crate::decode::FinishReason::StopToken,
                    vec![Boundary::new(end, entry, PrefixKind::Conversation, false)],
                    &[],
                    &[],
                    None,
                );
                assert_eq!(stored.checkpoints_captured, 1);
                assert_eq!(pc.peek_reused_for_adapter(None, prompt, false), 0);
                assert_eq!(pc.peek_reused(&changed, false), partial);
                for (key, expected) in [(changed.as_slice(), partial), (prompt, end)] {
                    let mut restored = StepKvCache::growing(&layout);
                    let hit = pc.restore_into(&mut restored, key, false)?;
                    assert_eq!(hit.map_or(0, |h| h.reused), expected);
                    assert_eq!(restored.offset() as usize, expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn uniformly_wrapped_layers_restore_only_their_absolute_boundary() -> Result<()> {
        let layout = crate::primitives::KvLayout {
            layers: vec![
                Some(crate::primitives::LayerKvShape {
                    retention: Some((3, 2)),
                    kv_heads: 1,
                    key_dim: 1,
                    value_dim: 1,
                    device: Device::Cpu,
                });
                2
            ],
            dtype: DType::F32,
        };
        for mut live in [
            StepKvCache::preallocated(&layout, 12)?,
            StepKvCache::growing(&layout),
        ] {
            for start in (0..8).step_by(2) {
                let t = Tensor::arange(start as f32, (start + 2) as f32, &Device::Cpu)?
                    .reshape((1, 1, 2, 1))?;
                for layer in 0..2 {
                    live.update(layer, &t, &t)?;
                }
            }
            let draft = BlockDraftPrefixSnapshot::dummy_for_test(
                BlockDraftIdentity::for_test(11),
                2,
                1,
                4,
                1,
                8,
            );
            let entry = live.snapshot(8)?.with_block_draft(Some(draft));
            assert_eq!(entry.positions(), 8);
            let target_only = entry.without_block_draft().unwrap();
            assert_eq!(target_only.positions(), 8);
            let mut direct = ContiguousKvCache::with_layout(&layout);
            assert!(direct.restore(&target_only, 4).is_err());
            assert_eq!(direct.offset(), 0);
            direct.restore(&target_only, 8)?;
            assert_eq!(direct.snapshot(8)?.positions(), 8);

            let mut pc = PrefixCache::with_budget(1 << 20);
            pc.store(&[0, 1, 2, 3, 4, 5, 6, 7], &[], &live, None, None)?;
            let mut restored = StepKvCache::growing(&layout);
            assert!(pc
                .restore_into(&mut restored, &[0, 1, 2, 3, 9], false)?
                .is_none());
            assert_eq!(restored.offset(), 0);
            let hit = pc
                .restore_into(&mut restored, &[0, 1, 2, 3, 4, 5, 6, 7, 8], false)?
                .expect("complete prefix");
            assert_eq!(hit.reused, 8);
            assert_eq!(restored.offset(), 8);
            for layer in 0..2 {
                let (k, _) = restored.layer_kv(layer)?.unwrap();
                assert_eq!(k.flatten_all()?.to_vec1::<f32>()?, [4., 5., 6., 7.]);
            }
        }
        Ok(())
    }

    #[test]
    fn glimmer_draft_prefix_requires_aligned_complete_state_and_matching_identity() -> Result<()> {
        let id = BlockDraftIdentity::glimmer_for_test(1);
        let other = BlockDraftIdentity::glimmer_for_test(2);
        let prompt = [1, 2, 3, 4, 5, 6];
        let snap = |len| BlockDraftPrefixSnapshot::dummy_for_test(id.clone(), 1, 1, 3, 2, len);
        for (draft, matched) in [(None, false), (Some(snap(4)), false), (Some(snap(5)), true)] {
            let mut pc = PrefixCache::with_budget(1 << 20);
            pc.insert(
                prompt[..5].to_vec(),
                kv(5, 0.).snapshot(5)?.with_block_draft(draft),
            );
            assert_eq!(
                pc.peek_for_draft(None, &prompt, false, Some(&id)).is_some(),
                matched
            );
            assert!(pc
                .peek_for_draft(None, &prompt, false, Some(&other))
                .is_none());
            assert!(pc
                .peek_for_draft(None, &prompt[..5], false, Some(&id))
                .is_none());
            let mut cache = ContiguousKvCache::new(1);
            let result = pc.restore_with_diagnostic_for_adapter_with_draft(
                None,
                &mut cache,
                &prompt,
                false,
                Some(&id),
            )?;
            assert_eq!(result.restored.is_some(), matched);
            assert_eq!(cache.offset(), if matched { 5 } else { 0 });
            if let Some(hit) = result.restored {
                let state = hit.block_draft.unwrap();
                assert_eq!((state.rows(), state.next_position()), (3, 5));
            }
        }
        Ok(())
    }

    #[test]
    fn packed_or_windowed_kv_only_reuses_the_complete_entry() -> Result<()> {
        let mut cache = ContiguousKvCache::new(2);
        for (layer, rows) in [(0, 3), (1, 5)] {
            let t = Tensor::ones((1, 1, rows, 2), DType::F32, &Device::Cpu)?;
            cache.update(layer, &t, &t)?;
        }
        let packed = PrefixEntry::Kv {
            window_end: None,
            layers: vec![Some((
                Tensor::zeros((1, 2, 5, 128), DType::U8, &Device::Cpu)?,
                Tensor::ones((1, 2, 5, 16), DType::F16, &Device::Cpu)?,
            ))],
            block_draft: None,
        };
        for entry in [cache.snapshot(5)?, packed] {
            let mut pc = PrefixCache::with_budget(1 << 20);
            pc.insert(vec![1, 2, 3, 4, 5], entry);
            let held = |entry: &PrefixEntry| Some(entry.positions());
            assert!(pc.store.lookup(&[1, 2, 3, 4, 0], held).is_none());
            let hit = pc
                .store
                .lookup(&[1, 2, 3, 4, 5, 6], held)
                .expect("complete prefix");
            assert_eq!(hit.reused, 5);
        }
        Ok(())
    }

    /// Defence in depth (sc-12455): if an entry's key ever over-states its KV again (the pre-fix
    /// budget-finish state), the restore clamps the reuse to the positions the tensors hold
    /// instead of failing the request.
    #[test]
    fn restore_clamps_the_reuse_to_the_stored_kv() {
        let mut pc = PrefixCache::with_budget(1 << 20);
        // Manufacture the inconsistent state directly: 6 keyed tokens, 5 positions of KV.
        let tokens: Vec<i32> = vec![1, 2, 3, 4, 5, 6];
        pc.insert(tokens.clone(), kv(5, 0.0).snapshot(5).unwrap());

        let mut prompt = tokens;
        prompt.extend_from_slice(&[7, 8]);
        let mut cache = ContiguousKvCache::new(1);
        let r = pc
            .restore_into(&mut cache, &prompt, false)
            .unwrap()
            .expect("hit");
        assert_eq!(r.reused, 5);
        assert_eq!(cache.offset(), 5);
        assert_eq!(pc.stats().reused_prefix_tokens, 5);
    }

    /// An entry is a copy: the cache it was taken from, and a cache restored from it, can be
    /// written without reaching it.
    #[test]
    fn entries_are_copies_no_live_cache_writes() {
        let mut pc = PrefixCache::with_budget(1 << 20);
        let layout = crate::primitives::KvLayout {
            layers: vec![Some(crate::primitives::LayerKvShape {
                retention: None,
                kv_heads: 1,
                key_dim: 2,
                value_dim: 2,
                device: Device::Cpu,
            })],
            dtype: DType::F32,
        };
        let mut live = StepKvCache::preallocated(&layout, 8).unwrap();
        let ones = Tensor::ones((1, 1, 4, 2), DType::F32, &Device::Cpu).unwrap();
        live.update(0, &ones, &ones).unwrap();
        pc.store(&[1, 2, 3, 4], &[], &live, None, None).unwrap();
        // The static buffer is rewritten in place after a rollback: the entry must not see it.
        live.truncate(1).unwrap();
        let twos = (ones.narrow(2, 0, 3).unwrap() * 2.0).unwrap();
        live.update(0, &twos, &twos).unwrap();

        let mut restored = StepKvCache::preallocated(&layout, 8).unwrap();
        let r = pc
            .restore_into(&mut restored, &[1, 2, 3, 4, 5], false)
            .unwrap()
            .unwrap();
        assert_eq!(r.reused, 4);
        let (k, _) = restored.layer_kv(0).unwrap().unwrap();
        let k: Vec<f32> = k.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            k.iter().all(|&x| x == 1.0),
            "the entry saw a live write: {k:?}"
        );
    }

    #[test]
    fn an_entry_past_the_budget_is_not_kept() {
        let cache = kv(4, 0.0);
        let bytes = cache.snapshot(4).unwrap().bytes();
        let mut pc = PrefixCache::with_budget(bytes - 1);
        pc.store(&[1, 2, 3, 4], &[], &cache, None, None).unwrap();
        assert!(pc.is_empty());
        assert_eq!(pc.stats().rejected, 1);
    }

    #[test]
    fn store_checkpoints_skips_cancelled_preserves_protected_and_demotes_oversized() {
        let prompt = vec![10, 11, 12, 13, 20, 21, 22, 23];
        let cache = kv(8, 1.0);
        let entry_bytes = cache.snapshot(8).unwrap().bytes();
        let doc_bytes = cache.snapshot(4).unwrap().bytes();

        // Cancelled runs must never insert partial/unconfirmed prefix state.
        let mut pc = PrefixCache::with_budget(entry_bytes * 4);
        let cancelled = pc
            .store_checkpoints(
                &prompt,
                &[99],
                crate::decode::FinishReason::Cancelled,
                &cache,
                &[PlannedBoundary {
                    position: 4,
                    kind: PrefixKind::Document,
                    protected: true,
                }],
                Vec::new(),
                &[],
                None,
            )
            .unwrap();
        assert!(pc.is_empty());
        assert_eq!(cancelled.checkpoints_captured, 0);
        assert_eq!(
            cancelled.fallbacks,
            vec![PREFIX_CANCELLED_NOT_STORED.to_string()]
        );

        // Protected Document slice survives intervening unrelated turns.
        let budget = doc_bytes + entry_bytes + doc_bytes / 2;
        let mut pc = PrefixCache::with_budget(budget);
        let stored = pc
            .store_checkpoints(
                &prompt,
                &[30],
                crate::decode::FinishReason::StopToken,
                &cache,
                &[
                    PlannedBoundary {
                        position: 4,
                        kind: PrefixKind::Document,
                        protected: true,
                    },
                    PlannedBoundary {
                        position: prompt.len(),
                        kind: PrefixKind::Conversation,
                        protected: false,
                    },
                ],
                Vec::new(),
                &[],
                None,
            )
            .unwrap();
        assert_eq!(stored.checkpoints_captured, 2);
        assert_eq!(pc.protected_bytes(), doc_bytes);

        let mut trimmed_pc = PrefixCache::with_budget(budget);
        let trimmed_out = trimmed_pc
            .store_checkpoints(
                &prompt,
                &[30],
                crate::decode::FinishReason::StopToken,
                &cache,
                &[PlannedBoundary {
                    position: 4,
                    kind: PrefixKind::Document,
                    protected: true,
                }],
                Vec::new(),
                &[],
                None,
            )
            .unwrap();
        assert_eq!(trimmed_out.checkpoints_captured, 1);
        assert_eq!(trimmed_pc.keys(), vec![vec![10, 11, 12, 13]]);
        drop(trimmed_pc);

        for base in [100, 200, 300] {
            let other: Vec<i32> = (0..8).map(|i| base + i).collect();
            pc.store_checkpoints(
                &other,
                &[31],
                crate::decode::FinishReason::StopToken,
                &kv(8, 2.0),
                &[],
                Vec::new(),
                &[],
                None,
            )
            .unwrap();
        }
        assert!(
            pc.keys().iter().any(|k| k == &[10, 11, 12, 13]),
            "protected document survived intervening turns: {:?}",
            pc.keys()
        );
        let mut restored_cache = ContiguousKvCache::new(1);
        let mut q2 = vec![10, 11, 12, 13];
        q2.extend_from_slice(&[50, 51, 52, 53]);
        let diag = pc
            .restore_with_diagnostic(&mut restored_cache, &q2, false)
            .unwrap();
        let hit = diag.restored.expect("document hit");
        assert_eq!(hit.reused, 4);
        assert_eq!(hit.kind, PrefixKind::Document);
        assert!(hit.protected);
        assert!(!diag.proposer_skipped_longer);

        let mut mtp_probe = ContiguousKvCache::new(1);
        let diag_mtp = pc
            .restore_with_diagnostic(&mut mtp_probe, &q2, true)
            .unwrap();
        assert!(diag_mtp.restored.is_none());
        assert!(diag_mtp.proposer_skipped_longer);

        // Oversized protected boundary gets demoted to unprotected with fallback constant.
        let mut tight = PrefixCache::with_budget(doc_bytes + 1);
        let out_demote = tight
            .store_checkpoints(
                &prompt,
                &[],
                crate::decode::FinishReason::StopToken,
                &kv(4, 1.0),
                &[PlannedBoundary {
                    position: 4,
                    kind: PrefixKind::SharedRoot,
                    protected: true,
                }],
                Vec::new(),
                &[],
                None,
            )
            .unwrap();
        assert_eq!(tight.protected_bytes(), 0);
        assert!(out_demote
            .fallbacks
            .contains(&PREFIX_PROTECTED_CAP_DEMOTED.to_string()));
    }

    #[test]
    fn admit_planned_for_pins_hit_and_handles_over_half_budget_self_supersede() {
        let prompt = vec![1, 2, 3, 4, 5, 6];
        let turn1 = kv(6, 1.0);
        let turn1_bytes = turn1.snapshot(6).unwrap().bytes();
        let mut pc = PrefixCache::with_budget(turn1_bytes + turn1_bytes / 2);
        pc.store_checkpoints(
            &prompt[..6],
            &[],
            crate::decode::FinishReason::StopToken,
            &turn1,
            &[],
            Vec::new(),
            &[],
            None,
        )
        .unwrap();

        let mut ext = prompt.clone();
        ext.extend_from_slice(&[7, 8]);
        let (match_idx, reused) = pc.peek_match(&ext, false).expect("hit");
        assert_eq!(reused, 6);

        let ext_bytes = kv(8, 1.0).snapshot(8).unwrap().bytes();
        let adm = pc.admit_planned_for(
            128,
            &[(
                PlannedBoundary {
                    position: ext.len(),
                    kind: PrefixKind::Conversation,
                    protected: false,
                },
                ext_bytes,
            )],
            1 << 20,
            PrefixPlannedContext {
                prompt: Some(&ext),
                adapter_key: None,
                keep_match: Some(match_idx),
                promote_reused: None,
                conversation_reuse: Some(PrefixReuse::AnyPrefix),
                conversation_lasts: false,
            },
        );
        assert!(adm.admission.snapshot);
        assert_eq!(
            adm.evicted_entries, 0,
            "matched entry must survive admission"
        );
        let mut restored_cache = ContiguousKvCache::new(1);
        let diag = pc
            .restore_with_diagnostic(&mut restored_cache, &ext, false)
            .unwrap();
        assert_eq!(diag.restored.expect("hit").reused, 6);
    }

    #[test]
    fn hybrid_multi_boundary_mtp_diagnostic_promotion_and_clear() {
        let prompt: Vec<i32> = (10..22).collect();
        let unit = Qwen35PrefixState::dummy_for_test(4).bytes() as u64;
        let mut pc = PrefixCache::with_budget(unit * 16);
        let boundaries = vec![
            Boundary::new(
                4,
                PrefixEntry::Hybrid {
                    state: Qwen35PrefixState::dummy_for_test(4),
                    mtp: None,
                    block_draft: None,
                },
                PrefixKind::SharedRoot,
                true,
            ),
            Boundary::new(
                6,
                PrefixEntry::Hybrid {
                    state: Qwen35PrefixState::dummy_for_test(6),
                    mtp: None,
                    block_draft: None,
                },
                PrefixKind::Document,
                true,
            ),
            Boundary::new(
                8,
                PrefixEntry::Hybrid {
                    state: Qwen35PrefixState::dummy_for_test(8),
                    mtp: None,
                    block_draft: None,
                },
                PrefixKind::MessageBoundary,
                false,
            ),
            Boundary::new(
                10,
                PrefixEntry::Hybrid {
                    state: Qwen35PrefixState::dummy_for_test(10),
                    mtp: None,
                    block_draft: None,
                },
                PrefixKind::Conversation,
                false,
            ),
            Boundary::new(
                11,
                PrefixEntry::Hybrid {
                    state: Qwen35PrefixState::dummy_for_test(11),
                    mtp: None,
                    block_draft: None,
                },
                PrefixKind::NearTail,
                false,
            ),
        ];
        let mtp_captured = vec![
            MtpBoundary::dummy_for_test(4),
            MtpBoundary::dummy_for_test(8),
        ];
        struct DummyHybridTarget;
        impl PrefixSnapshot for DummyHybridTarget {
            const REUSE: PrefixReuse = PrefixReuse::WholeEntry;
            fn snapshot(&self, _len: usize) -> Result<PrefixEntry> {
                unreachable!()
            }
            fn restore(&mut self, entry: &PrefixEntry, len: usize) -> Result<()> {
                assert_eq!(entry.positions(), len);
                Ok(())
            }
            fn positions(&self) -> usize {
                12
            }
        }
        let mut target = DummyHybridTarget;
        let out = pc
            .store_checkpoints(
                &prompt,
                &[99],
                crate::decode::FinishReason::StopToken,
                &target,
                &[],
                boundaries,
                &mtp_captured,
                None,
            )
            .unwrap();
        assert_eq!(out.checkpoints_captured, 5);
        let mtp_ext = [&prompt[..10], &[30]][..].concat();
        let diag = pc
            .restore_with_diagnostic(&mut target, &mtp_ext, true)
            .unwrap();
        assert!(diag.proposer_skipped_longer);
        let hit = diag.restored.expect("fallback mtp boundary");
        assert_eq!(hit.reused, 8);
        assert_eq!(hit.kind, PrefixKind::MessageBoundary);
        assert_eq!(hit.mtp.expect("mtp state").len(), 8);

        pc.clear();
        assert!(pc.is_empty());
        assert_eq!(pc.resident_bytes(), 0);
        assert_eq!(pc.protected_bytes(), 0);
    }

    #[test]
    fn prefix_cache_isolates_base_and_distinct_adapters_across_reuse_and_eviction() {
        let prompt = vec![101, 102, 103, 104, 105, 106];
        let ext = vec![101, 102, 103, 104, 105, 106, 200];
        let base_kv = kv(prompt.len(), 1.0);
        let a_kv = kv(prompt.len(), 2.0);
        let b_kv = kv(prompt.len(), 3.0);
        let entry_bytes = base_kv.snapshot(prompt.len()).unwrap().bytes();

        // Capacity fits at most two entries so storing a third forces LRU eviction.
        let mut pc = PrefixCache::with_budget_and_adapter(entry_bytes * 2 + 1, None);
        assert_eq!(pc.active_adapter(), None);
        pc.store_checkpoints_for_adapter(
            None,
            &prompt,
            &[],
            crate::decode::FinishReason::StopToken,
            &base_kv,
            &[],
            Vec::new(),
            &[],
            None,
        )
        .unwrap();
        let a_key = Some("sha256:adapter-a");
        let b_key = Some("sha256:adapter-b");
        pc.store_checkpoints_for_adapter(
            a_key,
            &prompt,
            &[],
            crate::decode::FinishReason::StopToken,
            &a_kv,
            &[],
            Vec::new(),
            &[],
            None,
        )
        .unwrap();

        assert!(pc.contains_exact_for_adapter(None, &prompt));
        assert!(pc.contains_exact_for_adapter(a_key, &prompt));
        assert!(!pc.contains_exact_for_adapter(b_key, &prompt));
        assert_eq!(pc.peek_reused_for_adapter(b_key, &ext, false), 0);

        // Restoring under base vs adapter_a yields the exact tensor value stored for each identity.
        let mut out_base = ContiguousKvCache::new(1);
        let res_base = pc
            .restore_with_diagnostic_for_adapter(None, &mut out_base, &ext, false)
            .unwrap();
        assert_eq!(res_base.restored.unwrap().reused, prompt.len());
        let base_val = out_base
            .peek(0)
            .unwrap()
            .0
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(base_val.iter().all(|&v| v == 1.0));

        let mut out_a = ContiguousKvCache::new(1);
        let res_a = pc
            .restore_with_diagnostic_for_adapter(a_key, &mut out_a, &ext, false)
            .unwrap();
        assert_eq!(res_a.restored.unwrap().reused, prompt.len());
        let a_val = out_a
            .peek(0)
            .unwrap()
            .0
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(a_val.iter().all(|&v| v == 2.0));

        // Storing adapter_b under tight budget evicts base (now LRU after a's hit) and leaves b isolated.
        pc.store_checkpoints_for_adapter(
            b_key,
            &prompt,
            &[],
            crate::decode::FinishReason::StopToken,
            &b_kv,
            &[],
            Vec::new(),
            &[],
            None,
        )
        .unwrap();
        assert!(!pc.contains_exact_for_adapter(None, &prompt));
        assert!(pc.contains_exact_for_adapter(a_key, &prompt));
        assert!(pc.contains_exact_for_adapter(b_key, &prompt));

        // Reloading with empty/unrelated cache or active adapter switch never cross-reads.
        pc.set_active_adapter(b_key);
        let mut out_b = ContiguousKvCache::new(1);
        let res_b = pc.restore_with_diagnostic(&mut out_b, &ext, false).unwrap();
        assert_eq!(res_b.restored.unwrap().reused, prompt.len());
        let b_val = out_b
            .peek(0)
            .unwrap()
            .0
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(b_val.iter().all(|&v| v == 3.0));
    }

    struct DummyKvModel;
    impl StepModel for DummyKvModel {
        type Cache = StepKvCache;
        fn new_cache(&self) -> Self::Cache {
            StepKvCache::growing(&crate::primitives::KvLayout {
                layers: vec![Some(crate::primitives::LayerKvShape {
                    retention: None,
                    kv_heads: 1,
                    key_dim: 2,
                    value_dim: 2,
                    device: Device::Cpu,
                })],
                dtype: DType::F32,
            })
        }
        fn device(&self) -> &Device {
            &Device::Cpu
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn forward_step(
            &self,
            cache: &mut Self::Cache,
            request: StepRequest<'_>,
        ) -> Result<crate::decode::step::StepOutput> {
            let len = request.len()?;
            let ones = Tensor::ones((1, 1, len, 2), DType::F32, &Device::Cpu)?;
            cache.update(0, &ones, &ones)?;
            Ok(crate::decode::step::StepOutput {
                logits: Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?,
                hidden: None,
            })
        }
    }

    #[test]
    fn mock_step_model_non_exact_document_edited_turn_and_cancel() {
        let mut pc = PrefixCache::with_budget(1 << 20);
        let turn1: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut c1 = DummyKvModel.new_cache();
        let pre1 = prefill_restored_with_plan(
            &DummyKvModel,
            &mut c1,
            PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer: false,
                restore_time: Duration::ZERO,
            },
            &turn1,
            &[],
            false,
            &CancelFlag::new(),
        )
        .unwrap();
        assert_eq!(pre1.reused, 0);
        pc.store_checkpoints(
            &turn1,
            &[9],
            crate::decode::FinishReason::StopToken,
            &c1,
            &[PlannedBoundary {
                position: 8,
                kind: PrefixKind::Conversation,
                protected: false,
            }],
            Vec::new(),
            &[],
            None,
        )
        .unwrap();

        let turn2: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 11];
        let reused2 = pc.peek_reused(&turn2, false);
        assert_eq!(reused2, 8);
        let plan2 = core_llm::plan_prefix_boundaries_with_exact(
            turn2.len(),
            reused2,
            PrefixReuse::AnyPrefix,
            core_llm::PrefixCheckpointPolicy::with_document(core_llm::PrefixDocumentSpan::Tokens {
                count: 4,
            }),
            core_llm::BoundaryCandidates {
                document: Some(4),
                shared_root: None,
                prev_message: Some(8),
                conversation_end: None,
                conversation_lasts: false,
            },
            core_llm::NearTailConfig::default(),
            |pos| pc.contains_exact(&turn2[..pos]),
        );
        assert_eq!(plan2.promote_reused, None);
        assert_eq!(plan2.captures.len(), 1);
        assert_eq!(plan2.captures[0].kind, PrefixKind::Document);

        let mut c2 = DummyKvModel.new_cache();
        let restore2 = pc.restore_with_diagnostic(&mut c2, &turn2, false).unwrap();
        let pre2 = prefill_restored_with_plan(
            &DummyKvModel,
            &mut c2,
            restore2,
            &turn2,
            &plan2.captures,
            false,
            &CancelFlag::new(),
        )
        .unwrap();
        assert_eq!(pre2.reused, 8);
        pc.store_checkpoints(
            &turn2,
            &[12],
            crate::decode::FinishReason::StopToken,
            &c2,
            &plan2.captures,
            Vec::new(),
            &[],
            plan2.promote_reused,
        )
        .unwrap();
        assert!(pc.contains_exact(&[1, 2, 3, 4]));

        let mut c3 = DummyKvModel.new_cache();
        let diag3 = pc
            .restore_with_diagnostic(&mut c3, &[1, 2, 3, 4, 99, 98], false)
            .unwrap();
        let hit3 = diag3.restored.expect("edited turn hits document");
        assert_eq!(hit3.reused, 4);
        assert_eq!(hit3.kind, PrefixKind::Document);

        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut c4 = DummyKvModel.new_cache();
        let err = prefill_restored_with_plan(
            &DummyKvModel,
            &mut c4,
            PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer: false,
                restore_time: Duration::ZERO,
            },
            &[40, 41, 42, 43],
            &[],
            false,
            &cancel,
        );
        assert!(matches!(err, Err(Error::Canceled)));
    }

    #[test]
    fn block_draft_prefix_snapshot_accounting_lru_tight_budget_and_identity_isolation() {
        use core_llm::{BlockDraftFormat, BlockDraftPrecision};

        struct DummyHybridTarget;
        impl PrefixSnapshot for DummyHybridTarget {
            const REUSE: PrefixReuse = PrefixReuse::WholeEntry;
            fn snapshot(&self, _len: usize) -> Result<PrefixEntry> {
                unreachable!()
            }
            fn restore(&mut self, entry: &PrefixEntry, len: usize) -> Result<()> {
                assert_eq!(entry.positions(), len);
                Ok(())
            }
            fn positions(&self) -> usize {
                12
            }
        }

        let target_only = PrefixEntry::Hybrid {
            state: Qwen35PrefixState::dummy_for_test(4),
            mtp: None,
            block_draft: None,
        };
        let target_bytes = target_only.bytes();
        let id_a = BlockDraftIdentity::for_test(11);
        let id_b = BlockDraftIdentity::for_test(22);
        let snap_a = BlockDraftPrefixSnapshot::dummy_for_test(id_a.clone(), 2, 2, 4, 16, 4);
        let snap_bytes = snap_a.bytes();
        assert!(snap_bytes > 0);
        let combined = target_only.clone().with_block_draft(Some(snap_a.clone()));
        assert_eq!(combined.bytes(), target_bytes + snap_bytes);

        // 1. Exact byte accounting + LRU eviction within budget.
        let budget = (target_bytes + snap_bytes) * 2 - 1;
        let mut pc = PrefixCache::with_budget(budget);
        let outcome = pc.store_boundary_snapshots_for_adapter_with_draft(
            None,
            &[1, 2, 3, 4],
            crate::decode::FinishReason::StopToken,
            vec![Boundary::new(
                4,
                target_only.clone(),
                PrefixKind::Conversation,
                false,
            )],
            &[],
            std::slice::from_ref(&snap_a),
            None,
        );
        assert_eq!(outcome.checkpoints_captured, 1);
        assert_eq!(outcome.captured_bytes, target_bytes + snap_bytes);
        assert_eq!(pc.resident_bytes(), target_bytes + snap_bytes);

        let snap_a2 = BlockDraftPrefixSnapshot::dummy_for_test(id_a.clone(), 2, 2, 4, 16, 4);
        let outcome2 = pc.store_boundary_snapshots_for_adapter_with_draft(
            None,
            &[5, 6, 7, 8],
            crate::decode::FinishReason::StopToken,
            vec![Boundary::new(
                4,
                target_only.clone(),
                PrefixKind::Conversation,
                false,
            )],
            &[],
            std::slice::from_ref(&snap_a2),
            None,
        );
        assert_eq!(outcome2.checkpoints_captured, 1);
        assert!(outcome2.evicted_entries >= 1);
        assert!(pc.resident_bytes() <= pc.budget_bytes());
        assert!(!pc.contains_exact(&[1, 2, 3, 4]));
        assert!(pc.contains_exact(&[5, 6, 7, 8]));

        // 2. Identity mismatch & offset mismatch degrade gracefully to `block_draft: None`.
        let mut t1 = DummyHybridTarget;
        let mismatch = pc
            .restore_with_diagnostic_with_draft(&mut t1, &[5, 6, 7, 8, 9], false, Some(&id_b))
            .unwrap()
            .restored
            .expect("target still restores");
        assert_eq!(mismatch.reused, 4);
        assert!(mismatch.block_draft.is_none());

        let mut t2 = DummyHybridTarget;
        let matched = pc
            .restore_with_diagnostic_with_draft(&mut t2, &[5, 6, 7, 8, 9], false, Some(&id_a))
            .unwrap()
            .restored
            .expect("target restores");
        assert_eq!(matched.block_draft.as_ref().unwrap().next_position(), 4);

        // 3. Tight budget where combined entry won't fit, while target-only entry fits cleanly.
        let mut tight = PrefixCache::with_budget(target_bytes + snap_bytes / 2);
        let tight_out = tight.store_boundary_snapshots_for_adapter_with_draft(
            None,
            &[9, 10, 11, 12],
            crate::decode::FinishReason::StopToken,
            vec![Boundary::new(
                4,
                target_only.clone(),
                PrefixKind::Conversation,
                false,
            )],
            &[],
            std::slice::from_ref(&snap_a),
            None,
        );
        assert_eq!(tight_out.checkpoints_captured, 1);
        assert_eq!(tight_out.captured_bytes, target_bytes);
        assert_eq!(tight.resident_bytes(), target_bytes);
        let mut t3 = DummyHybridTarget;
        let restored_tight = tight
            .restore_with_diagnostic_with_draft(&mut t3, &[9, 10, 11, 12, 13], false, Some(&id_a))
            .unwrap()
            .restored
            .expect("target-only fallback restores");
        assert!(restored_tight.block_draft.is_none());

        // 4. StaticRing compaction & chronological order preservation across wrap-around without
        // retaining capacity-sized ring buffers or graph handles.
        let dflash = crate::models::block_draft::tests::tiny_draft(
            BlockDraftFormat::DFlash2,
            Some(BlockDraftPrecision::Q8),
        );
        let cfg = dflash.config();
        let cap = cfg.context_rows().expect("tiny dflash2 sliding window");
        assert_eq!(cap, 7);
        let mut ring_ctx = crate::models::BlockDraftContext::new_ring(
            cfg,
            &candle_core::Device::Cpu,
            candle_core::DType::F32,
            0,
        )
        .unwrap();
        let total_rows = cap + 3; // 10 rows -> wraps circular ring past cap!
        let layers = cfg.num_hidden_layers;
        let kvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let make_side = |offset: f32| -> Vec<Tensor> {
            (0..layers)
                .map(|l| {
                    let vals: Vec<f32> = (0..(kvh * total_rows * hd))
                        .map(|i| offset + (l * 1000 + i) as f32 * 0.01)
                        .collect();
                    Tensor::from_vec(vals, (1, kvh, total_rows, hd), &candle_core::Device::Cpu)
                        .unwrap()
                })
                .collect()
        };
        let keys_in = make_side(10.0);
        let vals_in = make_side(200.0);
        // Seed first `cap` rows, then append 3 more rows to wrap modular slot pointer.
        let split_rows = |v: &[Tensor], start: usize, len: usize| -> Vec<Tensor> {
            v.iter()
                .map(|t| t.narrow(2, start, len).unwrap().contiguous().unwrap())
                .collect()
        };
        ring_ctx
            .seed_ring_rows_for_test(&split_rows(&keys_in, 0, cap), &split_rows(&vals_in, 0, cap))
            .unwrap();
        ring_ctx
            .seed_ring_rows_for_test(&split_rows(&keys_in, cap, 3), &split_rows(&vals_in, cap, 3))
            .unwrap();
        assert_eq!(ring_ctx.rows(), cap);
        assert_eq!(ring_ctx.next_position(), total_rows as i32);

        let compacted = dflash.snapshot_context(&ring_ctx).unwrap();
        assert_eq!(compacted.rows(), cap);
        assert_eq!(compacted.next_position(), total_rows as i32);
        assert_eq!(
            compacted.bytes(),
            dflash.snapshot_bytes_for_len(total_rows).unwrap()
        );
        assert!(compacted.bytes() <= ring_ctx.resident_bytes());
        // Verify compact storage does NOT keep larger ring capacity alive.
        assert_eq!(
            crate::primitives::decode_cache::pinned_f32_elems(&compacted.keys[0]),
            kvh * cap * hd
        );
        // The same rows in the memory for prefixes, as far as that goes.
        let few = crate::primitives::lasting::Few::new(1);
        let lasting = dflash.snapshot_context_in(&ring_ctx, Some(&*few)).unwrap();
        let tensors = |s: &BlockDraftPrefixSnapshot| [s.keys.clone(), s.values.clone()].concat();
        let (copies, expected) = (tensors(&lasting), tensors(&compacted));
        assert_eq!(copies.len(), expected.len());
        for (copy, expected) in copies.iter().zip(&expected) {
            let host = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!((copy.dims(), host(copy)), (expected.dims(), host(expected)));
        }
        let address = crate::primitives::storage_address(&copies[0]).unwrap();
        assert_eq!(*few.made.lock().unwrap(), [address]);
        let dyn_restored = dflash.restore_context(&compacted).unwrap();
        assert_eq!(dyn_restored.rows(), cap);
        assert_eq!(dyn_restored.next_position(), total_rows as i32);
        let orig_ring_tensors: Vec<Vec<f32>> = ring_ctx
            .tensors()
            .map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            .collect();
        let dyn_tensors: Vec<Vec<f32>> = dyn_restored
            .tensors()
            .map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            .collect();
        assert_eq!(orig_ring_tensors, dyn_tensors);
    }
}

/// The prefix cache under the engine on the tiny CPU decoders (story sc-24437): each family's
/// second turn restores the shared prefix, prefills only the rest — counted at the step seam, not
/// by the cache's own report — and decodes exactly what a cold run decodes.
#[cfg(test)]
mod engine_tests {
    use std::cell::Cell;
    use std::collections::HashMap;

    use candle_core::Device;

    use super::*;
    use crate::decode::engine::{generate_speculative, NoProposer, Proposer, SpeculativePrompt};
    use crate::decode::proposers::MtpProposer;
    use crate::decode::speculative::SpeculativeStats;
    use crate::decode::step::StepOutput;
    use crate::models::qwen35::tests::{text_model, text_model_with_mtp};
    use crate::primitives::sampler::SamplingParams;
    use crate::primitives::{SplitMix64, TokenRng, Weights};

    /// Counts the tokens every step feeds; can raise a cancel flag from inside a forward.
    struct Counted<'a, M> {
        inner: &'a M,
        fed: Cell<usize>,
        calls: Cell<usize>,
        cancel_in_forward: Option<&'a CancelFlag>,
        /// Run every step without its boundary snapshot: a model that captures nothing.
        drop_snapshot: bool,
    }

    impl<'a, M> Counted<'a, M> {
        fn new(inner: &'a M) -> Self {
            Self {
                inner,
                fed: Cell::new(0),
                calls: Cell::new(0),
                cancel_in_forward: None,
                drop_snapshot: false,
            }
        }

        fn take(&self) -> usize {
            self.fed.replace(0)
        }
    }

    impl<M: StepModel> StepModel for Counted<'_, M> {
        type Cache = M::Cache;
        fn new_cache(&self) -> M::Cache {
            self.inner.new_cache()
        }
        fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<M::Cache> {
            self.inner.new_cache_for(capacity, overshoot)
        }
        fn device(&self) -> &Device {
            self.inner.device()
        }
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn forward_step(
            &self,
            cache: &mut M::Cache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            self.fed.set(self.fed.get() + request.len()?);
            self.calls.set(self.calls.get() + 1);
            if let Some(cancel) = self.cancel_in_forward {
                cancel.cancel();
            }
            let request = if self.drop_snapshot {
                StepRequest {
                    snapshot_at: None,
                    snapshot_points: Vec::new(),
                    ..request
                }
            } else {
                request
            };
            self.inner.forward_step(cache, request)
        }
    }

    fn tiny_llama() -> CausalLm {
        tiny_llama_on(&Device::Cpu, candle_core::DType::F32)
    }

    /// [`tiny_llama`]'s weights on `device`, computing in `dtype`.
    fn tiny_llama_on(device: &Device, dtype: candle_core::DType) -> CausalLm {
        let (vocab, hidden, inter, heads, kv_heads, layers) = (40, 16, 32, 4, 2, 2);
        let head_dim = hidden / heads;
        let mut rng = SplitMix64::new(0x24437);
        let mut rand = |dims: &[usize]| {
            let n: usize = dims.iter().product();
            let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.8).collect();
            Tensor::from_vec(data, dims.to_vec(), device).unwrap()
        };
        let mut w = HashMap::new();
        w.insert(
            "model.embed_tokens.weight".to_string(),
            rand(&[vocab, hidden]),
        );
        w.insert("model.norm.weight".to_string(), rand(&[hidden]));
        w.insert("lm_head.weight".to_string(), rand(&[vocab, hidden]));
        for i in 0..layers {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            w.insert(p("input_layernorm.weight"), rand(&[hidden]));
            w.insert(p("post_attention_layernorm.weight"), rand(&[hidden]));
            w.insert(
                p("self_attn.q_proj.weight"),
                rand(&[heads * head_dim, hidden]),
            );
            w.insert(
                p("self_attn.k_proj.weight"),
                rand(&[kv_heads * head_dim, hidden]),
            );
            w.insert(
                p("self_attn.v_proj.weight"),
                rand(&[kv_heads * head_dim, hidden]),
            );
            w.insert(
                p("self_attn.o_proj.weight"),
                rand(&[hidden, heads * head_dim]),
            );
            w.insert(p("mlp.gate_proj.weight"), rand(&[inter, hidden]));
            w.insert(p("mlp.up_proj.weight"), rand(&[inter, hidden]));
            w.insert(p("mlp.down_proj.weight"), rand(&[hidden, inter]));
        }
        let cfg = crate::config::ModelConfig::from_json(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": heads, "num_key_value_heads": kv_heads,
            "vocab_size": vocab, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "max_position_embeddings": 256, "tie_word_embeddings": false
        }))
        .unwrap();
        CausalLm::from_weights_dtype(&Weights::from_map(w, device.clone()), "", cfg, None, dtype)
            .unwrap()
    }

    fn greedy(max_new_tokens: usize) -> GenerationConfig {
        GenerationConfig {
            max_new_tokens,
            sampling: SamplingParams::default(),
            seed: Some(7),
            stop_tokens: Vec::new(),
        }
    }

    fn cold<M: StepModel + ?Sized, P: Proposer + ?Sized>(
        model: &M,
        proposer: &mut P,
        prompt: &[i32],
        max_new: usize,
    ) -> (Vec<i32>, SpeculativeStats) {
        let run = generate_speculative(
            model,
            proposer,
            SpeculativePrompt::Tokens(prompt),
            &greedy(max_new),
            2,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        (run.output.tokens, run.stats)
    }

    /// One turn through the prefix cache on the engine: restore into a fresh step cache, prefill
    /// the rest (snapshotting at `boundary`), decode with `proposer`, store. Returns the tokens,
    /// the reused positions and the run's counters.
    fn turn<M, P>(
        model: &M,
        proposer: &mut P,
        pc: &mut PrefixCache,
        prompt: &[i32],
        boundary: Option<usize>,
        max_new: usize,
    ) -> (Vec<i32>, usize, SpeculativeStats)
    where
        M: StepModel + ?Sized,
        M::Cache: PrefixSnapshot,
        P: Proposer + ?Sized,
    {
        let mut cache = model.new_cache_for(prompt.len() + max_new, 2).unwrap();
        let restored = pc.restore_into(&mut cache, prompt, false).unwrap();
        let pre = prefill_restored(
            model,
            &mut cache,
            restored,
            prompt,
            boundary,
            false,
            &CancelFlag::new(),
        )
        .unwrap();
        let reused = pre.reused;
        let run = generate_speculative(
            model,
            proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits: pre.logits,
                hidden: None,
                history: prompt,
                position_delta: 0,
                warm_proposer: true,
            },
            &greedy(max_new),
            2,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        pc.store(prompt, &run.output.tokens, &cache, pre.boundary, None)
            .unwrap();
        (run.output.tokens, reused, run.stats)
    }

    /// sc-24441 × sc-24437: with device positions on, a prefix hit's decode steps attend with the
    /// length-aware decode attention while its restored suffix prefill — marked a prefill — and a
    /// cold prefill both attend `sdpa_gqa`. Greedy tokens of a prefix hit match a cold run (and,
    /// with `tol`, so do the prefill logits) — for a suffix inside and past the device step bound.
    /// The restored request's prefill logits (restore + suffix prefill) against a cold
    /// prefill's of the same prompt: within `tol` (absolute, per logit), when given.
    fn prefill_logits_match<M>(
        model: &M,
        pc: &mut PrefixCache,
        prompt: &[i32],
        tol: Option<f32>,
        what: &str,
    ) where
        M: StepModel + ?Sized,
        M::Cache: PrefixSnapshot,
    {
        let Some(tol) = tol else { return };
        let mut cache = model.new_cache_for(prompt.len() + 8, 2).unwrap();
        let restored = pc.restore_into(&mut cache, prompt, false).unwrap();
        assert!(restored.is_some(), "{what}: a hit");
        let hit = prefill_restored(
            model,
            &mut cache,
            restored,
            prompt,
            None,
            false,
            &CancelFlag::new(),
        )
        .unwrap()
        .logits;
        let mut cold_cache = model.new_cache_for(prompt.len() + 8, 2).unwrap();
        let cold = model
            .forward_step(&mut cold_cache, StepRequest::last(prompt))
            .unwrap()
            .logits;
        let diff = (hit.to_dtype(candle_core::DType::F32).unwrap()
            - cold.to_dtype(candle_core::DType::F32).unwrap())
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
        assert!(
            diff <= tol,
            "{what}: prefill logits differ by {diff} > {tol}"
        );
    }

    fn causal_hit_matches_cold(model: &CausalLm, tol: Option<f32>, what: &str) {
        assert!(model.device_positions_active(), "{what}: device positions");
        let p1 = vec![3, 9, 4, 11, 3, 9, 4, 11, 5];
        for suffix in [3usize, 20] {
            // A fresh cache per case: an earlier case's stored run would serve a longer prefix.
            let mut pc = PrefixCache::with_budget(1 << 30);
            let (gen1, _, _) = turn(model, &mut NoProposer, &mut pc, &p1, None, 6);
            let mut p2 = p1.clone();
            p2.extend_from_slice(&gen1);
            p2.extend((0..suffix).map(|i| (i * 7 % 37) as i32 + 1));
            let expected = p1.len() + gen1.len() - 1;
            prefill_logits_match(
                model,
                &mut pc,
                &p2,
                tol,
                &format!("{what}: suffix {suffix}"),
            );
            let (gen2, reused, _) = turn(model, &mut NoProposer, &mut pc, &p2, None, 8);
            assert_eq!(reused, expected, "{what}: suffix {suffix}");
            assert_eq!(
                gen2,
                cold(model, &mut NoProposer, &p2, 8).0,
                "{what}: suffix {suffix}"
            );
        }
    }

    /// The hybrid's half of [`causal_hit_matches_cold`]: restore the recurrent state at the
    /// boundary, prefill a suffix inside and past the device step bound, match a cold run.
    fn hybrid_hit_matches_cold(model: &crate::models::Qwen35Model, tol: Option<f32>, what: &str) {
        assert!(model.device_positions_active(), "{what}: device positions");
        let conversation = vec![3, 9, 4, 11, 3, 9, 4, 11];
        let mut p1 = conversation.clone();
        p1.extend_from_slice(&[40, 41]);
        for suffix in [5usize, 20] {
            let mut pc = PrefixCache::with_budget(1 << 30);
            turn(model, &mut NoProposer, &mut pc, &p1, Some(8), 5);
            let mut p = conversation.clone();
            p.extend((0..suffix).map(|i| (i * 7 % 37) as i32 + 1));
            prefill_logits_match(model, &mut pc, &p, tol, &format!("{what}: suffix {suffix}"));
            let (tokens, reused, _) = turn(model, &mut NoProposer, &mut pc, &p, None, 6);
            assert_eq!(reused, conversation.len(), "{what}: suffix {suffix}");
            assert_eq!(
                tokens,
                cold(model, &mut NoProposer, &p, 6).0,
                "{what}: suffix {suffix}"
            );
        }
    }

    /// sc-24441 × sc-24437: a prefill segment from a restored (non-empty) cache is marked a
    /// prefill, so with device positions on it runs the host-position path and the reference
    /// attention — bit for bit what the same model with device positions off computes from the
    /// same restored state — never the decode step's length-aware attention. Both families.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_restored_suffix_prefill_attends_as_a_cold_prefill() {
        fn restored_logits<M>(model: &M, pc: &mut PrefixCache, prompt: &[i32]) -> Vec<f32>
        where
            M: StepModel + ?Sized,
            M::Cache: PrefixSnapshot,
        {
            let mut cache = model.new_cache_for(prompt.len() + 8, 2).unwrap();
            let restored = pc.restore_into(&mut cache, prompt, false).unwrap();
            assert!(restored.is_some(), "a hit");
            prefill_restored(
                model,
                &mut cache,
                restored,
                prompt,
                None,
                false,
                &CancelFlag::new(),
            )
            .unwrap()
            .logits
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
        }
        let off = tiny_llama();
        let mut on = tiny_llama();
        on.set_device_positions(true);
        let mut pc = PrefixCache::with_budget(1 << 30);
        let p1 = vec![3, 9, 4, 11, 3, 9, 4, 11, 5];
        let (gen1, _, _) = turn(&off, &mut NoProposer, &mut pc, &p1, None, 6);
        let mut p2 = p1.clone();
        p2.extend_from_slice(&gen1);
        p2.extend_from_slice(&[7, 2, 13]);
        assert_eq!(
            restored_logits(&on, &mut pc, &p2),
            restored_logits(&off, &mut pc, &p2),
            "causal"
        );

        // A hybrid's prefix restores into caches of the model that made it only.
        let (_, mut model) = text_model();
        let mut pc = PrefixCache::with_budget(1 << 30);
        let conversation = vec![3, 9, 4, 11, 3, 9, 4, 11];
        let mut p1 = conversation.clone();
        p1.extend_from_slice(&[40, 41]);
        turn(&model, &mut NoProposer, &mut pc, &p1, Some(8), 5);
        let mut p = conversation;
        p.extend_from_slice(&[20, 21, 22, 40, 41]);
        let off = restored_logits(&model, &mut pc, &p);
        model.set_device_positions(true);
        assert_eq!(restored_logits(&model, &mut pc, &p), off, "hybrid");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_restored_suffix_prefill_attends_as_a_cold_prefill");
    }

    /// sc-24441 × sc-24437 on the CPU: a prefix hit with device positions on (decode steps
    /// through the reference decode attention) matches a cold run, both families.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn restored_prefills_on_device_positions_match_a_cold_run() {
        let mut causal = tiny_llama();
        causal.set_device_positions(true);
        causal_hit_matches_cold(&causal, Some(1e-4), "causal f32 cpu");
        let (_, mut hybrid) = text_model();
        hybrid.set_device_positions(true);
        hybrid_hit_matches_cold(&hybrid, Some(1e-4), "hybrid f32 cpu");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::restored_prefills_on_device_positions_match_a_cold_run");
    }

    /// sc-24441 × sc-24437 on CUDA (the `windows-cuda` lane): with the CUDA default (device
    /// positions on), a prefix hit's greedy tokens match a cold run's — causal and hybrid, f32
    /// and the production bf16.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn restored_prefills_match_a_cold_run_on_cuda() {
        let device = crate::device::select_device().unwrap();
        if !device.is_cuda() {
            eprintln!("skipping: no CUDA device");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/prefix.rs:1026 (restored_prefills_match_a_cold_run_on_cuda): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        }
        // Prefill logits within 1e-3 in f32 (a different but equally rounded order); in bf16 the
        // greedy tokens are the contract.
        for (dtype, tol) in [
            (candle_core::DType::F32, Some(1e-3)),
            (candle_core::DType::BF16, None),
        ] {
            let causal = tiny_llama_on(&device, dtype);
            causal_hit_matches_cold(&causal, tol, &format!("causal {dtype:?} cuda"));
            let (_, hybrid) = crate::models::qwen35::tests::text_model_dtype_on(&device, dtype);
            hybrid_hit_matches_cold(&hybrid, tol, &format!("hybrid {dtype:?} cuda"));
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::restored_prefills_match_a_cold_run_on_cuda");
    }

    /// AC1 on the softmax family (the static step cache): turn 2 extends turn 1's
    /// `prompt + reply`; it restores the whole shared run, prefills only the rest, and matches a
    /// cold run token for token.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_causal_second_turn_prefills_only_the_new_tokens() {
        let model = tiny_llama();
        let counted = Counted::new(&model);
        let mut pc = PrefixCache::with_budget(1 << 30);
        let p1 = vec![3, 9, 4, 11, 3, 9, 4, 11, 5];
        let (gen1, reused1, _) = turn(&counted, &mut NoProposer, &mut pc, &p1, None, 6);
        assert_eq!(reused1, 0);
        counted.take();

        let mut p2 = p1.clone();
        p2.extend_from_slice(&gen1);
        p2.extend_from_slice(&[7, 2, 13]);
        let expected = p1.len() + gen1.len() - 1;
        let mut cache = counted.new_cache_for(p2.len() + 8, 2).unwrap();
        let restored = pc.restore_into(&mut cache, &p2, false).unwrap();
        let pre = prefill_restored(
            &counted,
            &mut cache,
            restored,
            &p2,
            None,
            false,
            &CancelFlag::new(),
        )
        .unwrap();
        assert_eq!(pre.reused, expected, "N = turn 1's cached positions");
        assert_eq!(counted.take(), p2.len() - expected, "only the new tokens");

        let (gen2, reused2, _) = turn(&model, &mut NoProposer, &mut pc, &p2, None, 8);
        assert_eq!(reused2, expected);
        assert_eq!(gen2, cold(&model, &mut NoProposer, &p2, 8).0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_causal_second_turn_prefills_only_the_new_tokens");
    }

    /// sc-24446 (epic E1): on both decoder families, a prefix-cache hit on the boundary entry a
    /// single-forward miss stored decodes exactly the greedy tokens a plain, cache-free run of the
    /// same prompt decodes — over conversations shorter than one Gated DeltaNet chunk and past
    /// it, each continued by two different turns (ids below each fixture's vocabulary `v`). Sensitive to the boundary: a recurrent state
    /// captured one position off changes the hybrid's greedy stream here.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_hit_after_a_single_forward_miss_decodes_the_plain_run() {
        fn check<M>(model: &M, family: &str, v: i32)
        where
            M: StepModel,
            M::Cache: PrefixSnapshot,
        {
            const NEW: usize = 24;
            for conv_len in [5usize, 8, 13, 21, 34, 55, 70, 90] {
                let conversation: Vec<i32> = (0..conv_len as i32)
                    .map(|i| (i * 7 % (v - 4)) + 1)
                    .collect();
                let mut pc = PrefixCache::with_budget(1 << 30);
                let mut p1 = conversation.clone();
                p1.extend_from_slice(&[v - 2, v - 1]);
                let (_, reused1, _) =
                    turn(model, &mut NoProposer, &mut pc, &p1, Some(conv_len), NEW);
                assert_eq!(reused1, 0, "{family} {conv_len}: a miss");
                for next in [
                    [v - 7, v - 6, v - 5, v - 2, v - 1],
                    [3, 7, v - 3, v - 2, v - 1],
                ] {
                    let mut p = conversation.clone();
                    p.extend_from_slice(&next);
                    let (tokens, reused, _) = turn(model, &mut NoProposer, &mut pc, &p, None, NEW);
                    assert!(reused >= conv_len, "{family} {conv_len}: a hit ({reused})");
                    assert_eq!(
                        tokens,
                        cold(model, &mut NoProposer, &p, NEW).0,
                        "{family} {conv_len} {next:?}"
                    );
                }
            }
        }
        check(&tiny_llama(), "causal", 24);
        check(&text_model().1, "hybrid", 50);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_hit_after_a_single_forward_miss_decodes_the_plain_run");
    }

    /// AC2: the hybrid restores the recurrent state snapshotted at the boundary (through the
    /// checkpoint ring), prefills only past it, and matches a cold run; a third turn restores the
    /// same entry after the second decoded past it (the entry is an immutable copy).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_qwen35_second_turn_restores_the_recurrent_state_at_the_boundary() {
        let (_, model) = text_model();
        let counted = Counted::new(&model);
        let mut pc = PrefixCache::with_budget(1 << 30);
        let conversation = vec![3, 9, 4, 11, 3, 9, 4, 11];
        let mut p1 = conversation.clone();
        p1.extend_from_slice(&[40, 41]);
        let (_, reused1, _) = turn(&counted, &mut NoProposer, &mut pc, &p1, Some(8), 5);
        assert_eq!(reused1, 0);
        assert_eq!(pc.keys(), vec![conversation.clone()]);
        counted.take();

        for next in [[20, 21, 22, 40, 41], [30, 31, 32, 40, 41]] {
            let mut p = conversation.clone();
            p.extend_from_slice(&next);
            let mut cache = counted.new_cache_for(p.len() + 6, 2).unwrap();
            let restored = pc.restore_into(&mut cache, &p, false).unwrap();
            let pre = prefill_restored(
                &counted,
                &mut cache,
                restored,
                &p,
                None,
                false,
                &CancelFlag::new(),
            )
            .unwrap();
            assert_eq!(pre.reused, conversation.len());
            assert_eq!(counted.take(), next.len(), "only past the boundary");
            // The ring's oldest restorable position is the restored boundary.
            let (tokens, reused, _) = turn(&model, &mut NoProposer, &mut pc, &p, None, 6);
            assert_eq!(reused, conversation.len());
            assert_eq!(tokens, cold(&model, &mut NoProposer, &p, 6).0);
            // Prompt lookup verifies (and rolls back through the ring) on top of the restore.
            let mut lookup = crate::decode::NgramProposer::default();
            let (spec, _, _) = turn(&model, &mut lookup, &mut pc, &p, None, 6);
            assert_eq!(spec, tokens);
        }
        let mut other = conversation[..5].to_vec();
        other.extend_from_slice(&[1, 2]);
        let mut cache = model.new_cache_for(16, 2).unwrap();
        assert!(pc
            .restore_into(&mut cache, &other, false)
            .unwrap()
            .is_none());
        assert_eq!(cache.offset(), 0, "a miss leaves the cache untouched");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_qwen35_second_turn_restores_the_recurrent_state_at_the_boundary");
    }

    /// A softmax entry holds exactly the positions it is charged for: a copy of the static step
    /// cache's first `len` positions, not the whole preallocated buffer behind them.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_softmax_entry_pins_only_the_positions_it_is_charged_for() {
        use crate::primitives::decode_cache::pinned_f32_elems;
        let model = tiny_llama();
        let prompt = [3, 9, 4, 11, 3];
        let mut cache = model.new_cache_for(prompt.len() + 16, 2).unwrap();
        model
            .forward_step(&mut cache, StepRequest::last(&prompt))
            .unwrap();
        let entry = PrefixSnapshot::snapshot(&cache, prompt.len()).unwrap();
        let PrefixEntry::Kv { layers, .. } = &entry else {
            panic!("a softmax entry");
        };
        let mut charged = 0;
        for (k, v) in layers.iter().flatten() {
            for t in [k, v] {
                assert_eq!(t.dims()[SEQ_AXIS], prompt.len());
                assert_eq!(pinned_f32_elems(t), t.elem_count(), "{:?}", t.layout());
                charged += tensor_bytes(t);
            }
        }
        assert!(charged > 0);
        assert_eq!(entry.bytes(), charged as u64);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_softmax_entry_pins_only_the_positions_it_is_charged_for");
    }

    /// The boundary snapshot is a copy, not a view: the live cache it was taken from goes on to
    /// decode (prompt lookup verifying and rolling back through the DeltaNet checkpoint ring,
    /// whose slots are written in place), and a restore of the snapshot answers exactly as it
    /// did before that decode.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_boundary_snapshot_is_not_written_by_the_decode_that_continues_past_it() {
        use candle_core::DType;
        let (_, model) = text_model();
        let mut prompt = vec![3, 9, 4, 11, 3, 9, 4, 11];
        prompt.extend_from_slice(&[40, 41]);
        let mut cache = model.new_cache_for(prompt.len() + 24, 3).unwrap();
        let pre = prefill_restored(
            &model,
            &mut cache,
            None,
            &prompt,
            Some(8),
            false,
            &CancelFlag::new(),
        )
        .unwrap();
        let boundary = pre.boundary.expect("a snapshot at the boundary");
        let probe = |entry: &PrefixEntry| -> Vec<f32> {
            let mut fresh = model.new_cache_for(16, 3).unwrap();
            PrefixSnapshot::restore(&mut fresh, entry, 8).unwrap();
            model
                .forward_step(&mut fresh, StepRequest::last(&[20, 21]))
                .unwrap()
                .logits
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        let before = probe(&boundary.entry);
        generate_speculative(
            &model,
            &mut crate::decode::NgramProposer::default(),
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits: pre.logits,
                hidden: None,
                history: &prompt,
                position_delta: 0,
                warm_proposer: true,
            },
            &greedy(20),
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(probe(&boundary.entry), before);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_boundary_snapshot_is_not_written_by_the_decode_that_continues_past_it");
    }

    /// Speculative decoding on top of a hit: the MTP head resumes its warm-up from the state
    /// stored at the boundary; its drafts and the greedy tokens equal a cold MTP run's.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn mtp_resumes_its_warm_up_from_the_stored_boundary() {
        let (_, model, head) = text_model_with_mtp();
        let mut pc = PrefixCache::with_budget(1 << 30);
        let conversation = vec![3, 9, 4, 11, 3, 9, 4, 11];
        let mut run_mtp = |prompt: &[i32], boundary: Option<usize>| {
            let mut cache = model.new_cache_for(prompt.len() + 8, 2).unwrap();
            let restored = pc.restore_into(&mut cache, prompt, true).unwrap();
            let pre = prefill_restored(
                &model,
                &mut cache,
                restored,
                prompt,
                boundary,
                true,
                &CancelFlag::new(),
            )
            .unwrap();
            let mut proposer = MtpProposer::new(&head)
                .resume_from(pre.mtp)
                .capture_at(pre.boundary.as_ref().map(Boundary::len));
            let run = generate_speculative(
                &model,
                &mut proposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits: pre.logits,
                    hidden: pre.hidden,
                    history: prompt,
                    position_delta: 0,
                    warm_proposer: true,
                },
                &greedy(8),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            let captured = proposer.take_captured();
            pc.store(prompt, &[], &cache, pre.boundary, captured)
                .unwrap();
            (run.output.tokens, pre.reused, run.stats)
        };
        let mut p1 = conversation.clone();
        p1.extend_from_slice(&[40, 41]);
        let (tokens1, reused1, _) = run_mtp(&p1, Some(conversation.len()));
        assert_eq!(reused1, 0);
        assert_eq!(tokens1, cold(&model, &mut NoProposer, &p1, 8).0);

        let mut p2 = conversation.clone();
        p2.extend_from_slice(&[20, 21, 22, 40, 41]);
        let (tokens2, reused2, stats2) = run_mtp(&p2, None);
        assert_eq!(
            reused2,
            conversation.len(),
            "the MTP request hit the boundary"
        );
        let (cold_tokens, cold_stats) = cold(&model, &mut MtpProposer::new(&head), &p2, 8);
        assert_eq!(tokens2, cold_tokens);
        assert_eq!(tokens2, cold(&model, &mut NoProposer, &p2, 8).0);
        assert!(stats2.proposed > 0);
        assert_eq!(
            (stats2.proposed, stats2.accepted),
            (cold_stats.proposed, cold_stats.accepted)
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::mtp_resumes_its_warm_up_from_the_stored_boundary");
    }

    /// The head's state resumed at a boundary is the cold warm-up's: its cache after a resumed
    /// warm-up equals the one a whole-prompt warm-up builds.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_resumed_mtp_warm_up_matches_the_cold_warm_up() {
        let (_, model, head) = text_model_with_mtp();
        let prompt = [3, 9, 4, 11, 3, 9, 4, 11, 20, 21];
        let m = 6usize;
        let out = model
            .forward_step(
                &mut model.new_cache_for(prompt.len(), 0).unwrap(),
                StepRequest::last(&prompt).with_hidden(true),
            )
            .unwrap();
        let hidden = out.hidden.unwrap();
        let mut captured = MtpProposer::new(&head).capture_at(Some(m));
        captured.warm(&prompt, Some(&hidden)).unwrap();
        let boundary = captured.take_captured().expect("captured");
        let mut whole = MtpProposer::new(&head);
        whole.warm(&prompt, Some(&hidden)).unwrap();
        let mut resumed = MtpProposer::new(&head).resume_from(Some(boundary));
        let suffix = hidden.narrow(1, m, prompt.len() - m).unwrap();
        resumed.warm(&prompt, Some(&suffix)).unwrap();
        let bytes = |p: &MtpProposer<'_>| p.cache().bytes();
        assert_eq!(bytes(&resumed), bytes(&whole));
        assert_eq!(bytes(&captured), bytes(&whole));
        let flat = |p: &MtpProposer<'_>| -> Vec<f32> { p.cache().flat_keys().unwrap() };
        let (a, b, c) = (flat(&resumed), flat(&whole), flat(&captured));
        let diff = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max)
        };
        assert_eq!(a.len(), b.len());
        assert!(diff(&a, &b) < 1e-4, "resumed head diverged");
        assert!(diff(&c, &b) < 1e-4, "split warm-up diverged");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_resumed_mtp_warm_up_matches_the_cold_warm_up");
    }

    /// A cancel landing mid-prefill stops before the next forward, returns the typed cancel and
    /// snapshots nothing; the next request prefills cold and decodes correctly.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_cancel_mid_prefill_stores_nothing() {
        let (_, model) = text_model();
        let cancel = CancelFlag::new();
        let mut counted = Counted::new(&model);
        counted.cancel_in_forward = Some(&cancel);
        let mut pc = PrefixCache::with_budget(1 << 30);
        let prompt = vec![3, 9, 4, 11, 3, 9, 40];
        let mut cache = counted.new_cache_for(prompt.len() + 4, 2).unwrap();
        let err = prefill_restored(&counted, &mut cache, None, &prompt, Some(6), false, &cancel)
            .expect_err("cancelled");
        assert!(matches!(err, Error::Canceled), "{err}");
        assert_eq!(
            counted.take(),
            7,
            "one forward, past the boundary (sc-24446)"
        );
        assert!(pc.is_empty());

        let (tokens, reused, _) = turn(&model, &mut NoProposer, &mut pc, &prompt, Some(6), 4);
        assert_eq!(reused, 0);
        assert_eq!(tokens, cold(&model, &mut NoProposer, &prompt, 4).0);
        assert_eq!(pc.len(), 1);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_cancel_mid_prefill_stores_nothing");
    }

    /// sc-24446: a prefill whose forward fails part-way drops the boundary capture its linear
    /// layers never consumed, so a later prefill on the same cache captures nothing there.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_failed_prefill_leaves_no_stale_boundary_capture() {
        let (_, model) = text_model();
        let prompt: Vec<i32> = (0..12).map(|i| (i * 7 % 49) + 1).collect();
        let mut bad = prompt.clone();
        bad[3] = model.vocab_size() as i32 + 5; // past the embedding: the forward fails
        let mut cache = model.new_cache_for(prompt.len() + 8, 2).unwrap();
        let step = |tokens| StepRequest::last(tokens).as_prefill();
        assert!(model
            .forward_step(&mut cache, step(&bad).with_snapshot_at(8))
            .is_err());
        assert_eq!(cache.positions(), 0, "the failed prefill fed nothing");
        model.forward_step(&mut cache, step(&prompt)).unwrap();
        assert!(
            cache.prefix_snapshot_at(8).is_err(),
            "a stale boundary was captured by a later prefill"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_failed_prefill_leaves_no_stale_boundary_capture");
    }

    /// sc-24446: a boundary the forward does not capture costs the prefix-cache entry, never the
    /// request: the prefill returns its output with no boundary snapshot.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn an_uncaptured_boundary_skips_the_snapshot_not_the_request() {
        let (_, model) = text_model();
        let prompt: Vec<i32> = (0..12).map(|i| (i * 7 % 49) + 1).collect();
        let mut uncaptured = Counted::new(&model);
        uncaptured.drop_snapshot = true;
        let mut cache = model.new_cache_for(prompt.len() + 8, 2).unwrap();
        let pre = prefill_restored(
            &uncaptured,
            &mut cache,
            None,
            &prompt,
            Some(8),
            false,
            &CancelFlag::new(),
        )
        .expect("the request survives an uncaptured boundary");
        assert!(pre.boundary.is_none());
        assert_eq!(pre.fed_tokens, prompt.len());
        assert_eq!(cache.positions(), prompt.len());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::an_uncaptured_boundary_skips_the_snapshot_not_the_request");
    }

    /// sc-24446 (defect B): a miss with a boundary inside the prompt prefills in **one** forward
    /// — the uncached prefill's, bit for bit and step for step — and the snapshot it stores is the
    /// one a prefill split at the boundary into two forwards stores (to rounding); a later hit
    /// restoring it decodes the same greedy tokens as a hit on the split prefill's snapshot.
    /// A conversation shorter than one Gated DeltaNet chunk and one long enough to run chunkwise.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_boundary_miss_prefills_in_one_forward_and_stores_the_split_prefills_state() {
        let (_, model) = text_model();
        for conv_len in [8usize, 100] {
            let conversation: Vec<i32> = (0..conv_len as i32).map(|i| (i * 7 % 49) + 1).collect();
            let mut p1 = conversation.clone();
            p1.extend_from_slice(&[40, 41, 42, 43, 44]);
            let counted = Counted::new(&model);
            let prefill = |boundary: Option<usize>| {
                let mut cache = counted.new_cache_for(p1.len() + 8, 2).unwrap();
                let (pre, steps, _) = crate::primitives::gated_delta::counters::counting(|| {
                    prefill_restored(
                        &counted,
                        &mut cache,
                        None,
                        &p1,
                        boundary,
                        false,
                        &CancelFlag::new(),
                    )
                    .unwrap()
                });
                (pre, steps)
            };
            let (uncached, uncached_steps) = prefill(None);
            counted.take();
            counted.calls.set(0);
            let (pre, steps) = prefill(Some(conv_len));
            assert_eq!(counted.calls.get(), 1, "{conv_len}: one forward");
            assert_eq!(counted.take(), p1.len(), "{conv_len}: the whole prompt");
            // The miss is the uncached prefill plus the capture (cuda-campaign-a4f1: a split
            // recurrence put Qwen3.8's misses 50–90 ms behind it): the same per-token recurrence
            // steps — none past one chunk — and the same logits, bit for bit.
            assert_eq!(
                steps, uncached_steps,
                "{conv_len}: per-token recurrence steps"
            );
            let host = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(
                host(&pre.logits),
                host(&uncached.logits),
                "{conv_len}: the miss's logits are the uncached prefill's"
            );

            // The reference: the prefill split at the boundary, snapshotted between the forwards.
            let mut split = model.new_cache_for(p1.len() + 8, 2).unwrap();
            model
                .forward_step(&mut split, StepRequest::last(&p1[..conv_len]).as_prefill())
                .unwrap();
            let reference = split.prefix_snapshot().unwrap();
            let split_logits = model
                .forward_step(&mut split, StepRequest::last(&p1[conv_len..]).as_prefill())
                .unwrap()
                .logits;
            let boundary = pre.boundary.expect("a boundary snapshot");
            assert_eq!(boundary.len(), conv_len);
            let PrefixEntry::Hybrid { state, .. } = &boundary.entry else {
                panic!("a hybrid entry");
            };
            assert_eq!(state.len(), conv_len);
            // Equal up to the GEMM's row-count-dependent reduction order: one forward of `T` rows
            // vs `b` then `T - b` (last-ulp on x86, the S2 finding), and the chunkwise
            // recurrence's state at the boundary read off its chunk rather than run to it.
            let close = |g: &[f32], w: &[f32], what: &str| {
                assert_eq!(g.len(), w.len(), "{conv_len}: {what}");
                let scale = w.iter().fold(1.0f32, |m, x| m.max(x.abs()));
                let diff = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff <= 1e-5 * scale, "{conv_len}: {what} differs by {diff}");
            };
            let (got, want) = (state.host_tensors(), reference.host_tensors());
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                close(g, w, &format!("snapshot tensor {i}"));
            }
            close(&host(&pre.logits), &host(&split_logits), "logits");

            // A later hit on each snapshot decodes the same.
            let mut p2 = conversation.clone();
            p2.extend_from_slice(&[30, 31, 32, 40, 41]);
            let mut runs = Vec::new();
            for entry in [
                boundary.entry.clone(),
                PrefixEntry::Hybrid {
                    state: reference.clone(),
                    mtp: None,
                    block_draft: None,
                },
            ] {
                let mut pc = PrefixCache::with_budget(1 << 30);
                pc.insert(conversation.clone(), entry);
                let (tokens, reused, _) = turn(&model, &mut NoProposer, &mut pc, &p2, None, 6);
                assert_eq!(reused, conv_len);
                runs.push(tokens);
            }
            assert_eq!(runs[0], runs[1], "{conv_len}: decode after the hit");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_boundary_miss_prefills_in_one_forward_and_stores_the_split_prefills_state");
    }

    /// AC3 on real entries: past the budget the least-recently-used entry is evicted, and resident
    /// bytes never exceed the budget.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn real_entries_are_evicted_least_recently_used_within_the_budget() {
        let model = tiny_llama();
        let prompts = [vec![3, 9, 4, 11], vec![5, 6, 7, 8], vec![12, 13, 14, 15]];
        let mut sizing = PrefixCache::with_budget(1 << 30);
        turn(&model, &mut NoProposer, &mut sizing, &prompts[0], None, 3);
        let entry = sizing.resident_bytes();
        let mut pc = PrefixCache::with_budget(entry * 2 + entry / 2);
        turn(&model, &mut NoProposer, &mut pc, &prompts[0], None, 3);
        turn(&model, &mut NoProposer, &mut pc, &prompts[1], None, 3);
        assert!(pc.resident_bytes() <= pc.budget_bytes());
        let mut again = prompts[0].clone();
        again.push(1);
        let (_, reused, _) = turn(&model, &mut NoProposer, &mut pc, &again, None, 3);
        assert_eq!(reused, prompts[0].len());
        turn(&model, &mut NoProposer, &mut pc, &prompts[2], None, 3);
        assert!(pc.resident_bytes() <= pc.budget_bytes());
        assert_eq!(pc.len(), 2);
        let keys = pc.keys();
        assert!(
            keys.iter().all(|k| !k.starts_with(&prompts[1])),
            "the least-recently-used entry went: {keys:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::real_entries_are_evicted_least_recently_used_within_the_budget");
    }

    /// SW-7357 AC1 proof on Candle CPU: storing `(Qwen35PrefixState, BlockDraftPrefixSnapshot)`
    /// at a boundary restores both target and 5-layer draft KV on prefix hit, matching cold
    /// prefill logits and draft context (`<= 1e-4`) and greedy decode output across `DSpine` and
    /// `DFlash2` (including long suffixes exceeding the sliding window).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_block_draft_prefix_hit_resumes_kv_matching_cold_prefill() {
        use core_llm::{BlockDraftFormat, BlockDraftPrecision};

        use crate::decode::{BlockDraftProposer, TappedQwen35};
        use crate::models::block_draft::tests::{tiny_draft, tiny_target};

        let model = tiny_target();
        let drafts = [
            (
                "dspine",
                tiny_draft(BlockDraftFormat::DSpine, Some(BlockDraftPrecision::Q8)),
            ),
            (
                "dflash2",
                tiny_draft(BlockDraftFormat::DFlash2, Some(BlockDraftPrecision::Q8)),
            ),
        ];

        let host = |t: &Tensor| {
            t.to_dtype(candle_core::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let close = |g: &[f32], w: &[f32], what: &str| {
            assert_eq!(g.len(), w.len(), "{what} length mismatch");
            let scale = w.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            let diff = g
                .iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff <= 1e-4 * scale, "{what} differs by {diff}");
        };

        let prefix = vec![3, 9, 4, 11, 5];
        let p1 = [prefix.as_slice(), &[12, 13]].concat();
        let p2_short = [prefix.as_slice(), &[8, 2]].concat();
        let p2_long = [prefix.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]].concat();

        for (label, draft) in &drafts {
            let target = TappedQwen35::for_draft(&model, draft);
            let mut pc = PrefixCache::with_budget(1 << 24);
            let planned = [PlannedBoundary {
                position: prefix.len(),
                kind: PrefixKind::Conversation,
                protected: false,
            }];

            // Turn 1: cold prefill p1 with boundary snapshot, warm & capture BlockDraftPrefixSnapshot.
            let mut cache1 = target.new_cache_for(p1.len() + 12, 4).unwrap();
            let out1 = PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer: false,
                restore_time: Duration::ZERO,
            };
            let pre1 = prefill_restored_with_plan(
                &target,
                &mut cache1,
                out1,
                &p1,
                &planned,
                true,
                &CancelFlag::new(),
            )
            .unwrap();
            let cap_lens1: Vec<usize> = pre1.boundaries.iter().map(Boundary::len).collect();
            let mut prop1 = BlockDraftProposer::new(draft, &model).capture_at_many(&cap_lens1);
            let run1 = generate_speculative(
                &target,
                &mut prop1,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache1,
                    logits: pre1.logits,
                    hidden: pre1.hidden,
                    history: &p1,
                    position_delta: 0,
                    warm_proposer: true,
                },
                &greedy(4),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            let draft_snaps1 = prop1.take_captured_all();
            assert_eq!(draft_snaps1.len(), 1, "{label}: captured draft snapshot");
            assert_eq!(draft_snaps1[0].next_position(), prefix.len() as i32);
            let snap_bytes = draft_snaps1[0].bytes();
            assert!(snap_bytes > 0);
            pc.store_checkpoints_for_adapter_with_draft(
                None,
                &p1,
                &run1.output.tokens,
                run1.output.finish_reason,
                &cache1,
                &planned,
                pre1.boundaries,
                &[],
                &draft_snaps1,
                None,
            )
            .unwrap();
            assert!(pc.resident_bytes() > snap_bytes);
            assert!(pc.resident_bytes() <= pc.budget_bytes());

            // Turn 2a (`p2_short`, suffix <= draft window): compare logits, draft KV, and greedy decode.
            let mut cold_c = target.new_cache_for(p2_short.len() + 12, 4).unwrap();
            let cold_step = target
                .forward_step(
                    &mut cold_c,
                    StepRequest::last(&p2_short).with_hidden(true).as_prefill(),
                )
                .unwrap();
            let mut cold_warm = BlockDraftProposer::new(draft, &model);
            cold_warm
                .warm(&p2_short, cold_step.hidden.as_ref())
                .unwrap();
            let mut cold_prop = BlockDraftProposer::new(draft, &model);
            let cold_run = generate_speculative(
                &target,
                &mut cold_prop,
                SpeculativePrompt::Tokens(&p2_short),
                &greedy(6),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();

            let mut cache2 = target.new_cache_for(p2_short.len() + 12, 4).unwrap();
            let restore2 = pc
                .restore_with_diagnostic_with_draft(
                    &mut cache2,
                    &p2_short,
                    false,
                    Some(draft.identity()),
                )
                .unwrap();
            let pre2 = prefill_restored_with_plan(
                &target,
                &mut cache2,
                restore2,
                &p2_short,
                &[],
                true,
                &CancelFlag::new(),
            )
            .unwrap();
            assert_eq!(pre2.reused, prefix.len(), "{label}: reused prefix len");
            close(
                &host(&pre2.logits),
                &host(&cold_step.logits),
                &format!("{label}: post-prefill logits"),
            );
            let resumed_snap = pre2
                .block_draft
                .as_ref()
                .expect("restored block_draft snapshot");
            let resumed_ctx = draft.restore_context(resumed_snap).unwrap();
            assert_eq!(resumed_ctx.next_position(), prefix.len() as i32);

            let mut warm_prop =
                BlockDraftProposer::new(draft, &model).resume_from(Some(resumed_ctx));
            warm_prop.warm(&p2_short, pre2.hidden.as_ref()).unwrap();
            let cold_ctx = cold_warm.context().expect("cold draft ctx");
            let warm_ctx = warm_prop.context().expect("warm draft ctx");
            assert_eq!(warm_ctx.next_position(), cold_ctx.next_position());
            assert_eq!(warm_ctx.rows(), cold_ctx.rows());
            for (k, (ga, wa)) in warm_ctx.tensors().zip(cold_ctx.tensors()).enumerate() {
                close(&host(ga), &host(wa), &format!("{label}: resumed kv[{k}]"));
            }

            let mut cache2b = target.new_cache_for(p2_short.len() + 12, 4).unwrap();
            let restore2b = pc
                .restore_with_diagnostic_with_draft(
                    &mut cache2b,
                    &p2_short,
                    false,
                    Some(draft.identity()),
                )
                .unwrap();
            let pre2b = prefill_restored_with_plan(
                &target,
                &mut cache2b,
                restore2b,
                &p2_short,
                &[],
                true,
                &CancelFlag::new(),
            )
            .unwrap();
            let ctx2b = draft
                .restore_context(pre2b.block_draft.as_ref().unwrap())
                .unwrap();
            let mut prop2b = BlockDraftProposer::new(draft, &model).resume_from(Some(ctx2b));
            let warm_run = generate_speculative(
                &target,
                &mut prop2b,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache2b,
                    logits: pre2b.logits,
                    hidden: pre2b.hidden,
                    history: &p2_short,
                    position_delta: 0,
                    warm_proposer: true,
                },
                &greedy(6),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(
                warm_run.output.tokens, cold_run.output.tokens,
                "{label}: short output"
            );
            assert!(prop2b.draft_forwards > 0);

            // Turn 2b (`p2_long`, suffix > draft window): falls back to clean sliding-window tail.
            let mut cold_long_prop = BlockDraftProposer::new(draft, &model);
            let cold_long = generate_speculative(
                &target,
                &mut cold_long_prop,
                SpeculativePrompt::Tokens(&p2_long),
                &greedy(6),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            let mut cache3 = target.new_cache_for(p2_long.len() + 12, 4).unwrap();
            let restore3 = pc
                .restore_with_diagnostic_with_draft(
                    &mut cache3,
                    &p2_long,
                    false,
                    Some(draft.identity()),
                )
                .unwrap();
            let pre3 = prefill_restored_with_plan(
                &target,
                &mut cache3,
                restore3,
                &p2_long,
                &[],
                true,
                &CancelFlag::new(),
            )
            .unwrap();
            assert_eq!(pre3.reused, prefix.len());
            let ctx3 = draft
                .restore_context(pre3.block_draft.as_ref().unwrap())
                .unwrap();
            let mut prop3 = BlockDraftProposer::new(draft, &model).resume_from(Some(ctx3));
            let warm_long = generate_speculative(
                &target,
                &mut prop3,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache3,
                    logits: pre3.logits,
                    hidden: pre3.hidden,
                    history: &p2_long,
                    position_delta: 0,
                    warm_proposer: true,
                },
                &greedy(6),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(
                warm_long.output.tokens, cold_long.output.tokens,
                "{label}: long output"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::prefix::engine_tests::a_block_draft_prefix_hit_resumes_kv_matching_cold_prefill");
    }

    /// SW-7413: `PrefixEntry::Kv` stores, prices, drops (tight-budget fallback), and restores
    /// co-cached `BlockDraftPrefixSnapshot`s across exact matches, prefix slices, identity
    /// mismatches, and sliding-window-evicted snapshots.
    #[test]
    fn kv_entry_stores_prices_drops_and_restores_block_draft_snapshots() {
        let id_a = crate::models::BlockDraftIdentity::for_test(11);
        let id_b = crate::models::BlockDraftIdentity::for_test(22);
        let snap = BlockDraftPrefixSnapshot::dummy_for_test(id_a.clone(), 2, 2, 6, 4, 6);
        let snap_bytes = snap.bytes();
        assert!(snap_bytes > 0);

        // Build a 6-position ContiguousKvCache and attach `snap` via `with_block_draft`.
        let mut live = ContiguousKvCache::new(1);
        let k = Tensor::ones(
            (1, 2, 6, 4),
            candle_core::DType::F32,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        let v = Tensor::ones(
            (1, 2, 6, 4),
            candle_core::DType::F32,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        live.update(0, &k, &v).unwrap();
        let base_entry = live.snapshot(6).unwrap();
        let base_bytes = base_entry.bytes();
        let with_draft = base_entry.with_block_draft(Some(snap.clone()));
        assert_eq!(with_draft.bytes(), base_bytes + snap_bytes);

        // `without_block_draft` strips the draft snapshot cleanly for tight-budget fallback.
        let stripped = with_draft
            .without_block_draft()
            .expect("Kv entry with block_draft must strip cleanly");
        assert_eq!(stripped.bytes(), base_bytes);
        assert!(stripped.without_block_draft().is_none());

        // Store via `store_checkpoints_for_adapter_with_draft` and verify exact + sliced restores.
        let mut pc = PrefixCache::with_budget(1 << 20);
        let prompt = [10, 20, 30, 40];
        let generated = [50, 60];
        let outcome = pc
            .store_checkpoints_for_adapter_with_draft(
                None,
                &prompt,
                &generated,
                crate::decode::FinishReason::MaxTokens,
                &live,
                &[],
                Vec::new(),
                &[],
                &[snap],
                None,
            )
            .unwrap();
        assert!(outcome.captured_bytes > 0);
        assert_eq!(pc.resident_bytes(), base_bytes + snap_bytes);

        // Exact match on continuation prompt (`reused == 6`): restores full 6-row snapshot.
        let mut restore_exact = ContiguousKvCache::new(1);
        let exact_out = pc
            .restore_with_diagnostic_for_adapter_with_draft(
                None,
                &mut restore_exact,
                &[10, 20, 30, 40, 50, 60, 70],
                false,
                Some(&id_a),
            )
            .unwrap();
        let exact_r = exact_out.restored.expect("exact hit");
        assert_eq!(exact_r.reused, 6);
        let exact_bd = exact_r
            .block_draft
            .expect("Kv restore must return co-cached block_draft on exact hit");
        assert_eq!(exact_bd.next_position(), 6);
        assert_eq!(exact_bd.rows(), 6);

        // Prefix hit on repeated prompt (`reused == 3`): slices `[0..3]` cleanly!
        let mut restore_prefix = ContiguousKvCache::new(1);
        let prefix_out = pc
            .restore_with_diagnostic_for_adapter_with_draft(
                None,
                &mut restore_prefix,
                &prompt,
                false,
                Some(&id_a),
            )
            .unwrap();
        let prefix_r = prefix_out.restored.expect("prefix hit");
        assert_eq!(prefix_r.reused, 3);
        let prefix_bd = prefix_r
            .block_draft
            .expect("Kv restore must slice complete block_draft to reused len");
        assert_eq!(prefix_bd.next_position(), 3);
        assert_eq!(prefix_bd.rows(), 3);

        // Wrong draft identity -> `block_draft` is `None` while KV still restores.
        let mut restore_wrong_id = ContiguousKvCache::new(1);
        let wrong_out = pc
            .restore_with_diagnostic_for_adapter_with_draft(
                None,
                &mut restore_wrong_id,
                &prompt,
                false,
                Some(&id_b),
            )
            .unwrap();
        let wrong_r = wrong_out.restored.expect("KV hit even on draft mismatch");
        assert_eq!(wrong_r.reused, 3);
        assert!(wrong_r.block_draft.is_none());

        // Window-evicted snapshot (`rows = 4 < next = 6`): exact match at 6 works, earlier slice
        // at 3 returns `None` rather than serving truncated history.
        let evicted = BlockDraftPrefixSnapshot::dummy_for_test(id_a, 2, 2, 4, 4, 6);
        assert!(evicted.slice_to(6).unwrap().is_some());
        assert!(evicted.slice_to(3).unwrap().is_none());
    }
}
