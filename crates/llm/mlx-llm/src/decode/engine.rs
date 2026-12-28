//! The MLX speculative engine (epic sc-24432, story sc-24434).
//!
//! **One** decode loop for every MLX text decoder, mirroring Candle's `decode::engine`: the target
//! model sits behind [`SpeculativeTarget`], the proposal source behind [`Proposer`], the
//! cache-rollback policy behind [`CacheRollback`] and the token draws behind [`TokenSampler`]. It
//! replaces the Qwen35-only MTP loop (the pre-engine `qwen35_mtp` module, whose verify / accept /
//! rollback logic moved here) and the Causal-only prompt-lookup loop; with [`NoProposer`] it is the
//! token-at-a-time loop the provider runs when speculation is off, token-for-token identical to
//! [`generate`](super::generate) (tested below against that non-engine loop, so engine-vs-engine
//! agreement cannot hide a shared defect).
//!
//! ## One step
//! 1. **Propose** up to `K` drafts after `cur` (the last committed token, not yet in the cache),
//!    clamped so the commit cannot overrun the budget. A proposer draws any sampled drafts through
//!    the engine's [`DraftSampler`] — the same seeded sampler, knobs and (rewindable) constraint.
//! 2. **Verify** `[cur, d₁ … dₖ]` in one target forward. A step with no drafts runs the ordinary
//!    last-position forward ([`LogitsScope::Last`]), exactly the token-at-a-time loop's step;
//!    otherwise every position's logits ([`LogitsScope::All`]).
//! 3. **Decide** with `core_llm`'s policy: [`greedy_commit`] over the per-row argmax (one device ->
//!    host transfer, [`TokenSampler::argmax_rows`]) for a plain greedy run, the per-row host draw
//!    for a penalized or constrained greedy run, and the distribution-preserving
//!    [`accept_token`] rejection rule for a stochastic run (E1).
//! 4. **Recover** the cache to `[cur, accepted…]` through the target's [`CacheRollback`]: a
//!    [`Rollback::Direct`] truncation where the cache supports it — the softmax KV cache by
//!    offset ([`TruncateRollback`]), the Qwen35 hybrid by selecting its DeltaNet checkpoint
//!    ring's row for the last kept token and truncating its attention KV by offset
//!    ([`CheckpointRingRollback`], sc-24435) — else the cache is [`Rollback::Restored`] to the
//!    step start and the kept prefix is **replayed** in one forward ([`SnapshotRollback`], for a
//!    cache that can do neither). Both are counted.
//! 5. **Commit** through the shared event path: stop tokens, constraint advance, the caller's
//!    stop predicate and the budget, then the proposer reconciles its own state
//!    ([`Proposer::commit`]).
//!
//! Every run returns a [`DecodeReport`] naming the proposer, the depth, the verify steps and
//! accepted drafts, the recovery replays and the measured sampler path (E3); the provider adds the
//! request's fallback reasons (E2).
//!
//! ## Tree verification (feature SW-F328)
//! With [`EngineOptions::tree_rows`] set, a step asks the proposer for a candidate **tree**
//! ([`Proposer::propose_tree`]; the default is the linear proposal as one branch). A one-branch
//! tree takes the linear step above. A branching tree is verified in one target forward
//! ([`SpeculativeTarget::forward_tree`]: the anchor and every candidate, each row attending only
//! its ancestors at the RoPE position of its depth), walked from the anchor with `core_llm`'s tree
//! rules (greedy, or recursive rejection sampling over each row's children), and the target keeps
//! only the accepted branch ([`SpeculativeTarget::commit_tree`]: the softmax KV compacted into
//! place, the Qwen35 hybrid's DeltaNet state of the branch's last row). A failure after the
//! forward returns the cache to the step start ([`SpeculativeTarget::abort_tree`]).
//!
//! ## Extension points
//! A new proposal source (a draft model, a companion MTP head) is a [`Proposer`] impl; a cache that
//! can roll back per token (a DeltaNet checkpoint ring) is a [`CacheRollback`] impl returning
//! [`Rollback::Direct`], armed per step through [`CacheRollback::begin`]'s `&mut` cache; a
//! sampler is a [`TokenSampler`] impl handed to [`EngineOptions::sampler`] whose draws may stay
//! device-resident ([`SampledToken::Device`]) — the loop feeds the next forward from the array and
//! reads the id back only for the stop check, history, constraint and event; the default
//! [`MlxSampler`] draws greedy and temperature / top-k / top-p on the device, and the `off` loop
//! pipelines such draws ([`generate_speculative`], story sc-24439). Any step-only [`Decode`] model
//! runs the `off` loop through [`StepTarget`]. None of them touches this loop.
//!
//! The verify-vs-decode kernel caveat of [`speculative`](super::speculative) applies: a multi-token
//! verify rounds a few bf16 ULP differently from the single-token step, so on real weights a greedy
//! speculative run tracks, rather than bit-matches, the token-at-a-time run where a near-tie flips.

use std::borrow::Cow;
use std::time::Instant;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::{Array, Dtype};

use core_llm::speculative::tree::{greedy_tree_step, sampled_tree_step, walk_tree, TreeStep};
use core_llm::speculative::{accept_token, greedy_commit, Acceptance};
use core_llm::{
    ngram_peek_match_len, AdaptiveAction, AdaptiveSpeculativeController, AdaptiveSpeculativeReport,
    AdaptiveStepInput, AutoSpeculativePlan, CudaGraphsReport, DecodeClock, DecodePhaseTimings,
    DecodeReport, HostSampleReason, PathReport, PlainDecode, ProposerKind, SamplerPath,
    Speculative, StepCost, MAX_DRAFT_CATCHUP_TOKENS, MAX_MTP_CATCHUP_TOKENS,
    NGRAM_PEEK_WINDOW_TOKENS,
};
use core_llm::{DraftTree, TreeVerifyReport, TreeWalk};

use crate::decode::cancel::CancelFlag;
use crate::decode::speculative::SpeculativeStats;
use crate::decode::step_profile;
use crate::decode::stream::{
    ConstraintMask, FinishReason, GenerationConfig, GenerationOutput, GenerationTimer, StreamEvent,
};
use crate::decode::{BufferRelease, Decode};
use crate::error::{Error, Result};
use crate::models::{CausalLm, Qwen35Cache, Qwen35Model};
use crate::primitives::input_ids;
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};
pub use crate::primitives::sampler::SampledToken;
use crate::primitives::sampler::{
    acceptance_target, argmax_masked_rows_device, argmax_rows_array, argmax_rows_device,
    materialize_argmax_and_drafts, read_i32_array, sample_sparse_candidates,
    sample_with_packed_mask, sample_with_path, sample_with_processed_logprob, sampler_path,
    shape_sparse_candidates, verify_linear_device, verify_tree_device, DeviceDraftDist,
    PackedMaskSlice, SamplingParams, SplitMix64, TokenRng,
};

/// Constraint state that can be rewound after speculative exploration. The committed state is
/// advanced only by tokens that are actually emitted.
pub trait RewindableConstraintMask: ConstraintMask {
    /// Opaque checkpoint for the current committed state.
    fn checkpoint(&self) -> usize;
    /// Restore a checkpoint previously returned by [`Self::checkpoint`].
    fn rewind(&mut self, checkpoint: usize);
    /// Probe up to `max_len` consecutive deterministic tokens allowed by the constraint without
    /// mutating `self`. Empty when constrained grammar cannot deterministically jump forward.
    fn forced_tokens(&mut self, _max_len: usize) -> Vec<i32> {
        Vec::new()
    }
}

// ---------------------------------------------------------------------------------------------
// The target seam.
// ---------------------------------------------------------------------------------------------

/// Which positions' logits a target forward returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsScope {
    /// The last position only, `[1, vocab]` — prefill and the token-at-a-time step.
    Last,
    /// Every position, `[1, n, vocab]` — the verify step.
    All,
}

/// One target forward's outputs.
#[derive(Clone, Debug)]
pub struct TargetOutput {
    /// `[1, vocab]` for [`LogitsScope::Last`], `[1, n, vocab]` for [`LogitsScope::All`].
    pub logits: Array,
    /// The final-normalized hidden rows for every fed position, `[1, n, hidden]`, when asked for.
    pub hidden: Option<Array>,
}

/// How a [`CacheRollback`] recovered the cache after a verify step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollback {
    /// The cache now holds exactly the kept prefix (a truncation, or nothing to drop).
    Direct,
    /// The cache is back at the step start; the engine must replay the kept prefix.
    Restored,
}

/// The cache-rollback policy the engine recovers a partially accepted verify step through. A
/// strategy lives for one run; [`begin`](Self::begin) precedes every verify forward that carries
/// drafts and [`recover`](Self::recover) ends that step.
pub trait CacheRollback<C> {
    /// Stable lower-case label (`truncate`, `checkpoint_ring`, `snapshot_replay`).
    fn label(&self) -> &'static str;
    /// Remember whatever a later recovery needs, before the verify forward writes the cache. The
    /// cache is lent mutably so a strategy can arm per-step state inside it (a DeltaNet checkpoint
    /// ring, story sc-24435; a quantizing KV cache's exact-rollback window,
    /// [`KvCache::begin_speculation`], sc-20681).
    fn begin(&mut self, cache: &mut C) -> Result<()>;
    /// Keep the first `keep` positions after the verify forward, ending the step. `keep` is the
    /// step start plus `1 + accepted`, at most the cache's current length.
    fn recover(&mut self, cache: &mut C, keep: i32) -> Result<Rollback>;
}

/// The rollback of a target that only serves the token-at-a-time loop ([`NoProposer`]): that loop
/// never arms it (a step without drafts writes nothing to recover), and a recovery is refused,
/// never approximated — e.g. a sliding-window cache that evicts as it grows cannot rebuild a
/// rolled-back position.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoDraftRollback;

impl<C> CacheRollback<C> for NoDraftRollback {
    fn label(&self) -> &'static str {
        "none"
    }

    fn begin(&mut self, _: &mut C) -> Result<()> {
        Ok(())
    }

    fn recover(&mut self, _: &mut C, _: i32) -> Result<Rollback> {
        Err(Error::Unsupported(
            "this target decodes token-at-a-time; it never verifies drafts".into(),
        ))
    }
}

/// Direct rollback by [`KvCache::truncate`] — every softmax KV cache: dropping rejected positions
/// is bookkeeping, no forward. [`begin`](CacheRollback::begin) arms the cache's exact-rollback
/// window ([`KvCache::begin_speculation`]: a no-op on a dense cache, the unquantized step rows on
/// a compressed one, sc-20681) and every recovery truncates — to the current length too, which
/// closes that window — so a quantizing cache ends the step exactly as if only the kept positions
/// had been appended.
#[derive(Clone, Copy, Debug, Default)]
pub struct TruncateRollback;

impl<C: KvCache> CacheRollback<C> for TruncateRollback {
    fn label(&self) -> &'static str {
        "truncate"
    }

    fn begin(&mut self, cache: &mut C) -> Result<()> {
        cache.begin_speculation()
    }

    fn recover(&mut self, cache: &mut C, keep: i32) -> Result<Rollback> {
        cache.truncate(keep.min(cache.offset()))?;
        Ok(Rollback::Direct)
    }
}

/// Snapshot-and-replay rollback for a cache that can neither truncate nor checkpoint: the step
/// start is cloned before the verify forward — MLX arrays are refcounted, so the clone itself is
/// cheap, but while it is held every in-place KV write copies its block — and a partial acceptance
/// restores it, after which the engine replays the kept prefix. The snapshot is released at the
/// end of every step. No shipped target uses it since the Qwen35 hybrid rolls back through its
/// checkpoint ring ([`CheckpointRingRollback`]); it remains the generic fallback the
/// [`Rollback::Restored`] path serves.
#[derive(Clone, Debug)]
pub struct SnapshotRollback<C> {
    snapshot: Option<C>,
}

impl<C> Default for SnapshotRollback<C> {
    fn default() -> Self {
        Self { snapshot: None }
    }
}

impl<C: Clone + KvCache> CacheRollback<C> for SnapshotRollback<C> {
    fn label(&self) -> &'static str {
        "snapshot_replay"
    }

    fn begin(&mut self, cache: &mut C) -> Result<()> {
        self.snapshot = Some(cache.clone());
        Ok(())
    }

    fn recover(&mut self, cache: &mut C, keep: i32) -> Result<Rollback> {
        let snapshot = self.snapshot.take();
        if keep >= cache.offset() {
            return Ok(Rollback::Direct);
        }
        // Moved, not cloned: the replay then writes the restored buffers in place.
        *cache = snapshot.ok_or_else(|| {
            Error::Msg("SnapshotRollback: recover without a step-start snapshot".into())
        })?;
        Ok(Rollback::Restored)
    }
}

/// Direct rollback for the Qwen35 hybrid through its DeltaNet checkpoint ring (sc-24435):
/// [`begin`](CacheRollback::begin) opens a checkpoint window at the step start, so every forward
/// until the recovery — the verify forward, or a draft model's several proposal forwards — keeps
/// each token's recurrent + conv state, and [`recover`](CacheRollback::recover) truncates to the
/// kept prefix and closes the window: the DeltaNet layers select the state kept at the last kept
/// position and the attention KV drops the rejected positions by offset. No replay forward, and no
/// snapshot: the cache is never cloned, so the forwards write the attention KV block in place.
///
/// The window is armed for `width + 1` tokens — a full verify step of `width` drafts, or a draft
/// model's proposal of fewer single-token forwards — the most
/// [`Qwen35Model::checkpoint_ring_bytes`] prices for `width`; a forward past it is refused
/// ([`Error::CheckpointWindowFull`]) rather than growing the ring unpriced.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointRingRollback {
    max_tokens: i32,
}

impl CheckpointRingRollback {
    /// The ring rollback for a run of up to `width` drafts per step.
    pub fn new(width: usize) -> Self {
        let max_tokens = i32::try_from(width).map_or(i32::MAX, |w| w.saturating_add(1));
        Self { max_tokens }
    }
}

impl CacheRollback<Qwen35Cache> for CheckpointRingRollback {
    fn label(&self) -> &'static str {
        "checkpoint_ring"
    }

    fn begin(&mut self, cache: &mut Qwen35Cache) -> Result<()> {
        cache.arm_checkpoints(self.max_tokens);
        Ok(())
    }

    fn recover(&mut self, cache: &mut Qwen35Cache, keep: i32) -> Result<Rollback> {
        // Also closes the window when everything was kept (`keep == offset`).
        cache.truncate(keep)?;
        Ok(Rollback::Direct)
    }
}

/// A target model the engine verifies against.
pub trait SpeculativeTarget {
    /// The target's decode cache.
    type Cache;
    /// How a partially accepted verify step is recovered.
    type Rollback: CacheRollback<Self::Cache>;

    /// Terminal markers that must reach the reply stream as generated tokens.
    /// Unlike excluded stop tokens, these end verification *after* the marker.
    fn inclusive_stops(&self) -> &'static [u32] {
        &[]
    }

    /// A fresh, empty cache.
    fn new_cache(&self) -> Self::Cache;
    /// Positions the cache holds — the next forward's first cache position.
    fn cache_len(&self, cache: &Self::Cache) -> i32;
    /// A fresh rollback strategy for one run proposing up to `width` drafts per verify step (so
    /// a verify forward carries at most `width + 1` tokens).
    fn rollback(&self, width: usize) -> Self::Rollback;
    /// Run the `[1, n]` int32 token `ids` through the target, appending them to `cache`.
    /// `rope_offset` is the RoPE position of the first id (the cache length plus any multimodal
    /// continuation shift). The ids are an array, not a host slice, so a step's input can be a
    /// device-resident [`SampledToken`] that was never read back (the pipelining seam).
    fn forward(
        &self,
        cache: &mut Self::Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput>;
    /// Score each linear verification row with ordinary one-token decode kernels.
    fn linear_verify_per_row(&self) -> bool {
        false
    }

    /// Verify the anchor and all linear drafts, returning their rows and the number of target
    /// passes. Most targets score the block together.
    fn forward_linear_verify(
        &self,
        cache: &mut Self::Cache,
        ids: &Array,
        rope_offset: i32,
        want_hidden: bool,
    ) -> Result<(TargetOutput, usize)> {
        use mlx_rs::ops::indexing::TryIndexOp;
        if !self.linear_verify_per_row() {
            return Ok((
                self.forward(cache, ids, rope_offset, LogitsScope::All, want_hidden)?,
                1,
            ));
        }
        let mut logits = Vec::new();
        let mut hidden = Vec::new();
        for i in 0..ids.shape()[1] {
            let id = ids.try_index((.., i..i + 1))?;
            let row = self.forward(cache, &id, rope_offset + i, LogitsScope::Last, want_hidden)?;
            logits.push(row.logits);
            hidden.extend(row.hidden);
        }
        let passes = logits.len();
        Ok((
            TargetOutput {
                logits: mlx_rs::ops::stack_axis(&logits, 1)?,
                hidden: if want_hidden {
                    Some(mlx_rs::ops::concatenate_axis(&hidden, 1)?)
                } else {
                    None
                },
            },
            passes,
        ))
    }

    /// The KV cache label for the report (`growing`).
    fn kv_cache_label(&self) -> &'static str {
        "growing"
    }
    /// How attention is computed, for the report (`gqa`, `expanded`).
    fn attention_label(&self) -> &'static str;

    /// Why this target cannot verify a candidate tree on `cache`, or `None` when it can (feature
    /// SW-F328). A tree request on a target that cannot verifies linearly, the reason named.
    fn tree_unsupported(&self, _cache: &Self::Cache) -> Option<String> {
        Some("this target verifies only linear proposals".into())
    }

    /// The dtype of the additive tree mask ([`TreeInputs::mask`]) — the activation dtype.
    fn tree_mask_dtype(&self) -> Dtype {
        Dtype::Bfloat16
    }

    /// Verify the tree `inputs` in one forward (feature SW-F328), appending every row to `cache`
    /// with ancestor-only visibility; returns every row's logits `[1, rows, vocab]` (and hidden
    /// rows when asked). The cache holds all rows until [`commit_tree`](Self::commit_tree) keeps
    /// one branch or [`abort_tree`](Self::abort_tree) drops them.
    fn forward_tree(
        &self,
        _cache: &mut Self::Cache,
        _inputs: &TreeInputs,
        _want_hidden: bool,
    ) -> Result<TargetOutput> {
        Err(Error::Unsupported(
            "this target verifies only linear proposals".into(),
        ))
    }

    /// Keep the tree branch `path` (rows from the anchor) of the tree forward that started at
    /// cache position `base`: the cache then equals a linear decode of the branch.
    fn commit_tree(&self, _cache: &mut Self::Cache, _base: i32, _path: &[usize]) -> Result<()> {
        Err(Error::Unsupported(
            "this target verifies only linear proposals".into(),
        ))
    }

    /// Return the cache to position `base`, before a tree forward that will not be committed.
    fn abort_tree(&self, _cache: &mut Self::Cache, _base: i32) -> Result<()> {
        Ok(())
    }

    /// Bytes a tree forward's pending per-row state holds beside the cache (the hybrid's
    /// per-row recurrent states); the engine adds the mask's.
    fn tree_workspace_bytes(&self, _cache: &Self::Cache) -> u64 {
        0
    }
}

/// One tree verify forward's inputs (feature SW-F328): the anchor then every candidate in row
/// order, each row's RoPE position (the anchor's plus its depth), the additive ancestor-only
/// mask over `[cache ‖ rows]` and the tree's parent rows.
pub struct TreeInputs {
    /// `[1, rows]` int32 ids.
    pub ids: Array,
    /// Each row's RoPE position.
    pub positions: Vec<i32>,
    /// `[1, 1, rows, base + rows]`: `0` where a row may attend, `-inf` elsewhere.
    pub mask: Array,
    /// Each candidate's parent row (`parents[r - 1]` for row `r`).
    pub parents: Vec<usize>,
}

impl TreeInputs {
    /// The inputs of `tree` after `anchor`, the anchor at cache position `base` and RoPE
    /// position `rope_offset`, with the mask in `dtype`.
    pub fn new(
        tree: &DraftTree,
        anchor: i32,
        base: i32,
        rope_offset: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        let rows = tree.rows();
        let mut ids = Vec::with_capacity(rows);
        ids.push(anchor);
        ids.extend(tree.nodes().iter().map(|n| n.token));
        let positions = tree.depths().into_iter().map(|d| rope_offset + d).collect();
        let prefix = base.max(0) as usize;
        let cols = prefix + rows;
        let visible = tree.visibility();
        let mut mask = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..rows {
                if !visible[i * rows + j] {
                    mask[i * cols + prefix + j] = f32::NEG_INFINITY;
                }
            }
        }
        Ok(Self {
            ids: input_ids(&ids),
            positions,
            mask: Array::from_slice(&mask, &[1, 1, rows as i32, cols as i32]).as_dtype(dtype)?,
            parents: tree.nodes().iter().map(|n| n.parent).collect(),
        })
    }
}

impl SpeculativeTarget for CausalLm {
    type Cache = ContiguousKvCache;
    type Rollback = TruncateRollback;

    fn inclusive_stops(&self) -> &'static [u32] {
        if self.config().architecture == crate::config::Architecture::Glimmer {
            &core_llm::glimmer::EOS_IDS
        } else {
            &[]
        }
    }

    fn new_cache(&self) -> ContiguousKvCache {
        CausalLm::new_cache(self)
    }

    fn cache_len(&self, cache: &ContiguousKvCache) -> i32 {
        cache.offset()
    }

    fn rollback(&self, _: usize) -> TruncateRollback {
        TruncateRollback
    }

    fn forward(
        &self,
        cache: &mut ContiguousKvCache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        if want_hidden {
            return Err(Error::Msg(
                "CausalLm: the speculative target does not return hidden states".into(),
            ));
        }
        let logits = match scope {
            LogitsScope::Last => self.decode_logits(ids, cache, rope_offset)?,
            LogitsScope::All => self.decode_logits_all(ids, cache, rope_offset)?,
        };
        Ok(TargetOutput {
            logits,
            hidden: None,
        })
    }

    fn attention_label(&self) -> &'static str {
        // `sdpa_capped` leaves the fused native-GQA kernel for the eager, K/V-expanded path when
        // the scores are soft-capped or the MLA q/k and v head dims differ.
        let cfg = self.config();
        let mla_split = cfg
            .mla
            .is_some_and(|m| m.qk_nope_head_dim + m.qk_rope_head_dim != m.v_head_dim);
        if cfg.attn_logit_softcap.is_some() || mla_split {
            "expanded"
        } else {
            "gqa"
        }
    }

    fn tree_unsupported(&self, _: &ContiguousKvCache) -> Option<String> {
        CausalLm::tree_unsupported(self).map(str::to_string)
    }

    fn tree_mask_dtype(&self) -> Dtype {
        self.compute_dtype()
    }

    fn forward_tree(
        &self,
        cache: &mut ContiguousKvCache,
        inputs: &TreeInputs,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        causal_forward_tree(self, cache, inputs, want_hidden)
    }

    fn commit_tree(&self, cache: &mut ContiguousKvCache, base: i32, path: &[usize]) -> Result<()> {
        cache.compact_tail(base, &path_rows(path))
    }

    fn abort_tree(&self, cache: &mut ContiguousKvCache, base: i32) -> Result<()> {
        cache.truncate(base.min(cache.offset()))
    }
}

/// The causal decoder's tree forward over any KV cache that keeps a tree branch.
fn causal_forward_tree(
    model: &CausalLm,
    cache: &mut dyn KvCache,
    inputs: &TreeInputs,
    want_hidden: bool,
) -> Result<TargetOutput> {
    if want_hidden {
        return Err(Error::Msg(
            "CausalLm: the speculative target does not return hidden states".into(),
        ));
    }
    Ok(TargetOutput {
        logits: model.decode_logits_tree(&inputs.ids, cache, &inputs.positions, &inputs.mask)?,
        hidden: None,
    })
}

fn path_rows(path: &[usize]) -> Vec<i32> {
    path.iter().map(|&r| r as i32).collect()
}

impl SpeculativeTarget for Qwen35Model {
    type Cache = Qwen35Cache;
    type Rollback = CheckpointRingRollback;

    fn new_cache(&self) -> Qwen35Cache {
        Qwen35Model::new_cache(self)
    }

    fn cache_len(&self, cache: &Qwen35Cache) -> i32 {
        cache.offset()
    }

    fn rollback(&self, width: usize) -> CheckpointRingRollback {
        CheckpointRingRollback::new(width)
    }

    fn forward(
        &self,
        cache: &mut Qwen35Cache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        // A forward that fails part-way leaves a pending boundary capture (sc-24446) in the
        // DeltaNet layers it never reached: drop it, so no later forward on this cache captures
        // a stale boundary.
        let out = (|| -> Result<TargetOutput> {
            Ok(match (scope, want_hidden) {
                (LogitsScope::Last, false) => TargetOutput {
                    logits: self.decode_logits(ids, cache, rope_offset)?,
                    hidden: None,
                },
                (LogitsScope::All, false) => TargetOutput {
                    logits: self.forward(ids, cache, rope_offset)?,
                    hidden: None,
                },
                (LogitsScope::Last, true) => {
                    let (hidden, logits) =
                        self.prefill_hidden_and_last_logits(ids, cache, rope_offset)?;
                    TargetOutput {
                        logits,
                        hidden: Some(hidden),
                    }
                }
                (LogitsScope::All, true) => {
                    let (hidden, logits) = self.hidden_and_logits(ids, cache, rope_offset)?;
                    TargetOutput {
                        logits,
                        hidden: Some(hidden),
                    }
                }
            })
        })();
        if out.is_err() {
            cache.clear_boundary_capture();
        }
        out
    }

    fn linear_verify_per_row(&self) -> bool {
        // Multirow reductions can round differently and carry that change into retained KV
        // and DeltaNet states even when all drafts were rejected.
        self.supports_qwen4_lora()
    }

    fn attention_label(&self) -> &'static str {
        "gqa"
    }

    fn tree_unsupported(&self, _: &Qwen35Cache) -> Option<String> {
        self.config()
            .qwen4
            .as_ref()
            .map(|_| crate::models::qwen35::QWEN4_TREE_UNSUPPORTED.into())
    }

    fn tree_mask_dtype(&self) -> Dtype {
        self.compute_dtype()
    }

    fn forward_tree(
        &self,
        cache: &mut Qwen35Cache,
        inputs: &TreeInputs,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        let plan = std::sync::Arc::new(crate::primitives::gated_delta::TreePlan::from_parents(
            &inputs.parents,
        ));
        let (logits, hidden) = Qwen35Model::forward_tree(
            self,
            &inputs.ids,
            cache,
            &inputs.positions,
            plan,
            &inputs.mask,
            want_hidden,
        )?;
        if let Some(hidden) = hidden.as_ref() {
            MlxExecPolicy::new().materialize_all([hidden, &logits])?;
        }
        Ok(TargetOutput { logits, hidden })
    }

    fn commit_tree(&self, cache: &mut Qwen35Cache, base: i32, path: &[usize]) -> Result<()> {
        cache.commit_tree(base, path)
    }

    fn abort_tree(&self, cache: &mut Qwen35Cache, base: i32) -> Result<()> {
        cache.abort_tree(base)
    }

    fn tree_workspace_bytes(&self, cache: &Qwen35Cache) -> u64 {
        cache.tree_bytes()
    }
}

/// Any token-at-a-time [`Decode`] model as an engine target — the image-conditioned decoders
/// (StarVector's GPTBigCode / StarCoder2) whose prefill is caller-spliced embeddings and which only
/// expose a last-position step. It runs the engine's `off` loop ([`NoProposer`]); a verify forward
/// over drafts is refused, never approximated. Rollback is [`KvCache::truncate`].
pub struct StepTarget<'a>(pub &'a dyn Decode);

impl<'c> CacheRollback<Box<dyn KvCache + 'c>> for TruncateRollback {
    fn label(&self) -> &'static str {
        "truncate"
    }

    fn begin(&mut self, cache: &mut Box<dyn KvCache + 'c>) -> Result<()> {
        cache.begin_speculation()
    }

    fn recover(&mut self, cache: &mut Box<dyn KvCache + 'c>, keep: i32) -> Result<Rollback> {
        let keep = keep.min(cache.offset());
        cache.truncate(keep)?;
        Ok(Rollback::Direct)
    }
}

impl SpeculativeTarget for StepTarget<'_> {
    type Cache = Box<dyn KvCache>;
    type Rollback = TruncateRollback;

    fn new_cache(&self) -> Box<dyn KvCache> {
        self.0.make_cache()
    }

    fn cache_len(&self, cache: &Box<dyn KvCache>) -> i32 {
        cache.offset()
    }

    fn rollback(&self, _: usize) -> TruncateRollback {
        TruncateRollback
    }

    fn forward(
        &self,
        cache: &mut Box<dyn KvCache>,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        if want_hidden {
            return Err(Error::Msg(
                "step-only target does not return hidden states".into(),
            ));
        }
        match scope {
            LogitsScope::Last => Ok(TargetOutput {
                logits: self.0.step(ids, cache.as_mut(), rope_offset)?,
                hidden: None,
            }),
            LogitsScope::All => Err(Error::Msg("step-only target cannot verify drafts".into())),
        }
    }

    fn attention_label(&self) -> &'static str {
        // The engine sees only `Decode::step`; how the wrapped model attends is not visible here.
        "opaque"
    }
}

/// A causal decoder over a **caller-chosen KV cache representation** — the compressed
/// group-affine and paged packed caches (epic sc-20669) as well as the dense one — as an engine
/// target, so the compressed cache runs every engine path: the pipelined token-at-a-time loop,
/// prompt-lookup and draft-model verification and the acceptance monitor. A verify step arms the
/// cache's exact-rollback window before the forward ([`KvCache::begin_speculation`], through
/// [`TruncateRollback`]) and truncates to the kept prefix after it, so a quantizing cache rolls
/// back exactly (sc-20681).
pub struct DynCacheTarget<'m>(pub &'m CausalLm);

impl<'m> SpeculativeTarget for DynCacheTarget<'m> {
    type Cache = Box<dyn KvCache + 'm>;
    type Rollback = TruncateRollback;

    fn new_cache(&self) -> Box<dyn KvCache + 'm> {
        Box::new(self.0.new_cache())
    }

    fn cache_len(&self, cache: &Box<dyn KvCache + 'm>) -> i32 {
        cache.offset()
    }

    fn rollback(&self, _: usize) -> TruncateRollback {
        TruncateRollback
    }

    fn forward(
        &self,
        cache: &mut Box<dyn KvCache + 'm>,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        if want_hidden {
            return Err(Error::Msg(
                "CausalLm: the speculative target does not return hidden states".into(),
            ));
        }
        let logits = match scope {
            LogitsScope::Last => self.0.decode_logits(ids, cache.as_mut(), rope_offset)?,
            LogitsScope::All => self.0.decode_logits_all(ids, cache.as_mut(), rope_offset)?,
        };
        Ok(TargetOutput {
            logits,
            hidden: None,
        })
    }

    fn attention_label(&self) -> &'static str {
        SpeculativeTarget::attention_label(self.0)
    }

    fn tree_unsupported(&self, cache: &Box<dyn KvCache + 'm>) -> Option<String> {
        if let Some(why) = CausalLm::tree_unsupported(self.0) {
            return Some(why.into());
        }
        (!cache.supports_tree_verify())
            .then(|| "this KV cache representation cannot keep an arbitrary tree branch".into())
    }

    fn tree_mask_dtype(&self) -> Dtype {
        self.0.compute_dtype()
    }

    fn forward_tree(
        &self,
        cache: &mut Box<dyn KvCache + 'm>,
        inputs: &TreeInputs,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        causal_forward_tree(self.0, cache.as_mut(), inputs, want_hidden)
    }

    fn commit_tree(
        &self,
        cache: &mut Box<dyn KvCache + 'm>,
        base: i32,
        path: &[usize],
    ) -> Result<()> {
        cache.compact_tail(base, &path_rows(path))
    }

    fn abort_tree(&self, cache: &mut Box<dyn KvCache + 'm>, base: i32) -> Result<()> {
        let keep = base.min(cache.offset());
        cache.truncate(keep)
    }
}

/// A caller's `&mut dyn KvCache` as an owned [`DynCacheTarget`] cache: every [`KvCache`] method
/// forwards to the borrowed cache, so the engine drives the caller's representation itself (its
/// packed attention, prefix import, speculation window and evidence included).
pub(crate) struct BorrowedCache<'c>(pub(crate) &'c mut dyn KvCache);

impl KvCache for BorrowedCache<'_> {
    fn preflight_packed(&self, query_length: usize, mask: bool) -> crate::primitives::CacheRoute {
        self.0.preflight_packed(query_length, mask)
    }

    fn try_packed_attention(
        &mut self,
        layer: usize,
        query: &Array,
        keys: &Array,
        values: &Array,
        mask: crate::primitives::PackedAttentionMask,
        scale: f32,
        retained_for_sharing: bool,
    ) -> Result<Option<Array>> {
        self.0.try_packed_attention(
            layer,
            query,
            keys,
            values,
            mask,
            scale,
            retained_for_sharing,
        )
    }

    fn import_prefix(&mut self, layers: &[(Array, Array)]) -> Result<bool> {
        self.0.import_prefix(layers)
    }

    fn prepare_dense_fallback(&mut self, operation: &str, reason: &str) -> Result<()> {
        self.0.prepare_dense_fallback(operation, reason)
    }

    fn packed_evidence(&self) -> Option<crate::primitives::PackedCacheEvidence> {
        self.0.packed_evidence()
    }

    fn compressed_storage(&self) -> Result<Option<crate::primitives::CompressedCacheStorage>> {
        self.0.compressed_storage()
    }

    fn compressed_dense_fallback(&self) -> Option<&ContiguousKvCache> {
        self.0.compressed_dense_fallback()
    }

    fn update(&mut self, layer: usize, keys: &Array, values: &Array) -> Result<(Array, Array)> {
        self.0.update(layer, keys, values)
    }

    fn offset(&self) -> i32 {
        self.0.offset()
    }

    fn batch_size(&self) -> i32 {
        self.0.batch_size()
    }

    fn num_layers(&self) -> usize {
        self.0.num_layers()
    }

    fn retain_sequences(&mut self, keep: &[i32]) -> Result<()> {
        self.0.retain_sequences(keep)
    }

    fn truncate(&mut self, len: i32) -> Result<()> {
        self.0.truncate(len)
    }

    fn reset(&mut self) -> Result<()> {
        self.0.reset()
    }

    fn begin_speculation(&mut self) -> Result<()> {
        self.0.begin_speculation()
    }

    fn record_events(&mut self) {
        self.0.record_events()
    }

    fn supports_tree_verify(&self) -> bool {
        self.0.supports_tree_verify()
    }

    fn compact_tail(&mut self, base: i32, rows: &[i32]) -> Result<()> {
        self.0.compact_tail(base, rows)
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self.0.as_any_mut()
    }
}

// ---------------------------------------------------------------------------------------------
// The sampler seam.
// ---------------------------------------------------------------------------------------------

/// The engine's token draws — the seam a device sampler plugs in behind. Every draw is recorded,
/// so [`path`](Self::path) is measured rather than inferred from the request.
pub trait TokenSampler {
    /// Resolve the actual prefilled history boundary afresh for every request.
    fn begin_generation(&mut self, prompt_len: usize) -> Result<()> {
        let _ = prompt_len;
        if self.params().presence_penalty_generated_only {
            return Err(Error::Msg(
                "custom sampler does not support generated-only presence penalty".into(),
            ));
        }
        Ok(())
    }

    /// The sampling knobs.
    fn params(&self) -> &SamplingParams;
    /// Draw one token from a `[1, vocab]` (or `[vocab]`) logits row given the running `history`
    /// (the penalty window) and an optional constraint mask. A sampler may return the token
    /// device-resident ([`SampledToken::Device`]); the engine resolves it only where it must.
    fn sample(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<SampledToken>;
    /// The argmax of every row of `[1, n, vocab]` — the plain-greedy verify decision.
    fn argmax_rows(&mut self, logits: &Array) -> Result<Vec<i32>>;
    /// Lazy `[n]` `Int32` argmax array of every row of `[1, n, vocab]` for combined device
    /// read-back (SW-7353 AC1).
    fn argmax_rows_array(&mut self, logits: &Array) -> Result<Array> {
        let ids = self.argmax_rows(logits)?;
        let n =
            i32::try_from(ids.len()).map_err(|_| Error::Msg("argmax rows overflow i32".into()))?;
        Ok(Array::from_slice(&ids, &[n]))
    }
    /// The shaped distribution of one row, never empty: the acceptance test's target `p` and a
    /// sampled draft's proposal `q`.
    fn distribution(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<Vec<(i32, f32)>>;
    /// One uniform `[0, 1)` draw from the seeded stream.
    fn uniform(&mut self) -> f32;
    /// Where the run's draws happened: `Host(reason)` if any was on the host (the latest host
    /// reason), `Device` if all were on the device, `None` if nothing was drawn.
    fn path(&self) -> Option<SamplerPath>;
    /// Whether a draw reads the `history` window (a repetition / presence penalty). The engine
    /// pipelines only a sampler that does not: a look-ahead draw is made before the token it
    /// follows is known on the host, so its history is one token short. Conservatively `true`.
    fn reads_history(&self) -> bool {
        true
    }
    /// Whether this sampler supports on-device packed-bitmask / penalty verification.
    fn supports_device_verify(&self) -> bool {
        false
    }
    /// Draw one token with a compact packed `u32` allow bitset (falls back to unpacked host slice
    /// for custom sampler implementations).
    fn sample_packed(
        &mut self,
        logits: &Array,
        history: &[i32],
        mask: Option<PackedMaskSlice<'_>>,
    ) -> Result<SampledToken> {
        let vocab = *logits.shape().last().unwrap_or(&0) as usize;
        let bool_mask = mask.map(|m| {
            (0..vocab)
                .map(|i| {
                    let w = m.words.get(i >> 5).copied().unwrap_or(0);
                    ((w >> (i & 31)) & 1) != 0
                })
                .collect::<Vec<bool>>()
        });
        self.sample(logits, history, bool_mask.as_deref())
    }
    /// Batched masked/penalized greedy argmax across verify rows.
    fn argmax_masked_rows(
        &mut self,
        logits: &Array,
        base_history: &[i32],
        extra_histories: &[&[i32]],
        masks: &[Option<PackedMaskSlice<'_>>],
    ) -> Result<Vec<i32>> {
        let _ = (logits, base_history, extra_histories, masks);
        Err(Error::Unsupported(
            "sampler does not support batched masked device argmax".into(),
        ))
    }
    /// On-device linear speculative verification.
    fn verify_linear(
        &mut self,
        logits: &Array,
        draft_ids: &[i32],
        draft_dists: &[DeviceDraftDist<'_>],
        base_history: &[i32],
        stop_tokens: &[i32],
        masks: &[Option<PackedMaskSlice<'_>>],
    ) -> Result<(Vec<i32>, usize)> {
        let _ = (
            logits,
            draft_ids,
            draft_dists,
            base_history,
            stop_tokens,
            masks,
        );
        Err(Error::Unsupported(
            "sampler does not support on-device linear speculative verification".into(),
        ))
    }
    /// On-device tree speculative verification.
    fn verify_tree(
        &mut self,
        logits: &Array,
        tree: &DraftTree,
        base_history: &[i32],
        extra_histories: &[&[i32]],
        stop_tokens: &[i32],
        masks: &[Option<PackedMaskSlice<'_>>],
    ) -> Result<TreeWalk> {
        let _ = (
            logits,
            tree,
            base_history,
            extra_histories,
            stop_tokens,
            masks,
        );
        Err(Error::Unsupported(
            "sampler does not support on-device tree speculative verification".into(),
        ))
    }
}

/// Opt-in policy-sample recording sampler for RL rollout capture (`SW-7298`).
///
/// Installed on the engine's token-at-a-time loop only when `TextLlmRequest::capture_policy_trace`
/// is enabled. Every draw records the exact `(token_id, ln P_processed(token_id))` from the
/// identical post-constraint / post-penalty / post-temperature / post-top-k / post-top-p
/// distribution used to draw the token, including any sampled terminating EOS/stop token.
#[derive(Clone, Debug)]
pub struct PolicyTraceSampler {
    params: SamplingParams,
    rng: SplitMix64,
    sampled_token_ids: Vec<u32>,
    processed_logprobs: Vec<f32>,
    draws: u64,
}

impl PolicyTraceSampler {
    /// Build a policy trace sampler from a [`GenerationConfig`], observing the execution seed once.
    pub fn from_config(config: &GenerationConfig) -> Self {
        Self {
            params: config.sampling,
            rng: SplitMix64::new(config.execution_seed()),
            sampled_token_ids: Vec::with_capacity(config.max_new_tokens.min(4096)),
            processed_logprobs: Vec::with_capacity(config.max_new_tokens.min(4096)),
            draws: 0,
        }
    }

    /// Consume the sampler and return `(sampled_token_ids, processed_logprobs)` in draw order.
    pub fn into_samples(self) -> (Vec<u32>, Vec<f32>) {
        (self.sampled_token_ids, self.processed_logprobs)
    }
}

impl TokenSampler for PolicyTraceSampler {
    fn begin_generation(&mut self, prompt_len: usize) -> Result<()> {
        self.params.presence_penalty_prompt_len = prompt_len;
        core_llm::token_execution::observe_token_prompt_boundary(prompt_len);
        Ok(())
    }

    fn params(&self) -> &SamplingParams {
        &self.params
    }

    fn sample(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<SampledToken> {
        let (tok, logprob) =
            sample_with_processed_logprob(logits, history, &self.params, &mut self.rng, allowed)?;
        self.sampled_token_ids.push(tok as u32);
        self.processed_logprobs.push(logprob);
        self.draws += 1;
        Ok(SampledToken::Host(tok))
    }

    fn argmax_rows(&mut self, logits: &Array) -> Result<Vec<i32>> {
        let rows = argmax_rows_device(logits)?;
        Ok(rows)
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

    fn path(&self) -> Option<SamplerPath> {
        (self.draws > 0).then_some(SamplerPath::Host(HostSampleReason::Reference))
    }

    fn reads_history(&self) -> bool {
        true
    }

    fn supports_device_verify(&self) -> bool {
        false
    }
}

/// The MLX sampler: the shared decode sampler [`sample_with_path`] with the seeded [`SplitMix64`].
/// Every non-degenerate draw — including packed-bitmask constraints and repetition/presence
/// penalties — runs on the device when [`DEVICE_SAMPLER`](crate::switches::DEVICE_SAMPLER) is on;
/// only degenerate temperatures and disabled device sampler fallbacks draw on the host. Every draw
/// is recorded at the branch that ran.
#[derive(Clone, Debug)]
pub struct MlxSampler {
    params: SamplingParams,
    rng: SplitMix64,
    device_draws: u64,
    host_draws: u64,
    last_host: Option<HostSampleReason>,
}

impl MlxSampler {
    /// A sampler for `params` seeded with `seed`.
    pub fn new(params: SamplingParams, seed: u64) -> Self {
        Self {
            params,
            rng: SplitMix64::new(seed),
            device_draws: 0,
            host_draws: 0,
            last_host: None,
        }
    }

    /// The sampler a [`GenerationConfig`] asks for (its knobs, its seed or a fresh one) — the same
    /// seeded stream [`generate`](super::generate) draws from.
    pub fn from_config(config: &GenerationConfig) -> Self {
        Self::new(config.sampling, config.execution_seed())
    }

    fn penalized(&self) -> bool {
        self.params.is_penalized()
    }

    fn note_host(&mut self, reason: HostSampleReason) {
        self.host_draws += 1;
        self.last_host = Some(reason);
    }

    fn note(&mut self, path: SamplerPath) {
        match path {
            SamplerPath::Device => self.device_draws += 1,
            SamplerPath::Host(reason) => self.note_host(reason),
        }
    }
}

impl TokenSampler for MlxSampler {
    fn begin_generation(&mut self, prompt_len: usize) -> Result<()> {
        self.params.presence_penalty_prompt_len = prompt_len;
        core_llm::token_execution::observe_token_prompt_boundary(prompt_len);
        Ok(())
    }

    fn params(&self) -> &SamplingParams {
        &self.params
    }

    fn sample(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<SampledToken> {
        let (token, path) =
            sample_with_path(logits, history, &self.params, &mut self.rng, allowed)?;
        self.note(path);
        Ok(token)
    }

    fn argmax_rows(&mut self, logits: &Array) -> Result<Vec<i32>> {
        let rows = argmax_rows_device(logits)?;
        self.device_draws += rows.len() as u64;
        Ok(rows)
    }

    fn argmax_rows_array(&mut self, logits: &Array) -> Result<Array> {
        let count = {
            let shape = logits.shape();
            if shape.len() <= 1 {
                1
            } else {
                shape[..shape.len() - 1].iter().product::<i32>().max(0) as u64
            }
        };
        self.device_draws += count;
        argmax_rows_array(logits)
    }

    fn distribution(
        &mut self,
        logits: &Array,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<Vec<(i32, f32)>> {
        self.note_host(if allowed.is_some() {
            HostSampleReason::Constraint
        } else if self.penalized() {
            HostSampleReason::Penalty
        } else {
            HostSampleReason::SpeculativeDistribution
        });
        acceptance_target(logits, history, &self.params, allowed)
    }

    fn uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }

    fn path(&self) -> Option<SamplerPath> {
        match (self.host_draws, self.device_draws) {
            (0, 0) => None,
            (0, _) => Some(SamplerPath::Device),
            _ => self.last_host.map(SamplerPath::Host),
        }
    }

    fn reads_history(&self) -> bool {
        self.penalized()
    }

    fn supports_device_verify(&self) -> bool {
        sampler_path(&self.params, true) == SamplerPath::Device
    }

    fn sample_packed(
        &mut self,
        logits: &Array,
        history: &[i32],
        mask: Option<PackedMaskSlice<'_>>,
    ) -> Result<SampledToken> {
        let (token, path) =
            sample_with_packed_mask(logits, history, &self.params, &mut self.rng, mask)?;
        self.note(path);
        Ok(token)
    }

    fn argmax_masked_rows(
        &mut self,
        logits: &Array,
        base_history: &[i32],
        extra_histories: &[&[i32]],
        masks: &[Option<PackedMaskSlice<'_>>],
    ) -> Result<Vec<i32>> {
        let ids =
            argmax_masked_rows_device(logits, base_history, extra_histories, &self.params, masks)?;
        self.device_draws += ids.len() as u64;
        Ok(ids)
    }

    fn verify_linear(
        &mut self,
        logits: &Array,
        draft_ids: &[i32],
        draft_dists: &[DeviceDraftDist<'_>],
        base_history: &[i32],
        stop_tokens: &[i32],
        masks: &[Option<PackedMaskSlice<'_>>],
    ) -> Result<(Vec<i32>, usize)> {
        let res = verify_linear_device(
            logits,
            draft_ids,
            draft_dists,
            base_history,
            &self.params,
            stop_tokens,
            &mut self.rng,
            masks,
        )?;
        self.device_draws += res.0.len().max(1) as u64;
        Ok(res)
    }

    fn verify_tree(
        &mut self,
        logits: &Array,
        tree: &DraftTree,
        base_history: &[i32],
        extra_histories: &[&[i32]],
        stop_tokens: &[i32],
        masks: &[Option<PackedMaskSlice<'_>>],
    ) -> Result<TreeWalk> {
        let walk = verify_tree_device(
            logits,
            tree,
            base_history,
            extra_histories,
            &self.params,
            stop_tokens,
            &mut self.rng,
            masks,
        )?;
        self.device_draws += walk.committed.len().max(1) as u64;
        Ok(walk)
    }
}

// ---------------------------------------------------------------------------------------------
// The proposer seam.
// ---------------------------------------------------------------------------------------------

/// A proposer's drafts: host ids, or a `[1, K]` `Int32` array that stays device-resident until the
/// verify step's combined transfer (SW-7353 AC1).
#[derive(Clone, Debug)]
pub enum Drafts {
    /// Draft ids on the host.
    Host(Vec<i32>),
    /// Draft ids on the device, `[1, K]` `Int32`.
    Device(Array),
}

impl Default for Drafts {
    fn default() -> Self {
        Self::Host(Vec::new())
    }
}

impl Drafts {
    /// How many drafts were proposed.
    pub fn len(&self) -> usize {
        match self {
            Drafts::Host(d) => d.len(),
            Drafts::Device(a) => a.size(),
        }
    }

    /// `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// What a proposer returns for one step.
#[derive(Clone, Debug, Default)]
pub struct Proposal {
    /// The proposed continuation after `cur`, in order.
    pub drafts: Drafts,
    /// For a stochastic run, the host proposal distribution `q` each draft was drawn from, one per
    /// draft (populated when `device_draft_logits` is not used). Empty for greedy / point-mass.
    pub dists: Vec<Vec<(i32, f32)>>,
    /// Device-resident `[1, vocab]` draft logits per stochastic draft when on-device speculative
    /// verification applies (`dists` left empty to avoid vocab-sized DtoH copies).
    pub device_draft_logits: Vec<Array>,
}

/// What a proposer sees when asked for drafts.
pub struct ProposeContext<'a> {
    /// The last committed token — the first token the verify step feeds — not yet in the cache.
    pub cur: i32,
    /// The prompt plus every committed token (ends with `cur`): the n-gram context and the
    /// penalty window.
    pub history: &'a [i32],
    /// The target's final-normalized hidden row `[1, 1, hidden]` for the position before `cur`,
    /// when the proposer asked for hidden states.
    pub previous_hidden: Option<&'a Array>,
    /// The RoPE position `cur` occupies.
    pub position: i32,
    /// At most this many drafts (already clamped to the remaining budget, `>= 1`) — in a tree,
    /// the deepest a candidate may sit below the anchor.
    pub max_drafts: usize,
    /// The most drafts the remaining token budget alone allows (`>= max_drafts`): a proposer whose
    /// draft runs a fixed-size block shortens it only here.
    pub budget_drafts: usize,
    /// At most this many candidate rows in a tree proposal ([`Proposer::propose_tree`], feature
    /// SW-F328); `max_drafts` on a linear run.
    pub max_rows: usize,
}

/// One host-sampled draft: the token and, for a stochastic run, the proposal distribution it was
/// drawn from.
pub type DraftSample = (i32, Option<Vec<(i32, f32)>>);
pub type DraftSampleWithLogits = (i32, Option<Vec<(i32, f32)>>, Option<Array>);

/// The engine's draft-sampling policy handed to a proposer: the knobs, the run's sampler and the
/// (rewindable) constraint.
pub struct DraftSampler<'a, 'c> {
    config: &'a GenerationConfig,
    sampler: &'a mut dyn TokenSampler,
    constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    /// Whether a draft advanced the constraint — the engine rewinds it after the proposal only
    /// then.
    advanced: bool,
}

impl<'a, 'c> DraftSampler<'a, 'c> {
    /// Construct a draft sampler for continuous batched speculative decoding (`continuous.rs`).
    pub(crate) fn new(
        config: &'a GenerationConfig,
        sampler: &'a mut dyn TokenSampler,
        constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    ) -> Self {
        Self {
            config,
            sampler,
            constraint,
            advanced: false,
        }
    }

    /// Whether any draft advanced the constraint state and therefore requires a rewind.
    pub(crate) fn did_advance(&self) -> bool {
        self.advanced
    }
}

impl DraftSampler<'_, '_> {
    /// Whether drafts may be taken as the on-device argmax and stay there (`[1, K]` `Int32`):
    /// plain greedy (no temperature, no penalties) with no constraint (SW-7353 AC1).
    pub fn device_greedy(&self) -> bool {
        self.greedy() && self.constraint.is_none() && !self.sampler.reads_history()
    }

    /// Whether the run is greedy (`temperature <= 0`).
    pub fn greedy(&self) -> bool {
        self.config.sampling.temperature <= 0.0
    }

    /// Whether `token` is a stop token — a proposer stops drafting past one.
    pub fn is_stop(&self, token: i32) -> bool {
        self.config.stop_tokens.contains(&token)
    }

    /// Whether this step can draw drafts on-device via packed bitmasks and verify target/draft
    /// probabilities directly on the device without pulling `[vocab]` distributions to host.
    pub fn device_verify_eligible(&self, _logits: &Array) -> bool {
        self.sampler.supports_device_verify()
    }

    /// Sample one draft, using on-device packed-bitmask sampling and keeping `[1, vocab]` draft
    /// logits on-device for stochastic verification when eligible.
    pub fn sample_draft_for_verify(
        &mut self,
        logits: &Array,
        draft_history: &[i32],
    ) -> Result<DraftSampleWithLogits> {
        if self.device_verify_eligible(logits) {
            let vocab = *logits.shape().last().unwrap_or(&0) as usize;
            let packed = self.constraint.as_mut().map(|c| {
                let (words, cache_id, any) = c.allowed_packed_cached(vocab);
                PackedMaskSlice {
                    words: Cow::Owned(words.into_owned()),
                    cache_id,
                    any_allowed: any,
                }
            });
            let draft = self
                .sampler
                .sample_packed(logits, draft_history, packed)?
                .resolve()?;
            if !self.is_stop(draft) {
                if let Some(c) = self.constraint.as_mut() {
                    c.accept(draft);
                    self.advanced = true;
                }
            }
            let keep_logits = (!self.greedy()).then(|| logits.clone());
            return Ok((draft, None, keep_logits));
        }
        let (draft, dist) = self.sample_draft(logits, draft_history)?;
        Ok((draft, dist, None))
    }

    /// Sample one draft from `[1, vocab]` `logits` given the provisional `draft_history`: the
    /// token and — for a stochastic run — its proposal distribution. Advances the constraint by
    /// the draft unless it is a stop token (the engine rewinds the constraint after the proposal).
    pub fn sample_draft(&mut self, logits: &Array, draft_history: &[i32]) -> Result<DraftSample> {
        let greedy = self.greedy();
        if greedy && self.device_verify_eligible(logits) {
            let vocab = *logits.shape().last().unwrap_or(&0) as usize;
            let packed = self.constraint.as_mut().map(|c| {
                let (words, cache_id, any) = c.allowed_packed_cached(vocab);
                PackedMaskSlice {
                    words: Cow::Owned(words.into_owned()),
                    cache_id,
                    any_allowed: any,
                }
            });
            let draft = self
                .sampler
                .sample_packed(logits, draft_history, packed)?
                .resolve()?;
            if !self.is_stop(draft) {
                if let Some(c) = self.constraint.as_mut() {
                    c.accept(draft);
                    self.advanced = true;
                }
            }
            return Ok((draft, None));
        }
        let mask = self.constraint.as_mut().map(|c| c.allowed());
        let (draft, dist) = if greedy {
            let draft = self
                .sampler
                .sample(logits, draft_history, mask)?
                .resolve()?;
            (draft, None)
        } else {
            let dist = self.sampler.distribution(logits, draft_history, mask)?;
            (draw_from(&dist, self.sampler.uniform()), Some(dist))
        };
        if !self.is_stop(draft) {
            if let Some(c) = self.constraint.as_mut() {
                c.accept(draft);
                self.advanced = true;
            }
        }
        Ok((draft, dist))
    }
}

impl DraftSampler<'_, '_> {
    /// Sample one draft among `candidates` (distinct ids below `width`) scored `scores`, every other
    /// id of the `width`-wide vocabulary at `-inf` — a block draft's refined row (SW-F360).
    /// Evaluates candidates sparsely in host memory without allocating a full `width`-wide dense
    /// row. `None` when the constraint allows no candidate: the proposal stops there.
    pub fn sample_among(
        &mut self,
        candidates: &[i32],
        scores: &[f32],
        width: usize,
        draft_history: &[i32],
    ) -> Result<Option<DraftSample>> {
        if self.allowed_among(candidates).is_empty() {
            return Ok(None);
        }
        if self.greedy() && self.constraint.is_none() && !self.sampler.reads_history() {
            let best =
                candidates
                    .iter()
                    .zip(scores)
                    .fold(None, |best: Option<(i32, f32)>, (&t, &s)| match best {
                        Some((b, bs)) if s < bs || (s == bs && t > b) => best,
                        _ => Some((t, s)),
                    });
            return Ok(best.map(|(t, _)| (t, None)));
        }
        let params = *self.sampler.params();
        let (mask, mut u_fn) = (self.constraint.as_mut().map(|c| c.allowed()), || {
            self.sampler.uniform()
        });
        let Some((draft, dist)) = sample_sparse_candidates(
            candidates,
            scores,
            width,
            draft_history,
            &params,
            &mut u_fn,
            mask,
        ) else {
            return Ok(None);
        };
        if !self.is_stop(draft) {
            if let Some(c) = self.constraint.as_mut() {
                c.accept(draft);
                self.advanced = true;
            }
        }
        Ok(Some((draft, dist)))
    }

    /// The `candidates` the constraint (if any) allows in its current state, in order.
    pub fn allowed_among(&mut self, candidates: &[i32]) -> Vec<i32> {
        match self.constraint.as_mut() {
            Some(c) => {
                let allowed = c.allowed();
                candidates
                    .iter()
                    .copied()
                    .filter(|&t| {
                        usize::try_from(t).is_ok_and(|t| allowed.get(t).copied().unwrap_or(false))
                    })
                    .collect()
            }
            None => candidates.to_vec(),
        }
    }

    /// The stochastic proposal distribution `q` over a block draft's row — exactly the one
    /// [`sample_among`](Self::sample_among) draws a stochastic draft from — without drawing, or
    /// `None` when the constraint allows no candidate. Evaluated sparsely without allocating `width`.
    pub fn among_distribution(
        &mut self,
        candidates: &[i32],
        scores: &[f32],
        width: usize,
        draft_history: &[i32],
    ) -> Result<Option<Vec<(i32, f32)>>> {
        if self.allowed_among(candidates).is_empty() {
            return Ok(None);
        }
        let params = *self.sampler.params();
        let mask = self.constraint.as_mut().map(|c| c.allowed());
        Ok(Some(shape_sparse_candidates(
            candidates,
            scores,
            width,
            draft_history,
            &params,
            mask,
        )))
    }

    /// One draw from `dist` with the run's seeded stream — the inverse-CDF draw
    /// [`sample_draft`](Self::sample_draft) makes, so the draft is distributed exactly as `dist`.
    /// The constraint is not advanced.
    pub fn draw(&mut self, dist: &[(i32, f32)]) -> i32 {
        draw_from(dist, self.sampler.uniform())
    }

    /// The constraint's checkpoint at the proposal's start (`None` without a constraint).
    pub fn constraint_checkpoint(&self) -> Option<usize> {
        self.constraint.as_ref().map(|c| c.checkpoint())
    }

    /// Put the constraint in its state at a tree node (SW-7196): rewound to `checkpoint` (the
    /// proposal's start), then advanced by the node's `path` from the anchor, stop tokens
    /// excepted. The engine rewinds the constraint after the proposal as for any draft.
    pub fn enter_branch(&mut self, checkpoint: Option<usize>, path: &[i32]) {
        let stops = &self.config.stop_tokens;
        if let (Some(c), Some(checkpoint)) = (self.constraint.as_mut(), checkpoint) {
            c.rewind(checkpoint);
            for &token in path.iter().filter(|t| !stops.contains(t)) {
                c.accept(token);
                self.advanced = true;
            }
        }
    }
}

/// The engine's draft sampler as the shared block-draft tree builder's policy
/// ([`core_llm::build_lattice_tree`]): each operation is the sampler's own.
impl core_llm::LatticeSampler for DraftSampler<'_, '_> {
    type Error = Error;

    fn greedy(&self) -> bool {
        DraftSampler::greedy(self)
    }

    fn is_stop(&self, token: i32) -> bool {
        DraftSampler::is_stop(self, token)
    }

    fn constraint_checkpoint(&self) -> Option<usize> {
        DraftSampler::constraint_checkpoint(self)
    }

    fn enter_branch(&mut self, checkpoint: Option<usize>, path: &[i32]) {
        DraftSampler::enter_branch(self, checkpoint, path);
    }

    fn allowed_among(&mut self, candidates: &[i32]) -> Vec<i32> {
        DraftSampler::allowed_among(self, candidates)
    }

    fn choose_among(
        &mut self,
        candidates: &[i32],
        scores: &[f32],
        width: usize,
        history: &[i32],
    ) -> Result<Option<i32>> {
        Ok(self
            .sample_among(candidates, scores, width, history)?
            .map(|(token, _)| token))
    }

    fn among_distribution(
        &mut self,
        candidates: &[i32],
        scores: &[f32],
        width: usize,
        history: &[i32],
    ) -> Result<Option<Vec<(i32, f32)>>> {
        DraftSampler::among_distribution(self, candidates, scores, width, history)
    }

    fn draw(&mut self, dist: &[(i32, f32)]) -> i32 {
        DraftSampler::draw(self, dist)
    }
}

#[cfg(test)]
impl<'a, 'c> DraftSampler<'a, 'c> {
    /// A sampler over `config`, `sampler` and `constraint` — for unit tests of a proposal builder
    /// that run no model.
    pub(crate) fn for_tests(
        config: &'a GenerationConfig,
        sampler: &'a mut dyn TokenSampler,
        constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    ) -> Self {
        Self::new(config, sampler, constraint)
    }
}

/// The inverse-CDF draw over an unnormalised, never-empty distribution given a uniform `u` in
/// `[0, 1)` — [`sample`](crate::primitives::sample)'s host walk; the draft rule of every MLX
/// speculative loop.
fn draw_from(dist: &[(i32, f32)], u: f32) -> i32 {
    let total: f32 = dist.iter().map(|x| x.1).sum();
    let mut target = u * total;
    for &(token, weight) in dist {
        target -= weight;
        if target <= 0.0 {
            return token;
        }
    }
    dist.last().map_or(0, |x| x.0)
}

/// A proposal source for the engine over target `T`. Implementations:
/// [`NoProposer`], [`NgramProposer`](super::proposers::NgramProposer) (any target) and
/// [`MtpProposer`](super::proposers::MtpProposer) (the Qwen35 MTP head).
pub trait Proposer<T: SpeculativeTarget + ?Sized> {
    /// Which proposer this is (stamped on the report).
    fn kind(&self) -> ProposerKind;

    /// Whether the target's final-normalized hidden states are needed.
    fn wants_hidden(&self) -> bool {
        false
    }

    /// Warm from the prefilled prompt: `prompt` is the effective prompt ids, `prompt_hidden` the
    /// target's hidden rows for every prompt position when [`wants_hidden`](Self::wants_hidden).
    /// Returns an array to synchronize at the prefill boundary (a lazily built warm-up graph).
    fn warm(
        &mut self,
        target: &T,
        prompt: &[i32],
        prompt_hidden: Option<&Array>,
    ) -> Result<Option<Array>>;

    /// Propose up to `ctx.max_drafts` drafts after `ctx.cur`. Called only when `max_drafts > 0`.
    fn propose(
        &mut self,
        target: &T,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal>;

    /// Propose a **tree** of candidates after `ctx.cur` (feature SW-F328): at most
    /// `ctx.max_rows` candidates, none deeper than `ctx.max_drafts`. Called instead of
    /// [`propose`](Self::propose) on a tree run. The default is the linear proposal as a
    /// one-branch tree, so every proposer runs under a tree request; a proposer with several
    /// candidates per position overrides it. A candidate's distribution is the `q` it was drawn
    /// from (`None` for a deterministic candidate). [`commit`](Self::commit) then receives the
    /// accepted branch's candidates.
    fn propose_tree(
        &mut self,
        target: &T,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<DraftTree> {
        let Proposal { drafts, dists, .. } = self.propose(target, ctx, sampler)?;
        let drafts = match drafts {
            Drafts::Host(d) => d,
            Drafts::Device(a) => read_i32_array(&a)?,
        };
        Ok(DraftTree::chain(&drafts, &dists))
    }

    /// The verify outcome: `accepted` is the accepted draft prefix; `kept_hidden` the target's
    /// hidden rows `[1, 1 + accepted.len(), hidden]` for `[cur, accepted…]` when
    /// [`wants_hidden`](Self::wants_hidden); `position` the RoPE position of `accepted[0]`. A block
    /// draft is also handed the steps the target ran without a proposal this way, many at once, as
    /// one accepted run.
    fn commit(
        &mut self,
        target: &T,
        cur: i32,
        accepted: &[i32],
        kept_hidden: Option<&Array>,
        position: i32,
    ) -> Result<()>;

    /// Bring the proposer up to date with steps the target ran **without** a proposal — the plain
    /// probe `auto`'s timed acceptance monitor runs before the first proposal (sc-24446,
    /// [`core_llm::AcceptanceMonitor::probing`]), an inactive `prompt_lookup` stretch under
    /// adaptive `auto` (SW-7237), or a pause of drafting (SW-7386): `tokens` were fed at RoPE
    /// positions `position..`, each paired with its predecessor's target hidden row in
    /// `preceding_hidden` (`[1, tokens.len(), hidden]`, when [`wants_hidden`](Self::wants_hidden)).
    /// Called before the next [`propose`](Self::propose), and during a long stretch each time the
    /// backlog is full, inside the engine's `switch_overhead_ns` timing seam. The default does
    /// nothing — right for a proposer whose state is the history alone (n-gram) or that gets those
    /// steps through [`commit`](Self::commit) (a block draft);
    /// [`MtpProposer`](super::proposers::MtpProposer) and
    /// [`DraftModelProposer`](super::proposers::DraftModelProposer) replay their inactive backlog
    /// here so catch-up cost is charged as switching overhead.
    fn catch_up(
        &mut self,
        _target: &T,
        _tokens: &[i32],
        _preceding_hidden: Option<&Array>,
        _position: i32,
    ) -> Result<()> {
        Ok(())
    }
}

/// No proposal source: the engine is the token-at-a-time loop and reports `proposer=none`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoProposer;

impl<T: SpeculativeTarget + ?Sized> Proposer<T> for NoProposer {
    fn kind(&self) -> ProposerKind {
        ProposerKind::None
    }

    fn warm(&mut self, _: &T, _: &[i32], _: Option<&Array>) -> Result<Option<Array>> {
        Ok(None)
    }

    fn propose(
        &mut self,
        _: &T,
        _: &ProposeContext<'_>,
        _: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        Ok(Proposal::default())
    }

    fn commit(&mut self, _: &T, _: i32, _: &[i32], _: Option<&Array>, _: i32) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The engine.
// ---------------------------------------------------------------------------------------------

/// How the engine starts: a token prompt it prefills itself, or a cache the caller already
/// prefilled (the multimodal paths, whose prefill is spliced embeddings).
pub enum SpeculativePrompt<'a, C> {
    /// Prefill these ids into a fresh [`SpeculativeTarget::new_cache`] at position 0.
    Tokens(&'a [i32]),
    /// A caller-prefilled cache positioned past the prompt.
    Prefilled {
        /// The cache, borrowed: the caller still owns it afterwards.
        cache: &'a mut C,
        /// Last-position logits of the prefill, `[1, vocab]`.
        logits: Array,
        /// The target's hidden rows for every prompt position, when the proposer wants them.
        hidden: Option<Array>,
        /// The effective prompt ids (the penalty window / n-gram context).
        history: &'a [i32],
        /// Shift between cache positions and RoPE positions for the continuation (the M-RoPE
        /// continuation delta; `0` for text).
        position_delta: i32,
    },
}

/// The engine's optional request seams. `'c` is the lifetime of the constraint's and the
/// sampler's own borrows.
#[derive(Default)]
pub struct EngineOptions<'a, 'c> {
    /// A rewindable per-step constraint (structured output).
    pub constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    /// A caller stop predicate checked after each emitted token (request stop strings).
    pub should_stop: Option<&'a dyn Fn() -> bool>,
    /// Whether the caller has delivered output to its consumer yet. A streaming caller can hold
    /// the first emitted tokens back — a thinking marker the segmenter strips, a partial stop
    /// string, a detokenizer's incomplete character — so its time to first token is that of the
    /// first token it *delivers*, not the engine's token 0. Until this reports `true` (for at
    /// most [`FIRST_DELIVERY_HOLD_STEPS`] tokens) the pipelined loop reads every token back
    /// before it enqueues the next step, so the delivered token never waits behind a look-ahead
    /// step's host-side build and dispatch (sc-24446). `None`: every emitted token is delivered.
    pub delivered: Option<&'a dyn Fn() -> bool>,
    /// When set, the run is timed: the prefill phase starts at this instant and closes, after a
    /// device synchronization, once the prompt is prefilled and the proposer warmed.
    pub prefill_clock: Option<Instant>,
    /// The sampler; `None` runs an [`MlxSampler`] seeded from the config.
    pub sampler: Option<&'a mut (dyn TokenSampler + 'c)>,
    /// Whether the token-at-a-time loop may pipeline (see [`generate_speculative`]).
    pub pipelining: Pipelining,
    /// The request's speculative option (sc-24446). [`Speculative::Auto`] runs under `auto`'s
    /// acceptance monitor ([`core_llm::AcceptanceMonitor::for_request`], against the plain loop this run
    /// would fall back to — pipelined or not), which pauses a proposer that is not paying for
    /// itself and decodes token at a time until it does (see [`generate_speculative`]); any other
    /// option — an explicit proposer, `off`, the default — runs the proposer to the end.
    pub speculative_mode: Speculative,
    /// Candidate rows per tree verify pass (feature SW-F328); `0` (the default) verifies
    /// linearly. A target that cannot verify a tree on its cache
    /// ([`SpeculativeTarget::tree_unsupported`]) verifies linearly and the report names why.
    pub tree_rows: usize,
    /// Resolved candidate pool for `Speculative::Auto` (feature SW-F357, story SW-7237). When
    /// `None` under `Speculative::Auto`, the engine constructs a single-proposer plan from the
    /// passed proposer and `drafts`.
    pub adaptive_plan: Option<AutoSpeculativePlan>,
    /// Maximum verify overshoot provisioned by admission / cache sizing (`None`: `drafts`).
    /// Caps adaptive depth growth so a mid-request resize never overflows rollback buffers.
    pub provisioned_max_depth: Option<usize>,
    /// Optional explicit plain-decode reason stamped onto `AdaptiveSpeculativeReport` when no
    /// proposer runs.
    pub plain_reason: Option<String>,
}

/// The most tokens the pipelined loop reads back unpipelined while the caller has delivered
/// nothing ([`EngineOptions::delivered`]). Holding trades about one step's dispatch overlap per
/// token for the first delivered token's latency, which a look-ahead enqueued ahead of its read
/// raises by up to one step's host-side dispatch; past a few tokens the lost overlap outweighs it,
/// and a run whose output stays held for long (a tool call buffered whole) is pipelined again.
pub const FIRST_DELIVERY_HOLD_STEPS: usize = 8;

/// Whether [`generate_speculative`] pipelines its token-at-a-time loop (story sc-24439).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pipelining {
    /// Pipeline wherever it applies.
    #[default]
    Auto,
    /// Never: read every token back before the next step is enqueued (the parity reference).
    Off,
}

/// A finished engine run.
pub struct SpeculativeRun {
    /// The generated tokens and why generation stopped.
    pub output: GenerationOutput,
    /// The raw speculation counters.
    pub stats: SpeculativeStats,
    /// The measured decode report (fallbacks are the caller's to add).
    pub report: DecodeReport,
    /// The cache length the committed sequence accounts for: the prompt (or the caller's prefilled
    /// cache) plus every emitted token that has been fed back through the target — all of them
    /// after a stop-token end, all but the last otherwise (the last emitted token is the next
    /// forward's input). This is the length a [`Pipelining::Off`] run leaves, and the one a caller
    /// continuing a [`SpeculativePrompt::Prefilled`] cache resumes from: a pipelined run that ended
    /// with a discarded look-ahead ([`SpeculativeStats::discarded`]) — or a speculative step whose
    /// accepted drafts ran past the end — leaves rows beyond it (every row up to it is exact).
    /// An attention cache truncates back to it; a recurrent-state target (the Qwen35 hybrid's
    /// DeltaNet layers) cannot, so a caller that will continue such a cache runs with
    /// [`Pipelining::Off`].
    pub committed_cache_len: i32,
    timer: Option<GenerationTimer>,
}

impl SpeculativeRun {
    /// The synchronized phase timer of a timed run ([`EngineOptions::prefill_clock`]), which the
    /// provider finishes after its own stream dispatch.
    pub(crate) fn take_timer(&mut self) -> Option<GenerationTimer> {
        self.timer.take()
    }

    /// A run that did not go through the engine — the campaign receipt producer's observed plain
    /// decode (epic sc-20669), which measures the plain loop on purpose: its output with no
    /// speculation counters, no timer, and an empty report the provider does not publish.
    pub(crate) fn unmeasured(output: GenerationOutput, committed_cache_len: i32) -> Self {
        Self {
            output,
            stats: SpeculativeStats::default(),
            report: DecodeReport::default(),
            committed_cache_len,
            timer: None,
        }
    }
}

/// Generate through the engine with `proposer` proposing up to `drafts` tokens per verify step
/// (`0`, or [`NoProposer`], is the token-at-a-time loop). Returns [`Error::Canceled`] if `cancel`
/// is already set before any inference; a mid-run cancel returns the partial output as
/// [`FinishReason::Cancelled`].
///
/// ## Pipelining (story sc-24439)
/// The token-at-a-time loop ([`NoProposer`]) is **pipelined** when the draws are device-resident
/// and independent of the host: no constraint, and a sampler that does not read the history
/// ([`TokenSampler::reads_history`]). Step `t + 1`'s forward and draw are enqueued on step `t`'s
/// unevaluated token and handed to the device (`async_eval`) *before* step `t`'s id is read back,
/// so the device computes the next step while the host commits this one. The look-ahead is never
/// enqueued past the budget; when step `t` ends the run (a stop token, the caller's stop predicate,
/// a cancel) the already-enqueued step `t + 1` is discarded unread — never emitted — and counted
/// ([`SpeculativeStats::discarded`]). A caller-prefilled cache then holds that discarded position
/// past the committed tokens (every committed position is still exact);
/// [`SpeculativeRun::committed_cache_len`] is where the committed sequence ends. The draws, and so the
/// output, are the same with or without pipelining ([`Pipelining::Off`]).
///
/// The run's first token is read back and emitted before step 1 is built or enqueued, so its
/// delivery waits for the prefill and its own draw only — never for step 1's graph build and
/// dispatch, nor its forward (sc-24446). Pipelining starts at step 2 (enqueued before step 1 is
/// read back) — or, when the caller holds its first tokens back
/// ([`EngineOptions::delivered`]), after the first token it delivers, so that token's read-back
/// never waits behind a look-ahead's dispatch either.
///
/// A **speculative** step (any proposer) is not pipelined, even one whose proposer found nothing
/// to draft: the proposer must read the committed token on the host — the n-gram context, the MTP
/// head's hidden row — before it can draft the next step, and the verify decision reads the drafts'
/// rows, so there is no next step to enqueue before this one is read back. A penalized or
/// constrained run is not pipelined either: its draws read the host history / grammar that the
/// unread token would advance.
///
/// ## Pausing (sc-24446, SW-7386)
/// Under `auto` ([`EngineOptions::speculative_mode`]), timed by this thread's
/// [`decode_clock`](core_llm::decode_clock) (the wall clock), the run first takes a short plain
/// probe — [`PLAIN_PROBE_MAX_STEPS`](core_llm::PLAIN_PROBE_MAX_STEPS) steps without a proposal,
/// the proposer caught up on them ([`Proposer::catch_up`]) — then every window of
/// [`ACCEPTANCE_PROBE_VERIFIES`](core_llm::ACCEPTANCE_PROBE_VERIFIES) verify steps decides
/// whether the proposer is paying for itself: on the window's measured gain against the
/// request's own plain-step cost, or its static break-even where timing cannot decide (and, on
/// the pipelined path, which the probe cannot time, on either). A losing one **pauses** drafting:
/// where the draws allow pipelining the run goes on in the pipelined token-at-a-time loop, and
/// otherwise as unpipelined single-token verify steps. Both keep the hidden rows a proposer needs,
/// without reading them back, and hand them to it in pieces of at most [`MAX_MTP_CATCHUP_TOKENS`]
/// tokens (a draft model [`MAX_DRAFT_CATCHUP_TOKENS`]) and before it drafts again, which the
/// controller decides ([`AdaptiveSpeculativeController::observe_plain`]). The output is unchanged:
/// a step without drafts is the plain loop's draw. [`DecodeReport::speculative_demoted_at`] and
/// [`DecodeReport::speculative_monitor`] record where the run paused for good and on what, and
/// [`DecodeReport::adaptive_speculative`] every pause and return.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative<T, P>(
    target: &T,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, T::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    options: EngineOptions<'_, '_>,
) -> Result<SpeculativeRun>
where
    T: SpeculativeTarget + ?Sized,
    P: Proposer<T> + ?Sized,
{
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    let EngineOptions {
        mut constraint,
        should_stop,
        delivered,
        prefill_clock,
        sampler,
        pipelining,
        speculative_mode,
        tree_rows,
        adaptive_plan,
        provisioned_max_depth,
        plain_reason,
    } = options;
    let mut owned_sampler;
    let sampler: &mut dyn TokenSampler = match sampler {
        Some(s) => s,
        None => {
            owned_sampler = MlxSampler::from_config(config);
            &mut owned_sampler
        }
    };
    let kind = proposer.kind();
    let wants_hidden = proposer.wants_hidden();
    let width = if kind == ProposerKind::None {
        0
    } else {
        drafts
    };
    let provisioned_width = provisioned_max_depth
        .unwrap_or_else(|| {
            if speculative_mode == Speculative::Auto {
                adaptive_plan
                    .as_ref()
                    .map_or(width, |p| p.max_depth() as usize)
                    .max(width)
            } else {
                width
            }
        })
        .max(width);
    let can_pipeline = pipelining == Pipelining::Auto
        && crate::switches::PIPELINING.enabled()
        && constraint.is_none()
        && !sampler.reads_history();
    let plain_decode = if can_pipeline {
        PlainDecode::MlxPipelined
    } else {
        PlainDecode::MlxUnpipelined
    };
    let clock = core_llm::decode_clock();
    let plan = adaptive_plan.unwrap_or_else(|| {
        let mut fallback_plan = AutoSpeculativePlan::single(
            kind,
            u32::try_from(width).unwrap_or(u32::MAX),
            u32::try_from(provisioned_width).unwrap_or(u32::MAX),
        );
        if kind == ProposerKind::None {
            if let Some(reason) = plain_reason.clone() {
                fallback_plan.fallbacks.push(reason);
            }
        }
        fallback_plan
    });
    let mut switchable = vec![kind];
    if speculative_mode == Speculative::Auto
        && kind != ProposerKind::None
        && kind != ProposerKind::PromptLookup
        && plan.candidate(ProposerKind::PromptLookup).is_some()
    {
        switchable.push(ProposerKind::PromptLookup);
    }
    if !switchable.contains(&ProposerKind::None) {
        switchable.push(ProposerKind::None);
    }
    let mut controller = AdaptiveSpeculativeController::for_request(
        speculative_mode,
        plan,
        switchable,
        plain_decode,
        clock.is_some(),
        u32::try_from(provisioned_width).unwrap_or(u32::MAX),
        kind,
        u32::try_from(width).unwrap_or(u32::MAX),
        plain_reason,
    );
    let mut stats = SpeculativeStats::default();
    let mut generated: Vec<i32> = Vec::new();
    let mut finish = FinishReason::MaxTokens;
    let mut timer = prefill_clock.map(GenerationTimer::start_at);
    // The fused-primitive routes this run builds (E3); a caller that prefilled outside the engine
    // reports its own window instead.
    let fused_start = crate::primitives::fused::fused_tally();
    let finished = |generated: Vec<i32>,
                    finish: FinishReason,
                    stats: SpeculativeStats,
                    adaptive: AdaptiveSpeculativeReport,
                    sampler: &dyn TokenSampler,
                    timer: Option<GenerationTimer>,
                    start_len: i32,
                    on_event: &mut dyn FnMut(StreamEvent)| {
        on_event(StreamEvent::Done {
            reason: finish,
            generated: generated.len(),
        });
        // Every emitted token was fed back unless it is the last one and the run ended on it (a
        // stop token is never emitted, so a stop-token end fed them all).
        let fed = if finish == FinishReason::StopToken {
            generated.len()
        } else {
            generated.len().saturating_sub(1)
        };
        SpeculativeRun {
            committed_cache_len: start_len + fed as i32,
            output: GenerationOutput {
                tokens: generated,
                finish_reason: finish,
            },
            report: report(
                target,
                kind,
                width,
                &stats,
                Some(adaptive),
                sampler.path(),
                crate::primitives::fused::fused_tally().since(&fused_start),
            ),
            stats,
            timer,
        }
    };

    if let SpeculativePrompt::Tokens([]) = prompt {
        return Err(Error::Msg("generate_speculative: empty prompt".into()));
    }
    if config.max_new_tokens == 0 {
        if let Some(timer) = timer.as_mut() {
            timer.finish_prefill(std::iter::empty())?;
        }
        let start_len = match &prompt {
            SpeculativePrompt::Prefilled { cache, .. } => target.cache_len(cache),
            SpeculativePrompt::Tokens(_) => 0,
        };
        return Ok(finished(
            generated,
            finish,
            stats,
            controller.report(),
            sampler,
            timer,
            start_len,
            on_event,
        ));
    }

    // ---- Prefill (or adopt the caller's), warm the proposer, close the prefill phase. ----
    let mut owned_cache = None;
    let (cache, logits, prompt_hidden, mut history, position_delta) = match prompt {
        SpeculativePrompt::Tokens(ids) => {
            let cache = owned_cache.insert(target.new_cache());
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            let out = target.forward(cache, &input_ids(ids), 0, LogitsScope::Last, wants_hidden)?;
            (cache, out.logits, out.hidden, ids.to_vec(), 0)
        }
        SpeculativePrompt::Prefilled {
            cache,
            logits,
            hidden,
            history,
            position_delta,
        } => {
            if history.is_empty() {
                return Err(Error::Msg("generate_speculative: empty prompt".into()));
            }
            (cache, logits, hidden, history.to_vec(), position_delta)
        }
    };
    sampler.begin_generation(history.len())?;
    stats.forwards += 1;
    let start_len = target.cache_len(cache);
    let warm = proposer.warm(target, &history, prompt_hidden.as_ref())?;
    let mut previous_hidden = match prompt_hidden.as_ref() {
        Some(h) => Some(last_row(h)?),
        None => None,
    };
    if let Some(timer) = timer.as_mut() {
        let mut arrays = vec![&logits];
        arrays.extend(prompt_hidden.as_ref());
        arrays.extend(warm.as_ref());
        timer.finish_prefill(arrays)?;
        core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
    }
    let mut rollback = target.rollback(provisioned_width);
    // Tree verification (feature SW-F328): only on a speculative run, at most the shared row
    // bound, and only where the target can keep a tree branch on this cache — otherwise the run
    // verifies linearly and the report names why.
    let mut tree_fallback = None;
    let tree_rows = if width == 0 || tree_rows == 0 {
        0
    } else if let Some(why) = target.tree_unsupported(cache) {
        tree_fallback = Some(format!(
            "speculative: tree verification unavailable ({why}); verified linearly"
        ));
        0
    } else {
        tree_rows.min(core_llm::MAX_TREE_ROWS as usize)
    };
    controller = controller.with_tree_rows(tree_rows as u32);
    if tree_rows > 0 {
        stats.tree = Some(TreeVerifyReport {
            max_rows: tree_rows as u32,
            ..TreeVerifyReport::default()
        });
    }

    // A cancel that tripped during the prefill ends the run before its first draw, exactly as the
    // plain loop's per-step check does.
    if cancel.is_cancelled() {
        finish = FinishReason::Cancelled;
        let mut run = finished(
            generated,
            finish,
            stats,
            controller.report(),
            sampler,
            timer,
            start_len,
            on_event,
        );
        run.report.fallbacks.extend(tree_fallback);
        return Ok(run);
    }

    // ---- First token: an ordinary draw from the prefill logits. ----
    if clock.is_some() {
        stats.phase_timings = Some(DecodePhaseTimings::default());
    }
    let first_clock = clock.as_ref().map(|c| c.now());
    let first = draw_packed(&logits, &history, sampler, constraint.as_deref_mut())?;
    // Whether the token-at-a-time steps may pipeline: the draws are device-resident and
    // independent of the host. A run with no proposer pipelines from token 0; a speculative run
    // `auto` pauses hands its plain steps to the same loop.
    if can_pipeline && kind == ProposerKind::None && !wants_hidden {
        record_phase_step(
            &mut stats.phase_timings,
            0,
            clock_elapsed_ns(clock.as_deref(), first_clock),
            0,
        );
        if let Some(warm) = warm.as_ref() {
            MlxExecPolicy::new().materialize(warm)?;
        }
        drop(warm);
        drop(prompt_hidden);
        let end = pipelined_steps::<T, P>(
            target,
            cache,
            position_delta,
            first,
            Some(logits),
            None,
            &mut controller,
            PlainState {
                history: &mut history,
                generated: &mut generated,
                stats: &mut stats,
                release: &mut BufferRelease::new(),
            },
            None,
            config,
            &mut *sampler,
            should_stop,
            delivered,
            cancel,
            clock.as_deref(),
            on_event,
        )?;
        if let PlainEnd::Finished(reason) = end {
            finish = reason;
        }
        let mut run = finished(
            generated,
            finish,
            stats,
            controller.report(),
            sampler,
            timer,
            start_len,
            on_event,
        );
        run.report.fallbacks.extend(tree_fallback);
        return Ok(run);
    }
    // The next forward consumes the draw as drawn (device-resident or not); the host id serves
    // the stop check, the history, the constraint and the event.
    let mut cur_input = first.input()?;
    let first = first.resolve()?;
    #[cfg(all(test, feature = "model-inference-proof"))]
    crate::provider::glimmer_draft_proof::verify_rows(
        &logits,
        &history,
        &[first],
        start_len - 1,
        false,
    );
    record_phase_step(
        &mut stats.phase_timings,
        0,
        clock_elapsed_ns(clock.as_deref(), first_clock),
        0,
    );
    // The draw evaluated the target prefill; force the proposer's warm-up graph and the last
    // hidden row (a gather that owns its buffer once evaluated), then retire every prompt-length
    // array. The buffer release rides the first `advance`, after step 0 retires its transients.
    let mut pending: Vec<&Array> = warm.iter().collect();
    pending.extend(previous_hidden.as_ref());
    if !pending.is_empty() {
        MlxExecPolicy::new().materialize_all(pending)?;
    }
    drop(warm);
    drop(prompt_hidden);
    drop(logits);
    let mut release = BufferRelease::new();
    if config.stop_tokens.contains(&first) {
        finish = FinishReason::StopToken;
        let mut run = finished(
            generated,
            finish,
            stats,
            controller.report(),
            sampler,
            timer,
            start_len,
            on_event,
        );
        run.report.fallbacks.extend(tree_fallback);
        return Ok(run);
    }
    if let Some(c) = constraint.as_mut() {
        c.accept(first);
    }
    core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
    on_event(StreamEvent::Token { id: first, step: 0 });
    generated.push(first);
    history.push(first);
    let mut cur = first;
    if should_stop.is_some_and(|stop| stop()) {
        finish = FinishReason::Stopped;
    }

    // ---- Speculative steps. ----
    // Under `auto` (SW-F357 / SW-7237), `AdaptiveSpeculativeController` runs an initial plain
    // baseline probe, adapts depth within provisioned bounds, switches between the primary GPU
    // proposer and zero-memory `prompt_lookup` via bounded probing, and demotes losing paths to
    // plain decoding (pipelined when eligible). Explicit `off` / `{proposer, depth}` run
    // authoritatively without resizing or switching.
    let mut lookup_proposer = crate::decode::proposers::NgramProposer::default();
    let mut lookup_cascade_sam = (kind == ProposerKind::BlockDraft
        && controller.lookup_cascade_configured())
    .then(|| core_llm::SuffixAutomaton::from_tokens(&history));
    let mut probed: Vec<(i32, Option<Array>)> = Vec::new();
    let mut probe_position = 0i32;
    let demoted = controller.is_demoted();
    let elapsed_ns =
        |start: Option<std::time::Duration>| -> u64 { clock_elapsed_ns(clock.as_deref(), start) };
    'outer: while generated.len() < config.max_new_tokens && finish != FinishReason::Stopped {
        if cancel.is_cancelled() {
            finish = FinishReason::Cancelled;
            break;
        }
        let step_plan = controller.next_step();
        let probing = step_plan.probing_plain;
        let paused = step_plan.paused;
        if paused && can_pipeline {
            // Hand the pause to the pipelined loop: one plain step feeds `cur` (committed, emitted,
            // not yet in the cache) and draws the next token, which the loop then dispatches,
            // enqueues ahead of and reads back like any pipelined token.
            let handoff_clock = clock.as_ref().map(|c| c.now());
            let position = target.cache_len(cache) + position_delta;
            let out =
                target.forward(cache, &cur_input, position, LogitsScope::Last, wants_hidden)?;
            stats.forwards += 1;
            stats.verify_steps += 1;
            let next = sampler.sample(&out.logits, &history, None)?;
            let verify_ns = elapsed_ns(handoff_clock);
            record_phase_step(&mut stats.phase_timings, verify_ns, 0, 0);
            let mut cost = StepCost {
                verify_ns,
                total_ns: verify_ns,
                host_syncs: u64::from(!next.is_device()),
                ..StepCost::default()
            };
            let mut waiting = PausedProposer {
                proposer: &mut *proposer,
                previous_hidden: &mut previous_hidden,
                probed: &mut probed,
                probe_position: &mut probe_position,
            };
            let feed_clock = clock.as_ref().map(|c| c.now());
            cost.host_syncs = cost
                .host_syncs
                .saturating_add(waiting.fed(target, cur, out.hidden, position)?);
            cost.total_ns = cost.total_ns.saturating_add(elapsed_ns(feed_clock));
            drop(out.logits);
            let end = pipelined_steps(
                target,
                cache,
                position_delta,
                next,
                None,
                Some(cost),
                &mut controller,
                PlainState {
                    history: &mut history,
                    generated: &mut generated,
                    stats: &mut stats,
                    release: &mut release,
                },
                Some(waiting),
                config,
                &mut *sampler,
                should_stop,
                delivered,
                cancel,
                clock.as_deref(),
                on_event,
            )?;
            match end {
                PlainEnd::Finished(reason) => {
                    finish = reason;
                    break;
                }
                PlainEnd::Draft { token, input } => {
                    cur = token;
                    cur_input = input;
                    continue;
                }
            }
        }
        let use_lookup = !demoted
            && !probing
            && step_plan.proposer == ProposerKind::PromptLookup
            && kind != ProposerKind::PromptLookup;
        let use_primary =
            !demoted && !probing && step_plan.proposer == kind && kind != ProposerKind::None;
        let step_started = clock.as_ref().map(|c| c.now());
        let mut catchup_ns = 0u64;
        let mut proposal_ns = 0u64;
        let verify_ns;
        let sync_ns;
        let rollback_ns;
        let mut step_host_syncs = 0u64;
        let remaining = config.max_new_tokens - generated.len();
        let active_depth = (step_plan.depth as usize).min(provisioned_width);
        let active_tree_rows = if demoted || probing || tree_rows == 0 {
            0
        } else if step_plan.proposer.builds_trees() {
            (step_plan.tree_rows as usize).min(tree_rows)
        } else {
            tree_rows
        };
        let k = if demoted || probing || step_plan.proposer == ProposerKind::None {
            0
        } else {
            active_depth.min(remaining.saturating_sub(1))
        };
        let jump_cap = if tree_rows > 0 { k.min(tree_rows) } else { k };
        let mut forced = if jump_cap > 0 {
            constraint
                .as_deref_mut()
                .map(|c| c.forced_tokens(jump_cap))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if let Some(stop) = forced.iter().position(|t| config.stop_tokens.contains(t)) {
            forced.truncate(stop + 1);
        }
        let forced_jump = !forced.is_empty();
        // Zero-latency per-step suffix-automaton prompt-lookup cascade ahead of `BlockDraft`
        // (SW-7360): triggers on prompt/history matches >= 4 tokens with 0 ms draft forward cost
        // (including during `probing_plain()` so verbatim prompt copies never pay the initial
        // plain-probe tax) and falls straight through to `BlockDraftProposer` (or plain probe) on
        // misses.
        let cascade_depth = controller
            .lookup_cascade_depth()
            .min(provisioned_width)
            .min(remaining.saturating_sub(1));
        let cascade_cap = if tree_rows > 0 {
            cascade_depth.min(tree_rows)
        } else {
            cascade_depth
        };
        let cascade_drafts =
            if cascade_cap > 0 && !demoted && !forced_jump && (use_primary || probing) {
                lookup_cascade_sam
                    .as_mut()
                    .and_then(|sam| {
                        propose_lookup_cascade(
                            sam,
                            &history,
                            cascade_cap,
                            1,
                            &config.stop_tokens,
                            constraint.as_deref_mut(),
                        )
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
        let lookup_cascade = !cascade_drafts.is_empty();
        // A block draft is committed every step it is not paused for; the others once they propose.
        let proposer_needs_steps = match kind {
            ProposerKind::BlockDraft => !paused,
            _ => use_primary && !forced_jump,
        };
        if proposer_needs_steps && !probed.is_empty() {
            let cu_clock = clock.as_ref().map(|c| c.now());
            catch_up(target, &mut *proposer, &mut probed, probe_position)?;
            catchup_ns = elapsed_ns(cu_clock);
            proposal_ns = proposal_ns.saturating_add(catchup_ns);
            if matches!(kind, ProposerKind::DraftModel) {
                // `DraftModelProposer::catch_up` runs a host-synchronized `eval(...)` over the
                // caught-up state; `MtpProposer::catch_up` submits asynchronously via `async_eval`.
                step_host_syncs += 1;
            }
        }
        // A hidden-row route asks every step for its rows, whoever proposes, and while drafting is
        // paused too: the proposer may need them later.
        let step_want_hidden = wants_hidden && !demoted;
        let base = target.cache_len(cache);
        let position = base + position_delta;
        let forced_mtp_defer = forced_jump && kind == ProposerKind::Mtp && !demoted;
        let record_catchup = match kind {
            ProposerKind::BlockDraft => paused,
            ProposerKind::Mtp | ProposerKind::DraftModel => {
                probing || paused || forced_mtp_defer || use_lookup
            }
            ProposerKind::PromptLookup | ProposerKind::None => false,
        };
        let prev_hidden_for_catchup = if record_catchup && wants_hidden {
            previous_hidden.clone()
        } else {
            None
        };
        let checkpoint = constraint.as_ref().map(|c| c.checkpoint());

        // 1. Propose. Lookup cascade fires before the `k == 0` plain-probe early exit so
        //    verbatim prompt-copy spans bypass the initial plain probe at 0 ms draft cost;
        //    deterministic grammar jump-forward emits a zero-draft-cost linear chain without
        //    invoking the proposer; otherwise the constraint is rewound only when a sampled draft
        //    advanced it, and tree runs ask for a tree.
        let (proposal, branching) = if lookup_cascade {
            let prop_clock = clock.as_ref().map(|c| c.now());
            let dists = if config.sampling.temperature <= 0.0 {
                Vec::new()
            } else {
                cascade_drafts.iter().map(|&d| vec![(d, 1.0)]).collect()
            };
            let proposed = (
                Proposal {
                    drafts: Drafts::Host(cascade_drafts),
                    dists,
                    device_draft_logits: Vec::new(),
                },
                None,
            );
            proposal_ns = proposal_ns.saturating_add(elapsed_ns(prop_clock));
            proposed
        } else if k == 0 {
            (Proposal::default(), None)
        } else if forced_jump {
            let prop_clock = clock.as_ref().map(|c| c.now());
            let draft_started = std::time::Instant::now();
            let dists = if config.sampling.temperature <= 0.0 {
                Vec::new()
            } else {
                forced.iter().map(|&d| vec![(d, 1.0)]).collect()
            };
            let proposed = (
                Proposal {
                    drafts: Drafts::Host(forced),
                    dists,
                    device_draft_logits: Vec::new(),
                },
                None,
            );
            proposal_ns = proposal_ns.saturating_add(elapsed_ns(prop_clock));
            stats
                .draft_time
                .get_or_insert_with(core_llm::DraftTime::default)
                .record(draft_started.elapsed(), true);
            proposed
        } else {
            let ctx = ProposeContext {
                cur,
                history: &history,
                previous_hidden: if use_primary {
                    previous_hidden.as_ref()
                } else {
                    None
                },
                position,
                max_drafts: k,
                budget_drafts: remaining.saturating_sub(1),
                max_rows: if active_tree_rows > 0 {
                    active_tree_rows
                } else {
                    k
                },
            };
            let mut draft_sampler = DraftSampler {
                config,
                sampler: &mut *sampler,
                constraint: constraint.as_deref_mut(),
                advanced: false,
            };
            // Every MLX proposal (a draft list or a tree) is host tokens, so the call's wall time
            // includes the draft's device work (SW-7200).
            let prop_clock = clock.as_ref().map(|c| c.now());
            let draft_started = std::time::Instant::now();
            let drafting = step_profile::part("draft");
            let proposed = if use_lookup {
                // Only build a branching lookup tree when tree workspace was provisioned and
                // admitted for the primary route (`kind.builds_trees()`); otherwise run linear
                // lookup within `k <= provisioned_width`.
                if active_tree_rows > 0 && kind.builds_trees() {
                    let tree = lookup_proposer
                        .propose_tree(target, &ctx, &mut draft_sampler)?
                        .pruned(k, active_tree_rows, |t| config.stop_tokens.contains(&t));
                    if tree.is_chain() {
                        let drafts = tree.nodes().iter().map(|n| n.token).collect();
                        let dists = tree.nodes().iter().map_while(|n| n.dist.clone()).collect();
                        (
                            Proposal {
                                drafts: Drafts::Host(drafts),
                                dists,
                                ..Proposal::default()
                            },
                            None,
                        )
                    } else {
                        (Proposal::default(), Some(tree))
                    }
                } else if tree_rows > 0 {
                    let capped = ProposeContext {
                        max_drafts: k.min(tree_rows),
                        ..ctx
                    };
                    (
                        lookup_proposer.propose(target, &capped, &mut draft_sampler)?,
                        None,
                    )
                } else {
                    (
                        lookup_proposer.propose(target, &ctx, &mut draft_sampler)?,
                        None,
                    )
                }
            } else if active_tree_rows > 0 {
                let tree = proposer
                    .propose_tree(target, &ctx, &mut draft_sampler)?
                    .pruned(k, active_tree_rows, |t| config.stop_tokens.contains(&t));
                if tree.is_chain() {
                    let drafts = tree.nodes().iter().map(|n| n.token).collect();
                    let dists = tree.nodes().iter().map_while(|n| n.dist.clone()).collect();
                    (
                        Proposal {
                            drafts: Drafts::Host(drafts),
                            dists,
                            ..Proposal::default()
                        },
                        None,
                    )
                } else {
                    (Proposal::default(), Some(tree))
                }
            } else {
                (proposer.propose(target, &ctx, &mut draft_sampler)?, None)
            };
            drop(drafting);
            proposal_ns = proposal_ns.saturating_add(elapsed_ns(prop_clock));
            let on_device = matches!(proposed.0.drafts, Drafts::Device(_));
            if !use_lookup && kind != ProposerKind::PromptLookup && !on_device {
                step_host_syncs += 1;
            }
            stats
                .draft_time
                .get_or_insert_with(core_llm::DraftTime::default)
                .record(draft_started.elapsed(), !on_device);
            if draft_sampler.advanced {
                if let (Some(c), Some(checkpoint)) = (constraint.as_mut(), checkpoint) {
                    c.rewind(checkpoint);
                }
            }
            proposed
        };
        let verified_tree_rows = if branching.is_some() {
            1 + branching.as_ref().map_or(0, DraftTree::len)
        } else {
            0
        };
        let (committed, accepted, last, kept_hidden, draft_ids, num_drafts) = if let Some(tree) =
            branching
        {
            // A branching tree: verify every candidate in one forward, walk the tree, keep only
            // the accepted branch (feature SW-F328).
            stats.proposed += tree.len();
            if cancel.is_cancelled() {
                // Nothing has been written to the target cache yet.
                finish = FinishReason::Cancelled;
                break;
            }
            let step = tree_step(
                target,
                cache,
                &tree,
                (cur, base, position),
                step_want_hidden,
                &history,
                config,
                sampler,
                constraint.as_deref_mut(),
                clock.as_deref(),
            )?;
            verify_ns = step.forward_ns;
            sync_ns = step.walk_ns;
            rollback_ns = step.commit_ns;
            let (walk, kept_hidden, workspace) = (step.walk, step.kept_hidden, step.workspace);
            step_host_syncs += 1;
            if let (Some(c), Some(checkpoint)) = (constraint.as_mut(), checkpoint) {
                c.rewind(checkpoint);
            }
            stats.forwards += 1;
            stats.verify_steps += 1;
            stats.accepted += walk.accepted;
            if walk.accepted < tree.len() {
                stats.direct_rollbacks += 1;
            }
            if let Some(report) = stats.tree.as_mut() {
                report.tree_passes += 1;
                report.tree_rows_verified += 1 + tree.len() as u64;
                report.tree_accepted_tokens += walk.accepted as u64;
                report.peak_workspace_bytes = report.peak_workspace_bytes.max(workspace);
            }
            let TreeWalk {
                committed,
                accepted,
                ..
            } = walk;
            let accepted_drafts = committed[..accepted].to_vec();
            (
                committed,
                accepted,
                None,
                kept_hidden,
                accepted_drafts,
                tree.len(),
            )
        } else {
            let Proposal {
                drafts,
                dists,
                device_draft_logits,
            } = proposal;
            let draft_cap = if lookup_cascade { cascade_cap } else { k };
            let drafted = match drafts {
                Drafts::Host(mut host) => {
                    // Nothing past the first stop token is a proposal: it could never be committed.
                    if let Some(stop) = host.iter().position(|t| config.stop_tokens.contains(t)) {
                        host.truncate(stop + 1);
                    }
                    host.truncate(draft_cap);
                    Drafts::Host(host)
                }
                Drafts::Device(dev) => {
                    let d_len = dev.size();
                    if k == 0 {
                        Drafts::Host(Vec::new())
                    } else if d_len > k {
                        let d_row = if dev.ndim() == 2 {
                            dev
                        } else {
                            dev.reshape(&[1, d_len as i32])?
                        };
                        let idx = Array::arange::<i32, i32>(0, k as i32, None)?;
                        Drafts::Device(d_row.take_axis(&idx, 1)?)
                    } else {
                        Drafts::Device(dev)
                    }
                }
            };
            let num_drafts = drafted.len();
            stats.proposed += num_drafts;
            if cancel.is_cancelled() {
                // Nothing has been written to the target cache yet.
                finish = FinishReason::Cancelled;
                break;
            }

            // 2. Verify `[cur, drafts…]` against the target. A step without drafts feeds `cur` as
            // it was drawn, and a device-resident greedy proposal stays on-device across verify so
            // no host sync splits proposal from verify (SW-7353 AC1).
            let (scope, input) = if num_drafts == 0 {
                (LogitsScope::Last, cur_input)
            } else {
                rollback.begin(cache)?;
                let verify_input = match &drafted {
                    Drafts::Host(d) => {
                        let mut verify = Vec::with_capacity(1 + d.len());
                        verify.push(cur);
                        verify.extend_from_slice(d);
                        input_ids(&verify)
                    }
                    Drafts::Device(d) => {
                        let d_row = if d.ndim() == 2 {
                            d.clone()
                        } else {
                            d.reshape(&[1, num_drafts as i32])?
                        };
                        mlx_rs::ops::concatenate_axis(&[&cur_input, &d_row], 1)?
                    }
                };
                (LogitsScope::All, verify_input)
            };
            let ver_clock = clock.as_ref().map(|c| c.now());
            let (out, passes) = if scope == LogitsScope::All {
                target.forward_linear_verify(cache, &input, position, step_want_hidden)?
            } else {
                (
                    target.forward(cache, &input, position, scope, step_want_hidden)?,
                    1,
                )
            };
            drop(input);
            if let Some(hidden) = out.hidden.as_ref() {
                let _part = step_profile::part("run the verify step");
                MlxExecPolicy::new().materialize_all([hidden, &out.logits])?;
            }
            verify_ns = elapsed_ns(ver_clock);
            stats.forwards += passes;
            stats.verify_steps += passes;

            // 3. Decide. Only a decision over drafts advances the constraint provisionally.
            let sync_clock = clock.as_ref().map(|c| c.now());
            let deciding = step_profile::part("decide");
            let (mut draft_ids, mut decision) = decide_with_drafts(
                &out.logits,
                &drafted,
                &dists,
                &device_draft_logits,
                &history,
                config,
                sampler,
                constraint.as_deref_mut(),
            )?;
            decision.retain_through_terminal(target.inclusive_stops(), &mut draft_ids);
            let Decision {
                committed,
                accepted,
                last,
            } = decision;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::verify_rows(
                &out.logits,
                &history,
                &committed,
                base,
                num_drafts > 0,
            );
            drop(deciding);
            sync_ns = elapsed_ns(sync_clock);
            step_host_syncs += 1;
            if num_drafts > 0 {
                if let (Some(c), Some(checkpoint)) = (constraint.as_mut(), checkpoint) {
                    // A decision over on-device masks has already put the constraint back.
                    if c.checkpoint() != checkpoint {
                        c.rewind(checkpoint);
                    }
                }
            }
            // Device-resident greedy drafts cannot inspect stop tokens on-device; drop anything
            // past the first stop token from proposed accounting just like Candle.
            stats.proposed -= num_drafts - draft_ids.len();
            stats.accepted += accepted;

            // 4. Recover the cache to `[cur, accepted…]`.
            let rb_clock = clock.as_ref().map(|c| c.now());
            let _recovering = step_profile::part("keep the accepted tokens");
            let keep_len = 1 + accepted;
            let kept_hidden = if num_drafts == 0 {
                out.hidden
            } else {
                match rollback.recover(cache, base + keep_len as i32)? {
                    Rollback::Direct => {
                        if accepted < num_drafts {
                            stats.direct_rollbacks += 1;
                        }
                        match out.hidden {
                            Some(h) if accepted < num_drafts => {
                                Some(seq_rows(&h, 0, keep_len as i32)?)
                            }
                            other => other,
                        }
                    }
                    Rollback::Restored => {
                        drop(out);
                        let mut replay = Vec::with_capacity(keep_len);
                        replay.push(cur);
                        replay.extend_from_slice(&draft_ids[..accepted]);
                        let replayed = target.forward(
                            cache,
                            &input_ids(&replay),
                            position,
                            LogitsScope::Last,
                            step_want_hidden,
                        )?;
                        if let Some(hidden) = replayed.hidden.as_ref() {
                            MlxExecPolicy::new().materialize(hidden)?;
                        }
                        stats.forwards += 1;
                        stats.replays += 1;
                        replayed.hidden
                    }
                }
            };
            rollback_ns = elapsed_ns(rb_clock);
            (
                committed,
                accepted,
                last,
                kept_hidden,
                draft_ids,
                num_drafts,
            )
        };
        if let Some(report) = stats.tree.as_mut() {
            report.passes += 1;
            report.rows_verified += 1 + num_drafts as u64;
            report.max_rows_per_pass = report.max_rows_per_pass.max(1 + num_drafts as u64);
            report.accepted_tokens += accepted as u64;
        }
        release.advance(committed.len());
        let mut commit_extra_ns = 0u64;
        if !demoted {
            if record_catchup {
                if probed.is_empty() {
                    probe_position = position;
                }
                // A block draft reads the row of the token itself, the others its predecessor's.
                let row = match kind {
                    ProposerKind::BlockDraft => kept_hidden.clone(),
                    _ => prev_hidden_for_catchup,
                };
                probed.push((cur, row));
                if accepted > 0 {
                    for (i, &tok) in draft_ids[..accepted].iter().enumerate() {
                        let pred = match kept_hidden.as_ref() {
                            Some(h) => Some(seq_rows(h, i as i32, 1)?),
                            None => None,
                        };
                        probed.push((tok, pred));
                    }
                }
                if probed.len() >= most_catch_up_tokens(kind) {
                    let cu_clock = clock.as_ref().map(|c| c.now());
                    catch_up(target, &mut *proposer, &mut probed, probe_position)?;
                    commit_extra_ns = commit_extra_ns.saturating_add(elapsed_ns(cu_clock));
                    if matches!(kind, ProposerKind::DraftModel) {
                        step_host_syncs += 1;
                    }
                }
            }
            if !forced_mtp_defer
                && (use_primary
                    || probing
                    || (use_lookup && kind != ProposerKind::Mtp)
                    || (paused && kind == ProposerKind::DraftModel))
            {
                let commit_clock = clock.as_ref().map(|c| c.now());
                proposer.commit(
                    target,
                    cur,
                    &draft_ids[..accepted],
                    kept_hidden.as_ref(),
                    position + 1,
                )?;
                #[cfg(all(test, feature = "model-inference-proof"))]
                if kind == ProposerKind::BlockDraft {
                    crate::provider::glimmer_draft_proof::target_commit(
                        base,
                        target.cache_len(cache),
                        cur,
                        &draft_ids[..accepted],
                        draft_ids.len(),
                    );
                }
                commit_extra_ns = commit_extra_ns.saturating_add(elapsed_ns(commit_clock));
            }
            previous_hidden = match kept_hidden.as_ref() {
                Some(h) => {
                    let row = seq_rows(h, accepted as i32, 1)?;
                    MlxExecPolicy::new().async_eval([&row])?;
                    Some(row)
                }
                None => None,
            };
        }
        record_phase_step(
            &mut stats.phase_timings,
            verify_ns,
            sync_ns,
            rollback_ns.saturating_add(commit_extra_ns),
        );
        let total_ns = elapsed_ns(step_started);
        let lookup_peek_len = if controller.is_adaptive()
            && !demoted
            && !probing
            && !controller.lookup_cascade_configured()
            && step_plan.proposer != ProposerKind::PromptLookup
            && controller.can_switch_to(ProposerKind::PromptLookup)
        {
            // Peek over history + committed tokens of this step (without mutating history yet).
            let mut peek_history =
                Vec::with_capacity(history.len().min(NGRAM_PEEK_WINDOW_TOKENS) + committed.len());
            let start = history.len().saturating_sub(NGRAM_PEEK_WINDOW_TOKENS);
            peek_history.extend_from_slice(&history[start..]);
            peek_history.extend_from_slice(&committed);
            ngram_peek_match_len(
                &peek_history,
                lookup_proposer.max_ngram,
                4,
                NGRAM_PEEK_WINDOW_TOKENS,
            )
        } else {
            0
        };
        controller.note_step_tree_rows(verified_tree_rows);
        if lookup_cascade {
            controller.note_step_lookup_cascade();
        }
        controller.observe_step(AdaptiveStepInput {
            accepted,
            drafts: num_drafts,
            committed: committed.len(),
            generated_tokens: (generated.len() + committed.len()) as u64,
            cost: StepCost {
                proposal_ns,
                verify_ns,
                rollback_ns,
                sync_ns,
                switch_overhead_ns: catchup_ns,
                total_ns,
                host_syncs: step_host_syncs,
            },
            lookup_peek_len,
        });

        // 5. Commit through the shared event path.
        for &token in &committed {
            if config.stop_tokens.contains(&token) {
                finish = FinishReason::StopToken;
                break 'outer;
            }
            if let Some(c) = constraint.as_mut() {
                c.accept(token);
            }
            core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
            on_event(StreamEvent::Token {
                id: token,
                step: generated.len(),
            });
            generated.push(token);
            history.push(token);
            cur = token;
            if should_stop.is_some_and(|stop| stop()) {
                finish = FinishReason::Stopped;
                break 'outer;
            }
            if generated.len() >= config.max_new_tokens {
                finish = FinishReason::MaxTokens;
                break 'outer;
            }
        }
        // The whole run committed: the next step feeds its last token as drawn.
        cur_input = match last {
            Some(token) => token.input()?,
            None => input_ids(&[cur]),
        };
        if paused {
            controller.observe_plain(&history, generated.len() as u64);
        }
    }
    stats.monitor = controller.last_monitor_decision();
    // The step that paused drafting can end the run inside its committed tokens.
    stats.demoted_at = controller
        .paused_at()
        .map(|at| (at as usize).min(generated.len()));

    let mut run = finished(
        generated,
        finish,
        stats,
        controller.report(),
        sampler,
        timer,
        start_len,
        on_event,
    );
    run.report.fallbacks.extend(tree_fallback);
    Ok(run)
}

/// Try the zero-latency per-step suffix-automaton prompt-lookup cascade (SW-7360).
///
/// Synchronizes `sam` with `history`, proposes up to `max_drafts` continuation tokens when the
/// trailing suffix matches an earlier span of `>= PROMPT_LOOKUP_CASCADE_MIN_MATCH` tokens,
/// truncates at the first stop token (inclusive), filters to the valid prefix under `constraint`
/// (rewinding `constraint` back to its checkpoint before returning), and returns `Some(drafts)`
/// when at least `min_drafts` valid tokens remain. Returns `None` on miss so callers fall straight
/// through to `BlockDraftProposer::propose()`.
pub(crate) fn propose_lookup_cascade(
    sam: &mut core_llm::SuffixAutomaton,
    history: &[i32],
    max_drafts: usize,
    min_drafts: usize,
    stop_tokens: &[i32],
    constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Option<Vec<i32>> {
    core_llm::propose_lookup_cascade(sam, history, max_drafts, min_drafts, stop_tokens, |cand| {
        let Some(c) = constraint else {
            return cand.len();
        };
        let cp = c.checkpoint();
        let mut valid_len = 0usize;
        for &tok in cand {
            let allow = c.allowed();
            let allowed = usize::try_from(tok)
                .ok()
                .and_then(|idx| allow.get(idx).copied())
                .unwrap_or(false);
            if !allowed {
                break;
            }
            valid_len += 1;
            if stop_tokens.contains(&tok) {
                break;
            }
            c.accept(tok);
        }
        c.rewind(cp);
        valid_len
    })
}

fn clock_elapsed_ns(clock: Option<&dyn DecodeClock>, started: Option<std::time::Duration>) -> u64 {
    started.zip(clock).map_or(0, |(s, c)| {
        u64::try_from(c.now().saturating_sub(s).as_nanos()).unwrap_or(u64::MAX)
    })
}

fn record_phase_step(
    timings: &mut Option<DecodePhaseTimings>,
    target_verify_ns: u64,
    decide_host_ns: u64,
    commit_ns: u64,
) {
    if let Some(timings) = timings.as_mut() {
        timings.record_step(target_verify_ns, decide_host_ns, commit_ns);
    }
}

struct TreeStepOutcome {
    walk: TreeWalk,
    kept_hidden: Option<Array>,
    workspace: u64,
    forward_ns: u64,
    walk_ns: u64,
    commit_ns: u64,
}

/// One branching tree verify step (feature SW-F328): the tree forward, the walk from the anchor
/// with `core_llm`'s tree rules — the per-row argmax for a plain greedy run, per-row host draws
/// with the running history and constraint for a penalized or constrained one, recursive
/// rejection sampling over each row's children for a stochastic one — then the target keeps only
/// the accepted branch. Any failure after the forward returns the cache to the step start. The
/// constraint is advanced along the accepted branch (the caller rewinds it). Returns the walk,
/// the kept hidden rows `[1, 1 + accepted, hidden]` when asked, the step's workspace bytes, and
/// split phase timings.
#[allow(clippy::too_many_arguments)]
fn tree_step<T: SpeculativeTarget + ?Sized>(
    target: &T,
    cache: &mut T::Cache,
    tree: &DraftTree,
    (anchor, base, position): (i32, i32, i32),
    wants_hidden: bool,
    history: &[i32],
    config: &GenerationConfig,
    sampler: &mut dyn TokenSampler,
    constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
    clock: Option<&dyn DecodeClock>,
) -> Result<TreeStepOutcome> {
    let f_clock = clock.map(|c| c.now());
    let inputs = TreeInputs::new(tree, anchor, base, position, target.tree_mask_dtype())?;
    let out = match target.forward_tree(cache, &inputs, wants_hidden) {
        Ok(out) => out,
        Err(e) => {
            target.abort_tree(cache, base)?;
            return Err(e);
        }
    };
    let forward_ns = clock_elapsed_ns(clock, f_clock);
    let workspace = inputs.mask.nbytes() as u64 + target.tree_workspace_bytes(cache);
    let w_clock = clock.map(|c| c.now());
    let walk = match tree_walk(&out.logits, tree, history, config, sampler, constraint) {
        Ok(walk) => walk,
        Err(e) => {
            target.abort_tree(cache, base)?;
            return Err(e);
        }
    };
    let walk_ns = clock_elapsed_ns(clock, w_clock);
    let c_clock = clock.map(|c| c.now());
    if let Err(e) = target.commit_tree(cache, base, &walk.path) {
        target.abort_tree(cache, base)?;
        return Err(e);
    }
    let kept_hidden = match out.hidden {
        Some(h) => {
            let rows = path_rows(&walk.path);
            Some(h.take_axis(Array::from_slice(&rows, &[rows.len() as i32]), 1)?)
        }
        None => None,
    };
    let commit_ns = clock_elapsed_ns(clock, c_clock);
    Ok(TreeStepOutcome {
        walk,
        kept_hidden,
        workspace,
        forward_ns,
        walk_ns,
        commit_ns,
    })
}

/// The tree decision over every row's logits `[1, rows, vocab]` (see [`tree_step`]).
fn tree_walk(
    logits: &Array,
    tree: &DraftTree,
    history: &[i32],
    config: &GenerationConfig,
    sampler: &mut dyn TokenSampler,
    mut constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<TreeWalk> {
    let rows = match logits.shape() {
        [_, n, _] => *n as usize,
        _ => 1,
    };
    if rows != tree.rows() {
        return Err(Error::Msg(format!(
            "tree verify returned {rows} positions for {} rows",
            tree.rows()
        )));
    }
    let is_stop = |t: i32| config.stop_tokens.contains(&t);
    if config.sampling.is_plain_greedy() && constraint.is_none() {
        let argmax = sampler.argmax_rows(logits)?;
        return walk_tree(tree, is_stop, |row, children| {
            Ok(greedy_tree_step(tree, children, argmax[row]))
        });
    }
    if sampler.supports_device_verify() {
        let vocab = *logits.shape().last().unwrap_or(&0) as usize;
        let mut extra_histories = vec![Vec::new(); rows];
        let mut masks: Vec<Option<PackedMaskSlice<'static>>> = vec![None; rows];
        let mut path_tokens = Vec::new();
        collect_tree_contexts(
            0,
            tree,
            &config.stop_tokens,
            vocab,
            &mut path_tokens,
            &mut constraint,
            &mut extra_histories,
            &mut masks,
        );
        let extra_refs: Vec<&[i32]> = extra_histories.iter().map(Vec::as_slice).collect();
        let borrowed_masks: Vec<Option<PackedMaskSlice<'_>>> = masks
            .iter()
            .map(|m| {
                m.as_ref().map(|p| PackedMaskSlice {
                    words: Cow::Borrowed(p.words.as_ref()),
                    cache_id: p.cache_id,
                    any_allowed: p.any_allowed,
                })
            })
            .collect();
        return sampler.verify_tree(
            logits,
            tree,
            history,
            &extra_refs,
            &config.stop_tokens,
            &borrowed_masks,
        );
    }
    let greedy = config.sampling.temperature <= 0.0;
    let mut running = history.to_vec();
    walk_tree(tree, is_stop, |row, children| -> Result<TreeStep> {
        let row_logits = logits_row(logits, row as i32)?;
        let mask = constraint.as_mut().map(|c| c.allowed());
        let step = if greedy {
            let target = sampler.sample(&row_logits, &running, mask)?.resolve()?;
            greedy_tree_step(tree, children, target)
        } else {
            let p = sampler.distribution(&row_logits, &running, mask)?;
            sampled_tree_step(tree, &p, children, &mut || sampler.uniform())
        };
        if let TreeStep::Child(child) = step {
            let token = tree.node(child).token;
            if !is_stop(token) {
                if let Some(c) = constraint.as_mut() {
                    c.accept(token);
                }
                running.push(token);
            }
        }
        Ok(step)
    })
}

/// One packed-mask draw through `sampler` when supported, falling back to `allowed()` otherwise.
fn draw_packed(
    logits: &Array,
    history: &[i32],
    sampler: &mut dyn TokenSampler,
    constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<SampledToken> {
    if sampler.supports_device_verify() {
        let vocab = *logits.shape().last().unwrap_or(&0) as usize;
        let packed = constraint.map(|c| {
            let (words, cache_id, any) = c.allowed_packed_cached(vocab);
            PackedMaskSlice {
                words: Cow::Owned(words.into_owned()),
                cache_id,
                any_allowed: any,
            }
        });
        sampler.sample_packed(logits, history, packed)
    } else {
        let mask = constraint.map(|c| c.allowed());
        sampler.sample(logits, history, mask)
    }
}

fn collect_linear_masks(
    drafts: &[i32],
    stop_tokens: &[i32],
    vocab: usize,
    constraint: &mut Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Vec<Option<PackedMaskSlice<'static>>> {
    let mut masks = Vec::with_capacity(drafts.len() + 1);
    let mut accepted_any = 0usize;
    let cp = constraint.as_ref().map(|c| c.checkpoint());
    for i in 0..=drafts.len() {
        let m = constraint.as_mut().map(|c| {
            let (words, cache_id, any) = c.allowed_packed_cached(vocab);
            PackedMaskSlice {
                words: Cow::Owned(words.into_owned()),
                cache_id,
                any_allowed: any,
            }
        });
        masks.push(m);
        if i < drafts.len() {
            let tok = drafts[i];
            if !stop_tokens.contains(&tok) {
                if let Some(c) = constraint.as_mut() {
                    c.accept(tok);
                    accepted_any += 1;
                }
            }
        }
    }
    if accepted_any > 0 {
        if let (Some(c), Some(cp)) = (constraint.as_mut(), cp) {
            c.rewind(cp);
        }
    }
    masks
}

#[allow(clippy::too_many_arguments)]
fn collect_tree_contexts(
    row: usize,
    tree: &DraftTree,
    stop_tokens: &[i32],
    vocab: usize,
    path_tokens: &mut Vec<i32>,
    constraint: &mut Option<&mut (dyn RewindableConstraintMask + '_)>,
    extra_histories: &mut [Vec<i32>],
    masks: &mut [Option<PackedMaskSlice<'static>>],
) {
    extra_histories[row] = path_tokens.clone();
    masks[row] = constraint.as_mut().map(|c| {
        let (words, cache_id, any) = c.allowed_packed_cached(vocab);
        PackedMaskSlice {
            words: Cow::Owned(words.into_owned()),
            cache_id,
            any_allowed: any,
        }
    });
    for child in tree.children(row) {
        let tok = tree.node(child).token;
        if stop_tokens.contains(&tok) {
            continue;
        }
        let cp = constraint.as_ref().map(|c| c.checkpoint());
        if let Some(c) = constraint.as_mut() {
            c.accept(tok);
        }
        path_tokens.push(tok);
        collect_tree_contexts(
            child,
            tree,
            stop_tokens,
            vocab,
            path_tokens,
            constraint,
            extra_histories,
            masks,
        );
        path_tokens.pop();
        if let (Some(c), Some(cp)) = (constraint.as_mut(), cp) {
            c.rewind(cp);
        }
    }
}

/// Hand the proposer the steps the target ran without it, fed from `position`: each token with the
/// hidden row it needs (when the proposer asked for rows). A block draft's are its next context
/// rows ([`Proposer::commit`]); the others replay them ([`Proposer::catch_up`]).
fn catch_up<T, P>(
    target: &T,
    proposer: &mut P,
    probed: &mut Vec<(i32, Option<Array>)>,
    position: i32,
) -> Result<()>
where
    T: SpeculativeTarget + ?Sized,
    P: Proposer<T> + ?Sized,
{
    let tokens: Vec<i32> = probed.iter().map(|(token, _)| *token).collect();
    let rows: Option<Vec<&Array>> = probed.iter().map(|(_, row)| row.as_ref()).collect();
    let rows = match rows {
        Some(rows) if !rows.is_empty() => Some(mlx_rs::ops::concatenate_axis(&rows, 1)?),
        _ => None,
    };
    if proposer.kind() == ProposerKind::BlockDraft {
        proposer.commit(target, tokens[0], &tokens[1..], rows.as_ref(), position + 1)?;
    } else {
        proposer.catch_up(target, &tokens, rows.as_ref(), position)?;
    }
    probed.clear();
    Ok(())
}

/// The most tokens a proposer of `kind` is handed at once ([`catch_up`]).
fn most_catch_up_tokens(kind: ProposerKind) -> usize {
    match kind {
        ProposerKind::DraftModel => MAX_DRAFT_CATCHUP_TOKENS,
        _ => MAX_MTP_CATCHUP_TOKENS,
    }
}

/// The paused proposer behind a pipelined stretch ([`pipelined_steps`]): the controller decides
/// when it drafts again, and the stretch's tokens and hidden rows reach it as the unpipelined
/// steps' do.
struct PausedProposer<'s, P: ?Sized> {
    proposer: &'s mut P,
    /// The row of the last token the target was fed.
    previous_hidden: &'s mut Option<Array>,
    probed: &'s mut Vec<(i32, Option<Array>)>,
    probe_position: &'s mut i32,
}

impl<P: ?Sized> PausedProposer<'_, P> {
    /// The target was fed `token` at RoPE position `position` and returned its hidden `row`.
    /// Nothing here waits for the device, except a draft model's hand-over, once in
    /// [`MAX_DRAFT_CATCHUP_TOKENS`] tokens.
    fn fed<T>(&mut self, target: &T, token: i32, row: Option<Array>, position: i32) -> Result<u64>
    where
        T: SpeculativeTarget + ?Sized,
        P: Proposer<T>,
    {
        let kind = self.proposer.kind();
        if kind == ProposerKind::PromptLookup {
            return Ok(0);
        }
        if self.probed.is_empty() {
            *self.probe_position = position;
        }
        let preceding = std::mem::replace(self.previous_hidden, row.clone());
        let row = match kind {
            ProposerKind::BlockDraft => row,
            _ => preceding,
        };
        self.probed.push((token, row));
        let catching_up = self.probed.len() >= most_catch_up_tokens(kind);
        if catching_up {
            catch_up(
                target,
                &mut *self.proposer,
                self.probed,
                *self.probe_position,
            )?;
        }
        if kind == ProposerKind::DraftModel {
            self.proposer
                .commit(target, token, &[], None, position + 1)?;
        }
        Ok(u64::from(catching_up && kind == ProposerKind::DraftModel))
    }
}

/// How a pipelined stretch ended.
enum PlainEnd {
    /// The run is over.
    Finished(FinishReason),
    /// The paused proposer is to draft again after `token` — committed and emitted, its forward not
    /// run — whose ids the next forward takes as `input`.
    Draft { token: i32, input: Array },
}

/// The committed-sequence state the pipelined loop extends: the history (prompt + every committed
/// token), the emitted tokens, the run's counters and its buffer release.
struct PlainState<'s> {
    history: &'s mut Vec<i32>,
    generated: &'s mut Vec<i32>,
    stats: &'s mut SpeculativeStats,
    release: &'s mut BufferRelease,
}

thread_local! {
    /// Drawn tokens [`dispatch_token`] handed to the device on this thread.
    static TOKEN_DISPATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Hand a drawn, device-resident token to the device (`async_eval`) so it is computed before
/// any later step enqueued behind it — the read-back then waits for this token only, never for the
/// step enqueued after it. `row` is the hidden row the same forward returned for a paused
/// proposer. Counted ([`token_dispatches`]) so the order is observable.
fn dispatch_token(id: &Array, row: Option<&Array>) -> Result<()> {
    let _part = step_profile::part("hand the step to the GPU");
    MlxExecPolicy::new().async_eval(std::iter::once(id).chain(row))?;
    TOKEN_DISPATCHES.with(|n| n.set(n.get() + 1));
    Ok(())
}

/// Wait for a dispatched look-ahead the run will never read back (no host read): the device work
/// it enqueued finishes inside the request that enqueued it. Counted ([`drained_tokens`]).
fn drain_token(token: &SampledToken) -> Result<()> {
    if let SampledToken::Device(id) = token {
        MlxExecPolicy::new().materialize(id)?;
    }
    #[cfg(test)]
    DRAINED_TOKENS.with(|n| n.set(n.get() + 1));
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Discarded look-aheads [`drain_token`] waited for on this thread.
    static DRAINED_TOKENS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many discarded look-aheads this thread's pipelined loops waited for before returning.
#[cfg(test)]
fn drained_tokens() -> u64 {
    DRAINED_TOKENS.with(std::cell::Cell::get)
}

/// How many drawn tokens this thread's decode loops handed to the device ahead of their
/// read-back ([`dispatch_token`]).
#[cfg(test)]
fn token_dispatches() -> u64 {
    TOKEN_DISPATCHES.with(std::cell::Cell::get)
}

/// The pipelined token-at-a-time loop (story sc-24439) from `pending` — a drawn token not yet
/// emitted whose forward has not run, the next position of `cache` — to the end of the run, or
/// until the `paused` proposer is to draft again (SW-7386); returns which. `retire_on_first_read`
/// is an array the first read-back retires (the prefill logits).
///
/// Step `t + 1`'s forward and draw are enqueued on step `t`'s unread token and handed to the
/// device before step `t`'s id is read back, so the device computes the next step while the host
/// commits this one. `pending` itself — and every token drawn without a look-ahead — is handed to
/// the device first (sc-24446): otherwise its read-back, queued behind step `t + 1`, waits for
/// that whole forward. The run's first token (an empty `generated`) — and every token until the
/// caller has delivered one (`delivered`, at most [`FIRST_DELIVERY_HOLD_STEPS`] of them) — is read
/// back before the step after it is built at all, so the first delivered token never waits for a
/// look-ahead's host-side graph build and dispatch. The
/// look-ahead is never enqueued past the budget, and a
/// look-ahead enqueued behind the token that ends the run is discarded unread and counted
/// ([`SpeculativeStats::discarded`]). The caller has checked the draws are device-resident and
/// independent of the host (no constraint, a sampler that does not read the history).
#[allow(clippy::too_many_arguments)]
fn pipelined_steps<T: SpeculativeTarget + ?Sized, P: Proposer<T> + ?Sized>(
    target: &T,
    cache: &mut T::Cache,
    position_delta: i32,
    mut pending: SampledToken,
    mut retire_on_first_read: Option<Array>,
    mut pending_cost: Option<StepCost>,
    controller: &mut AdaptiveSpeculativeController,
    state: PlainState<'_>,
    mut paused: Option<PausedProposer<'_, P>>,
    config: &GenerationConfig,
    sampler: &mut dyn TokenSampler,
    should_stop: Option<&dyn Fn() -> bool>,
    delivered: Option<&dyn Fn() -> bool>,
    cancel: &CancelFlag,
    clock: Option<&dyn DecodeClock>,
    on_event: &mut dyn FnMut(StreamEvent),
) -> Result<PlainEnd> {
    let want_hidden = paused
        .as_ref()
        .is_some_and(|paused| paused.proposer.wants_hidden());
    // Whether the paused proposer drafts after the token `pending` holds.
    let mut drafting = false;
    let PlainState {
        history,
        generated,
        stats,
        release,
    } = state;
    if let SampledToken::Device(id) = &pending {
        let t0 = clock.map(|c| c.now());
        dispatch_token(id, None)?;
        let dispatch_ns = clock_elapsed_ns(clock, t0);
        record_phase_step(&mut stats.phase_timings, dispatch_ns, 0, 0);
        if let Some(cost) = pending_cost.as_mut() {
            cost.verify_ns = cost.verify_ns.saturating_add(dispatch_ns);
            cost.total_ns = cost.total_ns.saturating_add(dispatch_ns);
        }
    }
    // Until the caller has delivered its first token, every token is read back and emitted
    // before anything is enqueued behind it: the look-ahead's graph build and dispatch are host
    // time spent ahead of the read, and they would add to the time to the first *delivered*
    // token (sc-24446) — the run's token 0, or a later one when the caller holds the first
    // tokens back ([`EngineOptions::delivered`]; a thinking model's opening marker). The next
    // step is then enqueued and dispatched as soon as the token is out, and once the caller has
    // delivered (or after [`FIRST_DELIVERY_HOLD_STEPS`] held tokens) every step overlaps the
    // read of the one before it.
    let holding = |generated: &[i32]| {
        generated.is_empty()
            || (generated.len() < FIRST_DELIVERY_HOLD_STEPS
                && delivered.is_some_and(|delivered| !delivered()))
    };
    loop {
        // Enqueue step t + 1 on step t's unread token, then read step t back while the device
        // runs it. Never past the budget; a host draw is already read back, so it waits.
        let ahead = if !drafting
            && !holding(generated)
            && pending.is_device()
            && generated.len() + 1 < config.max_new_tokens
        {
            let t0 = clock.map(|c| c.now());
            let position = target.cache_len(cache) + position_delta;
            let out = target.forward(
                cache,
                &pending.input()?,
                position,
                LogitsScope::Last,
                want_hidden,
            )?;
            let next = sampler.sample(&out.logits, history, None)?;
            if let SampledToken::Device(id) = &next {
                dispatch_token(id, out.hidden.as_ref())?;
            }
            let verify_ns = clock_elapsed_ns(clock, t0);
            record_phase_step(&mut stats.phase_timings, verify_ns, 0, 0);
            stats.forwards += 1;
            stats.pipelined += 1;
            let cost = StepCost {
                verify_ns,
                total_ns: verify_ns,
                host_syncs: u64::from(!next.is_device()),
                ..StepCost::default()
            };
            Some((next, out.hidden, position, cost))
        } else {
            None
        };
        let draft_input = if drafting {
            Some(pending.input()?)
        } else {
            None
        };
        let decide_clock = clock.map(|c| c.now());
        let waiting = step_profile::part("wait for the token");
        let token = pending.resolve()?;
        drop(waiting);
        let sync_ns = clock_elapsed_ns(clock, decide_clock);
        record_phase_step(&mut stats.phase_timings, 0, sync_ns, 0);
        // The initial draw from the prefill is outside decode-step cost, just as in
        // the ordinary loop. Every subsequent token carries its own forward cost.
        if let Some(mut cost) = pending_cost.take() {
            cost.sync_ns = cost.sync_ns.saturating_add(sync_ns);
            cost.total_ns = cost.total_ns.saturating_add(sync_ns);
            cost.host_syncs = cost
                .host_syncs
                .saturating_add(u64::from(pending.is_device()));
            controller.record_step_cost(cost, 1);
        }
        // The first read-back evaluated the prefill: its prompt-length logits retire here and
        // the post-prefill buffer release rides the first `advance` below.
        drop(retire_on_first_read.take());
        let end = if config.stop_tokens.contains(&token) {
            Some(FinishReason::StopToken)
        } else {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
            on_event(StreamEvent::Token {
                id: token,
                step: generated.len(),
            });
            generated.push(token);
            history.push(token);
            if should_stop.is_some_and(|stop| stop()) {
                Some(FinishReason::Stopped)
            } else if generated.len() >= config.max_new_tokens {
                Some(FinishReason::MaxTokens)
            } else if cancel.is_cancelled() {
                Some(FinishReason::Cancelled)
            } else {
                None
            }
        };
        if let Some(end) = end {
            if let Some((ahead, _, _, mut cost)) = ahead {
                // An end the loop could not foresee (a stop token, a caller stop, a cancel): the
                // look-ahead is already on the device, enqueued but never read back or emitted.
                // Wait for it here so its device time lands in this request rather than in the
                // next request's prefill (sc-24446); the cache row it wrote is past
                // `committed_cache_len`.
                stats.discarded += 1;
                let t0 = clock.map(|c| c.now());
                drain_token(&ahead)?;
                let drain_ns = clock_elapsed_ns(clock, t0);
                record_phase_step(&mut stats.phase_timings, drain_ns, 0, 0);
                cost.verify_ns = cost.verify_ns.saturating_add(drain_ns);
                cost.total_ns = cost.total_ns.saturating_add(drain_ns);
                cost.host_syncs = cost.host_syncs.saturating_add(u64::from(ahead.is_device()));
                // The drained look-ahead consumed work but contributed no committed token.
                controller.record_step_cost(cost, 0);
            }
            return Ok(PlainEnd::Finished(end));
        }
        release.advance(1);
        if let Some(input) = draft_input {
            return Ok(PlainEnd::Draft { token, input });
        }
        if paused.is_some() {
            let generated_tokens = generated.len() as u64;
            drafting =
                controller.observe_plain(history, generated_tokens) != AdaptiveAction::Continue;
        }
        let (next, row, position, mut cost) = match ahead {
            // The step after `token` is enqueued already: the proposer drafts after its token.
            Some(ahead) => ahead,
            None if drafting => {
                return Ok(PlainEnd::Draft {
                    token,
                    input: input_ids(&[token]),
                });
            }
            None => {
                let t0 = clock.map(|c| c.now());
                let position = target.cache_len(cache) + position_delta;
                let out = target.forward(
                    cache,
                    &input_ids(&[token]),
                    position,
                    LogitsScope::Last,
                    want_hidden,
                )?;
                stats.forwards += 1;
                let next = sampler.sample(&out.logits, history, None)?;
                // Handed to the device now, so its read-back never waits for the step enqueued
                // behind it on the next iteration.
                if let SampledToken::Device(id) = &next {
                    dispatch_token(id, out.hidden.as_ref())?;
                }
                let verify_ns = clock_elapsed_ns(clock, t0);
                record_phase_step(&mut stats.phase_timings, verify_ns, 0, 0);
                let cost = StepCost {
                    verify_ns,
                    total_ns: verify_ns,
                    host_syncs: u64::from(!next.is_device()),
                    ..StepCost::default()
                };
                (next, out.hidden, position, cost)
            }
        };
        stats.verify_steps += 1;
        if let Some(paused) = paused.as_mut() {
            let feed_clock = clock.map(|c| c.now());
            cost.host_syncs = cost
                .host_syncs
                .saturating_add(paused.fed(target, token, row, position)?);
            cost.total_ns = cost
                .total_ns
                .saturating_add(clock_elapsed_ns(clock, feed_clock));
        }
        pending = next;
        pending_cost = Some(cost);
    }
}

/// The run's measured report. Backend features MLX does not have (CUDA graphs, NVFP4
/// projections) report `none`; the fused primitives report the routes the run's ops took
/// (`fused`, the tally since the run started).
fn report<T: SpeculativeTarget + ?Sized>(
    target: &T,
    proposer: ProposerKind,
    drafts: usize,
    stats: &SpeculativeStats,
    adaptive_speculative: Option<AdaptiveSpeculativeReport>,
    sampler: Option<SamplerPath>,
    fused: core_llm::FusedTally,
) -> DecodeReport {
    let path = match proposer {
        ProposerKind::None => "step_model",
        ProposerKind::Mtp => "mtp",
        ProposerKind::PromptLookup => "prompt_lookup",
        ProposerKind::DraftModel => "draft_model",
        ProposerKind::BlockDraft => "block_draft",
    };
    let none = || PathReport {
        path: "none".into(),
        reason: None,
    };
    DecodeReport {
        path: path.into(),
        proposer,
        draft_tokens: (proposer != ProposerKind::None)
            .then(|| u32::try_from(drafts).unwrap_or(u32::MAX)),
        // The provider names the draft weights it resident-loaded (SW-F360 E8).
        draft: None,
        sampler: sampler.map_or_else(|| "none".to_string(), |p| p.to_string()),
        kv_cache: target.kv_cache_label().into(),
        attention: target.attention_label().into(),
        cuda_graphs: CudaGraphsReport {
            enabled: false,
            path: "none".into(),
            ..CudaGraphsReport::default()
        },
        graph_path: "none".into(),
        nvfp4_projections: none(),
        fused_primitives: fused.path_report(),
        target_forwards: stats.forwards as u64,
        // The engine prefills the prompt (or counts a caller's prefill) as one forward; a caller
        // whose prefill took more adds them (sc-24437).
        prefill_forwards: 1,
        proposed_tokens: stats.proposed as u64,
        accepted_tokens: stats.accepted as u64,
        verify_steps: stats.verify_steps as u64,
        replay_forwards: stats.replays as u64,
        // A pipelined loop's look-ahead enqueued and never read back (counted in
        // `target_forwards`), so `target_forwards == prefill + verify + replay + discarded`.
        discarded_forwards: stats.discarded as u64,
        speculative_demoted_at: stats.demoted_at.map(|n| n as u64),
        speculative_monitor: stats.monitor,
        prefix_hit_tokens: 0,
        prefix_cache: none(),
        prefix_checkpoints: None,
        adaptive_speculative,
        fallbacks: Vec::new(),
        tree_verify: stats.tree,
        draft_time: stats.draft_time,
        phase_timings: stats.phase_timings,
    }
}

/// A verify decision: the committed run, the accepted draft count and, when the run's last token
/// came from [`TokenSampler::sample`], that draw as drawn (possibly device-resident) so the next
/// forward can consume it without a read-back.
pub(crate) struct Decision {
    pub(crate) committed: Vec<i32>,
    pub(crate) accepted: usize,
    pub(crate) last: Option<SampledToken>,
}

impl Decision {
    /// A reply stream can require the terminal token for framing and training
    /// traces. Avoid advancing either KV or the draft's hidden history beyond it.
    fn retain_through_terminal(&mut self, ids: &[u32], drafts: &mut Vec<i32>) {
        if ids.is_empty() {
            return;
        }
        if let Some(pos) = self
            .committed
            .iter()
            .position(|&id| ids.contains(&(id as u32)))
        {
            if pos < self.accepted {
                self.accepted = pos + 1;
                drafts.truncate(self.accepted);
                self.last = None;
            }
            self.committed.truncate(pos + 1);
        }
    }
}

#[cfg(test)]
#[test]
fn glimmer_terminal_keeps_eom_and_excludes_verified_rows_past_eot() {
    use core_llm::glimmer::{EOM, EOS_IDS};
    let mut drafts = vec![EOM as i32, 7, EOS_IDS[1] as i32, 9];
    let mut decision = Decision {
        accepted: drafts.len(),
        committed: [drafts.as_slice(), &[10]].concat(),
        last: None,
    };
    decision.retain_through_terminal(&EOS_IDS, &mut drafts);
    assert_eq!(decision.committed, vec![EOM as i32, 7, EOS_IDS[1] as i32]);
    assert_eq!(decision.accepted, 3);
    assert_eq!(drafts, decision.committed);
}

/// The verify decision. Returns the committed run (accepted drafts + the bonus / correction token)
/// and the accepted draft count.
///
/// A step with **no drafts** has no decision to make: its one row is an ordinary draw, exactly the
/// token-at-a-time loop's. With drafts: a plain greedy, unconstrained run takes every row's argmax
/// in one transfer and applies [`greedy_commit`]; a penalized or constrained greedy run draws each
/// row on the host with the running history; a stochastic run applies the distribution-preserving
/// [`accept_token`] test per draft and draws the bonus from the row past the last accepted draft.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_with_drafts(
    logits: &Array,
    drafts: &Drafts,
    dists: &[Vec<(i32, f32)>],
    device_draft_logits: &[Array],
    history: &[i32],
    config: &GenerationConfig,
    sampler: &mut dyn TokenSampler,
    constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<(Vec<i32>, Decision)> {
    if drafts.is_empty() {
        let token = draw_packed(logits, history, sampler, constraint)?;
        return Ok((
            Vec::new(),
            Decision {
                committed: vec![token.resolve()?],
                accepted: 0,
                last: Some(token),
            },
        ));
    }
    let rows = match logits.shape() {
        [_, n, _] => *n as usize,
        _ => 1,
    };
    if rows != drafts.len() + 1 {
        return Err(Error::Msg(format!(
            "verify returned {rows} positions for {} drafts",
            drafts.len()
        )));
    }
    if config.sampling.is_plain_greedy() && constraint.is_none() {
        let (target_argmax, mut draft_ids) = match drafts {
            Drafts::Host(d) => (sampler.argmax_rows(logits)?, d.clone()),
            Drafts::Device(d) => {
                let argmax = sampler.argmax_rows_array(logits)?;
                materialize_argmax_and_drafts(&argmax, d)?
            }
        };
        if let Some(stop) = draft_ids
            .iter()
            .position(|t| config.stop_tokens.contains(t))
        {
            draft_ids.truncate(stop + 1);
        }
        let (mut committed, accepted) =
            greedy_commit(&target_argmax[..=draft_ids.len()], &draft_ids);
        if let Some(stop) = committed
            .iter()
            .position(|t| config.stop_tokens.contains(t))
        {
            committed.truncate(stop + 1);
        }
        return Ok((
            draft_ids,
            Decision {
                committed,
                accepted,
                last: None,
            },
        ));
    }
    let mut draft_ids = match drafts {
        Drafts::Host(d) => d.clone(),
        Drafts::Device(d) => read_i32_array(d)?,
    };
    if let Some(stop) = draft_ids
        .iter()
        .position(|t| config.stop_tokens.contains(t))
    {
        draft_ids.truncate(stop + 1);
    }
    let decision = decide(
        logits,
        &draft_ids,
        dists,
        device_draft_logits,
        history,
        config,
        sampler,
        constraint,
    )?;
    Ok((draft_ids, decision))
}

#[allow(clippy::too_many_arguments)]
fn decide(
    logits: &Array,
    drafts: &[i32],
    dists: &[Vec<(i32, f32)>],
    device_draft_logits: &[Array],
    history: &[i32],
    config: &GenerationConfig,
    sampler: &mut dyn TokenSampler,
    mut constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<Decision> {
    if drafts.is_empty() {
        let token = draw_packed(logits, history, sampler, constraint)?;
        return Ok(Decision {
            committed: vec![token.resolve()?],
            accepted: 0,
            last: Some(token),
        });
    }
    let greedy = config.sampling.temperature <= 0.0;
    if config.sampling.is_plain_greedy() && constraint.is_none() {
        let target_argmax = sampler.argmax_rows(logits)?;
        let (mut committed, accepted) = greedy_commit(&target_argmax, drafts);
        if let Some(stop) = committed
            .iter()
            .position(|t| config.stop_tokens.contains(t))
        {
            committed.truncate(stop + 1);
        }
        return Ok(Decision {
            committed,
            accepted,
            last: None,
        });
    }

    if sampler.supports_device_verify() {
        let vocab = *logits.shape().last().unwrap_or(&0) as usize;
        let masks = collect_linear_masks(drafts, &config.stop_tokens, vocab, &mut constraint);
        let borrowed_masks: Vec<Option<PackedMaskSlice<'_>>> = masks
            .iter()
            .map(|m| {
                m.as_ref().map(|p| PackedMaskSlice {
                    words: Cow::Borrowed(p.words.as_ref()),
                    cache_id: p.cache_id,
                    any_allowed: p.any_allowed,
                })
            })
            .collect();
        if greedy {
            let mut extra_storage: Vec<Vec<i32>> = Vec::with_capacity(drafts.len() + 1);
            for r in 0..=drafts.len() {
                extra_storage.push(drafts[..r].to_vec());
            }
            let extra_refs: Vec<&[i32]> = extra_storage.iter().map(Vec::as_slice).collect();
            let targets =
                sampler.argmax_masked_rows(logits, history, &extra_refs, &borrowed_masks)?;
            let (mut committed, accepted) = greedy_commit(&targets, drafts);
            if let Some(stop) = committed
                .iter()
                .position(|t| config.stop_tokens.contains(t))
            {
                committed.truncate(stop + 1);
            }
            return Ok(Decision {
                committed,
                accepted,
                last: None,
            });
        }
        let dev_dists: Vec<DeviceDraftDist<'_>> = (0..drafts.len())
            .map(|i| {
                if let Some(dl) = device_draft_logits.get(i) {
                    DeviceDraftDist::DeviceLogits(dl)
                } else if let Some(q) = dists.get(i) {
                    DeviceDraftDist::Sparse(q)
                } else {
                    DeviceDraftDist::PointMass
                }
            })
            .collect();
        let (committed, accepted) = sampler.verify_linear(
            logits,
            drafts,
            &dev_dists,
            history,
            &config.stop_tokens,
            &borrowed_masks,
        )?;
        return Ok(Decision {
            committed,
            accepted,
            last: None,
        });
    }

    let mut committed = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    let mut running = history.to_vec();
    for (i, &draft) in drafts.iter().enumerate() {
        let row = logits_row(logits, i as i32)?;
        let mask = constraint.as_mut().map(|c| c.allowed());
        let outcome = if greedy {
            let target = sampler.sample(&row, &running, mask)?.resolve()?;
            if target == draft {
                Acceptance::Accepted(draft)
            } else {
                Acceptance::Rejected(target)
            }
        } else {
            let target = sampler.distribution(&row, &running, mask)?;
            let point_mass;
            let q = match dists.get(i) {
                Some(q) => q.as_slice(),
                None => {
                    point_mass = [(draft, 1.0)];
                    &point_mass[..]
                }
            };
            let (u_accept, u_resample) = (sampler.uniform(), sampler.uniform());
            accept_token(&target, q, draft, u_accept, u_resample)
        };
        let token = outcome.token();
        committed.push(token);
        if outcome.is_accepted() {
            accepted += 1;
        }
        let stop = config.stop_tokens.contains(&token);
        if !stop {
            if let Some(c) = constraint.as_mut() {
                c.accept(token);
            }
            running.push(token);
        }
        if stop || !outcome.is_accepted() {
            return Ok(Decision {
                committed,
                accepted,
                last: None,
            });
        }
    }
    // Every draft accepted: the bonus from the position past the last draft.
    let row = logits_row(logits, drafts.len() as i32)?;
    let mask = constraint.as_mut().map(|c| c.allowed());
    let bonus = sampler.sample(&row, &running, mask)?;
    committed.push(bonus.resolve()?);
    Ok(Decision {
        committed,
        accepted,
        last: Some(bonus),
    })
}

/// Position `i`'s logits row `[1, vocab]` from an all-positions `[1, n, vocab]` block.
fn logits_row(all: &Array, i: i32) -> Result<Array> {
    let idx = Array::from_slice(&[i], &[1]);
    let sh = all.shape();
    Ok(all.take_axis(&idx, 1)?.reshape(&[sh[0], sh[2]])?)
}

/// Rows `start .. start + len` of the sequence axis of `[1, n, hidden]`.
pub(crate) fn seq_rows(a: &Array, start: i32, len: i32) -> Result<Array> {
    let indices: Vec<i32> = (start..start + len).collect();
    Ok(a.take_axis(Array::from_slice(&indices, &[len]), 1)?)
}

/// The last sequence row of `[1, n, hidden]`, `[1, 1, hidden]`.
fn last_row(hidden: &Array) -> Result<Array> {
    let n = hidden.shape()[1];
    seq_rows(hidden, n - 1, 1)
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
pub(crate) mod tree_tests;

#[cfg(test)]
mod adaptive_tests;
